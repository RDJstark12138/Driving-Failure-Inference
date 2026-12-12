"""Checkpoint-compatible Top-K SAE and residual-preserving intervention.

For an activation h, z = TopK(ReLU(encoder((h - center) / scale))) and
h_hat = center + scale * decoder(z). Attenuating feature j by a factor a uses
h_prime = h + scale * (a - 1) * z_j * decoder.weight[:, j]. Thus the output
remains in the original activation dimension and a=1 is exactly the identity.

The parameter names and math match the existing Pluto SAE checkpoints. No
driving-model implementation or HEAD checkout is imported by this module.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


LAYER = "planning_decoder.feature_probe"


class TopKSAE(nn.Module):
    """An overcomplete dictionary whose per-vector activations are Top-K sparse."""

    def __init__(self, dim=128, width=512, k=16):
        super().__init__()
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (dim, width, k)):
            raise ValueError("dim, width, and k must be integers")
        if dim < 1 or width < 1 or not 1 <= k <= width:
            raise ValueError("dim and width must be positive; k must be between 1 and width")
        self.dim, self.width, self.k = dim, width, k
        self.register_buffer("center", torch.zeros(dim))
        self.register_buffer("scale", torch.ones(()))
        self.encoder = nn.Linear(dim, width)
        self.decoder = nn.Linear(width, dim, bias=False)
        self.normalize_dictionary()
        with torch.no_grad():
            self.encoder.weight.copy_(self.decoder.weight.T)
            self.encoder.bias.zero_()

    def encode(self, x):
        positive = F.relu(self.encoder((x - self.center) / self.scale))
        values, indices = positive.topk(self.k, dim=-1)
        return torch.zeros_like(positive).scatter(-1, indices, values)

    def forward(self, x):
        z = self.encode(x)
        return self.center + self.scale * self.decoder(z), z

    @torch.no_grad()
    def normalize_dictionary(self):
        self.decoder.weight.div_(self.decoder.weight.norm(dim=0, keepdim=True).clamp_min(1e-8))

    def intervene(self, x, feature, scale):
        if isinstance(feature, bool) or not isinstance(feature, int):
            raise ValueError("feature must be an integer")
        if not 0 <= feature < self.width or not 0 <= scale <= 1:
            raise ValueError("feature out of range or attenuation outside [0, 1]")
        if scale == 1:
            return x
        z = self.encode(x)
        # Keep h - h_hat rather than replacing the complete h by a reconstruction.
        return x + self.scale * (scale - 1) * z[..., feature:feature + 1] * self.decoder.weight[:, feature]

    def intervene_many(self, x, features, scales=0.0):
        """Simultaneous attenuation in THIS dictionary, with one encoding of x.

        Do not repeatedly re-encode after removing each feature: that changes
        Top-K membership and makes the result order dependent. The original
        reconstruction residual, center and 128-dimensional output are kept.
        """
        if not isinstance(features, (list, tuple)) or not features:
            raise ValueError("features must be a nonempty list of unique integers")
        if any(isinstance(f, bool) or not isinstance(f, int) or not 0 <= f < self.width for f in features):
            raise ValueError("feature out of range")
        if len(set(features)) != len(features):
            raise ValueError("duplicate features would double-count a contribution")
        if isinstance(scales, (int, float)) and not isinstance(scales, bool):
            scales = [scales] * len(features)
        if not isinstance(scales, (list, tuple)) or len(scales) != len(features):
            raise ValueError("one attenuation per feature required")
        if any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scales):
            raise ValueError("attenuations must be finite numbers in [0,1]")
        if all(s == 1 for s in scales):
            return x
        if len(features) == 1:
            return self.intervene(x, features[0], scales[0])
        z = self.encode(x)
        factors = x.new_tensor(scales) - 1
        delta = F.linear(z[..., list(features)] * factors, self.decoder.weight[:, list(features)])
        return x + self.scale * delta
