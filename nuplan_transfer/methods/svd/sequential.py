"""Cumulative historical SVD calibration with risk-only acquisition."""
from __future__ import annotations

import numpy as np

from nuplan_transfer.acquisition import select_risk
from nuplan_transfer.calibration import calibrated
from nuplan_transfer.methods.svd.legacy import response_basis
from nuplan_transfer.schema import validate_prediction_inputs

POLICIES = ("risk",)
# Compatibility for old script imports, never an active acquisition allocation.
MIXED_ROLES = ()


class SequentialSVD:
    """Keep historical bases frozen; update only from revealed target results."""

    def __init__(self, case_cube, *, rank=4, ridge=4.0):
        if isinstance(ridge, bool) or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("ridge must be finite and positive")
        self.mean, self.bases = response_basis(case_cube, max_rank=rank)
        self.ridge = float(ridge)
        self.indices = np.empty(0, dtype=int)
        self.observed = np.empty((0, 6))
        self.predictions = self.mean.copy()

    def fit(self, indices, observed):
        _, indices, observed = validate_prediction_inputs(
            np.broadcast_to(self.mean, (2, *self.mean.shape)), indices, observed
        )
        binary = observed[:, 1:][np.isfinite(observed[:, 1:])]
        if not np.isin(binary, [0, 1]).all():
            raise ValueError("Non-Score observations must be binary or missing")
        self.indices, self.observed = indices, observed
        self.predictions = calibrated(
            self.mean, indices, observed, ridge=self.ridge,
            basis=self.bases, expected_count=None,
        )
        return self.predictions.copy()

    def select_batch(self, candidates, *, policy="risk", batch_size=10,
                     rng=None, scene_ids=None):
        if policy != "risk":
            raise ValueError("Only risk acquisition is supported by the active workflow")
        return select_risk(self.predictions, candidates, self.indices,
                           batch_size=batch_size, scene_ids=scene_ids)
