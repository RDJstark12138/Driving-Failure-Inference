"""Shared risk-only acquisition; accepts predictions, never unrevealed labels."""
from __future__ import annotations

import numpy as np


def select_risk(predictions, candidates, observed_indices, *, batch_size=10, scene_ids=None):
    values = np.asarray(predictions, dtype=float)
    raw = np.asarray(candidates)
    if values.ndim != 2 or values.shape[1] != 6:
        raise ValueError("predictions must have shape [scenes,6]")
    if raw.ndim != 1 or raw.dtype.kind not in "iu" or len(np.unique(raw)) != len(raw):
        raise ValueError("Candidate indices must be distinct integers")
    if (raw < 0).any() or (raw >= len(values)).any():
        raise ValueError("Candidate outside scene range")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    names = np.arange(len(values)).astype(str) if scene_ids is None else np.asarray(scene_ids)
    if names.shape != (len(values),) or len(set(names)) != len(names):
        raise ValueError("scene_ids must be distinct and match the scene count")
    remaining = raw[~np.isin(raw, observed_indices)]
    p = values[remaining, 1:3]
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Risk predictions must be finite and in [0,1]")
    # Ranking heuristic, NOT a calibrated joint probability.
    scores = 1 - (1 - p[:, 0]) * (1 - p[:, 1])
    order = np.lexsort((names[remaining], -scores))[:batch_size]
    return [(int(remaining[k]), "risk", float(scores[k])) for k in order]
