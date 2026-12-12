"""Rank predicted target weaknesses, without reading target query answers."""
from __future__ import annotations

import numpy as np

from .schema import METRICS


def recommend(predictions, scene_ids, candidate_indices, *, top_k=20, rank_by="risk"):
    if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    values = np.asarray(predictions, float)
    if values.shape != (len(scene_ids), len(METRICS)):
        raise ValueError("predictions must have shape [scenes,6]")
    if len(set(scene_ids)) != len(scene_ids) or any(not isinstance(identity, str) or not identity for identity in scene_ids):
        raise ValueError("scene_ids must be distinct nonempty strings")
    finite = np.isfinite(values)
    if np.isinf(values).any() or ((values[finite] < 0) | (values[finite] > 1)).any():
        raise ValueError("predictions must be in [0,1], or NaN for unavailable values")
    candidates = np.asarray(candidate_indices)
    if (candidates.ndim != 1 or (candidates.size and candidates.dtype.kind not in "iu")
            or any(isinstance(item, (bool, np.bool_)) for item in candidate_indices)
            or len(np.unique(candidates)) != len(candidates)
            or np.any(candidates < 0) or np.any(candidates >= len(scene_ids))):
        raise ValueError("candidate_indices must be distinct integer indices inside the scene range")
    if rank_by == "risk":
        collision_event, road_departure_event = values[:, 1], values[:, 2]
        scores = 1 - (1 - collision_event) * (1 - road_departure_event)
    elif rank_by in METRICS:
        scores = values[:, METRICS.index(rank_by)]
        if rank_by not in ("collision_event", "road_departure_event"):
            scores = 1 - scores
    else:
        raise ValueError("rank_by must be risk or one of the six metric names")
    eligible = [int(index) for index in candidate_indices if np.isfinite(scores[index])]
    ordered = sorted(eligible, key=lambda index: (-scores[index], scene_ids[index]))[:top_k]
    return [dict(rank=position + 1, scene_id=scene_ids[index], weakness_score=float(scores[index]))
            for position, index in enumerate(ordered)]
