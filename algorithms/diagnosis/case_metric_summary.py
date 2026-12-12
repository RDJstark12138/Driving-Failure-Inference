"""Metric-specific reference portraits from the experiment's historical matrix.

These are reference-case measurements, not target findings or causal claims.
Target outcomes and future target feedback are never used in these summaries.
"""
from collections import defaultdict

import numpy as np

from ..quality import QUALITY_BINARY, QUALITY_METRICS


def build_case_metric_summaries(cube, case_ids, scene_ids, metrics, metadata):
    cube = np.asarray(cube, dtype=float)
    if cube.shape != (len(case_ids), len(scene_ids), len(metrics)):
        raise ValueError("Case metric summary axes do not match the matrix")
    items = metadata.get("items", []) if isinstance(metadata, dict) else metadata
    by_id = {item["scene_id"]: item for item in items}
    groups = {"maneuver": defaultdict(list), "family": defaultdict(list)}
    for index, scene in enumerate(scene_ids):
        for field, rows in groups.items():
            value = by_id.get(scene, {}).get(field)
            if value:
                rows[value].append(index)

    def summarize(vector, metric):
        known = vector[np.isfinite(vector)]
        return dict(evaluable=int(known.size), unavailable=int(vector.size-known.size),
                    mean=float(known.mean()) if known.size else None,
                    failed=int((known == 0).sum()) if metric in QUALITY_BINARY else None)

    result = {}
    for case_index, case_id in enumerate(case_ids):
        result[case_id] = {}
        for column, metric in enumerate(metrics):
            if metric not in QUALITY_METRICS:
                continue
            vector = cube[case_index, :, column]
            result[case_id][metric] = dict(
                **summarize(vector, metric), total=len(scene_ids),
                source="historical_reference_matrix", scope="full_reference_scene_pool",
                groups={field: [dict(key=key, **summarize(vector[indices], metric))
                                for key, indices in rows.items()]
                        for field, rows in groups.items()})
    return result
