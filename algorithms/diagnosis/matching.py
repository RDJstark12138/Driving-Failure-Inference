"""Match selected target feedback to historical cases on identical scenes.

MAE compares every selected scene equally. For a binary metric, balanced error
weights target classes 0 and 1 equally and is undefined when either is absent.
All nearest ties are retained before display rounding.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import numpy as np

METRIC_KEYS = ("aggregate_score", "collision_event", "road_departure_event", "destination_reached", "ttc_pass", "comfort_pass")
METRIC_LABELS = ("综合得分", "碰撞避免", "边界保持", "任务完成", "TTC安全", "舒适控制")
RAW_LABELS = ("aggregate_score", "碰撞指示", "越界指示", "完成指示", "TTC通过", "舒适通过")
HIGHER_IS_BETTER = (True, False, False, True, True, True)
TIE_ATOL = 1e-12


def nearest_ties(distances: Sequence[float], case_ids: Sequence[str], *, atol: float = TIE_ATOL) -> list[str]:
    """Return every case at the minimum finite distance, in library order."""
    values = np.asarray(distances, dtype=float)
    if values.ndim != 1 or len(values) != len(case_ids) or not len(values):
        raise ValueError("distance and case identifier axes must be nonempty and equal")
    if not np.isfinite(values).all() or not math.isfinite(atol) or atol < 0:
        raise ValueError("distances and tolerance must be finite")
    best = float(values.min())
    return [str(case_ids[i]) for i in np.flatnonzero(np.abs(values - best) <= atol)]


def compare_metric(historical: np.ndarray, target: np.ndarray, case_ids: Sequence[str], *, binary: bool) -> dict:
    """Compare [case, selected scene] responses against a selected target vector."""
    a, y = np.asarray(historical, dtype=float), np.asarray(target, dtype=float)
    if a.ndim != 2 or y.ndim != 1 or a.shape != (len(case_ids), len(y)) or not len(y):
        raise ValueError("expected historical[case, scene] and nonempty target[scene]")
    if not np.isfinite(a).all() or not np.isfinite(y).all():
        raise ValueError("matching requires measured finite original metrics")
    if binary and (not np.isin(a, (0, 1)).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("binary metrics must contain only 0 and 1")
    error = np.abs(a - y[None, :])
    mae = error.mean(axis=1)
    n0, n1 = int((y == 0).sum()), int((y == 1).sum())
    balanced = None
    if binary and n0 and n1:
        balanced = .5 * (error[:, y == 0].mean(axis=1) + error[:, y == 1].mean(axis=1))
    details = []
    for i, case_id in enumerate(case_ids):
        details.append({
            "case": str(case_id), "mae": float(mae[i]),
            "balanced_error": None if balanced is None else float(balanced[i]),
            "case_mean_same_scenes": float(a[i].mean()),
            "exact_agree": int((error[i] <= TIE_ATOL).sum()),
            "target1_case0": None if not binary else int(((y == 1) & (a[i] == 0)).sum()),
            "target0_case1": None if not binary else int(((y == 0) & (a[i] == 1)).sum()),
        })
    return {
        "mae": mae.tolist(),
        "balanced_error": [None] * len(case_ids) if balanced is None else balanced.tolist(),
        "nearest_mae": nearest_ties(mae, case_ids),
        "nearest_balanced": None if balanced is None else nearest_ties(balanced, case_ids),
        "best_mae": float(mae.min()),
        "best_balanced": None if balanced is None else float(balanced.min()),
        "target_mean": float(y.mean()), "target0": n0, "target1": n1,
        "n_discriminative": int((np.ptp(a, axis=0) > TIE_ATOL).sum()),
        "case_results": details,
    }


def _validate_cube(cube: np.ndarray, scene_ids: Sequence[str], case_ids: Sequence[str]) -> np.ndarray:
    cube = np.asarray(cube, dtype=float)
    if cube.shape != (len(case_ids), len(scene_ids), len(METRIC_KEYS)):
        raise ValueError("case cube must have axes [case, scene, original six metrics]")
    if not len(case_ids) or len(set(case_ids)) != len(case_ids) or len(set(scene_ids)) != len(scene_ids):
        raise ValueError("case and scene identifiers must be nonempty and unique")
    if not np.isfinite(cube).all() or (cube < 0).any() or (cube > 1).any():
        raise ValueError("original metrics must be finite values in [0, 1]")
    if not np.isin(cube[:, :, 1:], (0, 1)).all():
        raise ValueError("the five original event/pass metrics must be binary")
    return cube


def _profile(case_id: str, source: Mapping | None) -> dict:
    """Normalize external language profiles without inheriting unrelated labels."""
    source = source or {}
    statements = source.get("metric_specific_statements", {})
    return {
        "case": case_id, "case_id": str(source.get("case_id", case_id)),
        "one_sentence": str(source.get("one_sentence", "")),
        "metric_specific_statements": {k: str(statements.get(k, "")) for k in METRIC_KEYS},
    }


def build_payload(
    case_cube: np.ndarray, scene_ids: Sequence[str], trajectories: Mapping[str, Sequence[Mapping]],
    *, case_ids: Sequence[str] | None = None, profiles: Mapping[str, Mapping] | None = None,
    scene_maneuvers: Mapping[str, str] | None = None, method_names: Mapping[str, str] | None = None,
) -> dict:
    """Build a browser payload using only each trajectory's selected feedback.

    A trajectory consists of batches with ``indices`` and ``feedback`` fields.
    The batch boundaries, not each serialized row, define cumulative updates.
    """
    case_cube = np.asarray(case_cube, dtype=float)
    if case_cube.ndim != 3:
        raise ValueError("case cube must have three axes")
    scene_ids = [str(s) for s in scene_ids]
    case_ids = list(case_ids) if case_ids is not None else [f"D{i+1:02d}" for i in range(np.shape(case_cube)[0])]
    cube = _validate_cube(case_cube, scene_ids, case_ids)
    profiles, scene_maneuvers, method_names = profiles or {}, scene_maneuvers or {}, method_names or {}
    out = {
        "schema": "autodiagnose.ability_match.web.v2", "metric_order": list(METRIC_KEYS),
        "case_order": case_ids,
        "metrics": [{"key": k, "label": METRIC_LABELS[m], "raw_label": RAW_LABELS[m],
                     "higher_is_better": HIGHER_IS_BETTER[m], "is_binary": m > 0}
                    for m, k in enumerate(METRIC_KEYS)],
        "cases": [_profile(case_id, profiles.get(case_id)) for case_id in case_ids], "arms": {},
    }
    if not trajectories:
        raise ValueError("provide at least one selected-feedback trajectory")
    for method, batches in trajectories.items():
        indices, feedback, rounds, checkpoints = [], [], [], []
        if not batches:
            raise ValueError("a trajectory must contain at least one measured batch")
        for b, batch in enumerate(batches):
            ids = batch.get("indices", [])
            yy = batch.get("feedback", [])
            if not ids or len(ids) != len(yy):
                raise ValueError("every batch needs matching nonempty indices and feedback")
            if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or not 0 <= i < len(scene_ids) for i in ids):
                raise ValueError("selected scene indices must be integers inside the historical scene axis")
            indices.extend(int(i) for i in ids); feedback.extend(yy)
            rounds.extend([int(batch.get("round", b))] * len(ids)); checkpoints.append(len(indices))
        if len(set(indices)) != len(indices):
            raise ValueError("selected scenes must be permanently without replacement")
        y = np.asarray(feedback, dtype=float)
        if y.shape != (len(indices), len(METRIC_KEYS)) or not np.isfinite(y).all() or (y < 0).any() or (y > 1).any():
            raise ValueError("selected target feedback must be finite [selected scene, original six]")
        if not np.isin(y[:, 1:], (0, 1)).all():
            raise ValueError("selected event/pass feedback must be binary")
        a = cube[:, indices, :]
        prefixes = []
        for n in checkpoints:
            rows = [compare_metric(a[:, :n, m], y[:n, m], case_ids, binary=m > 0) for m in range(6)]
            prefixes.append({"n": n, "is_update_boundary": True, "metrics": rows})
        series = [{"record": i+1, "round": rounds[i], "scene_index": idx, "scene_id": scene_ids[idx],
                   "maneuver": str(scene_maneuvers.get(scene_ids[idx], "unknown")), "target": y[i].tolist(),
                   "is_update_boundary": i+1 in checkpoints} for i, idx in enumerate(indices)]
        out["arms"][str(method)] = {
            "name": str(method_names.get(method, method)), "n": len(indices), "checkpoints": checkpoints,
            "series": series, "case_values": a.tolist(), "prefix": prefixes,
            "target_means_raw6": y.mean(axis=0).tolist(),
        }
    return out
