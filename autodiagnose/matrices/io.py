"""Explicit case, scene, and metric ordering for historical response cubes."""
from pathlib import Path

import numpy as np
from ..quality import QUALITY_METRICS, QUALITY_BINARY

PERFORMANCE_METRICS = (
    "aggregate_score", "collision_event", "road_departure_event",
    "destination_reached", "ttc_pass", "comfort_pass",
)
DIAGNOSTIC_METRICS = (
    "response_delay", "braking_deficit", "premature_release",
    "progress_recovery_delay", "reference_path_deviation", "control_reversal",
)
BEHAVIOR4_METRICS = (
    "interaction_risk_mitigation_shortfall", "low_speed_recovery_wait",
    "navigation_reference_path_deviation", "front_vehicle_passage_action",
)
MIXED10_METRICS = PERFORMANCE_METRICS + BEHAVIOR4_METRICS
MIXED13_METRICS = QUALITY_METRICS + BEHAVIOR4_METRICS
METRIC_GROUPS = (PERFORMANCE_METRICS, DIAGNOSTIC_METRICS, BEHAVIOR4_METRICS, MIXED10_METRICS, QUALITY_METRICS, MIXED13_METRICS)
OBSERVATION_STATUSES = ("point", "unknown", "no_exposure", "censored")


def _identities(items, label):
    value = list(items)
    if not value or any(not isinstance(x, str) or not x for x in value) or len(value) != len(set(value)):
        raise ValueError(label + " must be unique nonempty strings")
    return value


def _metric_ids(metrics):
    ids = tuple(_identities(metrics, "metrics"))
    if ids not in METRIC_GROUPS:
        raise ValueError("Use a declared quality9, mixed13, legacy performance6, diagnostic6, behavior4, or mixed10 order")
    return ids


def _unit_interval(values, field):
    observed = values[np.isfinite(values)]
    if np.isinf(values).any() or np.any((observed < 0) | (observed > 1)):
        raise ValueError(f"{field} must be in [0, 1] or missing")


def _validate_cube(cube, case_ids, scene_ids, metrics):
    if cube.shape != (len(case_ids), len(scene_ids), len(metrics)):
        raise ValueError("Cube shape does not match identities")
    _unit_interval(cube, "Values")
    for index, metric in enumerate(metrics):
        if metric in PERFORMANCE_METRICS[1:] or metric in QUALITY_BINARY:
            values = cube[..., index]
            if not np.isin(values[np.isfinite(values)], [0, 1]).all():
                raise ValueError("Outcome indicators must be binary or missing")


def _validate_evidence(cube, status, lower_bound, upper_bound):
    if any(value.shape != cube.shape for value in (status, lower_bound, upper_bound)):
        raise ValueError("Evidence shape does not match the value cube")
    if not np.isin(status, OBSERVATION_STATUSES).all():
        raise ValueError("Unrecognized observation status")
    if not np.array_equal(status == "point", np.isfinite(cube)):
        raise ValueError("Exactly point observations must carry a scalar value")
    _unit_interval(lower_bound, "Lower bounds")
    _unit_interval(upper_bound, "Upper bounds")
    lower_known = np.isfinite(lower_bound)
    upper_known = np.isfinite(upper_bound)
    if np.any((lower_known | upper_known) & (status != "censored")):
        raise ValueError("Only censored observations may carry bounds")
    if np.any(lower_known & upper_known & (lower_bound > upper_bound)):
        raise ValueError("Lower bounds cannot exceed upper bounds")


def assemble_observations(rows, case_ids, scene_ids, metrics=PERFORMANCE_METRICS):
    """Build a cube and aligned evidence from complete case/scene cells.

    A cell's ``values`` can map metric IDs to numbers, null, or observation
    objects with status, value, and optional lower_bound/upper_bound fields.
    """
    case_ids = _identities(case_ids, "case_ids")
    scene_ids = _identities(scene_ids, "scene_ids")
    metrics = _metric_ids(metrics)
    shape = (len(case_ids), len(scene_ids), len(metrics))
    cube = np.full(shape, np.nan)
    status = np.full(shape, "unknown", dtype="U11")
    lower_bound, upper_bound = np.full(shape, np.nan), np.full(shape, np.nan)
    cases = {case_id: i for i, case_id in enumerate(case_ids)}
    scenes = {scene_id: i for i, scene_id in enumerate(scene_ids)}
    seen = set()
    for row in rows:
        key = (row["case_id"], row["scene_id"])
        if key[0] not in cases or key[1] not in scenes or key in seen:
            raise ValueError(f"Unknown or duplicate case/scene cell: {key}")
        values = row["values"]
        if isinstance(values, dict):
            if any(metric not in values for metric in metrics):
                raise ValueError("Cell values omit one or more declared metrics")
            values = [values[metric] for metric in metrics]
        if len(values) != len(metrics):
            raise ValueError("Cell value count does not match the metric group")
        for index, value in enumerate(values):
            cell = (cases[key[0]], scenes[key[1]], index)
            if isinstance(value, dict):
                if value.get("status") not in OBSERVATION_STATUSES:
                    raise ValueError("Unrecognized observation status")
                status[cell] = value["status"]
                cube[cell] = value.get("value")
                lower_bound[cell] = value.get("lower_bound")
                upper_bound[cell] = value.get("upper_bound")
            else:
                cube[cell] = value
                status[cell] = "point" if np.isfinite(cube[cell]) else "unknown"
        seen.add(key)
    if len(seen) != len(case_ids) * len(scene_ids):
        raise ValueError("Input omits case/scene cells; supply explicit null values for missing measurements")
    _validate_cube(cube, case_ids, scene_ids, metrics)
    _validate_evidence(cube, status, lower_bound, upper_bound)
    return cube, {"status": status, "lower_bound": lower_bound, "upper_bound": upper_bound}


def assemble_rows(rows, case_ids, scene_ids, metrics=PERFORMANCE_METRICS):
    return assemble_observations(rows, case_ids, scene_ids, metrics)[0]


def save_matrix(path, cube, case_ids, scene_ids, metrics=PERFORMANCE_METRICS, *, evidence=None):
    cube = np.asarray(cube, dtype=float)
    case_ids = _identities(case_ids, "case_ids")
    scene_ids = _identities(scene_ids, "scene_ids")
    metrics = _metric_ids(metrics)
    _validate_cube(cube, case_ids, scene_ids, metrics)
    if evidence is None and metrics in (BEHAVIOR4_METRICS, MIXED10_METRICS):
        evidence = {
            "status": np.where(np.isfinite(cube), "point", "unknown"),
            "lower_bound": np.full(cube.shape, np.nan),
            "upper_bound": np.full(cube.shape, np.nan),
        }
    saved_evidence = {}
    if evidence is not None:
        status = np.asarray(evidence["status"], dtype=str)
        lower_bound = np.asarray(evidence["lower_bound"], dtype=float)
        upper_bound = np.asarray(evidence["upper_bound"], dtype=float)
        _validate_evidence(cube, status, lower_bound, upper_bound)
        saved_evidence = dict(status=status, lower_bound=lower_bound, upper_bound=upper_bound)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, case_cube=cube, model_ids=np.asarray(case_ids),
                            case_ids=np.asarray(case_ids), scene_ids=np.asarray(scene_ids),
                            metrics=np.asarray(metrics), **saved_evidence)


def load_matrix_observations(path):
    """Load the validated cube, its axes, and an optional aligned evidence mapping."""
    with np.load(path, allow_pickle=False) as data:
        cube = np.asarray(data["case_cube"], dtype=float)
        if "model_ids" in data and "case_ids" in data and data["model_ids"].tolist() != data["case_ids"].tolist():
            raise ValueError("Conflicting model_ids and case_ids")
        identity_key = "model_ids" if "model_ids" in data else "case_ids"
        case_ids = _identities(data[identity_key].tolist(), "case_ids")
        scene_ids = _identities(data["scene_ids"].tolist(), "scene_ids")
        metrics = _metric_ids(data["metrics"].tolist())
        fields = ("status", "lower_bound", "upper_bound")
        evidence = {key: data[key].copy() for key in fields if key in data}
    _validate_cube(cube, case_ids, scene_ids, metrics)
    if evidence:
        if set(evidence) != set(fields):
            raise ValueError("Incomplete matrix evidence")
        _validate_evidence(cube, **evidence)
    return cube, case_ids, scene_ids, list(metrics), evidence or None


def load_matrix(path):
    return load_matrix_observations(path)[:4]
