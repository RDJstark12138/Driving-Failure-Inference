"""Portable JSON/NPZ prediction inputs, intentionally excluding query truth."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .schema import METRICS, validate_prediction_inputs


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jsonable(value):
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def _ids(values, size, name):
    if not isinstance(values, (list, tuple, np.ndarray)) or len(values) != size:
        raise ValueError(f"{name} must contain {size} unique nonempty strings")
    result = list(values)
    if any(not isinstance(item, str) or not item.strip() for item in result) or len(set(result)) != size:
        raise ValueError(f"{name} must contain {size} unique nonempty strings")
    return result


def read_prediction_input(path):
    """Load only case_cube, identifiers, current probes and optional candidates.

    NPZ uses allow_pickle=False. JSON missing values must be null, not NaN.
    Candidate scenes default to all non-probe scenes. Unknown keys are rejected
    so a full target-answer table is not accidentally passed to the predictor.
    """
    path = Path(path)
    if path.suffix.lower() == ".json":
        def reject_constant(value):
            raise ValueError(f"Nonstandard JSON constant {value}; use null for missing values")
        data = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_constant)
    elif path.suffix.lower() == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            data = {key: archive[key] for key in archive.files}
    else:
        raise ValueError("Prediction input must be .json or .npz (not pickle)")
    required = {"case_cube", "case_ids", "scene_ids", "probe_indices", "observed_probe_values"}
    allowed = required | {"metrics", "candidate_scene_ids"}
    if not isinstance(data, dict) or not required.issubset(data) or set(data) - allowed:
        raise ValueError(f"Input requires {sorted(required)}; optional keys: metrics, candidate_scene_ids; no query truth")
    if "metrics" in data and tuple(data["metrics"]) != METRICS:
        raise ValueError(f"Metric order must be {METRICS}")
    cube, probes, observed = validate_prediction_inputs(
        data["case_cube"], data["probe_indices"], data["observed_probe_values"], min_cases=1
    )
    case_ids = _ids(data["case_ids"], cube.shape[0], "case_ids")
    scene_ids = _ids(data["scene_ids"], cube.shape[1], "scene_ids")
    lookup = {identity: index for index, identity in enumerate(scene_ids)}
    if "candidate_scene_ids" in data:
        identities = data["candidate_scene_ids"]
        identities = _ids(identities, len(identities), "candidate_scene_ids")
        if any(identity not in lookup for identity in identities):
            raise ValueError("Unknown candidate scene ID")
        candidates = [lookup[identity] for identity in identities]
        if set(candidates).intersection(probes):
            raise ValueError("Candidate scenes must be disjoint from the current probes")
    else:
        used = set(probes)
        candidates = [index for index in range(len(scene_ids)) if index not in used]
    if not candidates:
        raise ValueError("At least one unobserved candidate scene is required")
    return dict(case_cube=cube, probe_indices=probes, observed_probe_values=observed,
                case_ids=case_ids, scene_ids=scene_ids, candidate_indices=candidates,
                input_sha256=file_hash(path))
