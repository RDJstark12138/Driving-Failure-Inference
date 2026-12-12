"""Shared input contract: historical responses plus observed target probes only."""
from __future__ import annotations

import numpy as np


METRICS = ("aggregate_score", "collision_event", "road_departure_event", "destination_reached", "ttc_pass", "comfort_pass")


def validate_prediction_inputs(case_cube, probe_indices, observed_probe_values, *, min_cases=2):
    """Return independent arrays; NaN means unknown, never a safe outcome.

    This low-level contract permits arbitrary probe counts. Historical SVD and
    TabPFN additionally require exactly ten current probes in their calibration.
    No unobserved target answers are accepted at this boundary.
    """
    cases = np.array(case_cube, dtype=float, copy=True)
    raw_probes = np.asarray(probe_indices)
    observed = np.array(observed_probe_values, dtype=float, copy=True)
    if cases.ndim != 3 or cases.shape[0] < min_cases or cases.shape[1] < 1 or cases.shape[2] != len(METRICS):
        raise ValueError(f"case_cube must have shape [at least {min_cases} cases, scenes, 6]")
    contains_bool = raw_probes.ndim == 1 and any(isinstance(item, (bool, np.bool_)) for item in probe_indices)
    if raw_probes.ndim != 1 or contains_bool or (raw_probes.size and raw_probes.dtype.kind not in "iu"):
        raise ValueError("probe indices must be distinct one-dimensional integers")
    probes = raw_probes.astype(int, copy=True)
    if len(np.unique(probes)) != len(probes):
        raise ValueError("probe indices must be distinct")
    if np.any(probes < 0) or np.any(probes >= cases.shape[1]):
        raise ValueError("probe index outside scene range")
    if observed.shape != (len(probes), len(METRICS)):
        raise ValueError("Only observed probe values [number of probes, 6] are accepted")
    for name, values in (("case_cube", cases), ("observed_probe_values", observed)):
        valid = np.isfinite(values)
        if np.isinf(values).any() or ((values[valid] < 0) | (values[valid] > 1)).any():
            raise ValueError(f"{name}: metric outside [0,1]; use NaN/null for missing values")
    return cases, probes, observed
