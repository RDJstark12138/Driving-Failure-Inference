"""Historical response SVD with score ridge and binary logistic calibration.

Unlike ``svd.predictor``, this protocol uses smoothed historical means,
logit-space binary residuals, unit-RMS basis columns, and a penalized intercept.
It requires exactly ten current probes. Defaults (max rank 4, ridge 4) match
the frozen historical prediction_probe10_v1 configuration, verified by hash.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import logit

from nuplan_transfer.calibration import calibrated, historical_mean
from nuplan_transfer.schema import METRICS, validate_prediction_inputs


DEFAULT_RANK = 4
DEFAULT_RIDGE = 4.0
PROTOCOL = "legacy_response_svd_logistic"
SOURCE_PROTOCOL = {
    "experiment": "prediction_probe10_v1_20260930",
    "protocol_sha256": "815143d0817b07069ec2f6a63b47b5f4fd3bc1e73c553b1b0ac6cb8ca8874998",
    "source_methods_sha256": "353194e11e857b9c93a98bca2900bbf0eebef4fe7cd8fc257c934daee621f1c8",
    "rank": 4, "ridge": 4.0,
    "selection": "historical configuration-group holdout; no current target query labels",
}


def _check_rank(rank: int) -> None:
    if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)) or rank < 0:
        raise ValueError("rank must be a nonnegative integer")


def _historical_case_precision(original: np.ndarray, validated: np.ndarray) -> np.ndarray:
    """Keep the old library's floating accumulation precision after validation.

    Historical response files can contain float32 arrays. Casting those to
    float64 before the CASE mean would subtly change the frozen arithmetic.
    JSON/null and nonfloating inputs still use the shared float conversion.
    """
    raw = np.asarray(original)
    return raw.copy() if raw.dtype.kind == "f" and raw.dtype.itemsize <= 8 else validated


def response_basis(lib: np.ndarray, max_rank: int = DEFAULT_RANK) -> tuple[np.ndarray, list[np.ndarray]]:
    """Return historical means and per-metric normalized SVD bases.

    Missing CASE entries are filled from the smoothed historical means, as
    in the original implementation. Entirely missing scene-metric cells
    therefore have a 0.5 prior, not an observed safe outcome.
    """
    _check_rank(max_rank)
    cases, _, _ = validate_prediction_inputs(lib, [], np.empty((0, len(METRICS))), min_cases=2)
    cases = _historical_case_precision(lib, cases)
    mean = historical_mean(cases)
    bases = []
    for j in range(len(METRICS)):
        fill = np.where(np.isfinite(cases[:, :, j]), cases[:, :, j], mean[:, j])
        if j:
            matrix = logit(np.clip(fill, .05, .95)) - logit(np.clip(mean[:, j], .05, .95))[None]
        else:
            matrix = fill - mean[:, j][None]
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        rank = min(max_rank, max(1, len(cases) - 1), int((s > 1e-8).sum()))
        x = vt[:rank].T * s[:rank] / np.sqrt(max(1, len(cases)))
        scale = np.sqrt((x * x).mean(axis=0))
        x = np.divide(x, scale, out=np.zeros_like(x), where=scale > 1e-8)
        bases.append(x)
    return mean, bases


def predict_from_probes(case_cube: np.ndarray, probe_indices: list[int] | np.ndarray,
                        observed_probe_values: np.ndarray, rank: int = DEFAULT_RANK,
                        ridge: float = DEFAULT_RIDGE) -> tuple[np.ndarray, list[dict]]:
    """Predict with the historical protocol; target input is ten probes only."""
    cases, probes, observed = validate_prediction_inputs(
        case_cube, probe_indices, observed_probe_values, min_cases=2
    )
    cases = _historical_case_precision(case_cube, cases)
    _check_rank(rank)
    if isinstance(ridge, (bool, np.bool_)) or ridge <= 0 or not math.isfinite(ridge):
        raise ValueError("ridge must be finite and positive")
    mean, bases = response_basis(cases, max_rank=rank)
    predicted = calibrated(mean, probes, observed, ridge=ridge, basis=bases)
    diagnostics = []
    for j, metric in enumerate(METRICS):
        valid = np.isfinite(cases[:, :, j])
        finite_probes = int(np.isfinite(observed[:, j]).sum())
        diagnostics.append(dict(
            metric=metric, protocol=PROTOCOL, requested_rank=int(rank),
            effective_rank=int(bases[j].shape[1]), ridge=float(ridge),
            status="probe_conditioned" if finite_probes else "no_finite_probes_historical_mean_only",
            finite_probes=finite_probes, missing_probe_values=int(len(probes) - finite_probes),
            missing_case_entries=int((~valid).sum()),
            all_case_missing_backoff_scenes=int((~valid.any(axis=0)).sum()),
            all_case_missing_prior=0.5,
            intercept_penalized=True,
            calibration="linear_score" if j == 0 else "logistic_binary_indicator",
        ))
    return predicted, diagnostics
