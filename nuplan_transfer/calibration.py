"""Historical mean and probe-only calibration shared by SVD and TabPFN.

The binary smoothing, logit clipping, penalized intercept and Newton solver
preserve the original prediction_probe10_v1 numerical protocol.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit, logit


def historical_mean(lib):
    valid = np.isfinite(lib)
    n = valid.sum(axis=0)
    s = np.where(valid, lib, 0).sum(axis=0)
    mean = (s + .5) / (n + 1.)
    mean[:, 0] = np.divide(s[:, 0], n[:, 0], out=np.full(n.shape[0], .5), where=n[:, 0] > 0)
    return mean


def check_context(indices, truth, *, expected_count=10):
    raw_indices = np.asarray(indices)
    if (raw_indices.ndim != 1 or raw_indices.dtype.kind not in "iu"
            or any(isinstance(item, (bool, np.bool_)) for item in indices)
            or (expected_count is not None and len(indices) != expected_count)
            or len(set(indices)) != len(indices)
            or np.any(raw_indices < 0) or np.asarray(truth).shape != (len(indices), 6)):
        if expected_count == 10:
            raise ValueError("Exactly ten distinct current probes required; no accumulation")
        raise ValueError("Distinct nonnegative probe indices and matching [N,6] observations required")
    valid = np.isfinite(truth)
    if np.isinf(truth).any() or np.any((np.asarray(truth)[valid] < 0) | (np.asarray(truth)[valid] > 1)):
        raise ValueError("Metric outside [0,1]")


def fit_logistic(x, y, offset, ridge):
    w = np.zeros(x.shape[1], dtype=float)
    for _ in range(60):
        z = offset + x @ w
        p = expit(z)
        g = x.T @ (p - y) + ridge * w
        h = (x.T * (p * (1 - p))) @ x + ridge * np.eye(len(w))
        delta = np.linalg.solve(h, g)
        value = np.logaddexp(0, z).sum() - y @ z + .5 * ridge * (w @ w)
        step = 1.
        while step > 1e-5:
            trial = w - step * delta
            t = offset + x @ trial
            new = np.logaddexp(0, t).sum() - y @ t + .5 * ridge * (trial @ trial)
            if new <= value + 1e-12:
                break
            step *= .5
        w = trial
        if np.linalg.norm(step * delta) < 1e-7:
            break
    return w


def calibrated(mean, indices, truth, ridge=4., basis=None, *, expected_count=10):
    check_context(indices, truth, expected_count=expected_count)
    out = mean.copy()
    for j in range(6):
        valid = np.isfinite(truth[:, j])
        if not valid.any():
            continue
        feature = np.ones((len(mean), 1))
        if basis is not None:
            feature = np.column_stack([feature, basis[j]])
        x = feature[np.asarray(indices)[valid]]
        y = np.asarray(truth)[valid, j]
        if j == 0:
            residual = y - mean[np.asarray(indices)[valid], j]
            w = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ residual)
            out[:, j] = np.clip(mean[:, j] + feature @ w, 0, 1)
        else:
            offset = logit(np.clip(mean[:, j], 1e-4, 1 - 1e-4))
            w = fit_logistic(x, y, offset[np.asarray(indices)[valid]], ridge)
            out[:, j] = expit(offset + feature @ w)
    return out
