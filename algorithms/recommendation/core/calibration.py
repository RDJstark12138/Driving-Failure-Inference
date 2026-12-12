"""Penalized logistic calibration shared by the recommendation predictors."""

import numpy as np
from scipy.special import expit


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
