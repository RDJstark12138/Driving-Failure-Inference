"""Recommend scenarios from a detected behavior-strength response cube.

The parent protocol defines a scalar detector result in0..1: confirmed behavior
severity/confirmed lower evidence when admitted, otherwise0=not detected.0 is a
valid detector output, not a measured-safe raw severity point or proof of ability.
Raw evidence and the detector's mapping are audited outside this predictor.

The historical detector IDs are continuous. The recommendation wrapper uses
the shared response predictors.

Import is inert. Only an explicit production constructor/predict call performs
historical SVD preparation or model context fitting/inference.
"""
from __future__ import annotations

import numpy as np

AXES = (
    'response_delay', 'braking_deficit', 'premature_release',
    'progress_recovery_delay', 'reference_path_deviation', 'control_reversal',
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def _scores(value, shape, label):
    a = np.asarray(value, dtype=np.float64)
    need(a.shape == shape and np.isfinite(a).all() and
         np.all((0. <= a) & (a <= 1.)),
         label + ' must contain finite continuous detector scores in0..1')
    return a.copy()


def _context(axis, seen, observed6):
    need(type(axis) is int and 0 <= axis < 6, 'One fixed detector axis0..5 required')
    raw = np.asarray(seen)
    need(raw.ndim == 1 and raw.dtype.kind in 'iu' and
         20 <= len(raw) <= 80 and len(set(raw.tolist())) == len(raw) and
         np.all((0 <= raw) & (raw < 500)), 'Own20..80 cumulative unique scene indices required')
    indices = raw.astype(np.int64, copy=True)
    observations = _scores(observed6, (len(indices), 6), 'Own selected detector feedback')
    # No other current-target behavior label participates in this head.
    labels = observations[:, axis].copy()
    return indices, labels


class ScorePredictor:
    """Compatibility wrapper for the six detector IDs."""

    def __init__(self, source_cube, method, checkpoint=None, device="cpu", *, axes=AXES):
        from .sequential_testing import Predictor

        if tuple(axes) != AXES:
            raise ValueError("Expected the six historical detector IDs")
        self.predictor = Predictor(source_cube, method, metrics=AXES,
                                   checkpoints={"regressor": checkpoint}, device=device)

    def predict(self, axis, seen, observed6):
        indices, labels = _context(axis, seen, observed6)
        context = np.full((len(indices), len(AXES)), np.nan)
        context[:, axis] = labels
        prediction, details = self.predictor.fit(indices, context)
        return prediction[:, axis], details[axis]


BehaviorPredictor = ScorePredictor
ContinuousPredictor = ScorePredictor


def select(scores, seen):
    """Select up to five by descending score and ascending scene index for ties."""
    scores = np.asarray(scores, dtype=float)
    seen = list(seen)
    need(scores.shape == (500,) and np.isfinite(scores).all() and
         np.all((0. <= scores) & (scores <= 1.)), 'Finite500 normalized ranking scores required')
    need(len(seen) == len(set(seen)) and
         all(type(i) is int and 0 <= i < 500 for i in seen), 'Unique selected scene indices required')
    remaining = sorted(set(range(500)) - set(seen))
    need(len(remaining) >= 5, 'At least5 untested scenes required')
    return sorted(remaining, key=lambda i: (-float(scores[i]), i))[:5]
