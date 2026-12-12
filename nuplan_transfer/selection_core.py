"""Pure selection and budget checks for the approved nuPlan E53 transfer.

No simulation, checkpoint loading, target-file access, or remote execution.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

METRICS = ('score', 'collision', 'offroad', 'completion', 'ttc_strict', 'comfort_strict')


def case_features(case_cube):
    """Case-only z-scores; missing values become the finite column mean.

    The source cube remains untouched. All-missing/constant columns become zero.
    Missing masks remain separate from the D-optimal coverage objective.
    """
    cube = np.asarray(case_cube, dtype=np.float64)
    if cube.ndim != 3 or cube.shape[2] != len(METRICS):
        raise ValueError('Expected cases x scenes x six metrics')
    if np.isinf(cube).any():
        raise ValueError('Infinite case responses are invalid')
    values = cube.transpose(1, 0, 2).reshape(cube.shape[1], -1).copy()
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    safe = np.where(finite, values, 0.0)
    means = np.divide(safe.sum(axis=0), counts, out=np.zeros(values.shape[1]), where=counts > 0)
    centered = np.where(finite, values - means, 0.0)
    variance = np.divide((centered * centered).sum(axis=0), counts,
                         out=np.zeros(values.shape[1]), where=counts > 0)
    scale = np.sqrt(variance)
    features = centered / np.where(scale > 1e-8, scale, 1.0)
    return features, {
        'cases': int(cube.shape[0]), 'scenes': int(cube.shape[1]),
        'dimensions': int(features.shape[1]), 'missing_values': int((~finite).sum()),
        'all_missing_columns': np.flatnonzero(counts == 0).tolist(),
        'constant_columns': np.flatnonzero(scale <= 1e-8).tolist(),
        'column_mean': means.tolist(), 'column_std': scale.tolist(),
    }


def d_optimal_initial(case_cube, count=50, precision=4.0):
    """E53's deterministic greedy leverage rule, with case-only NaN handling."""
    features, transform = case_features(case_cube)
    n, dimensions = features.shape
    if not 0 < count <= n or precision <= 0:
        raise ValueError('Invalid initialization size or prior precision')
    covariance = np.eye(dimensions) / precision
    chosen = []
    for _ in range(count):
        # Preserve E53's arithmetic/order; avoid random starts or target labels.
        leverage = np.einsum('ij,jk,ik->i', features, covariance, features)
        leverage[chosen] = -np.inf
        index = int(np.argmax(leverage))
        chosen.append(index)
        vector = covariance @ features[index]
        covariance -= np.outer(vector, vector) / (1 + features[index] @ vector)
    return chosen, transform


def collision_batch(prediction, seen, budget=500, batch_size=25):
    prediction = np.asarray(prediction, dtype=float)
    if prediction.ndim != 2 or prediction.shape[1] != len(METRICS):
        raise ValueError('Expected scenes x six predicted metrics')
    seen = list(map(int, seen))
    if len(seen) != len(set(seen)) or len(seen) > budget:
        raise ValueError('Duplicate scenes or exhausted budget')
    if any(i < 0 or i >= len(prediction) for i in seen):
        raise ValueError('Seen index out of bounds')
    remaining = np.setdiff1d(np.arange(len(prediction)), np.asarray(seen, dtype=int))
    count = min(batch_size, budget - len(seen), len(remaining))
    risk = prediction[remaining, 1]
    if not np.isfinite(risk).all() or ((risk < 0) | (risk > 1)).any():
        raise ValueError('Invalid collision probabilities; log predictor fallback explicitly')
    order = np.argsort(-risk, kind='stable')
    return remaining[order[:count]].tolist()


def json_metrics(values):
    values = np.asarray(values, dtype=float)
    if np.isinf(values).any():
        raise ValueError('Infinite metrics')
    return [[float(x) if np.isfinite(x) else None for x in row] for row in values]


def context_hash(seen, observed):
    payload = [list(map(int, seen)), json_metrics(np.asarray(observed).reshape(-1, 6))]
    return hashlib.sha256(json.dumps(payload, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass
class ArmBudget:
    method: str
    pool_size: int = 10000
    budget: int = 500
    initial_size: int = 50
    batch_size: int = 25
    seen: list = field(default_factory=list)
    observed: list = field(default_factory=list)
    pending: dict | None = None

    def expected_count(self):
        return self.initial_size if not self.seen else min(self.batch_size, self.budget - len(self.seen))

    def freeze(self, chosen):
        if self.pending is not None:
            raise RuntimeError('Pending batch must be resolved before any new choice')
        chosen = list(map(int, chosen))
        if not chosen or len(chosen) != self.expected_count():
            raise ValueError('Wrong batch size')
        if len(set(chosen)) != len(chosen) or set(chosen).intersection(self.seen):
            raise ValueError('Repeated scene query')
        if any(i < 0 or i >= self.pool_size for i in chosen):
            raise ValueError('Out-of-pool scene')
        if len(self.seen) + len(chosen) > self.budget:
            raise ValueError('Budget exceeded')
        self.pending = {'method': self.method, 'indices': chosen,
                        'prior_context_sha256': context_hash(self.seen, self.observed),
                        'budget_before': len(self.seen)}
        return deepcopy(self.pending)

    def reveal(self, indices, feedback):
        if self.pending is None or list(indices) != self.pending['indices']:
            raise ValueError('Feedback does not match a frozen pending batch')
        observed = np.asarray(feedback, dtype=float)
        if observed.shape != (len(indices), len(METRICS)) or np.isinf(observed).any():
            raise ValueError('Malformed feedback')
        finite = np.isfinite(observed)
        if ((observed[finite] < 0) | (observed[finite] > 1)).any():
            raise ValueError('Scores outside [0,1]')
        binary = observed[:, 1:][finite[:, 1:]]
        if not np.isin(binary, [0, 1]).all():
            raise ValueError('Strict metrics must be binary or unknown')
        # All queries count, including unknown/no-takeover/planner-error labels.
        self.seen.extend(indices)
        self.observed.extend(json_metrics(observed))
        self.pending = None

    def summary(self):
        y = np.asarray(self.observed, dtype=float).reshape(-1, 6)
        valid = np.isfinite(y[:, 1])
        hits = int(np.sum(y[:, 1] == 1))
        return {'method': self.method, 'budget_used': len(self.seen),
                'collision_count': hits, 'collision_valid': int(valid.sum()),
                'collision_unknown': int((~valid).sum()),
                'collision_per_query': hits / len(self.seen) if self.seen else None,
                'collision_per_valid': hits / int(valid.sum()) if valid.any() else None}


def write_frozen_intent(path, intent):
    """Caller must return from this fsync before requesting oracle feedback."""
    import os
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(intent, stream, ensure_ascii=False, allow_nan=False, sort_keys=True)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
