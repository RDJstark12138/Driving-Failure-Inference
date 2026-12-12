"""SVD and TabPFN prediction from case responses and measured target probes.

For the native six-axis contract, declare (continuous, binary, binary, binary,
binary, binary) to reproduce first-revision predictions. New behavioral axes
must be declared continuous; NaN means unavailable, never an observed zero.
All fitting receives only the currently revealed target indices and labels.
"""

from collections.abc import Sequence
import numpy as np
from scipy.special import expit, logit

from .calibration import fit_logistic
from .methods.tabpfn.predictor import _load_tabpfn, _local_checkpoint

CASE_ORDER_SEED = 20261112
TABPFN_FEATURE_LIMIT = 500


def _validate(cube, indices, observations, types, *, min_cases=2):
    cases = np.array(cube, dtype=float, copy=True)
    probes_raw = np.asarray(indices)
    labels = np.array(observations, dtype=float, copy=True)
    kinds = tuple(types)
    if cases.ndim != 3 or cases.shape[0] < min_cases or cases.shape[1] < 1 or not cases.shape[2]:
        raise ValueError("case_cube must be [cases, scenes, metrics]")
    if len(kinds) != cases.shape[2] or any(k not in ("continuous", "binary") for k in kinds):
        raise ValueError("declare continuous or binary for each metric")
    if probes_raw.ndim != 1 or (probes_raw.size and probes_raw.dtype.kind not in "iu"):
        raise ValueError("indices must be distinct integers")
    if any(isinstance(x, (bool, np.bool_)) for x in indices):
        raise ValueError("indices must not be boolean")
    probes = probes_raw.astype(int, copy=True)
    if len(set(probes)) != len(probes) or np.any(probes < 0) or np.any(probes >= cases.shape[1]):
        raise ValueError("invalid or repeated index")
    if labels.shape != (len(probes), len(kinds)):
        raise ValueError("observed labels must be [indices, metrics]")
    for value in (cases, labels):
        finite = np.isfinite(value)
        if np.isinf(value).any() or ((value[finite] < 0) | (value[finite] > 1)).any():
            raise ValueError("values must be in [0,1] or NaN")
    for j, kind in enumerate(kinds):
        if kind == "binary":
            for column in (cases[:, :, j], labels[:, j]):
                if not np.isin(column[np.isfinite(column)], [0, 1]).all():
                    raise ValueError("binary values must be 0, 1 or NaN")
    return cases, probes, labels, kinds


def historical_mean(cases, kinds):
    finite = np.isfinite(cases)
    n = finite.sum(axis=0)
    total = np.where(finite, cases, 0).sum(axis=0)
    mean = (total + .5) / (n + 1.)
    for j, kind in enumerate(kinds):
        if kind == "continuous":
            mean[:, j] = np.divide(total[:, j], n[:, j], out=np.full(n.shape[0], .5), where=n[:, j] > 0)
    return mean


def calibrated(mean, indices, labels, kinds, *, ridge=4., basis=None):
    out = mean.copy()
    for j, kind in enumerate(kinds):
        valid = np.isfinite(labels[:, j])
        if not valid.any():
            continue
        design = np.ones((len(mean), 1))
        if basis is not None:
            design = np.column_stack([design, basis[j]])
        x = design[indices[valid]]
        y = labels[valid, j]
        if kind == "continuous":
            residual = y - mean[indices[valid], j]
            w = np.linalg.solve(x.T @ x + ridge * np.eye(x.shape[1]), x.T @ residual)
            out[:, j] = np.clip(mean[:, j] + design @ w, 0, 1)
        else:
            offset = logit(np.clip(mean[:, j], 1e-4, 1-1e-4))
            w = fit_logistic(x, y, offset[indices[valid]], ridge)
            out[:, j] = expit(offset + design @ w)
    return out


def _column_space(matrix):
    u, s, _ = np.linalg.svd(matrix, full_matrices=False)
    tolerance = np.finfo(float).eps * max(matrix.shape) * max(1., s[0])
    return u[:, s > tolerance]


def _native_basis(cases, mean, kinds, rank):
    bases = []
    for j, kind in enumerate(kinds):
        fill = np.where(np.isfinite(cases[:, :, j]), cases[:, :, j], mean[:, j])
        matrix = (logit(np.clip(fill, .05, .95)) - logit(np.clip(mean[:, j], .05, .95))[None]
                  if kind == "binary" else fill - mean[:, j][None])
        _, s, vt = np.linalg.svd(matrix, full_matrices=False)
        effective = min(rank, max(1, len(cases)-1), int((s > 1e-8).sum()))
        x = vt[:effective].T * s[:effective] / np.sqrt(max(1, len(cases)))
        scale = np.sqrt((x*x).mean(axis=0))
        bases.append(np.divide(x, scale, out=np.zeros_like(x), where=scale > 1e-8))
    return bases


class GeneralizedSVD:
    """First-revision SVD: metric-native and orthogonal cross-metric bases."""

    def __init__(self, cube, types: Sequence[str], *, rank=4, ridge=4.):
        cases, _, _, kinds = _validate(cube, [], np.empty((0, len(types))), types)
        if not isinstance(rank, int) or isinstance(rank, bool) or rank < 0 or not np.isfinite(ridge) or ridge <= 0:
            raise ValueError("rank must be nonnegative and ridge positive")
        self.types, self.ridge = kinds, ridge
        self.mean = historical_mean(cases, kinds)
        self._anchor = np.broadcast_to(self.mean.mean(axis=0), self.mean.shape)
        native = _native_basis(cases, self.mean, kinds, rank)
        filled = np.where(np.isfinite(cases), cases, self.mean)
        blocks = filled.transpose(2, 1, 0).copy()
        blocks -= blocks.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(blocks, axis=(1, 2), keepdims=True)
        blocks = np.divide(blocks, norms, out=np.zeros_like(blocks), where=norms > 0)
        scene_count = cases.shape[1]
        self.designs = []
        for j, native_j in enumerate(native):
            prior = self.mean[:, j]
            if kinds[j] == "binary":
                prior = logit(np.clip(prior, 1e-4, 1-1e-4))
            prior = prior - prior.mean()
            scale = np.sqrt(np.mean(prior**2))
            direct = np.column_stack((native_j, prior / scale)) if scale > 1e-8 else native_j
            if len(kinds) > 1:
                others = np.concatenate([b for k, b in enumerate(blocks) if k != j], axis=1)
                current = _column_space(np.column_stack((np.ones(scene_count), direct)))
                others -= current @ (current.T @ others)
                extra = _column_space(others)[:, :rank] * np.sqrt(scene_count)
            else:
                extra = np.empty((scene_count, 0))
            self.designs.append(np.column_stack((direct, extra)))

    def fit(self, indices, observations):
        _, idx, y, _ = _validate(
            np.zeros((2, *self.mean.shape)), indices, observations, self.types
        )
        varied = [np.unique(col[np.isfinite(col)]).size >= 2 for col in y.T]
        means = np.where(varied, self._anchor, self.mean)
        empty = np.empty((len(means), 0))
        bases = [design if v else empty for design, v in zip(self.designs, varied)]
        return calibrated(means, idx, y, self.types, ridge=self.ridge, basis=bases)


def _case_orders(n):
    seq = tuple(range(n))
    return list(dict.fromkeys([seq, seq[::-1], tuple(np.random.Generator(np.random.PCG64(CASE_ORDER_SEED)).permutation(n).tolist())]))


def _one_view(cube, indices, observed, types, *, classifier_checkpoint, regressor_checkpoint,
              device, n_estimators, random_state, n_jobs, expected_version, chunk_size):
    means = historical_mean(cube, types)
    fallback = calibrated(means, indices, observed, types)
    values = cube.transpose(1, 0, 2).reshape(cube.shape[1], -1).copy()
    mask = np.isfinite(values)
    values[~mask] = np.nan
    features = np.column_stack((values, mask.astype(np.float32)))
    feature_count = features.shape[1]
    exceeds_feature_limit = feature_count > TABPFN_FEATURE_LIMIT
    limit_options = {"ignore_pretraining_limits": True} if exceeds_feature_limit else {}
    predictions = np.empty_like(means, dtype=float)
    metadata, backend = [], None
    for j, kind in enumerate(types):
        valid = np.isfinite(observed[:, j])
        labels = observed[valid, j]
        is_fallback = len(labels) < 2 or np.unique(labels).size < 2
        info = {
            "metric_index": j, "type": kind, "valid_probe_count": int(valid.sum()),
            "used_fallback": is_fallback, "input_feature_count": feature_count,
            "case_count": len(cube), "ignore_pretraining_limits": exceeds_feature_limit,
            "fallback_reason": None,
        }
        if is_fallback:
            predictions[:, j] = fallback[:, j]
            info["estimator"] = "historical_mean_plus_probe_offset"
            info["fallback_reason"] = (
                "insufficient_valid_probes" if len(labels) < 2 else "single_class_or_constant"
            )
            metadata.append(info)
            continue
        if backend is None:
            backend = _load_tabpfn(expected_version)
        classifier, regressor, installed = backend
        model = (regressor if kind == "continuous" else classifier)(
            device=device, n_estimators=n_estimators, random_state=random_state,
            model_path=str(regressor_checkpoint if kind == "continuous" else classifier_checkpoint),
            n_jobs=n_jobs, **limit_options)
        info.update(estimator="TabPFNRegressor" if kind == "continuous" else "TabPFNClassifier", installed_version=installed)
        try:
            model.fit(features[indices][valid], labels if kind == "continuous" else labels.astype(int))
            if kind == "binary":
                classes = np.asarray(model.classes_)
                positive = np.flatnonzero(classes == 1)
                if classes.ndim != 1 or positive.size != 1:
                    raise RuntimeError("classifier must expose exactly one class 1")
            for start in range(0, cube.shape[1], chunk_size):
                stop = min(start + chunk_size, cube.shape[1])
                rows = features[start:stop]
                if kind == "continuous":
                    output = np.asarray(model.predict(rows), dtype=float)
                else:
                    probs = np.asarray(model.predict_proba(rows), dtype=float)
                    if probs.shape != (stop-start, len(classes)):
                        raise RuntimeError("invalid classification output")
                    output = probs[:, int(positive[0])]
                if output.shape != (stop-start,) or not np.isfinite(output).all():
                    raise RuntimeError("invalid TabPFN output")
                predictions[start:stop, j] = np.clip(output, 0., 1.)
        finally:
            del model
        metadata.append(info)
    return predictions, metadata


def predict_generalized_tabpfn(cube, indices, observations, types, *, case_ids,
                               classifier_checkpoint, regressor_checkpoint, device="cpu",
                               n_estimators=4, random_state=20261020, n_jobs=4,
                               expected_version="2.2.1", chunk_size=512):
    """First-revision 3-view TabPFN with per-axis regression/classification."""
    cases, idx, y, kinds = _validate(cube, indices, observations, types, min_cases=1)
    ids = list(case_ids)
    if len(ids) != len(cases) or any(not isinstance(i, str) or not i.strip() for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("case_ids must be unique nonempty strings")
    if isinstance(n_estimators, bool) or not isinstance(n_estimators, int) or n_estimators < 1:
        raise ValueError("n_estimators must be positive")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    classifier = (_local_checkpoint(classifier_checkpoint, "classifier_checkpoint")
                  if "binary" in kinds else None)
    regressor = (_local_checkpoint(regressor_checkpoint, "regressor_checkpoint")
                 if "continuous" in kinds else None)
    cases = np.ascontiguousarray(cases, dtype="<f8")[sorted(range(len(ids)), key=ids.__getitem__)]
    kwargs = dict(classifier_checkpoint=classifier, regressor_checkpoint=regressor, device=device,
                  n_estimators=n_estimators, random_state=random_state, n_jobs=n_jobs,
                  expected_version=expected_version, chunk_size=chunk_size)
    baseline, metadata = _one_view(cases, idx, y, kinds, **kwargs)
    fallback = np.array([x["used_fallback"] for x in metadata], dtype=bool)
    views = [baseline]
    if not fallback.all():
        for order in _case_orders(len(cases))[1:]:
            predicted, info = _one_view(cases[list(order)], idx, y, kinds, **kwargs)
            if [x["used_fallback"] for x in info] != fallback.tolist():
                raise RuntimeError("case views disagree on fallback")
            views.append(predicted)
    stack = np.stack(views)
    result = stack.mean(axis=0)
    result[:, fallback] = baseline[:, fallback]
    if not np.isfinite(result).all() or (result < 0).any() or (result > 1).any():
        raise RuntimeError("invalid combined output")
    span = np.ptp(stack, axis=0).max(axis=0)
    for j, info in enumerate(metadata):
        info.update(case_order_policy="canonical_three_view_mean", case_order_seed=CASE_ORDER_SEED,
                    case_order_views=1 if fallback[j] else len(views),
                    case_order_max_probability_span=0. if fallback[j] else float(span[j]))
    return result, metadata
