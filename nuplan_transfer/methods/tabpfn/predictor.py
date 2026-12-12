"""Portable extraction of the historical TabPFN-v2 probe predictor.

Inputs contain historical case responses and CURRENT target probe
answers, never target query answers. All six historical metrics are available to
each estimator; this differs from fitting the SVD predictor metric by metric.

This module performs no simulation, training of a driving model, model download,
or result-file writes. TabPFN's ``fit`` prepares its inference context, rather
than gradient-finetuning the pretrained network. Explicit, trusted local model
files are required because PyTorch checkpoints can contain executable objects.
"""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

import numpy as np

from ...calibration import calibrated, historical_mean
from ...schema import METRICS, validate_prediction_inputs


def feature_table(case_cube: np.ndarray, feature_mode: str = "full") -> np.ndarray:
    """Build one row per scene, using historical responses ONLY.

    ``full`` flattens case-major, metric-minor responses and appends a matching
    observation mask: M cases produce 12*M features. Missing numeric values stay
    NaN, not zero. ``mean_only`` is the historical six-feature ablation, using the
    shared historical mean (including its binary smoothing and missing prior).
    No scene geometry or SAE activations are used by either mode.
    """
    cube = np.asarray(case_cube, dtype=float)
    if cube.ndim != 3 or cube.shape[2] != len(METRICS):
        raise ValueError("case_cube must have shape (cases, scenes, 6)")
    if not cube.shape[0] or not cube.shape[1]:
        raise ValueError("case_cube must contain at least one case and scene")
    if feature_mode == "mean_only":
        return historical_mean(cube).astype(np.float32)
    if feature_mode != "full":
        raise ValueError("feature_mode must be 'full' or 'mean_only'")
    values = cube.transpose(1, 0, 2).reshape(cube.shape[1], -1).copy()
    mask = np.isfinite(values)
    values[~mask] = np.nan
    return np.column_stack((values, mask.astype(np.float32)))


def _local_checkpoint(value: str | Path, label: str) -> Path:
    """Reject missing paths before any optional backend is imported."""
    if value is None:
        raise ValueError(f"{label} must be an explicit trusted local checkpoint file")
    path = Path(value).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"{label} does not exist or is not a file: {path}. "
            "Supply a trusted existing local checkpoint; automatic download is disabled."
        )
    return path


def _load_tabpfn(expected_version: str | None) -> tuple[Any, Any, str]:
    """Lazy-load an explicitly pinned optional dependency, without downloading."""
    try:
        version = importlib.metadata.version("tabpfn")
    except importlib.metadata.PackageNotFoundError as exc:
        pin = expected_version or "2.2.1"
        raise ImportError(
            "TabPFN is optional and is not installed in the active environment. "
            "Activate your Conda environment, then run "
            f"python -m pip install 'tabpfn=={pin}'. "
            "Obtain trusted classifier/regressor checkpoints separately."
        ) from exc
    if expected_version is not None and version != expected_version:
        raise RuntimeError(
            f"TabPFN version mismatch: expected {expected_version}, found {version}. "
            "Use the pinned package inside your Conda environment, or explicitly "
            "change expected_version after checking compatibility."
        )
    try:
        from tabpfn import TabPFNClassifier, TabPFNRegressor
        from tabpfn.base import ClassifierModelSpecs, RegressorModelSpecs
        from tabpfn.model_loading import load_model_criterion_config
    except ImportError as exc:
        raise ImportError(
            "TabPFN or its supported offline loading API could not be imported. "
            "Check the pinned 2.2.1 package and dependencies in the active Conda "
            "environment; this predictor does not silently download or use SVD."
        ) from exc
    return (
        _offline_estimator_factory(
            TabPFNClassifier, ClassifierModelSpecs, load_model_criterion_config, regression=False
        ),
        _offline_estimator_factory(
            TabPFNRegressor, RegressorModelSpecs, load_model_criterion_config, regression=True
        ),
        version,
    )


def _offline_estimator_factory(estimator_class, model_spec_class, checkpoint_loader, *, regression):
    """Keep v2.2.1's public estimator from enabling automatic downloads.

    That release's default path loader internally sets download=True even for a
    supplied path. Preload with download=False instead and pass in-memory model
    specifications, supported by both its classifier and regressor. No patching
    of TabPFN internals or process-global environment variables is involved.
    A different package's incompatible API raises an error instead of trying an
    online fallback. Checkpoint contents/config are read from the same file.
    """
    def construct(**kwargs):
        path = _local_checkpoint(kwargs.pop("model_path"), "model_path")
        try:
            model, criterion, config = checkpoint_loader(
                model_path=path,
                check_bar_distribution_criterion=regression,
                cache_trainset_representation=False,
                which="regressor" if regression else "classifier",
                version="v2",
                download=False,
            )
        except TypeError as exc:
            raise RuntimeError(
                "The installed TabPFN checkpoint loader is incompatible with the "
                "pinned 2.2.1 offline API. Use the supported version inside Conda "
                "or explicitly adapt the offline loader; no download was attempted."
            ) from exc
        spec_options = {"model": model, "config": config}
        if regression:
            spec_options["norm_criterion"] = criterion
        return estimator_class(model_path=model_spec_class(**spec_options), **kwargs)

    return construct


def _positive_integer(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def predict_from_probes(
    case_cube: np.ndarray,
    probe_indices: np.ndarray,
    observed_probe_values: np.ndarray,
    *,
    classifier_checkpoint: str | Path,
    regressor_checkpoint: str | Path,
    device: str = "cpu",
    n_estimators: int = 4,
    random_state: int = 20260930,
    n_jobs: int = 4,
    expected_version: str | None = "2.2.1",
    chunk_size: int = 512,
    feature_mode: str = "full",
    cumulative: bool = False,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Predict all S scenes (S x 6) from historical cases and ten probe answers.

    Score uses TabPFNRegressor; the other five metrics use TabPFNClassifier and
    return the probability of class 1 (not always the bad outcome: see schema).
    Each metric drops only its own missing probe labels. Fewer than two valid
    labels, or a single unique label, uses the historical ``calibrated`` fallback
    with ridge=4, exactly as in the historical experiment. This fallback does NOT
    use SVD. Backend import/version failures are raised, never silently hidden.

    Checkpoints must be existing trusted local files, even if every metric falls
    back. A fully degenerate probe batch needs no TabPFN import. Return metadata
    explicitly identifies each estimator/fallback and whether version was checked.
    ``expected_version=None`` deliberately opts out of version pinning.
    """
    cube, probes, observed = validate_prediction_inputs(
        case_cube, probe_indices, observed_probe_values, min_cases=1
    )
    binary_labels = observed[:, 1:][np.isfinite(observed[:, 1:])]
    if not np.isin(binary_labels, [0.0, 1.0]).all():
        raise ValueError("TabPFN's five non-Score probe labels must be binary 0/1, or NaN")
    _positive_integer(n_estimators, "n_estimators")
    _positive_integer(chunk_size, "chunk_size")
    if isinstance(n_jobs, bool) or not isinstance(n_jobs, (int, np.integer)) or n_jobs == 0:
        raise ValueError("n_jobs must be a nonzero integer")
    if not isinstance(device, str) or not device.strip():
        raise ValueError("device must be a nonempty string such as 'cpu' or 'cuda'")
    if expected_version is not None and (
        not isinstance(expected_version, str) or not expected_version.strip()
    ):
        raise ValueError("expected_version must be a nonempty string or None")
    classifier_path = _local_checkpoint(classifier_checkpoint, "classifier_checkpoint")
    regressor_path = _local_checkpoint(regressor_checkpoint, "regressor_checkpoint")
    features = feature_table(cube, feature_mode)
    means = historical_mean(cube)
    if not isinstance(cumulative, bool):
        raise ValueError("cumulative must be boolean")
    fallback = calibrated(means, probes, observed, ridge=4.0,
                          expected_count=None if cumulative else 10)
    predictions = np.empty_like(means, dtype=float)
    diagnostics: list[dict[str, Any]] = []
    backend = None
    for metric_index, metric in enumerate(METRICS):
        valid = np.isfinite(observed[:, metric_index])
        labels = observed[valid, metric_index]
        unique = np.unique(labels)
        is_regression = metric_index == 0
        info: dict[str, Any] = {
            "metric": metric,
            "method": "tabpfn",
            "feature_mode": feature_mode,
            "input_feature_count": int(features.shape[1]),
            "case_count": int(cube.shape[0]),
            "probe_count": int(len(probes)),
            "context_mode": "cumulative" if cumulative else "independent_ten",
            "valid_probe_count": int(valid.sum()),
            "prediction_count": int(cube.shape[1]),
            "query_truth_used": False,
            "used_fallback": len(labels) < 2 or len(unique) < 2,
            "expected_version": expected_version,
            "installed_version": None,
            "checkpoint": str(regressor_path if is_regression else classifier_path),
            "n_estimators": int(n_estimators),
            "random_state": int(random_state),
            "device": device,
            "n_jobs": int(n_jobs),
            "chunk_size": int(chunk_size),
        }
        if info["used_fallback"]:
            predictions[:, metric_index] = fallback[:, metric_index]
            info.update(
                estimator="historical_mean_plus_probe_offset",
                fallback_reason=("insufficient_valid_probes" if len(labels) < 2 else "single_class_or_constant"),
                fallback_ridge=4.0,
            )
            diagnostics.append(info)
            continue
        if backend is None:
            backend = _load_tabpfn(expected_version)
        classifier, regressor, installed_version = backend
        factory = regressor if is_regression else classifier
        model = factory(
            device=device,
            n_estimators=n_estimators,
            random_state=random_state,
            model_path=str(regressor_path if is_regression else classifier_path),
            n_jobs=n_jobs,
        )
        info.update(
            estimator="TabPFNRegressor" if is_regression else "TabPFNClassifier",
            installed_version=installed_version,
            fallback_reason=None,
        )
        try:
            model.fit(features[probes][valid], labels if is_regression else labels.astype(int))
            if not is_regression:
                classes = np.asarray(model.classes_)
                positive_positions = np.flatnonzero(classes == 1)
                if classes.ndim != 1 or positive_positions.size != 1:
                    raise RuntimeError(f"{metric}: classifier must expose exactly one class 1")
                positive_column = int(positive_positions[0])
                info["classes"] = classes.tolist()
            for start in range(0, cube.shape[1], chunk_size):
                stop = min(start + chunk_size, cube.shape[1])
                rows = features[start:stop]
                if is_regression:
                    values = np.asarray(model.predict(rows), dtype=float)
                else:
                    probabilities = np.asarray(model.predict_proba(rows), dtype=float)
                    if probabilities.ndim != 2 or probabilities.shape != (stop - start, len(classes)):
                        raise RuntimeError(f"{metric}: invalid predict_proba output shape")
                    values = probabilities[:, positive_column]
                if values.shape != (stop - start,) or not np.isfinite(values).all():
                    raise RuntimeError(f"{metric}: nonfinite or incorrectly shaped TabPFN prediction")
                predictions[start:stop, metric_index] = np.clip(values, 0.0, 1.0)
        finally:
            # Release the per-metric estimator without importing torch on fallback
            # paths or modifying process-wide thread settings/global CUDA caches.
            del model
        diagnostics.append(info)
    if not np.isfinite(predictions).all():
        raise RuntimeError("Nonfinite TabPFN prediction or calibrated fallback")
    return predictions, diagnostics
