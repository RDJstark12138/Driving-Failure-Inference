"""Offline TabPFN checkpoint loading and prediction adapter.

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

from ...schema import METRICS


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
    if feature_mode != "full":
        raise ValueError("TabPFN response prediction requires the full historical feature table")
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


def predict_from_probes(case_cube, probe_indices, observed_probe_values, **options):
    """Predict six outcome metrics with the shared response estimator."""
    from .. import predict

    return predict("tabpfn", case_cube, probe_indices, observed_probe_values, **options)
