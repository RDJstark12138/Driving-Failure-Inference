"""Wire registered policies to the common closed-loop worker."""

import hashlib
from importlib.resources import files
import json
import os
from pathlib import Path
from statistics import fmean
import sys

from ...models.registry import file_sha256


def configure_environment(request, head_root):
    """Make explicitly selected local dependencies available inside the worker."""
    if not (head_root / "head").is_dir():
        raise ValueError("HEAD_CHECKOUT must point to the trusted HEAD source tree")
    source = request.get("model_source")
    model_id = request["model_id"]
    source_binding = None
    if model_id in ("carl", "driverl_2400"):
        if not source:
            raise ValueError("model_source must name the registered model's local upstream checkout")
        source = Path(source).resolve(strict=True)
        package_dir = {
            "carl": "nuPlan/carl_nuplan", "driverl_2400": "src/driverl",
        }[model_id]
        if not (source / package_dir).is_dir():
            raise ValueError(f"model_source is missing {package_dir}")
        registry = files(__package__).joinpath("model_source_pins.json").read_bytes()
        family = "driverl" if model_id == "driverl_2400" else model_id
        source_files = json.loads(registry)[family]
        for relative_path, expected in source_files.items():
            if file_sha256(source / relative_path) != expected:
                raise ValueError(f"{family} source differs from the registered file: {relative_path}")
        source_binding = {"file_count": len(source_files),
                          "registry_sha256": hashlib.sha256(registry).hexdigest()}
        request["model_source"] = str(source)
        path = str((source / package_dir).parent)
        if path not in sys.path:
            sys.path.insert(0, path)
    if request.get("nuplan_source") is not None:
        nuplan = Path(request["nuplan_source"]).resolve(strict=True)
        if not (nuplan / "nuplan").is_dir():
            raise ValueError("nuplan_source must contain the nuplan package")
        if str(nuplan) not in sys.path:
            sys.path.insert(0, str(nuplan))
    return source_binding


def use_readonly_assets(request):
    from metadrive.engine import asset_loader
    from metadrive.version import VERSION

    asset_dir = request.get("metadrive_assets") or os.environ.get("METADRIVE_ASSETS")
    if not asset_dir:
        raise ValueError("Registered profiles require metadrive_assets or METADRIVE_ASSETS")
    assets = Path(asset_dir).resolve(strict=True)
    version_file = assets / "version.txt"

    def cached_version():
        return version_file.read_text().splitlines()[0].strip()

    if cached_version() != VERSION:
        raise RuntimeError("The MetaDrive runtime and asset versions differ")
    asset_loader.AssetLoader.asset_path = assets
    asset_loader.asset_version = cached_version
    if asset_loader.AssetLoader.should_update_asset():
        raise RuntimeError("The registered MetaDrive asset cache is incomplete")
    return {"asset_version": VERSION, "version_file_sha256": file_sha256(version_file)}


def policy_binding(request, default_policy):
    """Return the registered policy class and external adapter options."""
    model_id = request["model_id"]
    if model_id == "carl":
        from .carl_policy import CaRLPolicy as base
    elif model_id == "driverl_2400":
        from .driverl_east import DriveRLEastPolicy as base
    else:
        return default_policy, model_id, {}

    # The policy configuration and request live on a fresh class per episode.
    return type(base.__name__, (base,), {"request": request}), model_id, {}


def model_evidence(request, policy, frames):
    """Collect the exact model-specific audit fields before closing the simulator."""
    model_id = request["model_id"]
    if model_id == "carl":
        bridge = policy.bridge
        if any(row["scene_id"] != request["scene_id"] for row in bridge.audits):
            raise RuntimeError("Model input scene ID differs from the registered scene")
        summary = bridge.summary()
        metadata = bridge.hook.summary()
        protocol = {"controller": "CaRL ActionTrajectoryBuilder and MetaDrive physical force adapter",
                    "trajectory_selection": "deterministic CaRL native action",
                    "route_note": "Predeclared static lanes represent roadblocks for the CaRL renderer.",
                    "decision_dt_s": 0.1}
        protocol.update(trajectory_selection_mode="native", rule_based_score_weight=0.0,
                        learning_based_score_weight=None)
        return protocol, {}, metadata, summary
    if model_id == "driverl_2400":
        if policy.query_steps != list(range(21, 21 + frames, 2)):
            raise ValueError("DriveRL policy decision clock differs from its registered profile")
        protocol = {"controller": "DriveRL bicycle dynamics and MetaDrive native force adapter",
                    "trajectory_selection": "deterministic DriveRL action with TTS disabled",
                    "trajectory_selection_mode": "native", "rule_based_score_weight": 0.0,
                    "learning_based_score_weight": None,
                    "route_note": "Predeclared lane geometry and realized actor history.",
                    "traffic_light_input": "unknown category for East road boundaries",
                    "config_sha256": file_sha256(request["config"])}
        details = {"policy_decisions": len(policy.query_steps), "clipped_actuator_commands": policy.clipped_commands,
                   "mean_policy_query_ms": fmean(policy.query_ms) if policy.query_ms else None}
        return protocol, details, None, None
    return {}, {}, None, None


def close_adapter(request, policy):
    model_id = request["model_id"]
    if model_id == "carl":
        hook = policy.bridge.hook
        if hasattr(hook, "close"):
            hook.close()
