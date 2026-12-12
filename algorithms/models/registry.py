"""Source-bound target configurations and the published CaRL case recipes."""

import hashlib
import json
from importlib.resources import files
from pathlib import Path


def _resource(name):
    return json.loads(files(__package__).joinpath(name).read_text(encoding="utf-8"))


def target_profiles():
    """Return independent model profiles for API clients and CLI callers."""
    return _resource("target_profiles.json")["profiles"]


def carl_casebook():
    """Return the 20 published recipes, including dictionary identities."""
    return _resource("carl_casebook20.json")


def file_sha256(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _bound_file(value, expected_sha, label):
    if not isinstance(value, (str, Path)) or not value:
        raise ValueError(f"{label} must be a trusted local file path")
    path = Path(value).resolve(strict=True)
    if not path.is_file() or file_sha256(path) != expected_sha:
        raise ValueError(f"{label} differs from the registered SHA-256")
    return str(path)


def prepare_target(request):
    """Bind one registered profile to exact East500 scene and checkpoint bytes."""
    profile_id = request.get("profile_id")
    profiles = target_profiles()
    if not isinstance(profile_id, str) or profile_id not in profiles:
        raise ValueError("profile_id must name a registered target configuration")
    profile = profiles[profile_id]
    result = dict(request)
    defaults = {k: v for k, v in profile.items() if k not in {"label", "checkpoint_sha256", "config_sha256", "upstream_revision"}}
    for key, value in defaults.items():
        if key in result and result[key] != value:
            raise ValueError(f"{key} disagrees with profile {profile_id}")
        result[key] = value
    result["checkpoint"] = _bound_file(request.get("checkpoint"), profile["checkpoint_sha256"], "checkpoint")
    if "config_sha256" in profile:
        config_field = "config"
        result[config_field] = _bound_file(request.get(config_field), profile["config_sha256"], config_field)

    scene_id = result.get("scene_id")
    row = next((item for item in _resource("east500_scene_bindings.json")["scenes"] if item["scene_id"] == scene_id), None)
    if row is None:
        raise ValueError("Registered model profiles require an East500 scene ID")
    scenario = Path(result.get("scenario_path", "")).resolve(strict=True)
    if not scenario.is_dir():
        raise ValueError("scenario_path must be a prepared East500 single-scenario directory")
    binding = dict(row, scenario_path=str(scenario),
                   source_file=str(scenario / f"sd_{scene_id}.pkl"),
                   summary_file=str(scenario / "dataset_summary.pkl"),
                   mapping_file=str(scenario / "dataset_mapping.pkl"))
    for key in ("source_sha256", "route_lane_ids", "route_id"):
        if key in result and result[key] != binding[key]:
            raise ValueError(f"{key} disagrees with the frozen East500 scene")
        result[key] = binding[key]
    if "dataset_binding" in result:
        raise ValueError("dataset_binding is generated from the registered East500 scene")
    result.update(scenario_path=str(scenario), dataset_binding=binding)

    case_id = result.setdefault("case_id", profile_id)
    if isinstance(case_id, str) and case_id.startswith("CARL-D"):
        recipes = carl_casebook()
        case = next((item for item in recipes["cases"] if item["case_id"] == case_id), None)
        if profile_id != recipes["model_profile_id"] or case is None:
            raise ValueError("case_id must name a registered CaRL recipe for this profile")
        dictionary = _bound_file(request.get("sae_checkpoint"), case["dictionary_sha256"], "CaRL SAE dictionary")
        sae = dict(mode="ablate", checkpoint=dictionary, checkpoint_sha256=case["dictionary_sha256"],
                   width=case["width"], k=case["k"], feature=case["feature_id"], scale=case["attenuation"])
    else:
        sae = {"mode": "off"}
    if "sae" in request and request["sae"] != sae:
        raise ValueError("SAE settings are fixed by the registered profile and case recipe")
    result["sae"] = sae
    return result, profile
