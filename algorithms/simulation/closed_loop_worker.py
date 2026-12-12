"""One isolated, real MetaDrive episode using unchanged HEAD model/control code.

Run under the existing Conda environment.  The request points at an exported
single-scenario dataset, never at a mutable original source directory.  A JSON
result contains actual physics states; no rendered video or dataset cache is
created.  The process boundary isolates MetaDrive's singleton engine per job.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace
from .native_boundary import PERFORMANCE_METRICS, native_event_flags, performance_from_head_result

ROOT = Path(__file__).resolve().parent
HEAD_ROOT = Path(os.environ.get("HEAD_CHECKOUT", Path.cwd() / "external/HEAD-release")).resolve()
METRIC_KEYS = PERFORMANCE_METRICS
SAE_LAYER = "planning_decoder.feature_probe"
SAE_IMPLEMENTATION = ROOT.parent / "models/sae/model.py"


def trajectory_scoring(request):
    """Explicit opt-in to HEAD's existing rule/learning selector.

    Missing configuration reproduces the historical neural-only experiments.
    This does not edit the model, evaluator, controller or any HEAD source.
    """
    config = request.get("trajectory_scoring", {})
    if not isinstance(config, dict):
        raise ValueError("trajectory_scoring must be an object")
    mode = config.get("mode", "neural_only")
    if mode not in ("neural_only", "hybrid"):
        raise ValueError("Unsupported trajectory selection mode")
    rule = config.get("rule_weight", 0.0)
    learning = config.get("learning_weight", 1.0)
    for name, value in (("rule",rule),("learning",learning)):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or value<0:
            raise ValueError(name+" weight must be finite and nonnegative")
    if mode == "neural_only" and (rule != 0 or learning != 1):
        raise ValueError("neural_only uses rule=0, learning=1")
    if mode == "hybrid" and (request.get("model_id") != "pluto" or rule<=0):
        raise ValueError("HEAD hybrid selection requires Pluto and a positive rule weight")
    return dict(mode=mode, rule_weight=float(rule), learning_weight=float(learning))


def validate_sae_request(request):
    """Opt-in research hook; ordinary model loading always keeps SAE disabled."""
    cfg = request.get("sae") or {"mode": "off"}
    if not isinstance(cfg, dict):
        raise ValueError("sae must be an object")
    cfg = dict(cfg)
    mode = str(cfg.get("mode", "off"))
    if mode not in {"off", "identity", "capture", "collect", "reconstruct", "ablate", "ablate_many"}:
        raise ValueError("unsupported SAE mode")
    cfg["mode"] = mode
    if mode == "off":
        return cfg
    if request.get("model_id") != "pluto":
        raise ValueError("SAE research interventions currently support Pluto only")
    if mode in {"capture", "reconstruct", "ablate", "ablate_many"} or cfg.get("checkpoint"):
        checkpoint = Path(cfg.get("checkpoint", "")).resolve()
        if not checkpoint.is_file():
            raise ValueError("SAE checkpoint must be an existing trusted local file")
        cfg["checkpoint"] = str(checkpoint)
    if mode == "collect":
        destination = Path(cfg.get("output", "")).resolve()
        if destination.suffix != ".pt" or destination.exists() or not destination.parent.is_dir():
            raise ValueError("collect output must be a new .pt file in an existing experiment directory")
        maximum = cfg.get("max_vectors", 512)
        if isinstance(maximum, bool) or not isinstance(maximum, int) or not 32 <= maximum <= 4096:
            raise ValueError("collect max_vectors must be an integer in [32,4096]")
        cfg.update(output=str(destination), max_vectors=maximum)
    if mode == "ablate":
        feature = cfg.get("feature")
        if isinstance(feature, bool) or not isinstance(feature, int) or feature < 0:
            raise ValueError("SAE ablation feature must be a non-negative integer")
        scale = cfg.get("scale", 0.0)
        if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not math.isfinite(scale) or not 0 <= scale <= 1:
            raise ValueError("SAE scale must be a finite attenuation in [0, 1]")
        cfg["scale"] = float(scale)
    if mode == "ablate_many":
        features = cfg.get("features")
        if (not isinstance(features, list) or len(features) < 2 or
            any(isinstance(f, bool) or not isinstance(f, int) or f < 0 for f in features) or
            len(set(features)) != len(features)):
            raise ValueError("multi-feature ablation requires at least two distinct non-negative integers")
        if "scales" in cfg and "scale" in cfg:
            raise ValueError("specify scales or a shared scale, not both")
        scales = cfg.get("scales", cfg.get("scale", 0.0))
        if isinstance(scales, (int, float)) and not isinstance(scales, bool):
            scales = [scales] * len(features)
        if (not isinstance(scales, list) or len(scales) != len(features) or
            any(isinstance(s, bool) or not isinstance(s, (int, float)) or not math.isfinite(s) or not 0 <= s <= 1 for s in scales)):
            raise ValueError("one finite attenuation in [0,1] per feature required")
        pairs = sorted(zip(features, scales))
        cfg["features"], cfg["scales"] = [f for f, s in pairs], [float(s) for f, s in pairs]
        cfg.pop("scale", None)
    return cfg


def _sae_module():
    """Read the existing trusted implementation, without changing HEAD imports."""
    name = "_autodiagnose_trusted_pluto_sae"
    if name not in sys.modules:
        if not SAE_IMPLEMENTATION.is_file():
            raise FileNotFoundError(f"Existing research SAE implementation missing: {SAE_IMPLEMENTATION}")
        spec = importlib.util.spec_from_file_location(name, SAE_IMPLEMENTATION)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        sys.modules[name] = module
    return sys.modules[name]


class StreamingSAEExperiment:
    """Bounded activation summaries and residual-preserving latent interventions.

    Ordinary capture stores only aggregates. Explicit collect mode uses a
    bounded, seeded uniform-key reservoir and exports one training capture.
    Capture, collect and identity return the exact original tensor. Ablation implements
    x + SAE.scale * (attenuation - 1) * z_feature * dictionary_feature, retaining
    the SAE reconstruction residual exactly as the original research code.
    """
    def __init__(self, cfg, model, device):
        import numpy as np
        import torch
        self.cfg, self.mode = dict(cfg), cfg["mode"]
        self.context = None  # Updated by the unchanged Pluto adapter per replan.
        self.calls = self.vectors = 0
        self.x_squared = self.error_squared = self.removed_squared = 0.0
        self.x_norm_sum = self.removed_norm_sum = self.removed_norm_max = 0.0
        self.last_context = self.first_context = self.shape = None
        self.sae, self.checkpoint_sha256 = None, None
        self.mean_sum = self.active_sum = None
        if self.mode == "collect":
            self.reservoir_x = torch.empty((0, 128), dtype=torch.float32)
            self.reservoir_keys = torch.empty((0,), dtype=torch.float32)
            self.reservoir_rng = torch.Generator().manual_seed(0)
        model.eval().requires_grad_(False)
        if cfg.get("checkpoint"):
            state = torch.load(cfg["checkpoint"], map_location=device, weights_only=False)
            if state.get("layer") != SAE_LAYER:
                raise ValueError("SAE checkpoint layer does not match Pluto's pre-trajectory probe")
            self.sae = _sae_module().TopKSAE(**state["architecture"]).to(device)
            self.sae.load_state_dict(state["state_dict"], strict=True)
            self.sae.eval().requires_grad_(False)
            if self.sae.dim != 128:
                raise ValueError("Expected the current Pluto 128-dimensional pre-trajectory feature")
            if not bool(torch.isfinite(self.sae.scale).all()) or float(self.sae.scale) <= 0:
                raise ValueError("SAE normalization scale must be finite and positive")
            if self.mode == "ablate" and cfg["feature"] >= self.sae.width:
                raise ValueError("SAE feature index exceeds checkpoint dictionary width")
            if self.mode == "ablate_many" and any(f >= self.sae.width for f in cfg["features"]):
                raise ValueError("SAE feature index exceeds checkpoint dictionary width")
            self.checkpoint_sha256 = file_hash(cfg["checkpoint"])
            self.mean_sum = np.zeros(self.sae.width, dtype=np.float64)
            self.active_sum = np.zeros(self.sae.width, dtype=np.int64)
        self.handle = model.get_submodule(SAE_LAYER).register_forward_hook(self._hook)

    def _hook(self, module, inputs, x):
        import torch
        with torch.no_grad():
            flat = x.detach().reshape(-1, x.shape[-1])
            if flat.shape[-1] != 128 or not bool(torch.isfinite(flat).all()):
                raise ValueError("SAE probe produced invalid or unexpected hidden-state vectors")
            self.calls += 1
            self.vectors += len(flat)
            self.shape = list(x.shape)
            self.last_context = list(self.context) if self.context else None
            if self.first_context is None:
                self.first_context = self.last_context
            self.x_squared += float(flat.double().square().sum())
            self.x_norm_sum += float(flat.norm(dim=-1).double().sum())
            if self.mode == "collect":
                keys = torch.rand(len(flat), generator=self.reservoir_rng)
                all_keys = torch.cat([self.reservoir_keys, keys])
                all_x = torch.cat([self.reservoir_x, flat.float().cpu()])
                keep = min(len(all_keys), self.cfg["max_vectors"])
                selected = all_keys.topk(keep, sorted=False).indices
                self.reservoir_keys, self.reservoir_x = all_keys[selected], all_x[selected]
            if self.sae is None:
                return x
            reconstructed, z = self.sae(x)
            if not bool(torch.isfinite(z).all()) or not bool(torch.isfinite(reconstructed).all()):
                raise ValueError("SAE produced nonfinite reconstruction or latent activations")
            latent = z.reshape(-1, z.shape[-1])
            self.mean_sum += latent.double().sum(dim=0).cpu().numpy()
            self.active_sum += (latent > 0).sum(dim=0).cpu().numpy()
            self.error_squared += float((reconstructed - x).double().square().sum())
            output = x
            if self.mode == "reconstruct":
                output = reconstructed
            elif self.mode == "ablate" and self.cfg["scale"] != 1:
                feature = self.cfg["feature"]
                output = x + self.sae.scale * (self.cfg["scale"] - 1) * z[..., feature:feature + 1] * self.sae.decoder.weight[:, feature]
            elif self.mode == "ablate_many" and any(s != 1 for s in self.cfg["scales"]):
                features = self.cfg["features"]
                factors = x.new_tensor(self.cfg["scales"]) - 1
                output = x + self.sae.scale * torch.nn.functional.linear(
                    z[..., features] * factors, self.sae.decoder.weight[:, features])
            removed = (output - x).reshape(-1, x.shape[-1])
            norms = removed.norm(dim=-1)
            self.removed_squared += float(removed.double().square().sum())
            self.removed_norm_sum += float(norms.double().sum())
            if norms.numel():
                self.removed_norm_max = max(self.removed_norm_max, float(norms.max()))
            return output

    def metadata(self):
        result = dict(mode=self.mode, layer=SAE_LAYER,
                    checkpoint_sha256=self.checkpoint_sha256,
                    implementation_sha256=file_hash(SAE_IMPLEMENTATION) if self.sae else None,
                    architecture=dict(dim=self.sae.dim, width=self.sae.width, k=self.sae.k) if self.sae else None,
                    feature=self.cfg.get("feature") if self.mode == "ablate" else None,
                    attenuation=self.cfg.get("scale") if self.mode == "ablate" else None,
                    residual_preserved=self.mode != "reconstruct", frozen_model=True, frozen_sae=True)
        if self.mode == "ablate_many":
            result.update(features=self.cfg["features"], attenuations=self.cfg["scales"],
                          simultaneous=True, latent_reencoding=False)
        return result

    def summary(self):
        summary = dict(inference_calls=self.calls, vector_count=self.vectors, last_shape=self.shape,
                       first_context=self.first_context, last_context=self.last_context,
                       mean_input_l2=self.x_norm_sum / self.vectors if self.vectors else None,
                       reconstruction_relative_squared_error=self.error_squared / self.x_squared if self.sae and self.x_squared else None,
                       intervention_relative_squared_norm=self.removed_squared / self.x_squared if self.x_squared else None,
                       mean_intervention_l2=self.removed_norm_sum / self.vectors if self.vectors else None,
                       max_intervention_l2=self.removed_norm_max,
                       activation_storage="bounded per-feature aggregates; no hidden-state tensors persisted")
        if self.sae is not None:
            mean = self.mean_sum / max(self.vectors, 1)
            active = self.active_sum / max(self.vectors, 1)
            summary.update(latent_mean_activation=mean.tolist(), latent_active_fraction=active.tolist(),
                           mean_active_latents=float(active.sum()) if self.vectors else None,
                           top_latents=[dict(feature=int(index), mean_activation=float(mean[index]),
                                             active_fraction=float(active[index]))
                                        for index in mean.argsort()[::-1][:20]])
            if self.mode == "ablate":
                feature = self.cfg["feature"]
                summary["intervened_feature"] = dict(feature=feature, mean_activation=float(mean[feature]),
                                                      active_fraction=float(active[feature]))
            if self.mode == "ablate_many":
                summary["intervened_features"] = [dict(feature=f, mean_activation=float(mean[f]),
                                                       active_fraction=float(active[f])) for f in self.cfg["features"]]
        if self.mode == "collect":
            summary.update(activation_storage="bounded uniform-key reservoir; frozen-Pluto x returned unchanged",
                           stored_vectors=len(self.reservoir_x), capture_max_vectors=self.cfg["max_vectors"])
        return summary

    def write_capture(self, scene_id, model_sha256, source_sha256):
        import torch
        if self.mode != "collect" or not len(self.reservoir_x):
            raise ValueError("No collected activations to export")
        destination = Path(self.cfg["output"])
        if destination.exists():
            raise FileExistsError("Refusing to overwrite an existing activation capture")
        torch.save(dict(layer=SAE_LAYER, samples=[dict(scenario_id=scene_id, x=self.reservoir_x)],
                        provenance=dict(model_sha256=model_sha256, scene_sha256=source_sha256,
                            input_unchanged=True, observed_vectors=self.vectors,
                            sampling="seed0 uniform-key reservoir across all post-warmup replans")), destination)
        return dict(file=destination.name, sha256=file_hash(destination), vectors=len(self.reservoir_x))

    def close(self):
        self.handle.remove()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value):
    """Strict JSON, including explicit null for unavailable/nonfinite values."""
    import numpy as np
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [jsonable(item) for item in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, Path):
        return str(value)
    return value


def validate_request(request, *, registered=False):
    if not registered and request.get("model_id") not in ("pluto", "wayformer"):
        raise ValueError("model_id must be pluto or wayformer")
    scenario = Path(request.get("scenario_path", "")).resolve()
    if not scenario.is_dir() or not (scenario / "dataset_summary.pkl").is_file():
        raise ValueError("scenario_path must be a prepared single-scenario dataset directory")
    checkpoint = Path(request.get("checkpoint", "")).resolve()
    if not checkpoint.is_file():
        raise ValueError("checkpoint must be an existing trusted local file")
    max_steps = int(request.get("max_steps", 120))
    warmup = int(request.get("warmup_steps", 21))
    replan = int(request.get("replan_frequency", 5))
    if not 1 <= max_steps <= 1000 or not 0 <= warmup < 1000 or not 1 <= replan <= 50:
        raise ValueError("invalid step/warmup/replan limits")
    device = str(request.get("device", "cpu"))
    if device not in ("auto", "cpu") and not re.fullmatch(r"cuda(?::[0-9]+)?", device):
        raise ValueError("device must be auto, cpu or cuda[:index]")
    if not registered:
        validate_sae_request(request)
    trajectory_scoring(request)
    if request.get('npc_policy', 'recorded_replay') not in ('recorded_replay', 'idm_all_vehicles', 'reactive_conservative'):
        raise ValueError('Unsupported background traffic policy')
    if request.get("case_id") is not None and (not isinstance(request["case_id"], str) or not 1 <= len(request["case_id"]) <= 160):
        raise ValueError("case_id must be a nonempty string of at most 160 characters")
    return scenario, checkpoint, max_steps, warmup, replan, device


def _snapshot(env, *, preserve_actor_types=False):
    """Actual instantiated objects, mapped back to source IDs when possible."""
    from metadrive.component.vehicle.base_vehicle import BaseVehicle
    from metadrive.component.traffic_participants.base_traffic_participant import BaseTrafficParticipant
    from metadrive.component.static_object.traffic_object import TrafficObject
    if preserve_actor_types:
        from metadrive.component.traffic_participants.cyclist import Cyclist
        from metadrive.component.traffic_participants.pedestrian import Pedestrian
    manager = getattr(env.engine, "traffic_manager", None)
    lookup = getattr(manager, "_obj_id_to_scenario_id", {}) or {}
    metadata = env.engine.data_manager.current_scenario["metadata"]
    ego_id = str(metadata["sdc_id"])
    # ScenarioDataManager always centralizes internally. The API/UI maps use
    # the original exported coordinates, so undo the recorded translation.
    origin = metadata.get("old_origin_in_current_coordinate", [0.0, 0.0])
    output = {}
    for obj in env.engine.get_objects().values():
        if not isinstance(obj, (BaseVehicle, BaseTrafficParticipant, TrafficObject)):
            continue
        identity = ego_id if obj is env.vehicle else str(lookup.get(obj.id, "sim_" + str(obj.id)))
        if isinstance(obj, BaseVehicle):
            kind = "VEHICLE"
        elif not preserve_actor_types or isinstance(obj, Pedestrian):
            kind = "PEDESTRIAN"
        elif isinstance(obj, Cyclist):
            kind = "CYCLIST"
        else:
            kind = "OTHER"
        output[identity] = dict(
            id=identity, type=kind,
            is_ego=obj is env.vehicle, length=float(obj.LENGTH), width=float(obj.WIDTH),
            position=[float(obj.position[index]) - float(origin[index]) for index in range(2)],
            velocity=[float(item) for item in obj.velocity[:2]], heading=float(obj.heading_theta),
        )
    return output


def _replay(snapshots, stages, actions, dt, request):
    identities = list(dict.fromkeys(key for snapshot in snapshots for key in snapshot))
    actors = []
    for identity in identities:
        first = next(snapshot[identity] for snapshot in snapshots if identity in snapshot)
        actor = {key: first[key] for key in ("id", "type", "is_ego", "length", "width")}
        actor.update(positions=[], velocities=[], headings=[], valid=[])
        for snapshot in snapshots:
            item = snapshot.get(identity)
            actor["positions"].append(item["position"] if item else [0.0, 0.0])
            actor["velocities"].append(item["velocity"] if item else [0.0, 0.0])
            actor["headings"].append(item["heading"] if item else 0.0)
            actor["valid"].append(item is not None)
        actors.append(actor)
    return dict(scene_id=request["scene_id"], map_id=request.get("map_id"),
                length=len(snapshots), dt=dt, actors=actors,
                stages=stages, actions=actions, source_kind="target_closed_loop",
                coordinate_frame="source_world_meters", controlled_actor="ego",
                original_source_unchanged=True)


def _post_scene(replay, selected):
    """Metric helper input; excludes every replay warmup frame."""
    actors = []
    for actor in replay["actors"]:
        item = dict(actor)
        for key in ("positions", "velocities", "headings", "valid"):
            item[key] = [actor[key][index] for index in selected]
        actors.append(item)
    return dict(id=replay["scene_id"], map_id=replay.get("map_id"),
                length=len(selected), dt=replay["dt"], actors=actors)


def run_episode(request):
    """Run an existing request or a registered East500 target profile."""
    if "profile_id" not in request:
        return _run_episode(request)

    from ..models.registry import prepare_target
    from .adapters.dataset_guard import guard
    from .adapters.dispatch import configure_environment, use_readonly_assets

    prepared, profile = prepare_target(request)
    source_binding = configure_environment(prepared, HEAD_ROOT)
    assets = use_readonly_assets(prepared)
    binding = prepared["dataset_binding"]
    with guard(binding) as loader:
        result = _run_episode(prepared, registered=True)
    result["record"]["protocol"]["profile_id"] = prepared["profile_id"]
    result["record"]["protocol"].update({key: profile[key] for key in ("upstream_revision",) if key in profile})
    if source_binding is not None:
        result["record"]["protocol"]["source_binding"] = source_binding
    result["record"]["details"]["readonly_assets"] = assets
    result["record"]["details"]["dataset_guard"] = {
        **loader, **{key: binding[key] for key in ("source_sha256", "summary_sha256", "mapping_sha256")}
    }
    return result


def _run_episode(request, *, registered=False, environment_factory=None):
    if registered:
        scenario, checkpoint, max_steps, warmup, replan, device = validate_request(request, registered=True)
    else:
        scenario, checkpoint, max_steps, warmup, replan, device = validate_request(request)
    scoring = trajectory_scoring(request)
    npc_policy = request.get('npc_policy', 'recorded_replay')
    sae_cfg = {"mode": "off"} if registered else validate_sae_request(request)
    compact = bool(request.get("compact", False))
    default_case = request["model_id"] + "_" + ("original" if sae_cfg["mode"] == "off" else sae_cfg["mode"])
    if sae_cfg["mode"] == "ablate":
        default_case += f"_f{sae_cfg['feature']}_s{sae_cfg['scale']:g}"
    if sae_cfg["mode"] == "ablate_many":
        default_case += "_"+"_".join(f"f{f}s{s:g}" for f, s in zip(sae_cfg["features"], sae_cfg["scales"]))
    case_id = request.get("case_id", default_case)
    if str(HEAD_ROOT) not in sys.path:
        sys.path.insert(0, str(HEAD_ROOT))
    os.environ.setdefault("WANDB_MODE", "disabled")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import numpy as np
    import torch
    from omegaconf import OmegaConf
    from metadrive.envs.scenario_env import ScenarioEnv
    from head.policy.imitation_policy.imitation_planning_policy import ImitationPlanningPolicy
    from head.manager.evaluation_v2 import EvaluationV2
    from evaluation.closed_loop_metrics import metric_metadata
    from evaluation.compute_puffer_nuplan_style_scores import FORMULA_VERSION
    from .evaluation_adapter import evaluate_recorded_scene
    from .adapters.dispatch import close_adapter, model_evidence, policy_binding

    torch.set_num_threads(max(1, min(16, int(request.get("cpu_threads", 2)))))
    if device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available in this Conda environment")
    started = time.monotonic()
    model_hash = file_hash(checkpoint)
    policy_class, policy_model, model_options = (
        policy_binding(request, ImitationPlanningPolicy) if registered
        else (ImitationPlanningPolicy, request["model_id"], {})
    )
    cfg = SimpleNamespace(args=OmegaConf.create({
        "runtime": {"device": device}, "evaluation": {"max_steps": max_steps},
        "workflow": {"policies": {"imitation": {
            "model": policy_model, "checkpoint": str(checkpoint),
            "warmup_steps": warmup, "replan_frequency": replan,
            "max_closed_loop_steps": max_steps, "controller": {
                "dt": 0.1, "lateral_pid": {"kp": 0.8, "ki": 0.05, "kd": 0.0},
                "longitudinal_pid": {"kp": 2.0, "ki": 0.0, "kd": 0.0},
                "lookahead": {"min_distance": 2.0, "max_distance": 6.0}},
            "options": {"trajectory_selection_mode": scoring["mode"],
                        "learning_based_score_weight": scoring["learning_weight"],
                        "rule_based_score_weight": scoring["rule_weight"], **model_options},
            "sae": {"mode": "off"},
        }}},
    }))
    policy_class.configure(cfg)
    # Native ScenarioEnv termination and event detection are deliberately not
    # overridden. Early warmup termination is reported as no_takeover.
    environment = ScenarioEnv
    if npc_policy == 'idm_all_vehicles':
        from ..east_scenarios.idm_traffic import AllMovingIDMEnv
        environment = AllMovingIDMEnv
    elif npc_policy == 'reactive_conservative':
        from ..east_scenarios.east_repaired_traffic import ConservativeTrafficEnv
        environment = ConservativeTrafficEnv
    if environment_factory is not None:
        environment = environment_factory
    env = environment(dict(
        data_directory=str(scenario), num_scenarios=1, start_scenario_index=0,
        agent_policy=policy_class, horizon=max_steps,
        use_render=False, image_observation=False, log_level=40,
        decision_repeat=5, physics_world_step_size=0.02,
        no_traffic=False, no_static_vehicles=False, reactive_traffic=False,
        filter_overlapping_car=False, no_light=False, skip_missing_light=True,
        store_map=False, store_data=False, sequential_seed=True,
        vehicle_config=dict(lidar=dict(num_lasers=0), side_detector=dict(num_lasers=0),
                            lane_line_detector=dict(num_lasers=0)),
    ))
    evaluator = EvaluationV2()
    snapshots, stages, actions = [], [], []
    native_events, final_info, selected = [], {}, []
    decision_flags = []
    previous_flags = {}
    termination = "step_limit"
    experiment = None
    sae_summary = None
    policy = None
    adapter_protocol, adapter_details = {}, {}
    sae_metadata = dict(mode="off", layer=None, checkpoint_sha256=None,
                        feature=None, attenuation=None, residual_preserved=True, frozen_model=True)
    try:
        env.reset(seed=0)
        scenario_length = int(env.engine.data_manager.current_scenario["length"])
        policy = env.engine.get_policy(env.vehicle.id)
        # Attach only after normal model initialization, keeping published
        # checkpoints, network inputs, trajectory selection and control fixed.
        policy.model.eval().requires_grad_(False)
        if sae_cfg["mode"] != "off":
            experiment = StreamingSAEExperiment(sae_cfg, policy.model, device)
            policy._inference.adapter.sae_experiment = experiment
            sae_metadata = experiment.metadata()
        snapshots.append(_snapshot(env, preserve_actor_types=registered)); stages.append("initial"); actions.append(None)
        origin = env.engine.data_manager.current_scenario["metadata"].get(
            "old_origin_in_current_coordinate", [0.0, 0.0])
        source_world_translation = [-float(origin[0]), -float(origin[1])]
        dt = float(env.config["physics_world_step_size"] * env.config["decision_repeat"])
        for step in range(min(max_steps, scenario_length - 1)):
            _, _, terminated, truncated, info = env.step([0.0, 0.0])
            final_info = dict(info)
            evaluator.step(info, env)
            flags_now = native_event_flags(info)
            decision_flags.append(dict(collision=bool(flags_now['collision_event']),
                                       out_of_road=bool(flags_now['road_departure_event']),
                                       arrive_dest=bool(flags_now['destination_reached'])))
            stage = policy.action_info.get("closed_loop_stage", "unknown")
            snapshots.append(_snapshot(env, preserve_actor_types=registered)); stages.append(stage)
            action = policy.action_info.get("action")
            actions.append(jsonable(action) if action is not None else None)
            if stage == "inference":
                selected.append(len(snapshots) - 1)
                flags = native_event_flags(info)
                for kind, value in flags.items():
                    if value and not previous_flags.get(kind, False):
                        native_events.append(dict(
                            type=kind, frame=len(snapshots) - 1, time_s=(step + 1) * dt,
                            position=[float(env.vehicle.position[index]) + source_world_translation[index]
                                      for index in range(2)],
                            actors=[str(env.engine.data_manager.current_scenario["metadata"]["sdc_id"])],
                            source="MetaDrive.ScenarioEnv.native_event",
                            evidence={key: bool(info.get(key)) for key in (
                                "crash_vehicle", "crash_object", "crash_human", "crash_building",
                                "crash_sidewalk", "out_of_road", "arrive_dest")},
                        ))
                previous_flags = flags
            if terminated or truncated:
                reasons = [key for key in ("arrive_dest", "out_of_road", "crash_vehicle", "crash_object",
                           "crash_human", "crash_building", "max_step") if info.get(key)]
                termination = ",".join(reasons) or ("terminated" if terminated else "truncated")
                break
        if termination == "step_limit" and len(snapshots) - 1 >= scenario_length - 1:
            termination = "source_horizon"
        result = evaluator.finish()
        traffic_evidence = dict(getattr(env.engine.traffic_manager, 'assignment_evidence', {}))
        input_scope = policy._inference.adapter.input_scope
        observation_version = policy.observation_version
        actual_warmup = policy.warmup_steps
        if experiment is not None:
            sae_summary = experiment.summary()
            if sae_cfg["mode"] == "collect" and selected:
                sae_summary["capture"] = experiment.write_capture(request["scene_id"], model_hash,
                                                                  request.get("source_sha256"))
        if registered:
            adapter_protocol, adapter_details, adapter_sae, sae_summary = model_evidence(request, policy, len(selected))
            if adapter_sae is not None:
                sae_metadata = adapter_sae
    finally:
        if experiment is not None:
            experiment.close()
            policy._inference.adapter.sae_experiment = None
        try:
            if registered and policy is not None:
                close_adapter(request, policy)
        finally:
            env.close()

    replay = _replay(snapshots, stages, actions, dt, request) if not compact else None
    row = result.get("metrics", {})
    metrics = performance_from_head_result(result, has_observations=bool(selected))
    curves, derived_events = {}, []
    if selected and not compact:
        observed = evaluate_recorded_scene(_post_scene(replay, selected))
        curves = observed["curves"]
        curves["time"] = [index * dt for index in selected]
        for event in observed["events"]:
            if event["type"] not in ("ttc", "comfort"):
                continue
            event = dict(event)
            event["frame"] = selected[event["frame"]]
            event["time_s"] = event["frame"] * dt
            event["source"] = "HEAD.metrics_on_realized_closed_loop_states"
            derived_events.append(event)
    protocol = dict(
        version="autodiagnose_metadrive_closed_loop_v1", head_metrics=metric_metadata(dt),
        aggregate_score_formula_version=FORMULA_VERSION, metric_order=list(METRIC_KEYS),
        aggregate_score_formula="(1-collision_event)*(1-road_departure_event)*(5*destination_reached+5*ttc_pass+2*comfort_pass)/12",
        controller="HEAD-release.TrajectoryController", dt=dt, replan_frequency=replan,
        npc_policy=npc_policy, npc_assignments=traffic_evidence,
        npc_source_sha256=(file_hash(ROOT.parent/'east_scenarios/east_repaired_traffic.py') if npc_policy=='reactive_conservative' else file_hash(ROOT.parent/'east_scenarios/idm_traffic.py') if npc_policy=='idm_all_vehicles' else None),
        nonvehicle_policy='continuous_reactive' if npc_policy=='reactive_conservative' else 'scripted_replay', warmup_steps=actual_warmup, warmup_excluded=True,
        focal_scope="controlled_ego_only", model_input_scope=input_scope,
        observation_version=observation_version,
        trajectory_selection=("network_highest_probability" if scoring["mode"]=="neural_only" else "head_rule_neural_hybrid"),
        trajectory_selection_mode=scoring["mode"],
        rule_based_score_weight=scoring["rule_weight"], learning_based_score_weight=scoring["learning_weight"],
        route_note=("Pluto legacy adapter can use full recorded ego route; not strict history-only evaluation."
                    if input_scope != "history_only" else "Model adapter declares history_only."),
        destination_reached_definition="native arrival event; not continuous route progress",
        simulator_seed=0, simulator_to_source_translation=source_world_translation,
        source_sha256={str(path.relative_to(HEAD_ROOT)): file_hash(path) for path in (
            HEAD_ROOT / "head/policy/imitation_policy/imitation_planning_policy.py",
            HEAD_ROOT / "head/policy/imitation_policy/realized_observation.py",
            HEAD_ROOT / "head/policy/imitation_policy/trajectory_controller.py",
            HEAD_ROOT / "head/manager/evaluation_v2.py",
            HEAD_ROOT / "evaluation/closed_loop_metrics.py",
            HEAD_ROOT / "evaluation/compute_puffer_nuplan_style_scores.py",
        )},
        case_id=case_id, sae=sae_metadata,
    )
    protocol.update(adapter_protocol)
    status = "completed" if selected else "no_takeover"
    identity = "closedloop-" + hashlib.sha256(json.dumps({
        "scene": request["scene_id"], "model": model_hash, "started": time.time_ns()
    }, sort_keys=True).encode()).hexdigest()[:16]
    record = dict(
        id=identity, scene_id=request["scene_id"], map_id=request.get("map_id"),
        model_id=request["model_id"], model_version=model_hash[:16], case_id=case_id,
        source_kind="target_closed_loop", status=status, performance_metrics=metrics,
        validity={key: dict(valid=metrics[key] is not None,
                           reason="real post-warmup simulator observation" if metrics[key] is not None
                           else "no model takeover" if not selected else "insufficient metric frames",
                           frames=len(selected)) for key in METRIC_KEYS},
        frames=len(selected), total_frames=len(snapshots),
        events=sorted(native_events + derived_events, key=lambda event: event["frame"]),
        curves=curves, protocol=protocol,
        details=dict(head_metric_row=row, evaluated_frames=len(selected),
                     warmup_frames=result.get("warmup_frames", 0),
                     warmup_events=result.get("warmup_events"),
                     model_takeover=bool(selected), actual_actions=sum(action is not None for action in actions),
                     termination=termination, source_horizon=scenario_length,
                     requested_max_steps=max_steps, elapsed_seconds=time.monotonic() - started,
                     aux_metadrive_route_progress=row.get("aux_metadrive_route_progress"),
                     device=device, checkpoint_name=checkpoint.name, checkpoint_sha256=model_hash,
                     sae_summary=sae_summary, compact=compact,
                     source_scene_sha256=request.get("source_sha256"),
                     final_native_flags={key: final_info.get(key) for key in (
                         "crash_vehicle", "crash_object", "crash_human", "crash_building",
                         "out_of_road", "arrive_dest", "route_completion", "max_step")}),
        source_note=("真实 MetaDrive 自车模型闭环；周车按日志回放；只统计模型接管后的帧。"
                     if selected else "仿真在模型接管前结束，本次没有有效目标模型成绩。"),
    )
    if replay is not None:
        replay.update(id=identity, model_id=request["model_id"], model_version=model_hash[:16],
                      case_id=case_id, takeover_frame=selected[0] if selected else None,
                      simulator_to_source_translation=source_world_translation)
    record["details"].update(adapter_details)
    if registered and selected:
        record["source_note"] = "真实 MetaDrive 目标模型闭环，采用反应式交通并统计模型接管后的帧。"
    return jsonable(dict(record=record, replay=replay, native_decision_flags=decision_flags))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    try:
        request = json.loads(args.request.read_text(encoding="utf-8"))
        payload = run_episode(request)
        code = 0
    except Exception as exc:
        payload = dict(error=dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc()),
                       elapsed_seconds=time.monotonic() - started)
        code = 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    if code:
        print(payload["error"]["traceback"], file=sys.stderr)
    else:
        print(json.dumps(dict(status=payload["record"]["status"],
                              model_id=payload["record"]["model_id"],
                              frames=payload["record"]["frames"], performance_metrics=payload["record"]["performance_metrics"])))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
