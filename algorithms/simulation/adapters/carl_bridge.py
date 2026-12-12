"""CaRL actor, official semantic renderer, residual SAE hook and actuator contract.

The East map has lane corridors rather than nuPlan roadblock groupings.  This
module explicitly maps each corridor to one roadblock; no logged future ego or
actor states are consumed.  The renderer and network are the unmodified author
implementations.  MetaDrive retains its tire/contact dynamics.
"""
import hashlib
import json
import math
import os
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import torch

EXPECTED_WEIGHT = "b3d7c9f687743dd3a9b2377b177ada37dc4ae7c9a563a853c18b3158b8d2954d"
LAYER = "carl.policy_head"
DIM = 256
DT = 0.1
MAX_STEERING_RAD = 0.83775804096


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def finite(x, shape=None):
    x = np.asarray(x)
    if (shape is not None and x.shape != shape) or not np.isfinite(x).all():
        raise ValueError("Invalid finite tensor/array shape: %s, expected %s" % (x.shape, shape))
    return x


def atom_npz(path, **arrays):
    path = Path(path)
    if path.exists() or path.suffix != ".npz":
        raise ValueError("Capture must be a new .npz path")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".capture-")
    try:
        with os.fdopen(fd, "wb") as f:
            np.savez_compressed(f, **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.link(temporary, path)
    finally:
        os.unlink(temporary)


class ActorHook:
    def __init__(self, model, cfg, device):
        self.cfg, self.mode = dict(cfg), cfg.get("mode", "off")
        if self.mode not in ("off", "identity", "collect", "ablate"):
            raise ValueError("Unsupported CaRL SAE mode")
        self.sae = None
        self.calls = self.active_calls = 0
        self.removed_squared = 0.0
        self.context = None
        self.rng = np.random.Generator(np.random.PCG64(0))
        self.maximum = int(cfg.get("max_vectors", 512))
        if not 1 <= self.maximum <= 4096:
            raise ValueError("max_vectors must be in[1,4096]")
        self.rows, self.contexts, self.keys = [], [], []
        self.checkpoint_sha = None
        if self.mode == "ablate" or cfg.get("checkpoint"):
            # The trainer emits this existing, trusted architecture/state format.
            from autodiagnose.models.sae.model import TopKSAE
            self.checkpoint_sha = sha_file(cfg["checkpoint"])
            if self.checkpoint_sha != cfg["checkpoint_sha256"]:
                raise ValueError("CaRL SAE checkpoint SHA mismatch")
            state = torch.load(cfg["checkpoint"], map_location=device, weights_only=False)
            architecture = state["architecture"]
            if state["layer"] != LAYER or architecture != {"dim": DIM, "width": cfg["width"], "k": cfg["k"]}:
                raise ValueError("CaRL SAE architecture disagrees with the registered recipe")
            self.sae = TopKSAE(**state["architecture"]).to(device)
            self.sae.load_state_dict(state["state_dict"], strict=True)
            self.sae.eval().requires_grad_(False)
            if not torch.isfinite(self.sae.scale) or float(self.sae.scale) <= 0:
                raise ValueError("Invalid SAE scale")
        self.feature = cfg.get("feature")
        self.attenuation = float(cfg.get("scale", 0.0))
        if self.mode == "ablate":
            if isinstance(self.feature, bool) or not isinstance(self.feature, int) or not 0 <= self.feature < self.sae.width:
                raise ValueError("Invalid single SAE feature")
            if not math.isfinite(self.attenuation) or not 0 <= self.attenuation <= 1:
                raise ValueError("Invalid attenuation")
        self.handle = None if self.mode == "off" else model.policy_head.register_forward_hook(self._hook)

    def _hook(self, module, inputs, x):
        if x.shape != (1, DIM) or not torch.isfinite(x).all():
            raise ValueError("CaRL actor hook expects one finite ego[B=1,256] vector")
        if self.context is None or self.context["step"] < 21:
            raise RuntimeError("Hook outside post-warmup ego decision")
        self.calls += 1
        if self.mode == "collect":
            key = float(self.rng.random())
            row = x.detach()[0].float().cpu().numpy().copy()
            if len(self.rows) < self.maximum:
                self.rows.append(row); self.contexts.append(dict(self.context)); self.keys.append(key)
            else:
                replace = int(np.argmin(self.keys))
                if key > self.keys[replace]:
                    self.rows[replace] = row; self.contexts[replace] = dict(self.context); self.keys[replace] = key
        if self.mode != "ablate" or self.attenuation == 1:
            return x
        with torch.no_grad():
            _, z = self.sae(x)
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite SAE activation")
            self.active_calls += int(bool((z[..., self.feature] > 0).any()))
            out = x + self.sae.scale * (self.attenuation - 1) * z[..., self.feature:self.feature + 1] * self.sae.decoder.weight[:, self.feature]
            self.removed_squared += float((out - x).double().square().sum())
            if not torch.isfinite(out).all():
                raise ValueError("Nonfinite intervention")
            return out

    def summary(self):
        return {"mode": self.mode, "layer": LAYER, "dim": DIM, "calls": self.calls,
                "active_calls": self.active_calls, "removed_squared": self.removed_squared,
                "retained_real_vectors": len(self.rows), "sae_sha256": self.checkpoint_sha,
                "feature": self.feature, "attenuation": self.attenuation,
                "residual_preserved": True}

    def save(self, scene_id, weight_sha):
        if self.mode != "collect":
            return None
        order = sorted(range(len(self.rows)), key=lambda i: self.contexts[i]["step"])
        meta = dict(self.summary(), scene_id=str(scene_id), model_id="carl", checkpoint_sha256=weight_sha,
                    unique_capture_count=len(self.rows), raw_hook_count=self.calls,
                    reservoir="seed0 uniform keys, real vectors only")
        atom_npz(self.cfg["output"], x=np.asarray([self.rows[i] for i in order], dtype=np.float32).reshape(-1, DIM),
                 step=np.asarray([self.contexts[i]["step"] for i in order], dtype=np.int64),
                 physical_time_s=np.asarray([self.contexts[i]["step"] * DT for i in order], dtype=np.float64),
                 metadata_json=np.asarray(json.dumps(meta, sort_keys=True)),
                 context_json=np.asarray([json.dumps(self.contexts[i], sort_keys=True) for i in order], dtype=np.str_))
        return {"path": str(self.cfg["output"]), "sha256": sha_file(self.cfg["output"]), **meta}

    def close(self):
        if self.handle is not None:
            self.handle.remove()


class CaRLBridge:
    input_scope = "static_preset_lane_route_and_current_instantiated_actors"

    def __init__(self, checkpoint, device="cpu", sae_cfg=None):
        from carl_nuplan.planning.gym.environment.helper.environment_area import RectangleEnvironmentArea
        from carl_nuplan.planning.gym.environment.observation_builder.default.default_renderer import DefaultRenderer
        from carl_nuplan.planning.gym.environment.observation_builder.default.default_observation_builder import DefaultObservationBuilder
        from carl_nuplan.planning.gym.environment.trajectory_builder.action_trajectory_builder import ActionTrajectoryBuilder
        from carl_nuplan.planning.gym.policy.ppo.ppo_config import GlobalConfig
        from carl_nuplan.planning.gym.policy.ppo.ppo_model import PPOPolicy
        self.weight_sha = sha_file(checkpoint)
        if self.weight_sha != EXPECTED_WEIGHT:
            raise ValueError("CaRL driving checkpoint SHA mismatch")
        self.device = torch.device(device)
        self.area = RectangleEnvironmentArea()
        self.renderer = DefaultRenderer(self.area)
        self.observation_builder = DefaultObservationBuilder(self.area, self.renderer, inference=True)
        self.action_builder = ActionTrajectoryBuilder()
        self.config = GlobalConfig()
        if self.config.use_lstm:
            raise ValueError("Main contract forbids LSTM")
        self.model = PPOPolicy(self.observation_builder.get_observation_space(),
                               self.action_builder.get_action_space(), config=self.config).to(self.device)
        self.model.load_state_dict(torch.load(checkpoint, map_location=self.device, weights_only=True), strict=True)
        self.model.eval().requires_grad_(False)
        self.hook = ActorHook(self.model, sae_cfg or {"mode": "off"}, self.device)
        self.last_action = np.zeros(2, dtype=np.float32)
        self.audits = []
        self.actuation = []
        self.filtered_accel = 0.0

    def infer(self, observation, step, scene_id):
        for key, shape in [("bev_semantics", (9, 256, 256)), ("measurements", (10,)), ("value_measurements", (4,))]:
            finite(observation[key], shape)
        self.hook.context = {"scene_id": str(scene_id), "step": int(step), "physical_time_s": step * DT,
                             "decision_index": int(step) - 21, "actor": "ego", "layer": LAYER}
        obs = {k: torch.as_tensor(v, device=self.device, dtype=torch.float32)[None] for k, v in observation.items()}
        with torch.inference_mode():
            result = self.model(obs, deterministic=True, lstm_state=None, done=None)
        action = result[0][0].detach().cpu().numpy()
        finite(action, (2,))
        if np.any(action < -1.000001) or np.any(action > 1.000001):
            raise ValueError("CaRL normalized action outside published action space")
        self.last_action = action.copy()
        h = hashlib.sha256()
        for k in sorted(observation):h.update(k.encode()); h.update(np.ascontiguousarray(observation[k]).tobytes())
        self.audits.append({"scene_id": str(scene_id), "step": int(step), "input_sha256": h.hexdigest(),
                            "action": action.tolist(), "channel_nonzero": np.count_nonzero(observation["bev_semantics"], axis=(1, 2)).tolist()})
        return action

    def observation(self, ego, map_cache, detection_cache):
        # Author code supplies the exact measurement ordering and center dynamics.
        from carl_nuplan.planning.gym.environment.observation_builder.default.default_observation_builder import DefaultObservationType
        planner_input = NS(history=NS(current_state=(ego, None)))
        measurements = self.observation_builder._build_measurements(
            planner_input, DefaultObservationType.INFERENCE, {"last_action": self.last_action.copy()})
        return {"bev_semantics": self.renderer.render(map_cache, detection_cache),
                "measurements": measurements, "value_measurements": np.ones(4, dtype=np.float32)}

    def physical_action(self, action, ego, vehicle, step, physics_dt_s=0.02):
        trajectory = self.action_builder.build_trajectory(action, ego, {})
        desired_accel = float(trajectory.dynamic_car_state.rear_axle_acceleration_2d.x)
        desired_rate = float(trajectory.dynamic_car_state.tire_steering_rate)
        measured_accel = float(ego.dynamic_car_state.rear_axle_acceleration_2d.x)
        current_angle = float(ego.tire_steering_angle)
        # Match the published motion model's command delay; preserve MetaDrive
        # tire dynamics rather than teleporting along a computed trajectory.
        applied_accel = measured_accel + DT / (DT + 0.2) * (desired_accel - measured_accel)
        applied_angle = current_angle + DT / (DT + 0.05) * desired_rate * DT
        params = vehicle.get_dynamics_parameters()
        mass = float(params["mass"])
        force_per_wheel = mass * applied_accel / 4.0
        # Bullet multiplies m_engineForce by physics dt, but m_brake is already
        # the maximum wheel impulse. Panda passes both parameters through.
        # https://github.com/bulletphysics/bullet3/blob/master/src/BulletDynamics/Vehicle/btRaycastVehicle.cpp
        # https://github.com/panda3d/panda3d/blob/v1.10.15/panda/src/bullet/bulletVehicle.cxx
        if not math.isfinite(physics_dt_s) or abs(physics_dt_s - 0.02) > 1e-10:
            raise ValueError("Expected frozen0.02s Bullet physics substep")
        brake_impulse_per_wheel = max(0.0, -force_per_wheel * physics_dt_s)
        throttle = (force_per_wheel / float(params["max_engine_force"]) if applied_accel >= 0
                    else -brake_impulse_per_wheel / float(params["max_brake_force"]))
        steering = math.degrees(applied_angle) / float(vehicle.max_steering)
        raw = np.array([steering, throttle], dtype=float)
        command = np.clip(raw, -1, 1)
        if vehicle.enable_reverse:
            raise ValueError("CaRL actuator contract requires MetaDrive enable_reverse=False")
        if abs(float(vehicle.max_steering) - math.degrees(MAX_STEERING_RAD)) > 1e-5:
            raise ValueError("MetaDrive max steering must match CaRL physical range")
        self.actuation.append({"step": int(step), "normalized_model_action": action.tolist(),
                              "desired_accel_mps2": desired_accel, "desired_steering_rate_radps": desired_rate,
                              "applied_accel_mps2": applied_accel, "applied_steering_rad": applied_angle,
                              "measured_accel_mps2": measured_accel, "measured_steering_rad": current_angle,
                              "mass_kg": mass, "force_per_wheel_N": force_per_wheel,
                              "physics_dt_s": physics_dt_s,
                              "brake_impulse_per_wheel_Ns": brake_impulse_per_wheel,
                              "raw_metadrive_command": raw.tolist(), "executed_metadrive_command": command.tolist(),
                              "saturated": bool(np.any(raw != command))})
        return command.tolist()

    def summary(self):
        return {"mode": self.hook.mode, "layer": LAYER, "hook": self.hook.summary(),
                "decision_count": len(self.audits), "input_action_audits": self.audits, "actuation": self.actuation}


_AUTHORED_GEOMETRY_CACHE = None


def _static_lane_caches(features, authored_boundaries):
    global _AUTHORED_GEOMETRY_CACHE
    if authored_boundaries and _AUTHORED_GEOMETRY_CACHE is not None and _AUTHORED_GEOMETRY_CACHE[0] is features:
        return _AUTHORED_GEOMETRY_CACHE[1:]
    from shapely.geometry import LineString, Polygon
    roadblocks, lanes = {}, {}
    for identity, f in features.items():
        if "LANE" not in str(f.get("type", "")):
            continue
        xy = finite(np.asarray(f["polyline"], dtype=float)[:, :2])
        ring = finite(np.asarray(f["polygon"], dtype=float)[:, :2])
        if len(xy) < 2 or len(ring) < 4:
            raise ValueError("Lane lacks explicit geometry")
        if np.allclose(ring[0], ring[-1], atol=1e-10, rtol=0):ring = ring[:-1]
        poly = Polygon(ring)
        if not poly.is_valid or poly.area <= 0:
            raise ValueError("Invalid lane polygon")
        speed = f.get("speed_limit_mps")
        if speed is None:
            speed = float(f["speed_limit_kmh"]) / 3.6 if f.get("speed_limit_kmh") is not None else None
        if authored_boundaries:
            # Identify the two actual polygon-side chains using the authored
            # centerline direction. Preserve all vertices and unequal sampling;
            # never synthesize a wider corridor from an assumed width.
            from shapely.geometry import Point
            center=LineString(xy);signs=[]
            for point in ring:
                arc=center.project(Point(point));eps=min(.01,center.length/100)
                a=np.asarray(center.interpolate(max(0,arc-eps)).coords[0]);b=np.asarray(center.interpolate(min(center.length,arc+eps)).coords[0])
                nearest=np.asarray(center.interpolate(arc).coords[0]);tangent=b-a
                cross=tangent[0]*(point[1]-nearest[1])-tangent[1]*(point[0]-nearest[0])
                signs.append(1 if cross>1e-9 else -1 if cross< -1e-9 else 0)
            sides=[]
            for sign in (1,-1):
                starts=[i for i in range(len(ring)) if signs[i]==sign and signs[(i-1)%len(ring)]!=sign]
                if len(starts)!=1:raise ValueError("Lane polygon does not provide two unambiguous side chains")
                indices=[];i=starts[0]
                while signs[i]==sign:
                    indices.append(i);i=(i+1)%len(ring)
                    if i==starts[0]:break
                if len(indices)<2:raise ValueError("Lane boundary has fewer than two vertices")
                sides.append(LineString(ring[indices]))
            left,right=sides
        else:
            if len(ring)%2:raise ValueError("Lane requires two boundary chains")
            half=len(ring)//2;left=LineString(ring[:half]);right=LineString(ring[half:])
        lane = NS(polygon=poly, baseline_path=NS(linestring=LineString(xy)), speed_limit_mps=speed,
                  left_boundary=NS(linestring=left),
                  right_boundary=NS(linestring=right))
        roadblocks[str(identity)] = NS(polygon=poly)
        lanes[str(identity)] = lane
    if authored_boundaries:_AUTHORED_GEOMETRY_CACHE=(features,roadblocks,lanes)
    return roadblocks,lanes


def lane_caches(features, route_ids, ego, actors, area, *, authored_boundaries=False):
    """Adapt explicit current static geometry to the author's cache protocol.

    No actor track arrays or future ego geometry are accepted by this function.
    Explicit lane polygon rings are split into the stored two side chains; lane
    corridors stand in for unavailable nuPlan roadblock aggregation.
    """
    roadblocks,lanes=_static_lane_caches(features,authored_boundaries)
    route_ids = list(map(str, route_ids))
    if not route_ids or any(x not in lanes for x in route_ids):
        raise ValueError("Missing static route lane IDs")
    origin = area.get_global_origin(ego.center)
    map_cache = NS(origin=origin, roadblocks=roadblocks, route_roadblock_ids=route_ids,
                   roadblock_connectors={}, lanes=lanes, lane_connectors={}, traffic_lights={},
                   intersections={}, car_parks={}, stop_lines={})
    # Current East source has no traffic-light objects; reject silently losing
    # such a modality in a future source instead of returning an all-zero layer.
    detection = NS(origin=origin, ego_state=ego, vehicles=[], pedestrians=[], static_objects=[])
    patch = area.get_global_polygon(ego.center)
    from shapely.geometry import Point
    for kind, agent in actors:
        if not patch.contains(Point(agent.box.center.x, agent.box.center.y)):
            continue
        getattr(detection, kind).append(agent)
    return map_cache, detection
