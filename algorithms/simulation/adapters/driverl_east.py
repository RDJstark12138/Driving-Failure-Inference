"""DriveRL public policy in the East500 MetaDrive observation/action loop."""

from collections import deque
from dataclasses import dataclass
import math
from time import perf_counter
from types import MethodType, SimpleNamespace

import numpy as np
import torch

from driverl.datatypes.data_enums import AgentControlManager, LaneType
from driverl.datatypes.goal_position_utils import apply_goal_pair_mode, route_goal_positions
from driverl.datatypes.scenario_data import ScenarioData
from driverl.env.constants import DEFAULT_SPEED_LIMIT, MAX_SPEED_LIMIT
from driverl.env.domain_randomization.domain_randomization import sample_randomized_features
from driverl.env.engine.dynamics_model.nuplan_bicycle_model import NuplanBicycleModel
from driverl.nuplan.agent_loader import load_driverl_agent_for_nuplan
from driverl.nuplan.state_conversion import (
    DRIVERL_BICYCLE_TYPE, DRIVERL_EGO_TYPE, DRIVERL_GENERIC_TYPE,
    DRIVERL_PEDESTRIAN_TYPE, DRIVERL_VEHICLE_TYPE,
)
from head.policy.imitation_policy.imitation_planning_policy import ImitationPlanningPolicy
from .carl_policy import apply_native_force


DT = 0.1
HISTORY_STRIDE = 2
WARMUP = 21
MAP_RADIUS = 50.0


@dataclass(frozen=True)
class Actor:
    position: np.ndarray
    velocity: np.ndarray
    heading: float
    length: float
    width: float
    kind: float
    steering: float = 0.0


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def polyline(entry):
    points = np.asarray(entry["polyline"], dtype=np.float32)[:, :2]
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError("Invalid East map polyline")
    return points


class EastMap:
    def __init__(self, features, route_ids):
        center_parts, boundary_parts = [], []
        for entry in features.values():
            kind = entry["type"]
            if kind.startswith("LANE_SURFACE_"):
                code, parts, dim = LaneType.LANE_CENTER_LINE.code, center_parts, 4
            elif kind == "ROAD_EDGE_BOUNDARY":
                code, parts, dim = LaneType.ROAD_BOUNDARY.code, boundary_parts, 8
            else:
                continue
            points = polyline(entry)
            segments = np.stack((points[:-1], points[1:]), axis=1)
            segments = segments[np.linalg.norm(segments[:, 1] - segments[:, 0], axis=1) > 1e-3]
            values = np.zeros((len(segments), 2, dim), dtype=np.float32)
            values[..., :2] = segments
            values[..., 2] = code
            speed = float(entry.get("speed_limit_kmh") or 0.0) / 3.6
            values[..., 3] = min(speed or DEFAULT_SPEED_LIMIT, MAX_SPEED_LIMIT)
            if dim == 8:
                values[..., 4] = 1.0  # Official unknown traffic-light category.
            parts.append(values)
        self.centers = np.concatenate(center_parts) if center_parts else np.zeros((0, 2, 4), np.float32)
        self.boundaries = np.concatenate(boundary_parts) if boundary_parts else np.zeros((0, 2, 8), np.float32)
        if not len(self.centers) or not len(self.boundaries):
            raise ValueError("East map requires centers and road boundaries")
        route = np.concatenate([polyline(features[str(lane)]) for lane in route_ids])
        route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-3]]
        if len(route) < 2:
            raise ValueError("Empty static route")
        if len(route) > 100:
            indices = np.linspace(0, len(route) - 1, 100).round().astype(int)
            route = route[indices]
        self.route = route

    def local_segments(self, segments, origin, rotation, limit):
        start = segments[:, 0, :2] - origin
        delta = segments[:, 1, :2] - segments[:, 0, :2]
        fraction = np.clip(-np.sum(start * delta, axis=1) / np.sum(delta * delta, axis=1), 0, 1)
        distance = np.sum((start + fraction[:, None] * delta) ** 2, axis=1)
        order = np.argsort(distance, kind="stable")
        selected = order[distance[order] <= MAP_RADIUS ** 2][:limit]
        values = segments[selected].copy()
        values[..., :2] = (values[..., :2] - origin) @ rotation
        return values[None], np.ones((1, len(selected)), dtype=bool)


class DriveRLEastPolicy(ImitationPlanningPolicy):
    request = None
    observation_version = "east_realized_actors_5hz_static_route_v1"
    input_scope = "realized ego and actor history, static lane geometry and route"

    def _initialize_model(self):
        request = self.request
        self.runtime = load_driverl_agent_for_nuplan(
            config_path=request["config"], checkpoint_path=request["checkpoint"], device=self.device,
        )
        if (self.runtime.checkpoint_update != request["update"]
                or self.runtime.agent_config.history_steps != 5
                or not math.isclose(self.runtime.frame_time_interval, 0.2)):
            raise ValueError("Unexpected DriveRL release or policy input clock")
        self._model = self.runtime.agent
        self._inference = SimpleNamespace(adapter=self)
        dynamics_config = SimpleNamespace(**vars(self.runtime.engine_config))
        dynamics_config.frame_time_interval = DT
        self.dynamics = NuplanBicycleModel(dynamics_config)
        self.warmup_steps = WARMUP
        self.replan_frequency = HISTORY_STRIDE
        self.frames = deque(maxlen=9)
        self.map = None
        self.held_action = None
        self.query_steps = []
        self.query_ms = []
        self.clipped_commands = 0
        vehicle = self.control_object
        angle = math.degrees(float(self.runtime.engine_config.nuplan_bicycle_max_steering_angle))
        vehicle.max_steering = vehicle.config["max_steering"] = angle
        vehicle.enable_reverse = vehicle.config["enable_reverse"] = False
        vehicle._apply_throttle_brake = MethodType(apply_native_force, vehicle)

    def before_reset(self):
        self.frames.clear()
        self.map = None
        self.held_action = None

    def observe(self, scene):
        vehicle = self.control_object
        heading = float(vehicle.heading_theta)
        direction = np.array([math.cos(heading), math.sin(heading)], dtype=np.float32)
        ego = Actor(np.asarray(vehicle.position[:2]) - float(vehicle.REAR_WHEELBASE) * direction,
                    np.asarray(vehicle.velocity[:2]), heading, float(vehicle.LENGTH), float(vehicle.WIDTH),
                    DRIVERL_EGO_TYPE, math.radians(float(vehicle.steering) * float(vehicle.max_steering)))
        objects = self.engine.get_objects()
        mapping = self.engine.traffic_manager._scenario_id_to_obj_id
        actors = {"ego": ego}
        ego_id = str(scene["metadata"]["sdc_id"])
        actor_types = {"VEHICLE": DRIVERL_VEHICLE_TYPE, "PEDESTRIAN": DRIVERL_PEDESTRIAN_TYPE,
                       "CYCLIST": DRIVERL_BICYCLE_TYPE}
        for identity, track in scene["tracks"].items():
            if str(identity) == ego_id:
                continue
            obj = objects.get(mapping.get(identity, mapping.get(str(identity))))
            if obj is None:
                continue
            actors[str(identity)] = Actor(
                np.asarray(obj.position[:2]), np.asarray(obj.velocity[:2]), float(obj.heading_theta),
                float(obj.LENGTH), float(obj.WIDTH), actor_types.get(track["type"], DRIVERL_GENERIC_TYPE),
            )
        self.frames.append(actors)

    def scenario_input(self):
        cfg = self.runtime.agent_config
        frames = list(self.frames)[::HISTORY_STRIDE]
        if len(frames) != cfg.history_steps:
            raise RuntimeError("Incomplete causal DriveRL history")
        ego = frames[-1]["ego"]
        origin = ego.position
        c, s = math.cos(ego.heading), math.sin(ego.heading)
        rotation = np.array([[c, -s], [s, c]], dtype=np.float32)
        agents = sorted((i for i in frames[-1] if i != "ego"), key=lambda i: (
            min(np.linalg.norm(f[i].position - origin) for f in frames if i in f), i))
        preferred = [i for i in agents if frames[-1][i].kind == DRIVERL_VEHICLE_TYPE][:cfg.min_vehicle_agents]
        preferred_set = set(preferred)
        agents = ["ego", *preferred, *(i for i in agents if i not in preferred_set)][:cfg.max_agents]
        shape = (1, cfg.max_agents, cfg.history_steps)
        positions = np.zeros((*shape, 2), np.float32)
        velocities = np.zeros_like(positions)
        sizes = np.zeros_like(positions)
        headings = np.zeros(shape, np.float32)
        types = np.zeros_like(headings)
        acceleration = np.zeros_like(headings)
        yaw_rate = np.zeros_like(headings)
        steering = np.zeros_like(headings)
        mask = np.zeros(shape, bool)
        for slot, key in enumerate(agents):
            for time_index, frame in enumerate(frames):
                actor = frame.get(key)
                if actor is None:
                    continue
                index = (0, slot, time_index)
                positions[index] = (actor.position - origin) @ rotation
                velocities[index] = actor.velocity @ rotation
                sizes[index] = actor.length, actor.width
                headings[index] = wrap(actor.heading - ego.heading)
                types[index] = actor.kind
                steering[index] = actor.steering
                mask[index] = True
                previous = frames[time_index - 1].get(key) if time_index else None
                if previous is not None:
                    direction = np.array([math.cos(actor.heading), math.sin(actor.heading)])
                    acceleration[index] = ((actor.velocity - previous.velocity) @ direction) / 0.2
                    yaw_rate[index] = wrap(actor.heading - previous.heading) / 0.2

        def tensor(values):
            return torch.as_tensor(values, device=self.device)

        pos, vel, valid = tensor(positions), tensor(velocities), tensor(mask)
        zeros = torch.zeros_like(valid, dtype=torch.float32)
        route = tensor(((self.map.route - origin) @ rotation)[None])
        route_mask = torch.ones(route.shape[:-1], dtype=torch.bool, device=self.device)
        goals = route_goal_positions(pos[:, :1, -1], vel[:, :1, -1], route, route_mask,
                                     num_goal_positions=cfg.num_goal_positions)
        goals = apply_goal_pair_mode(goals, "legacy")
        goal_positions = pos.new_zeros((*shape, cfg.num_goal_positions * 2))
        goal_positions[:, :1, :, :] = goals.unsqueeze(2)
        boundaries, boundary_mask = self.map.local_segments(self.map.boundaries, origin, rotation, cfg.max_lanes)
        centers, center_mask = self.map.local_segments(self.map.centers, origin, rotation, cfg.max_lane_centers)
        if not center_mask.any():
            raise ValueError("No local lane centers during a DriveRL decision")
        agent_ids = torch.arange(cfg.max_agents, device=self.device)[None].masked_fill(~valid.any(dim=2), -1)
        controlled = torch.zeros((1, cfg.max_agents), dtype=torch.bool, device=self.device)
        controlled[:, 0] = True
        manager = AgentControlManager(1, cfg.max_agents, torch.device(self.device))
        manager.set_controlled(controlled)
        return ScenarioData(
            npc_id_array=agent_ids, lanes_points=tensor(boundaries), lanes_points_mask=tensor(boundary_mask),
            lanes_centers_points=tensor(centers), lanes_centers_mask=tensor(center_mask),
            route_points_array=route, route_points_mask=route_mask,
            occupancy_grid=torch.empty(0, dtype=torch.uint8, device=self.device),
            agent_positions_all=pos, agent_velocity_all=vel, agent_size_all=tensor(sizes),
            agent_orientation_all=tensor(headings), agent_type_all=tensor(types), npc_mask_all=valid,
            agent_acceleration_state_all=tensor(acceleration), agent_acceleration_control_all=tensor(acceleration),
            agent_yaw_rate_all=tensor(yaw_rate), agent_steering_state_all=tensor(steering),
            agent_steering_control_all=tensor(steering), agent_jerk_lat_all=zeros, agent_jerk_long_all=zeros,
            goal_positions=goal_positions, agent_goal_reached_all=torch.zeros_like(valid),
            frame_drop_mask_all=torch.ones_like(valid), agent_not_blind_mask=valid.any(dim=2),
            occ_surface_points_all=pos.new_full((1, 1, 1, 512, 2), -1),
            _agent_control_manager=manager,
            _randomized_features=sample_randomized_features(
                1, cfg.max_agents, self.runtime.engine_config.domain_randomization, torch.device(self.device)),
        )

    @torch.inference_mode()
    def control(self):
        ego = self.frames[-1]["ego"]
        prev = self.frames[-2]["ego"]
        direction = np.array([math.cos(ego.heading), math.sin(ego.heading)])
        acceleration = ((ego.velocity - prev.velocity) @ direction) / DT
        speed = ego.velocity @ direction
        local_state = self.held_action.new_tensor
        updated = self.dynamics._forward_internal(
            local_state([[[[0.0, 0.0]]]]), local_state([[[[speed, 0.0]]]]),
            local_state([[[acceleration]]]), local_state([[[0.0]]]),
            self.held_action.reshape(1, 1, 1, 2), local_state([[[1.0]]]),
            local_state([[[ego.steering]]]), duration_seconds=DT,
        )
        desired_acceleration, desired_angle = float(updated[3].item()), float(updated[5].item())
        vehicle = self.control_object
        parameters = vehicle.get_dynamics_parameters()
        force = float(parameters["mass"]) * desired_acceleration / 4.0
        physics_dt = float(self.engine.global_config["physics_world_step_size"])
        throttle = (force / float(parameters["max_engine_force"]) if force >= 0
                    else force * physics_dt / float(parameters["max_brake_force"]))
        raw = np.array([math.degrees(desired_angle) / float(vehicle.max_steering), throttle])
        if not np.isfinite(raw).all():
            raise ValueError("DriveRL generated a nonfinite physical command")
        clipped = np.clip(raw, -1.0, 1.0)
        self.clipped_commands += int(np.any(clipped != raw))
        return clipped.tolist()

    @torch.inference_mode()
    def act(self, agent_id):
        self.action_info.clear()
        step = max(int(self.engine.episode_step) - 1, 0)
        scene = self.engine.data_manager.current_scenario
        if step < self.warmup_steps:
            self._warmup(step)
        self.observe(scene)
        if step < self.warmup_steps:
            self.action_info["closed_loop_stage"] = "warmup"
            return None
        if self.map is None:
            if scene.get("dynamic_map_states"):
                raise ValueError("This East adapter supports scenes with no dynamic traffic-light inputs")
            self.map = EastMap(scene["map_features"], self.request["route_lane_ids"])
        if (step - self.warmup_steps) % HISTORY_STRIDE == 0:
            begin = perf_counter()
            data = self.scenario_input()
            features = self.model.preprocess(data)
            speeds = torch.linalg.norm(data.agent_velocity_all[:, :, -1], dim=-1)
            output = self.model.forward_with_features(features, sampling_method="argmax", current_speed=speeds)
            self.held_action = output[0].reshape(-1, 2)[0].detach()
            if not bool(torch.isfinite(self.held_action).all()):
                raise ValueError("DriveRL returned a nonfinite action")
            self.query_steps.append(step)
            self.query_ms.append(1000 * (perf_counter() - begin))
        action = self.control()
        self.action_info.update(action=action, closed_loop_stage="inference")
        return action
