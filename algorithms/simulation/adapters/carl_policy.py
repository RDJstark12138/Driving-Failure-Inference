"""Native-frequency CaRL action policy in the existing MetaDrive episode."""
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS, MethodType

import numpy as np
from head.policy.imitation_policy.imitation_planning_policy import ImitationPlanningPolicy as OriginalPolicy

from .carl_bridge import CaRLBridge, DT, MAX_STEERING_RAD, lane_caches


def wrap(angle):
    return (float(angle) + math.pi) % (2 * math.pi) - math.pi


def apply_native_force(vehicle, throttle_brake):
    """Ego-only physical command; no MetaDrive implicit brake at zero throttle.

    Positive scalar decodes to force N; negative scalar decodes to brake impulse
    Ns per Bullet physics step. The policy computes the dimensionally correct
    normalization, and MetaDrive still integrates tire/contact dynamics.
    """
    t = float(throttle_brake)
    force = float(vehicle.config["max_engine_force"]) * max(t, 0.0)
    if vehicle.speed_km_h > vehicle.max_speed_km_h:
        force = 0.0
    impulse = float(vehicle.config["max_brake_force"]) * max(-t, 0.0)
    for i in range(4):
        vehicle.system.applyEngineForce(force, i)
        vehicle.system.setBrake(impulse, i)


class CaRLPolicy(OriginalPolicy):
    request = None
    observation_version = "carl_current_instantiated_actors_v1"

    def _initialize_model(self):
        if self.request is None:
            raise RuntimeError("CaRL request not bound")
        req = self.request
        # Ego-only actuator range; do not alter NPC vehicle configuration.
        self.control_object.max_steering = math.degrees(MAX_STEERING_RAD)
        self.control_object.config["max_steering"] = math.degrees(MAX_STEERING_RAD)
        self.control_object.enable_reverse = False
        self.control_object.config["enable_reverse"] = False
        self.control_object._apply_throttle_brake = MethodType(apply_native_force, self.control_object)
        self.bridge = CaRLBridge(req["checkpoint"], self.device, req.get("sae", {"mode": "off"}))
        self._model = self.bridge.model
        self._inference = NS(adapter=self.bridge)
        self.sae_experiment = None  # The bridge owns its layer-specific hook.
        self.warmup_steps = 21
        self.replan_frequency = 1
        self.max_closed_loop_steps = 600
        self.previous_velocity = self.previous_heading = self.previous_yaw_rate = None
        self.previous_tire_angle = None
        self.route_ids = None

    def _route(self, scenario):
        if self.route_ids is not None:
            return self.route_ids
        req = self.request
        ids = req.get("route_lane_ids")
        if ids is None:
            ids = scenario["metadata"].get("autodiagnose", {}).get("route_lane_ids")
        if ids is None and req.get("static_route_manifest"):
            manifest = json.loads(Path(req["static_route_manifest"]).read_text())
            if "scene_routes" in manifest:
                ids = manifest["scene_routes"][str(scenario["id"])]["route_lane_ids"]
            else:
                rows = [r for r in manifest["scenes"] if r.get("scene_id", r.get("id")) == str(scenario["id"])]
                if len(rows) != 1:
                    raise ValueError("Ambiguous static route")
                ids = rows[0]["route_lane_ids"]
        if not isinstance(ids, list) or not ids or any(str(x) not in scenario["map_features"] for x in ids):
            raise ValueError("Must bind static route_lane_ids independently of ego future")
        self.route_ids = list(map(str, ids))
        return self.route_ids

    def _ego(self, step):
        from nuplan.common.actor_state.ego_state import EgoState
        from nuplan.common.actor_state.dynamic_car_state import DynamicCarState
        from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
        from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
        v = self.control_object
        velocity = np.asarray(v.velocity, dtype=float)[:2]
        heading = float(v.heading_theta)
        acceleration = np.zeros(2) if self.previous_velocity is None else (velocity - self.previous_velocity) / DT
        yaw = 0.0 if self.previous_heading is None else wrap(heading - self.previous_heading) / DT
        yaw_accel = 0.0 if self.previous_yaw_rate is None else (yaw - self.previous_yaw_rate) / DT
        angle = math.radians(float(v.steering) * float(v.max_steering))
        steering_rate = 0.0 if self.previous_tire_angle is None else (angle - self.previous_tire_angle) / DT
        front, rear = float(v.FRONT_WHEELBASE), float(v.REAR_WHEELBASE)
        length, width = float(v.LENGTH), float(v.WIDTH)
        if not 0 < rear < length / 2 or front <= 0:
            raise ValueError("Unexpected MetaDrive axle geometry")
        params = VehicleParameters(width=width, front_length=length / 2 + rear,
                                   rear_length=length / 2 - rear, cog_position_from_rear_axle=rear,
                                   wheel_base=front + rear, vehicle_name="MetaDrive_East_actual_vehicle",
                                   vehicle_type="sedan", height=float(v.HEIGHT))
        body = np.array([[math.cos(heading), math.sin(heading)], [-math.sin(heading), math.cos(heading)]])
        vel_body, accel_body = body @ velocity, body @ acceleration
        ego = EgoState.build_from_center(StateSE2(float(v.position[0]), float(v.position[1]), heading),
                                         StateVector2D(*vel_body), StateVector2D(*accel_body), angle,
                                         TimePoint(int(step * 100000)), params,
                                         angular_vel=yaw, angular_accel=yaw_accel)
        dyn = DynamicCarState.build_from_rear_axle(
            rear_axle_to_center_dist=rear, rear_axle_velocity_2d=ego.dynamic_car_state.rear_axle_velocity_2d,
            rear_axle_acceleration_2d=ego.dynamic_car_state.rear_axle_acceleration_2d,
            angular_velocity=yaw, angular_acceleration=yaw_accel, tire_steering_rate=steering_rate)
        ego = EgoState(ego.car_footprint, dyn, angle, True, ego.time_point)
        self.previous_velocity, self.previous_heading = velocity.copy(), heading
        self.previous_yaw_rate, self.previous_tire_angle = yaw, angle
        return ego

    def _actors(self):
        from metadrive.component.vehicle.base_vehicle import BaseVehicle
        from metadrive.component.traffic_participants.base_traffic_participant import BaseTrafficParticipant
        from metadrive.component.traffic_participants.cyclist import Cyclist
        from metadrive.component.traffic_participants.pedestrian import Pedestrian
        from metadrive.component.static_object.traffic_object import TrafficObject
        from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D
        from shapely.geometry import Polygon
        result = []
        for obj in self.engine.get_objects().values():
            if obj is self.control_object or not isinstance(obj, (BaseVehicle, BaseTrafficParticipant, TrafficObject)):
                continue
            position = np.asarray(obj.position, dtype=float)[:2]
            heading = float(obj.heading_theta)
            direction = np.array([math.cos(heading), math.sin(heading)])
            normal = np.array([-direction[1], direction[0]])
            points = [position + a * float(obj.LENGTH) / 2 * direction + b * float(obj.WIDTH) / 2 * normal
                      for a, b in [(1, 1), (1, -1), (-1, -1), (-1, 1)]]
            agent = NS(box=NS(geometry=Polygon(points), center=StateSE2(*position, heading)),
                       velocity=StateVector2D(*np.asarray(obj.velocity, dtype=float)[:2]))
            # Author DetectionCache puts bicycles in the vehicle/speed30 layer.
            if isinstance(obj, (BaseVehicle, Cyclist)):
                kind = "vehicles"
            elif isinstance(obj, TrafficObject):
                kind = "static_objects"
            elif isinstance(obj, Pedestrian):
                kind = "pedestrians"
            else:
                raise ValueError("Unsupported instantiated traffic participant: " + type(obj).__name__)
            result.append((kind, agent))
        return result

    def act(self, agent_id):
        self.action_info.clear()
        step = max(int(self.engine.episode_step) - 1, 0)
        if step < self.warmup_steps:
            self._warmup(step)
            self._ego(step)  # Only realized warmup state for finite differences.
            self.action_info["closed_loop_stage"] = "warmup"
            return None
        scenario = self.engine.data_manager.current_scenario
        if scenario.get("dynamic_map_states"):
            raise ValueError("Current adapter contract requires East scenes with no traffic-light dynamic modality")
        ego = self._ego(step)
        self._update_ego_history(step)
        maps, actors = lane_caches(scenario["map_features"], self._route(scenario), ego, self._actors(), self.bridge.area,
                                  authored_boundaries=self.request.get("authored_lane_boundaries", False))
        observation = self.bridge.observation(ego, maps, actors)
        normalized_action = self.bridge.infer(observation, step, scenario["id"])
        action = self.bridge.physical_action(normalized_action, ego, self.control_object, step,
                                             physics_dt_s=float(self.engine.global_config["physics_world_step_size"]))
        self.action_info.update(action=action, closed_loop_stage="inference")
        return action

    def before_reset(self):
        # Policy instances are replaced per isolated episode. Prevent inherited
        # trajectory tracker state from becoming an undeclared CaRL input.
        self._prediction = None
