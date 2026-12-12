"""Opt-in IDM for every moving motor vehicle in a native ScenarioEnv.

Routes and desired speeds come from the frozen scenario. Pedestrians/cyclists
retain their scripted policies. No installed MetaDrive or HEAD file is edited.
"""
import numpy as np
from metadrive.envs.scenario_env import ScenarioEnv
from metadrive.manager.scenario_traffic_manager import ScenarioTrafficManager
from metadrive.policy.idm_policy import TrajectoryIDMPolicy
from metadrive.scenario.parse_object_state import get_idm_route, get_max_valid_indicis


class AllMovingIDMManager(ScenarioTrafficManager):
    # Recompute longitudinal interaction at each 0.1 s decision, not every 0.5 s.
    IDM_ACT_BATCH_SIZE = 1

    def before_reset(self):
        super().before_reset()
        self.assignment_evidence = {}
        self.finished_ids = set()

    @staticmethod
    def get_traffic_v_config():
        config = ScenarioTrafficManager.get_traffic_v_config()
        config['lidar'] = dict(num_lasers=120, distance=50, num_others=4)
        return config

    def spawn_vehicle(self, v_id, track):
        # Native manager may otherwise respawn an IDM car after it reaches its
        # destination while its old script is still valid.
        if v_id in self.finished_ids:
            return
        super().spawn_vehicle(v_id, track)
        identity = self._scenario_id_to_obj_id.get(v_id)
        if identity is None:
            return
        begin, end = get_max_valid_indicis(track, self.episode_step)
        points = np.asarray(track['state']['position'][begin:end, :2])
        if len(points) < 2:
            self.assignment_evidence[str(v_id)] = dict(policy='stationary_replay')
            return
        points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-4]]
        distance = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
        if distance < .5:
            self.assignment_evidence[str(v_id)] = dict(policy='stationary_replay')
            return
        vehicle = self.engine.get_objects([identity])[identity]
        previous = self.engine.get_policy(identity)
        previous.destroy()
        policy = self.add_policy(identity, TrajectoryIDMPolicy, vehicle,
                                 self.generate_seed(), get_idm_route(points), 0)
        speeds = np.linalg.norm(track['state']['velocity'][begin:end, :2], axis=1)
        # MetaDrive IDM uses km/h. Preserve the scenario's intended speed tier.
        policy.target_speed = float(max(.5, np.percentile(speeds, 90)) * 3.6)
        self._static_car_id.discard(v_id)
        self._moving_car_id.add(v_id)
        self.assignment_evidence[str(v_id)] = dict(policy='TrajectoryIDMPolicy',
            target_speed_mps=policy.target_speed/3.6, route_length_m=distance,
            perception_range_m=50, speed_control_interval_s=.1)

    def before_step(self, *args, **kwargs):
        super().before_step(*args, **kwargs)
        self.finished_ids.update(self._obj_to_clean_this_frame)


class AllMovingIDMEnv(ScenarioEnv):
    def setup_engine(self):
        super().setup_engine()
        self.engine.update_manager('traffic_manager', AllMovingIDMManager())
