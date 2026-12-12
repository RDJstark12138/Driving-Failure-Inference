"""Pinned nuPlan metrics with HEAD recordings and the uploaded total formula.

The HEAD profile evaluates the entire test, rather than the source's fixed
15-second nuScenes/PPO experiment. All adaptations are written into the report.
"""
import importlib
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
import warnings
import numpy as np
import yaml
from shapely.geometry import LineString, Point

from nuplan.common.actor_state.ego_state import EgoState
from nuplan.common.actor_state.vehicle_parameters import VehicleParameters
from nuplan.common.actor_state.state_representation import StateSE2, StateVector2D, TimePoint
from nuplan.common.actor_state.agent import Agent
from nuplan.common.actor_state.static_object import StaticObject
from nuplan.common.actor_state.oriented_box import OrientedBox
from nuplan.common.actor_state.scene_object import SceneObjectMetadata
from nuplan.common.actor_state.tracked_objects import TrackedObjects
from nuplan.common.actor_state.tracked_objects_types import TrackedObjectType
from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.history.simulation_history import SimulationHistory, SimulationHistorySample
from nuplan.planning.simulation.simulation_time_controller.simulation_iteration import SimulationIteration
from nuplan.planning.metrics.evaluation_metrics.common.no_ego_at_fault_collisions import (
    EgoAtFaultCollisionStatistics, Collisions, find_new_collisions, classify_at_fault_collisions)
from nuplan.planning.metrics.utils.collision_utils import get_fault_type_statistics
from nuplan.planning.metrics.metric_result import Statistic, MetricStatisticsType, TimeSeries
from nuplan.planning.metrics.utils.route_extractor import get_route, get_route_simplified
from nuplan.planning.metrics.evaluation_metrics.common.time_to_collision_within_bound import (
    TimeToCollisionStatistics, compute_time_to_collision)

from head_engine.maps.driving_surface import SHORT_ROUTE_M, RouteProgress, reached_route_end

from .aggregation import FORMULA, STANDARD_ID, aggregate
from .direction import repair
from .road_map import RoadMap
from .schema import METRICS, PROTOCOL

ROOT = Path(__file__).resolve().parent


def implementation_sha256():
    """Identify score contents while keeping the public protocol/name stable."""
    digest = hashlib.sha256()
    for name in ('backend.py', 'inputs.py', 'direction.py', 'road_map.py', 'road_compliance.py',
                 'aggregation.py', 'metrics.yaml', 'schema.py', 'scope.py', 'third_party/nuplan/SOURCE.json'):
        digest.update(name.encode())
        digest.update((ROOT/name).read_bytes())
    digest.update((ROOT.parents[2]/'head_engine/maps/driving_surface.py').read_bytes())
    return digest.hexdigest()


class RecordedCollisionStatistics(EgoAtFaultCollisionStatistics):
    """Keep the pinned fault rules, but identify separate contact episodes.

    The upstream metric discards an actor forever after its first collision.
    Here an observed separation permits a new contact with that same actor.
    """

    def compute(self, history, scenario):
        active = set()
        self.all_collisions = []
        self.contact_timestamps = []
        self.contacts = {}
        for sample in history.data:
            contacts, data = find_new_collisions(sample.ego_state, sample.observation, set())
            timestamp = sample.ego_state.time_point.time_us
            if contacts:
                self.contact_timestamps.append(timestamp)
                self.contacts[timestamp] = Collisions(timestamp, data)
            new = {identity: value for identity, value in data.items() if identity not in active}
            if new:
                self.all_collisions.append(Collisions(timestamp, new))
            observed = {obj.track_token for obj in sample.observation.tracked_objects}
            # Missing observations alone do not prove a physical separation.
            active = (active - observed) | contacts
        self.timestamps_at_fault_collisions, self.all_at_fault_collisions = classify_at_fault_collisions(
            self.all_collisions, self._ego_lane_change_metric.timestamps_in_common_or_connected_route_objs)
        count = sum(map(len, self.all_at_fault_collisions.values()))
        stats = [Statistic(name=self.name, unit='boolean', value=count == 0, type=MetricStatisticsType.BOOLEAN),
                 Statistic(name='number_of_all_at_fault_collisions', unit='count', value=count,
                           type=MetricStatisticsType.COUNT)]
        stats.extend(get_fault_type_statistics(self.all_at_fault_collisions))
        self.results = self._construct_metric_results(metric_statistics=stats, scenario=scenario,
                                                      metric_score_unit=self.metric_score_unit)
        return self.results


class RecordedTimeToCollisionStatistics(TimeToCollisionStatistics):
    """Use the pinned forecast, allowing an actor back after contact ends."""

    def compute(self, history, scenario):
        collision = self._no_ego_at_fault_collisions_metric
        common = self._ego_lane_change_metric.timestamps_in_common_or_connected_route_objs
        values, stamps = [], []
        for sample in history.data:
            state = sample.ego_state
            stamp = state.time_point.time_us
            contact = collision.contacts.get(stamp)
            value = compute_time_to_collision(
                [state], np.asarray([stamp]), [sample.observation], common,
                [contact] if contact is not None else [], collision.timestamps_at_fault_collisions,
                history.map_api, self._time_step_size, self._time_horizon)[0]
            stamps.append(stamp)
            values.append(value)
        # A confirmed at-fault collision between nominal 10 Hz samples is still
        # a zero-TTC event. Keep its actual timestamp in the metric evidence.
        for stamp in collision.timestamps_at_fault_collisions:
            if stamp not in stamps:
                stamps.append(stamp)
                values.append(0.)
        order = np.argsort(stamps)
        series = TimeSeries(unit='seconds', time_stamps=[stamps[i] for i in order],
                            values=[values[i] for i in order])
        stats = [Statistic(name='min_time_to_collision', unit='seconds', value=min(values),
                           type=MetricStatisticsType.MIN),
                 Statistic(name=self.name, unit='boolean', value=bool(np.all(np.asarray(values) > self._least_min_ttc)),
                           type=MetricStatisticsType.BOOLEAN)]
        self.results = self._construct_metric_results(metric_statistics=stats, time_series=series,
                                                      scenario=scenario, metric_score_unit=self.metric_score_unit)
        return self.results


def audit_native_collisions(frames, metric):
    """Require contact evidence at every flagged observation, without guessing IDs.

    Native booleans do not identify the other participant. A neighboring contact
    cannot safely explain an unmatched flag; it may be a different collision.
    Consecutive flags are grouped for display only, not treated as one accident.
    """
    start = float(frames[0]['stamp'])
    contacts = np.asarray(metric.contact_timestamps, float) / 1e6
    episodes = []
    previous = False
    for frame in frames:
        flagged = bool(frame.get('metrics', {}).get('collision'))
        if flagged and not previous:
            stamp = float(frame['stamp']) - start
            episodes.append(dict(start_s=stamp, end_s=stamp, matched_geometry=True, unmatched_stamps_s=[]))
        if flagged:
            stamp = float(frame['stamp']) - start
            episodes[-1]['end_s'] = stamp
            if not np.any(np.isclose(contacts, stamp, atol=1e-6, rtol=0.)):
                episodes[-1]['matched_geometry'] = False
                episodes[-1]['unmatched_stamps_s'].append(stamp)
        previous = flagged
    return episodes


def audit_progress(history, expert):
    """Do not report nuPlan's default full credit when its route assumptions fail.

    The pinned roadblock formula assumes a connected expert route. HEAD's saved
    lane graph can instead jump between overlapping, disconnected baselines.
    Retain the formula for supported routes; expose the missing evidence rather
    than replace lane progress with a different reference-polyline metric.
    """
    route = get_route(history.map_api, [state.center.point for state in expert])
    missing = [i for i, objects in enumerate(route) if not objects]
    simplified = get_route_simplified(route)
    transitions = []
    for left, right in zip(simplified, simplified[1:]):
        a, b = left[0], right[0]
        if a.id != b.id and b.id not in {edge.id for edge in a.outgoing_edges}:
            transitions.append(dict(from_lane=a.id, to_lane=b.id))
    return dict(valid=not missing and bool(simplified) and not transitions,
                unmatched_reference_frames=missing, disconnected_transitions=transitions)


def metric_instances():
    configs = yaml.safe_load((ROOT/'metrics.yaml').read_text())
    built, order = {}, []

    def build(key):
        if key not in built:
            config = dict(configs[key])
            module, name = config.pop('_target_').rsplit('.', 1)
            config.pop('_convert_', None)
            config.update({argument: build(dependency) for argument, dependency in config.pop('required_metrics', {}).items()})
            cls = {'EgoAtFaultCollisionStatistics': RecordedCollisionStatistics,
                   'TimeToCollisionStatistics': RecordedTimeToCollisionStatistics}.get(name)
            if cls is None:
                cls = getattr(importlib.import_module(module), name)
            built[key] = cls(**config)
            order.append(built[key])
        return built[key]

    for key in ('no_ego_at_fault_collisions', 'ego_progress_along_expert_route',
                'ego_is_making_progress', 'time_to_collision_within_bound', 'ego_is_comfortable'):
        build(key + '_statistics')
    return order


def ego_states(xy, yaw, velocities, length, width, times=None, derivatives=None):
    xy, yaw, velocities = np.asarray(xy, float), np.unwrap(yaw), np.asarray(velocities, float)
    times = np.arange(len(xy))*.1 if times is None else np.asarray(times, float)
    acc = np.gradient(velocities, times, axis=0, edge_order=2)
    omega = np.gradient(yaw, times, edge_order=2)
    alpha = np.gradient(omega, times, edge_order=2)
    if derivatives is not None:
        acc, omega, alpha = derivatives
    params = VehicleParameters(width=float(width), front_length=float(length)/2, rear_length=float(length)/2,
                               cog_position_from_rear_axle=0., wheel_base=.6*float(length),
                               vehicle_name='recorded_ego', vehicle_type='center_reference', height=1.7)
    result = []
    for index, (p, heading, velocity, acceleration) in enumerate(zip(xy, yaw, velocities, acc)):
        c, s = math.cos(heading), math.sin(heading)
        result.append(EgoState.build_from_center(
            StateSE2(float(p[0]), float(p[1]), float(heading)),
            StateVector2D(float(c*velocity[0]+s*velocity[1]), float(-s*velocity[0]+c*velocity[1])),
            StateVector2D(float(c*acceleration[0]+s*acceleration[1]), float(-s*acceleration[0]+c*acceleration[1])),
            0., TimePoint(round(times[index]*1e6)), params, angular_vel=float(omega[index]), angular_accel=float(alpha[index])))
    return result


def observations(frame, index, timestamp_us=None):
    objects = []
    identities = set()
    for item in frame.get('objects', []):
        if item.get('valid') is False:
            continue
        identity = str(item.get('id', item.get('vehicle_id', '')))
        if not identity or identity in identities:
            raise ValueError('录制的参与者编号缺失或重复。')
        identities.add(identity)
        kind = str(item.get('type', item.get('obj_type', item.get('kind', 'VEHICLE')))).upper()
        typ = {'PEDESTRIAN': TrackedObjectType.PEDESTRIAN, 'CYCLIST': TrackedObjectType.BICYCLE,
               'BICYCLE': TrackedObjectType.BICYCLE, 'OTHER': TrackedObjectType.GENERIC_OBJECT,
               'OBSTACLE': TrackedObjectType.GENERIC_OBJECT,
               'TRAFFIC_CONE': TrackedObjectType.TRAFFIC_CONE,
               'TRAFFIC_BARRIER': TrackedObjectType.BARRIER}.get(kind, TrackedObjectType.VEHICLE)
        length, width = float(item['length']), float(item['width'])
        if min(length, width) <= 0 or not all(math.isfinite(float(item[key])) for key in ('x','y','yaw','length','width')):
            raise ValueError('录制的参与者尺寸无效。')
        box = OrientedBox(StateSE2(float(item['x']), float(item['y']), float(item['yaw'])), length, width, 1.7)
        metadata = SceneObjectMetadata(timestamp_us=index*100000 if timestamp_us is None else timestamp_us,
                                       token=identity+':'+str(index), track_id=None, track_token=identity)
        speed, yaw = float(item.get('speed', 0.)), float(item['yaw'])
        if typ in (TrackedObjectType.VEHICLE, TrackedObjectType.PEDESTRIAN, TrackedObjectType.BICYCLE):
            vx, vy = float(item.get('vx', speed*math.cos(yaw))), float(item.get('vy', speed*math.sin(yaw)))
            if not math.isfinite(vx) or not math.isfinite(vy):
                raise ValueError('录制的参与者速度无效。')
            objects.append(Agent(typ, box, StateVector2D(vx, vy), metadata))
        else:
            objects.append(StaticObject(typ, box, metadata))
    return DetectionsTracks(TrackedObjects(objects))


def arrival_efficiency(xy, reference, *, observations=(), ended=False,
                       reference_time_offset_s=0., history=()):
    """Keep the original finish predicate; measure time only after takeover.

    History initializes route traversal for loops, never contributes an arrival
    event. Reference arrival is found on the full route before subtracting the
    same episode-time offset used for the model's controlled interval.
    """
    line = LineString(reference)
    if line.length < SHORT_ROUTE_M:
        return .5, dict(status='neutral_short_route', reference_route_m=line.length,
                       finish_policy='full_route_finish_post_takeover_clock_v1',
                       time_offset_s=reference_time_offset_s)
    goal = Point(reference[-1])

    def arrival(samples, prefix=()):
        tracker = RouteProgress(line)
        for row in prefix:
            tracker.project(Point(*row['xy']))
        for stamp, xy in samples:
            position = Point(*xy)
            if reached_route_end(line, goal, position, progress=tracker.project(position)):
                return stamp
        return None

    reference_absolute = arrival((index * .1, point) for index, point in enumerate(reference))
    if reference_absolute is None:
        raise ValueError('参考轨迹没有有效的到达时刻。')
    reference_time = reference_absolute - reference_time_offset_s
    if observations:
        start = observations[0]['stamp']
        actual_time = arrival(((row['stamp'] - start, row['xy']) for row in observations), history)
    else:
        actual_time = arrival((index * .1, point) for index, point in enumerate(xy))
    terminal = observations[-1] if observations else {}
    stopped_at_native_goal = ended and terminal.get('done') and terminal.get('arrive_dest')
    if reference_time <= 0:
        status, value = 'reference_arrived_before_takeover', None
    elif actual_time == 0.:
        status, value = 'task_completed_before_controlled_action', None
    elif actual_time is not None:
        status, value = 'reached', reference_time / (reference_time + actual_time)
    elif stopped_at_native_goal:
        status, value = 'censored_by_native_arrival', None
    else:
        status, value = 'not_reached', 0.
    return value, dict(status=status,
                       reference_arrival_s=reference_time, actual_arrival_s=actual_time,
                       reference_absolute_arrival_s=reference_absolute,
                       time_offset_s=reference_time_offset_s,
                       reference_route_m=line.length, goal_xy=reference[-1].tolist(),
                       finish_policy='full_route_finish_post_takeover_clock_v1')


def evaluate(inputs):
    from .scope import controlled_inputs
    inputs = controlled_inputs(inputs)
    frames = inputs['frames']
    raw_frames = inputs.get('raw_frames', frames)
    start = float(raw_frames[0]['stamp'])
    times = np.asarray([float(frame['stamp'])-start for frame in frames])
    xy = np.asarray([[frame['ego']['x'], frame['ego']['y']] for frame in frames], float)
    yaw = np.asarray([frame['ego']['yaw'] for frame in frames], float)
    velocities = np.gradient(xy, times, axis=0, edge_order=2)
    velocity_source = 'derived_from_actual_recorded_positions_and_timestamps'
    if all('vx' in frame['ego'] and 'vy' in frame['ego'] for frame in frames):
        velocities = np.asarray([[frame['ego']['vx'],frame['ego']['vy']] for frame in frames],float)
        velocity_source = 'recorded_world_velocity'
    if not np.isfinite(xy).all() or not np.isfinite(yaw).all() or not np.isfinite(velocities).all():
        raise ValueError('主车轨迹含非有限数值。')
    ego = frames[0]['ego']
    states = ego_states(xy, yaw, velocities, ego['length'], ego['width'], times)
    reference = inputs['reference']
    vectors = np.gradient(reference, .1, axis=0)
    # Stationary tails keep the last moving heading; atan2(0, 0) is not a turn.
    headings = np.arctan2(vectors[:, 1], vectors[:, 0])
    for index in range(1, len(headings)):
        if np.linalg.norm(vectors[index]) < 1e-6:
            headings[index] = headings[index-1]
    if len(reference) < 3:
        raise ValueError('参考轨迹不足三帧。')
    expert = ego_states(reference, headings, vectors, ego['length'], ego['width'])
    api = RoadMap(inputs['features'], inputs['offset'], dataset=inputs.get('dataset'))
    def make_history(states, recorded=None):
        history = SimulationHistory(map_api=api, mission_goal=expert[-1].rear_axle)
        for index, state in enumerate(states):
            observation = observations(recorded[index], index, state.time_point.time_us) if recorded is not None else DetectionsTracks(TrackedObjects([]))
            history.add_sample(SimulationHistorySample(SimulationIteration(state.time_point, index), state, None,
                                                       observation, []))
        return history

    history = make_history(states, frames)
    raw_times = np.asarray([float(frame['stamp'])-start for frame in raw_frames])
    raw_xy = np.asarray([[frame['ego']['x'], frame['ego']['y']] for frame in raw_frames], float)
    raw_yaw = np.unwrap([frame['ego']['yaw'] for frame in raw_frames])
    raw_vel = np.gradient(raw_xy, raw_times, axis=0, edge_order=2)
    if all('vx' in frame['ego'] and 'vy' in frame['ego'] for frame in raw_frames):
        raw_vel = np.asarray([[frame['ego']['vx'], frame['ego']['vy']] for frame in raw_frames], float)
    if not all(np.isfinite(array).all() for array in (raw_xy, raw_yaw, raw_vel)):
        raise ValueError('原始主车轨迹含非有限数值。')
    raw_states = ego_states(raw_xy, raw_yaw, raw_vel, ego['length'], ego['width'], raw_times)
    raw_history = make_history(raw_states, raw_frames)
    grid = inputs.get('sample_grid', np.arange(len(states))*.1)
    # Safety uses observed poses only. Comfort's uniformly sampled filters get
    # kinematics derived on the real clock, then linearly resampled to 10 Hz.
    def interpolate(array):
        if array.ndim == 1:
            return np.interp(grid, raw_times, array)
        return np.column_stack([np.interp(grid, raw_times, column) for column in array.T])

    acceleration = np.gradient(raw_vel, raw_times, axis=0, edge_order=2)
    angular_velocity = np.gradient(raw_yaw, raw_times, edge_order=2)
    angular_acceleration = np.gradient(angular_velocity, raw_times, edge_order=2)
    comfort_history = make_history(ego_states(interpolate(raw_xy), interpolate(raw_yaw), interpolate(raw_vel),
        ego['length'], ego['width'], grid,
        tuple(interpolate(array) for array in (acceleration, angular_velocity, angular_acceleration))))
    def after_boundary(source):
        scored = SimulationHistory(map_api=source.map_api, mission_goal=source.mission_goal)
        for sample in source.data[1:]:
            scored.add_sample(sample)
        return scored
    controlled_safety = after_boundary(raw_history)
    controlled_ttc = after_boundary(history)
    controlled_comfort = after_boundary(comfort_history)
    scenario = SimpleNamespace(token='recorded_test', scenario_name='recorded_test',
                               scenario_type='head_recording', log_name='head_recording',
                               get_expert_ego_trajectory=lambda: expert)
    values, details = {}, {}
    collision_id = 'no_ego_at_fault_collisions'
    progress_audit = audit_progress(history, expert)
    progress_history = history
    if not progress_audit['valid']:
        route_api, recovery = api.reference_route_map(reference)
        original_audit = progress_audit
        if route_api is not None:
            progress_history = SimulationHistory(map_api=route_api, mission_goal=history.mission_goal)
            for sample in history.data:
                progress_history.add_sample(sample)
            progress_audit = audit_progress(progress_history, expert)
        progress_audit = dict(progress_audit, original_matching=original_audit, reference_binding=recovery)
    progress_ids = ('ego_progress_along_expert_route', 'ego_is_making_progress')
    comfort_ids = ('ego_is_comfortable', 'ego_jerk', 'ego_lat_acceleration', 'ego_lon_acceleration',
                   'ego_lon_jerk', 'ego_yaw_acceleration', 'ego_yaw_rate')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', RuntimeWarning)
        for metric in metric_instances():
            if metric.name in progress_ids and not progress_audit['valid']:
                values[metric.name] = None
                continue
            source = (raw_history if metric.name == 'ego_lane_change' else
                controlled_safety if metric.name == collision_id else
                controlled_ttc if metric.name == 'time_to_collision_within_bound' else
                controlled_comfort if metric.name in comfort_ids else
                progress_history if metric.name in progress_ids else history)
            output = metric.compute(source, scenario)
            if metric.name in dict(METRICS):
                values[metric.name] = float(output[0].metric_score)
            details[metric.name] = [dict(name=item.name,
                value=float(item.value) if np.isfinite(float(item.value)) else None) for item in output[0].statistics]
            if metric.name == collision_id:
                collision_metric = metric
                geometric_collisions = sum(len(event.collisions_id_data) for event in metric.all_collisions)
                at_fault_collisions = sum(len(events) for events in metric.all_at_fault_collisions.values())
        values['driving_direction_compliance'], direction_audit = repair(states, api)
    native_episodes = audit_native_collisions(raw_frames, collision_metric)
    collision_unresolved = any(not episode['matched_geometry'] for episode in native_episodes)
    collision_audit = dict(native_collision=inputs['native_collision'],
        native_flagged_frames=inputs.get('native_collision_frames'),
        native_first_stamp_s=inputs.get('native_collision_first_stamp_s'),
        geometric_collisions=geometric_collisions, at_fault_collisions=at_fault_collisions,
        unresolved_native_collision=collision_unresolved, native_episodes=native_episodes,
        geometric_events=[dict(time_s=event.timestamp/1e6, actors=[dict(id=identity, type=data.collision_type.name)
                          for identity, data in event.collisions_id_data.items()]) for event in collision_metric.all_collisions])
    if collision_unresolved:
        values[collision_id] = 0. if inputs['native_collision'] else values[collision_id]
    collision_audit['decision_source'] = 'native_collision_fallback' if collision_unresolved else 'geometry_fault_classification'
    collision_audit['fallback_applied'] = bool(collision_unresolved and inputs['native_collision'])
    # Keep native events across ALL recorded frames, excluding only corroborated
    # assumed-width seams identified by the shared road-surface policy.
    values['drivable_area_compliance'] = float(not inputs['native_offroad'])
    road_audit = inputs.get('road_audit', {})
    ended = inputs['end_reason'] == 'finished'
    values['arrival_efficiency'], efficiency = arrival_efficiency(
        xy, inputs.get('arrival_reference',reference),
        observations=inputs.get('arrival_observations', ()), ended=ended,
        reference_time_offset_s=inputs.get('arrival_reference_offset_s',0.),
        history=inputs.get('arrival_history', ()))
    issues = []
    if not progress_audit['valid']:
        issues.append('参考路线缺少连续、可验证的车道拓扑，最低进度和参考路线进度无法判定。')
    if values['driving_direction_compliance'] is None:
        issues.append('部分行驶方向缺少车道匹配，无法判定完整方向合规。')
    if road_audit.get('terminal_event_corrected'):
        issues.append('原运行因车道面拼接缝隙提前结束；评分仅覆盖已保存轨迹。')
    if efficiency['status'] in ('reference_arrived_before_takeover','task_completed_before_controlled_action'):
        issues.append('接管开始时参考或自车已完成任务，无法评价接管后的到达效率。')
    if efficiency['status'] == 'censored_by_native_arrival':
        issues.append('仿真按原生到达条件结束时尚未达到评分终点，无法确定到达效率。')
    if set(values) != set(dict(METRICS)) or any(
        value is not None and (not math.isfinite(value) or not 0 <= value <= 1)
        for value in values.values()
    ):
        raise ValueError('评测单项缺失或超出有效范围。')
    total = aggregate(values)
    partial = not ended or bool(issues)
    report = dict(schema_version=1, status='partial' if partial else 'complete',
        protocol_id=PROTOCOL, implementation_sha256=implementation_sha256(),
        source_standard_id=STANDARD_ID, total_score=total,
        evaluation_scope=inputs['evaluation_scope'],
        components=[dict(id=key, label=label, value=values[key],
                         score=100*values[key] if values[key] is not None else None)
                    for key,label in METRICS],
        formula=FORMULA, samples=len(states), duration_s=float(raw_times[-1]),
        recorded_frames=inputs['recorded_frames'], end_reason=inputs['end_reason'],
        details=details, arrival=efficiency,
        direction_audit={key:direction_audit[key] for key in ('changed_frames','corrected_worst_window_m','unmatched_frames')},
        progress_audit=progress_audit,
        adaptations=dict(horizon='model_controlled_interval', sample_dt_s=.1,
            reference_coordinate_offset=inputs['offset'].tolist(),
            reference_source=inputs['reference_source'], map_source='saved_source_driving_surfaces_and_lane_topology',
            road_compliance='native_HEAD_events_with_source_supported_assumed_lane_seam_audit',
            collision='pinned_nuplan_fault_rules_on_all_recorded_contact_episodes',
            arrival='full_route_finish_post_takeover_clock_v1',
            velocity=velocity_source,
            comfort='real_timestamp_derivatives_resampled_to_10Hz',
            safety_timestamps='actual_recorded_timestamps',
            progress='pinned_nuplan_with_geometry_verified_reference_lane_chain',
            ttc='pinned_constant_velocity_forecast_with_contact_episode_exclusion',
            direction='source_corrected_direction_with_binary_16m_threshold',
            original_fixed_15s_protocol=False),
        runtime_warnings=sorted({str(item.message) for item in caught}),
        road_audit=road_audit, collision_audit=collision_audit,
        map_audit={layer.name.lower(): len(objects) for layer, objects in api.layers.items()},
        native_events=dict(collision=inputs['native_collision'], out_of_road=inputs['native_offroad'],
                           recorded_out_of_road=inputs.get('recorded_native_offroad', inputs['native_offroad'])))
    if issues:
        report['reason'] = ' '.join(issues)
    return report
