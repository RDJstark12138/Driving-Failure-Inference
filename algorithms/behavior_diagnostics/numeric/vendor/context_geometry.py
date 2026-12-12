"""Current/past-state 2D conflict forecasts and tested braking-action sets.

This module computes a local counterfactual motion model, not a legal driving
decision or proof that braking is the uniquely correct response. It never reads
actor future replay states, target feedback, images, VLM output, or maps.

Ego keeps its current native velocity direction and a fixed native body heading;
each candidate applies constant deceleration until rest. Other actors maintain
their current native velocity and native body heading. Collision intervals are
continuous-time oriented-rectangle SAT results, including boundary contact.
"""
from __future__ import annotations

import math
from typing import Mapping

MODEL_ID = 'current_state_cv_obb_continuous_sat_brake_grid_v5'
DEFAULT_PARAMETERS = {
    'horizon_s': 3.0,
    'brake_step_mps2': 0.25,
    'max_brake_mps2': 12.0,
    'body_padding_m': 0.0,
    'history_window_s': 0.3,
    'turn_limit_rad': math.radians(10.0),
    'sideslip_limit_rad': math.radians(15.0),
    'sideslip_min_speed_mps': 0.5,
    'same_flow_label_angle_rad': math.radians(45.0),
}
NUMERIC_EPS = 1e-9


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(label + ': finite numeric value required')
    return float(value)


def _parameters(parameters=None):
    p = dict(DEFAULT_PARAMETERS)
    if parameters is not None:
        if not isinstance(parameters, Mapping) or set(parameters) - set(p):
            raise ValueError('unknown parameter or non-mapping parameters')
        p.update(parameters)
    p = {k: _number(v, k) for k, v in p.items()}
    if (p['horizon_s'] <= 0 or p['brake_step_mps2'] <= 0 or p['max_brake_mps2'] <= 0
            or p['body_padding_m'] < 0 or p['history_window_s'] <= 0
            or not 0 < p['turn_limit_rad'] < math.pi
            or not 0 < p['sideslip_limit_rad'] < math.pi
            or p['sideslip_min_speed_mps'] < 0
            or not 0 < p['same_flow_label_angle_rad'] < math.pi / 2):
        raise ValueError('invalid physical or model parameter')
    n = p['max_brake_mps2'] / p['brake_step_mps2']
    if abs(n - round(n)) > 1e-8 or n > 1000:
        raise ValueError('brake range must be an integral bounded grid')
    return p


def _state(actor):
    if not isinstance(actor, Mapping) or not isinstance(actor.get('id'), str) or not actor['id']:
        raise ValueError('nonempty actor id required')
    out = {'id': actor['id'], 'kind': str(actor.get('kind', 'unknown'))}
    for name in ['x', 'y', 'vx', 'vy', 'heading', 'length', 'width']:
        out[name] = _number(actor[name], name)
    if out['length'] <= 0 or out['width'] <= 0:
        raise ValueError('positive actor dimensions required')
    out['speed_mps'] = math.hypot(out['vx'], out['vy'])
    return out


def _angle(x, y):
    return abs(math.atan2(math.sin(x - y), math.cos(x - y)))


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _axes(actor):
    c, s = math.cos(actor['heading']), math.sin(actor['heading'])
    return ((c, s), (-s, c))


def _direction(ego, override=None):
    if override is not None:
        if not isinstance(override, (list, tuple)) or len(override) != 2:
            raise ValueError('velocity_direction_override must be a 2D vector')
        x, y = [_number(v, 'direction') for v in override]
        length = math.hypot(x, y)
        if length <= NUMERIC_EPS:
            raise ValueError('velocity direction must be nonzero')
        return (x / length, y / length)
    if ego['speed_mps'] > NUMERIC_EPS:
        return (ego['vx'] / ego['speed_mps'], ego['vy'] / ego['speed_mps'])
    return _axes(ego)[0]


def _roots(a, b, c):
    """Stable real roots of a quadratic, with scale-aware roundoff handling."""
    scale = max(abs(a), abs(b), abs(c), 1.0)
    if abs(a) <= 1e-13 * scale:
        return [] if abs(b) <= 1e-13 * scale else [-c / b]
    discriminant = b * b - 4 * a * c
    if discriminant < -1e-12 * max(b * b, abs(4 * a * c), 1.0):
        return []
    root = math.sqrt(max(0.0, discriminant))
    q = -0.5 * (b + math.copysign(root, b))
    if abs(q) <= 1e-15 * scale:
        return [-b / (2 * a)]
    return [q / a, c / q]


def _times(values, left, right):
    result = []
    for t in sorted(max(left, min(right, float(t))) for t in values
                    if left - NUMERIC_EPS <= t <= right + NUMERIC_EPS):
        if not result or t - result[-1] > NUMERIC_EPS:
            result.append(t)
    return result


def _poly(f, t):
    return (f[0] * t + f[1]) * t + f[2]


def _support(actor, axis, padding):
    forward, lateral = _axes(actor)
    return ((actor['length'] / 2 + padding) * abs(_dot(axis, forward))
            + (actor['width'] / 2 + padding) * abs(_dot(axis, lateral)))


def _functions(ego, actor, direction, brake, phase, padding, reaction_delay=0.0):
    relative = (actor['x'] - ego['x'], actor['y'] - ego['y'])
    if phase == 'stopped':
        distance = ego['speed_mps'] * reaction_delay + ego['speed_mps'] ** 2 / (2 * brake)
        constant = (relative[0] - direction[0] * distance,
                    relative[1] - direction[1] * distance)
        linear = (actor['vx'], actor['vy'])
        quadratic = (0.0, 0.0)
    elif phase == 'braking':
        constant = (relative[0] + 0.5 * brake * reaction_delay ** 2 * direction[0],
                    relative[1] + 0.5 * brake * reaction_delay ** 2 * direction[1])
        linear = (actor['vx'] - (ego['speed_mps'] + brake * reaction_delay) * direction[0],
                  actor['vy'] - (ego['speed_mps'] + brake * reaction_delay) * direction[1])
        quadratic = (0.5 * brake * direction[0], 0.5 * brake * direction[1])
    elif phase == 'coasting':
        constant = relative
        linear = (actor['vx'] - ego['speed_mps'] * direction[0],
                  actor['vy'] - ego['speed_mps'] * direction[1])
        quadratic = (0.0, 0.0)
    else:
        raise ValueError('unknown ego motion phase')
    functions = []
    for axis in _axes(ego) + _axes(actor):
        radius = _support(ego, axis, padding) + _support(actor, axis, padding)
        a, b, c = _dot(quadratic, axis), _dot(linear, axis), _dot(constant, axis)
        functions.extend([(a, b, c - radius), (-a, -b, -c - radius)])
    return functions


def _gap(functions, t):
    # Positive means separated on at least one SAT axis. This is not Euclidean
    # rectangle distance; negative means model overlap on every axis.
    return max(_poly(f, t) for f in functions)


def _segment_intervals(functions, left, right):
    cuts = [left, right]
    for f in functions:
        cuts.extend(_roots(*f))
    cuts = _times(cuts, left, right)
    intervals = [(t, t) for t in cuts if _gap(functions, t) <= NUMERIC_EPS]
    for a, b in zip(cuts, cuts[1:]):
        if _gap(functions, (a + b) / 2) <= NUMERIC_EPS:
            intervals.append((a, b))
    return intervals


def _segment_min_gap(functions, left, right):
    # The max of eight quadratic functions can change active branch only at a
    # pairwise crossing. Its minima therefore occur at a branch stationary
    # point, crossing, or boundary. Enumerating them avoids time-grid misses.
    candidates = [left, right]
    for i, f in enumerate(functions):
        if abs(f[0]) > 1e-13:
            candidates.append(-f[1] / (2 * f[0]))
        for g in functions[i + 1:]:
            candidates.extend(_roots(*(f[k] - g[k] for k in range(3))))
    return min((_gap(functions, t), t) for t in _times(candidates, left, right))


def _merge(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1] + NUMERIC_EPS:
            merged[-1][1] = max(merged[-1][1], right)
        else:
            merged.append([float(left), float(right)])
    return merged


def _corners(actor):
    u, v = _axes(actor)
    return [(actor['x'] + a * actor['length'] / 2 * u[0] + b * actor['width'] / 2 * v[0],
             actor['y'] + a * actor['length'] / 2 * u[1] + b * actor['width'] / 2 * v[1])
            for a, b in [(1, 1), (-1, 1), (-1, -1), (1, -1)]]


def _point_segment_distance(point, a, b):
    d = (b[0] - a[0], b[1] - a[1])
    t = max(0.0, min(1.0, _dot((point[0] - a[0], point[1] - a[1]), d) / _dot(d, d)))
    return math.hypot(point[0] - a[0] - t * d[0], point[1] - a[1] - t * d[1])


def _footprint_distance(ego, actor):
    functions = _functions(ego, actor, _direction(ego), 0.0, 'coasting', 0.0)
    if _gap(functions, 0.0) <= NUMERIC_EPS:
        return 0.0
    a, b = _corners(ego), _corners(actor)
    return min([_point_segment_distance(p, b[j], b[(j + 1) % 4]) for p in a for j in range(4)]
               + [_point_segment_distance(p, a[j], a[(j + 1) % 4]) for p in b for j in range(4)])


def action_pair(ego, actor, deceleration_mps2, horizon_s=3.0,
                velocity_direction_override=None, *, body_padding_m=0.0, diagnostics=True,
                reaction_delay_s=0.0):
    """Continuous collision_event prediction for one candidate brake and one actor.

    ``velocity_direction_override`` is a nonzero 2D vector, not a heading angle.
    It changes the hypothetical ego movement direction only, leaving its current
    native body heading and speed unchanged. This supports root-level comparisons
    with the event's prior direction; it does not construct a new driven replay.
    """
    ego, actor = _state(ego), _state(actor)
    if ego['id'] == actor['id']:
        raise ValueError('ego cannot be its own conflict actor')
    brake = _number(deceleration_mps2, 'deceleration_mps2')
    horizon = _number(horizon_s, 'horizon_s')
    padding = _number(body_padding_m, 'body_padding_m')
    reaction_delay = _number(reaction_delay_s, 'reaction_delay_s')
    if brake < 0 or horizon <= 0 or padding < 0 or reaction_delay < 0:
        raise ValueError('nonnegative deceleration/padding and positive horizon required')
    direction = _direction(ego, velocity_direction_override)
    stop = reaction_delay + ego['speed_mps'] / brake if brake > 0 else math.inf
    boundaries = sorted({0.0, horizon,
                         *([reaction_delay] if 0 < reaction_delay < horizon else []),
                         *([stop] if 0 < stop < horizon else [])})
    intervals, minima = [], []
    for left, right in zip(boundaries, boundaries[1:]):
        mid = (left + right) / 2
        phase = ('coasting' if brake == 0 or mid < reaction_delay
                 else 'stopped' if mid >= stop else 'braking')
        functions = _functions(ego, actor, direction, brake, phase, padding, reaction_delay)
        intervals.extend(_segment_intervals(functions, left, right))
        if diagnostics:
            minima.append(_segment_min_gap(functions, left, right))
    intervals = _merge(intervals)
    initial = _gap(_functions(ego, actor, direction, 0.0, 'coasting', padding), 0.0)
    minimum = min(minima) if minima else (None, None)
    return {
        'collision_event': bool(intervals),
        'collision_intervals_s': intervals,
        'first_contact_s': intervals[0][0] if intervals else None,
        'minimum_axis_separation_m': minimum[0],
        'time_of_min_axis_separation_s': minimum[1],
        'initial_axis_separation_m': initial,
        'initial_footprint_distance_m': _footprint_distance(ego, actor) if diagnostics else None,
        'initial_contact_or_overlap': initial <= NUMERIC_EPS,
        'initial_strict_overlap': initial < -NUMERIC_EPS,
        'ego_stop_time_s': stop if math.isfinite(stop) else None,
        'horizon_s': horizon,
        'body_padding_m': padding,
        'ego_motion_direction': list(direction),
        'ego_body_heading_rad': ego['heading'],
        'reaction_delay_s': reaction_delay,
    }


def action_scene(ego, actors, deceleration_mps2, horizon_s=3.0,
                 velocity_direction_override=None, *, body_padding_m=0.0, diagnostics=True,
                 reaction_delay_s=0.0):
    """Evaluate one actual or hypothetical braking value against every actor."""
    ego = _state(ego)
    deceleration_mps2 = _number(deceleration_mps2, 'deceleration_mps2')
    horizon_s = _number(horizon_s, 'horizon_s')
    reaction_delay_s = _number(reaction_delay_s, 'reaction_delay_s')
    body_padding_m = _number(body_padding_m, 'body_padding_m')
    if deceleration_mps2 < 0 or horizon_s <= 0 or reaction_delay_s < 0 or body_padding_m < 0:
        raise ValueError('invalid candidate action parameter')
    _direction(ego, velocity_direction_override)
    parsed = [_state(a) for a in actors if a['id'] != ego['id']]
    if len({a['id'] for a in parsed}) != len(parsed):
        raise ValueError('duplicate scene actor id')
    results = []
    for actor in parsed:
        result = action_pair(ego, actor, deceleration_mps2, horizon_s,
                             velocity_direction_override, body_padding_m=body_padding_m,
                             diagnostics=diagnostics, reaction_delay_s=reaction_delay_s)
        results.append({'actor_id': actor['id'], **result})
    conflicting = [a['actor_id'] for a in results if a['collision_event']]
    return {'collision_event': bool(conflicting), 'collision_free': not conflicting,
            'conflicting_actor_ids': conflicting, 'actors': results,
            'deceleration_mps2': float(deceleration_mps2), 'horizon_s': float(horizon_s),
            'reaction_delay_s': float(reaction_delay_s),
            'model_id': MODEL_ID}


def _kind(actor):
    kind = actor['kind'].strip().lower()
    if kind in {'vehicle', 'car', 'truck', 'bus'} or kind.endswith('.vehicle'):
        return 'vehicle'
    if kind in {'pedestrian', 'person', 'human'} or kind.endswith('.pedestrian'):
        return 'pedestrian'
    if kind in {'cyclist', 'bicycle', 'bike', 'bicyclist'} or kind.endswith('.cyclist'):
        return 'cyclist'
    return 'unknown'


def _classify(ego, actor, previous_ego, previous_actor, p):
    forward, lateral = _axes(ego)
    relative = (actor['x'] - ego['x'], actor['y'] - ego['y'])
    lat = _dot(relative, lateral)
    along = _dot(relative, forward)
    lateral_halfspan = ego['width'] / 2 + _support(actor, lateral, 0.0)
    entry = {'past_observed': previous_ego is not None and previous_actor is not None,
             'current_lateral_m': lat, 'current_lateral_body_gap_m': abs(lat) - lateral_halfspan,
             'past_lateral_m': None, 'past_lateral_body_gap_m': None,
             'moved_towards_corridor': False, 'past_body_outside_corridor': False}
    if entry['past_observed']:
        past_relative = (previous_actor['x'] - previous_ego['x'], previous_actor['y'] - previous_ego['y'])
        old_lat = _dot(past_relative, lateral)
        past_gap = abs(old_lat) - ego['width'] / 2 - _support(previous_actor, lateral, 0.0)
        entry.update(past_lateral_m=old_lat, past_lateral_body_gap_m=past_gap,
                     moved_towards_corridor=abs(lat) < abs(old_lat) - NUMERIC_EPS,
                     past_body_outside_corridor=past_gap > NUMERIC_EPS)
    velocity = (actor['vx'], actor['vy'])
    along_v, lat_v = _dot(velocity, forward), _dot(velocity, lateral)
    move_angle = _angle(math.atan2(actor['vy'], actor['vx']), ego['heading']) if actor['speed_mps'] > NUMERIC_EPS else None
    actor_kind = _kind(actor)
    crossing = (move_angle is not None
                and p['same_flow_label_angle_rad'] <= move_angle <= math.pi - p['same_flow_label_angle_rad'])
    cut_in = (actor_kind == 'vehicle' and along_v > 0 and not crossing
              and entry['past_body_outside_corridor'] and entry['moved_towards_corridor']
              and lat * lat_v < -NUMERIC_EPS)
    if actor_kind in {'pedestrian', 'cyclist'}:
        label = actor_kind + ('_crossing' if crossing else '_other_motion')
    elif cut_in:
        label = 'cut_in_or_merge_candidate'
    elif actor_kind == 'vehicle' and crossing:
        label = 'vehicle_crossing'
    elif actor_kind == 'vehicle' and along_v >= 0:
        label = 'following' if abs(lat) <= lateral_halfspan + NUMERIC_EPS else 'parallel_or_lateral_approach_ambiguous'
    elif actor_kind == 'vehicle':
        label = 'opposing_or_rear_motion'
    else:
        label = 'unknown_actor_motion'
    return {'actor_type': actor_kind, 'native_kind': actor['kind'], 'interaction_type': label,
            'longitudinal_position_m': along, 'lateral_velocity_mps': lat_v,
            'velocity_heading_difference_rad': move_angle, 'cut_in_evidence': entry,
            'semantic_confirmed': False,
            'needs_map_and_trajectory_review': bool(cut_in),
            'semantic_review_note': ('Relative lateral entry can arise from active lane change, turning/merging, or ego motion; native-frame evidence alone does not distinguish them'
                                     if cut_in else 'Geometric motion label, not a human-confirmed maneuver or cause')}


def _grid_runs(grid, safe):
    runs, begin = [], None
    for i, ok in enumerate(safe):
        if ok and begin is None:
            begin = i
        if begin is not None and (not ok or i == len(grid) - 1):
            end = i if ok else i - 1
            runs.append([grid[begin], grid[end]])
            begin = None
    return runs


def evaluate_frame(frame, previous_frame=None, parameters=None):
    """Forecast a frame using only itself and an optional earlier state.

    A missing past frame is recorded explicitly. A supplied frame must be0.3s
    earlier to support heading and cut-in history. Missing actor history does not
    assert it was stable; known fast turning invalidates a critical actor's
    decision support while its CV forecast remains available for inspection.
    """
    p = _parameters(parameters)
    ego = _state(frame['ego'])
    actors = [_state(a) for a in frame['actors'] if a['id'] != ego['id']]
    if len({a['id'] for a in actors}) != len(actors):
        raise ValueError('duplicate frame actor id')
    time_s = _number(frame['time_s'], 'time_s')
    previous_ego, previous_actors, history_status = None, {}, 'unavailable'
    if previous_frame is not None:
        lag = time_s - _number(previous_frame['time_s'], 'previous time_s')
        if lag <= 0:
            raise ValueError('previous frame must precede current frame')
        if abs(lag - p['history_window_s']) <= 1e-6:
            previous_ego = _state(previous_frame['ego'])
            if previous_ego['id'] != ego['id']:
                raise ValueError('past ego id changed')
            previous_actors = {a['id']: _state(a) for a in previous_frame['actors'] if a['id'] != ego['id']}
            history_status = 'observed_exact_window'
        else:
            history_status = 'window_mismatch'
    violations = []
    heading_change = _angle(ego['heading'], previous_ego['heading']) if previous_ego else None
    if heading_change is not None and heading_change > p['turn_limit_rad'] + NUMERIC_EPS:
        violations.append('turning_model_unsupported')
    if history_status == 'window_mismatch':
        violations.append('heading_history_window_mismatch')
    motion_difference = (_angle(math.atan2(ego['vy'], ego['vx']), ego['heading'])
                         if ego['speed_mps'] >= p['sideslip_min_speed_mps'] else None)
    if motion_difference is not None and motion_difference > p['sideslip_limit_rad'] + NUMERIC_EPS:
        violations.append('sideslip_or_heading_model_unsupported')
    zero = action_scene(ego, actors, 0.0, p['horizon_s'], body_padding_m=p['body_padding_m'])
    zero_index = {a['actor_id']: a for a in zero['actors']}
    descriptions = []
    for actor in actors:
        past = previous_actors.get(actor['id'])
        change = _angle(actor['heading'], past['heading']) if past else None
        stable = change is None or change <= p['turn_limit_rad'] + NUMERIC_EPS
        descriptions.append({'actor_id': actor['id'], **_classify(ego, actor, previous_ego, past, p),
                             'zero_action': zero_index[actor['id']],
                             'heading_history_status': 'observed_exact_window' if past else 'unavailable',
                             'heading_change_rad': change,
                             'motion_evidence_supported': stable,
                             'motion_evidence_limitations': [] if stable else ['actor_fast_turn_cv_heading_unsupported']})
    initial = [a['actor_id'] for a in zero['actors'] if a['initial_contact_or_overlap']]
    critical_limits = [a['actor_id'] for a in descriptions
                       if a['zero_action']['collision_event'] and not a['motion_evidence_supported']]
    supported = not violations and not initial and not critical_limits
    grid = [i * p['brake_step_mps2'] for i in range(round(p['max_brake_mps2'] / p['brake_step_mps2']) + 1)]
    tested, safe, action_conflicts = [0.0], [zero['collision_free']], [{'deceleration_mps2': 0.0, 'conflicting_actor_ids': zero['conflicting_actor_ids']}]
    full_grid = bool(supported and zero['collision_event'])
    if full_grid:
        for brake in grid[1:]:
            result = action_scene(ego, actors, brake, p['horizon_s'], body_padding_m=p['body_padding_m'], diagnostics=False)
            tested.append(brake); safe.append(result['collision_free'])
            action_conflicts.append({'deceleration_mps2': brake, 'conflicting_actor_ids': result['conflicting_actor_ids']})
    safe_grid = [b for b, ok in zip(tested, safe) if ok]
    runs = _grid_runs(tested, safe)
    upper_tail = bool(full_grid and len(runs) == 1 and runs[0][1] == grid[-1])
    scalar_valid = bool(supported and (not zero['collision_event'] or upper_tail))
    required = (safe_grid[0] if safe_grid else None) if scalar_valid else None
    feasible_hazard = bool(supported and zero['collision_event'] and safe_grid)
    if initial:
        status = 'initial_contact_or_overlap'
    elif violations:
        status = violations[0]
    elif critical_limits:
        status = 'critical_actor_motion_model_unsupported'
    elif not zero['collision_event']:
        status = 'no_zero_action_conflict_under_model'
    elif feasible_hazard:
        status = 'braking_feasible_predicted_conflict'
    else:
        status = 'no_collision_free_brake_on_grid'
    return {
        'schema': 'behavior_diagnostics.context_forecast.v5', 'model_id': MODEL_ID,
        'supported': supported, 'status': status, 'time_s': time_s,
        'zero_action_conflict': zero['collision_event'],
        'zero_action_conflicting_actor_ids': zero['conflicting_actor_ids'],
        'initial_overlap_actor_ids': initial, 'braking_feasible_hazard': feasible_hazard,
        'safe_brake_grid_mps2': safe_grid, 'tested_brake_grid_mps2': tested,
        'safe_brake_runs_mps2': runs, 'safe_brake_grid_complete': full_grid,
        'safe_brake_grid_is_upper_tail': upper_tail,
        'minimum_safe_grid_brake_mps2': safe_grid[0] if safe_grid else None,
        'scalar_requirement_valid': scalar_valid, 'required_mps2': required,
        'candidate_action_conflicts': action_conflicts, 'actors': descriptions,
        'ego_heading_history_status': history_status, 'ego_heading_change_rad': heading_change,
        'ego_velocity_heading_difference_rad': motion_difference,
        'ego_model_violations': violations, 'critical_actor_motion_limit_ids': critical_limits,
        'parameters': p,
        'model_assumptions': [
            'Current native velocity CV for actors, fixed native OBB headings; no actual future actor replay read',
            'Ego native speed/direction with fixed body heading and constant braking until rest',
            'Collision-free means native-body separation under this finite-horizon model; no added safety buffer or legal priority proof',
            'Safe upper tail describes evaluated brake grid only, not a proof of continuous monotonicity',
            'No exact-source map/reference is consumed; source/world alignment remains the caller verified input boundary',
            'Braking is one tested action family, not a uniquely required or universally safe action',
        ],
    }


def evaluate_episode(episode, parameters=None, *, evaluated_indices=None):
    """Causal prefix-invariant per-frame forecasts, strictly before first contact."""
    p = _parameters(parameters)
    frames = episode['frames']
    times = [_number(f['time_s'], 'time_s') for f in frames]
    if any(b <= a for a, b in zip(times, times[1:])):
        raise ValueError('episode frames must have strictly increasing times')
    by_time = {round(_number(f['time_s'], 'time_s'), 7): f for f in frames}
    if len(by_time) != len(frames):
        raise ValueError('duplicate episode timestamps')
    requested = None if evaluated_indices is None else set(evaluated_indices)
    start, end = episode['observation_start_s'], episode['observation_end_s']
    contact = episode.get('first_collision_time_s')
    results = []
    for f in frames:
        t = f['time_s']
        if t < start - NUMERIC_EPS or t > end + NUMERIC_EPS or (contact is not None and t >= contact - NUMERIC_EPS):
            continue
        if requested is not None and f.get('state_index') not in requested:
            continue
        previous = by_time.get(round(t - p['history_window_s'], 7))
        results.append(evaluate_frame(f, previous, p))
    return {'schema': 'behavior_diagnostics.context_episode.v5', 'case_id': episode['case_id'],
            'scene_id': episode['scene_id'], 'model_id': MODEL_ID,
            'parameters': p, 'frames': results,
            'clock': 'absolute_simulator_seconds', 'future_actor_states_used': False,
            'scope': 'Local physical forecasts only; no target outcomes, VLM, maps, or new simulations'}


def protocol_fragment():
    return {
        'model_id': MODEL_ID, 'parameters': dict(DEFAULT_PARAMETERS),
        'candidate_family': 'Ego fixed current native velocity direction, constant deceleration until rest, fixed native OBB heading',
        'actor_forecast': 'Current native velocity and fixed native body heading, CV; only current/past frames accepted',
        'delayed_action': 'reaction_delay_s permits coast, constant braking, and stopped phases, all continuous-time; onset deadline uses caller-frozen delay/brake grids, never blind bisection',
        'continuous_geometry': 'Oriented-rectangle SAT inequalities solved by real-root partitioning over braking/stopped segments',
        'minimum_gap_diagnostics': 'Current Euclidean footprint distance; future minimum SAT-axis separation explicitly not Euclidean distance',
        'hazard': 'Zero action has future body contact, no initial body overlap, supported ego/critical-actor motion, and at least one tested brake is contact-free against all actors',
        'nonmonotonicity': 'Test full brake grid for hazards; preserve all safe runs; minimum-safe-grid scalar only for one evaluated upper-tail run',
        'cut_in_or_merge_candidate': 'Vehicle has observed0.3s relative lateral-entry evidence, not confirmed active lane change. Turning/merging or ego motion can produce this geometry; semantic_confirmed=false and map plus longer trajectory review required. Missing entry history is not invented.',
        'missing_history': 'Recorded as unavailable; fixed-current-state forecasts remain diagnostic, with no claim that heading stability was observed',
        'unsupported': ['Ego observed0.3s heading change>10deg', 'Ego native motion/body heading mismatch>15deg at speed>=0.5', 'Initial body contact/overlap', 'Known fast-turning critical actor'],
        'information_boundary': 'No target labels or actual future actor trajectories; no map/legal-priority inference; no VLM or model training',
        'no_recommendation_authorization': True,
    }
