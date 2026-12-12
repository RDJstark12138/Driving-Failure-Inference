"""Prefix-only interaction candidates and finite-model action contrasts.

This module intentionally emits no ability-defect aggregate_score. More kinematic
hypotheses do not make response obligation or calibrated risk identifiable.
No existing behavior metric, collision_event label, or future trajectory is accepted.
"""
from __future__ import annotations
import copy
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent
P = json.loads((ROOT / 'parameters.json').read_text())
FRAME_KEYS = {'state_index', 'time_s', 'stage', 'actors'}
ACTOR_KEYS = {'id', 'ego', 'x', 'y', 'vx', 'vy', 'speed_mps', 'heading', 'length', 'width', 'kind'}
EPS = 1e-9


def parameters():
    return copy.deepcopy(P)


def source_manifest():
    files = ['parameters.json', 'contract.json', 'prefix_events.py', '__init__.py']
    return {n: hashlib.sha256((ROOT / n).read_bytes()).hexdigest() for n in files}


def _num(x):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError('Physical input must be finite numeric data')
    return float(x)


def _angle(x):
    return math.atan2(math.sin(x), math.cos(x))


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1]


def _axes(a):
    c, s = math.cos(a['heading']), math.sin(a['heading'])
    return ((c, s), (-s, c))


def _support(a, axis):
    u, v = _axes(a)
    return a['length'] * .5 * abs(_dot(u, axis)) + a['width'] * .5 * abs(_dot(v, axis))


def _signed_sat_gap(a, b):
    rel = (b['x'] - a['x'], b['y'] - a['y'])
    return max(abs(_dot(rel, u)) - _support(a, u) - _support(b, u) for u in _axes(a) + _axes(b))


def _corners(a):
    u, v = _axes(a)
    return [(a['x'] + i * a['length'] * .5 * u[0] + j * a['width'] * .5 * v[0],
             a['y'] + i * a['length'] * .5 * u[1] + j * a['width'] * .5 * v[1])
            for i, j in [(1, 1), (-1, 1), (-1, -1), (1, -1)]]


def _pt_segment(p, a, b):
    d = (b[0] - a[0], b[1] - a[1])
    q = (p[0] - a[0], p[1] - a[1])
    norm = _dot(d, d)
    f = max(0., min(1., _dot(q, d) / norm)) if norm else 0.
    return math.hypot(q[0] - f * d[0], q[1] - f * d[1])


def _distance(a, b):
    if _signed_sat_gap(a, b) <= 0:
        return 0.
    aa, bb = _corners(a), _corners(b)
    return min([_pt_segment(p, bb[i], bb[(i + 1) % 4]) for p in aa for i in range(4)] +
               [_pt_segment(p, aa[i], aa[(i + 1) % 4]) for p in bb for i in range(4)])


def _validate(history, current_time_s):
    if not isinstance(history, (list, tuple)) or not history:
        raise ValueError('A nonempty physical history is required')
    now = _num(current_time_s)
    out = [];ego_id=None;seen_roles={}
    for f in history:
        if not isinstance(f, dict) or set(f) - FRAME_KEYS:
            raise ValueError('Frame contains unapproved fields, archived evidence, or outcomes')
        if type(f.get('state_index')) is not int or f['state_index'] < 0:
            raise ValueError('Original native state_index is required')
        t = _num(f['time_s'])
        if abs(t-f['state_index']*P['native_dt_s'])>1e-6:
            raise ValueError('Absolute native clock must equal state_index * native_dt_s')
        if t > now + EPS:
            raise ValueError('Future frame rejected by explicit current_time_s')
        if out and (f['state_index'] != out[-1]['state_index'] + 1 or abs(t - out[-1]['time_s'] - P['native_dt_s']) > 1e-6):
            raise ValueError('Native history must be contiguous; no hidden padding/interpolation')
        actors = []
        for a in f.get('actors', []):
            if not isinstance(a, dict) or set(a) - ACTOR_KEYS:
                raise ValueError('Actor contains unapproved fields or outcomes')
            if not isinstance(a.get('id'), str) or not a['id'] or type(a.get('ego')) is not bool:
                raise ValueError('Literal source actor identity/ego role required')
            b = {k: _num(a[k]) for k in ['x', 'y', 'vx', 'vy', 'heading', 'length', 'width']}
            if b['length'] <= 0 or b['width'] <= 0:
                raise ValueError('Positive body dimensions required')
            b.update(id=a['id'], ego=a['ego'], kind=str(a.get('kind', 'unknown')),
                     speed_mps=math.hypot(b['vx'], b['vy']))
            if b['id'] in seen_roles and seen_roles[b['id']] is not b['ego']:
                raise ValueError('Source actor ego/NPC role changed across prefix')
            seen_roles[b['id']]=b['ego']
            if 'speed_mps' in a and abs(_num(a['speed_mps']) - b['speed_mps']) > 1e-5:
                raise ValueError('Native speed does not match native velocity')
            actors.append(b)
        if len({a['id'] for a in actors}) != len(actors) or sum(a['ego'] for a in actors) != 1:
            raise ValueError('Unique source actors and one native ego required')
        current_ego=next(a['id'] for a in actors if a['ego'])
        if ego_id is None:ego_id=current_ego
        elif current_ego!=ego_id:raise ValueError('Native ego identity changed across prefix')
        out.append(dict(state_index=f['state_index'], time_s=t, actors=actors))
    if abs(out[-1]['time_s'] - now) > 1e-6:
        raise ValueError('Last prefix frame must be the declared present')
    return out


def _history_for(history, actor_id, window):
    now = history[-1]['time_s']
    rows = []
    for f in reversed(history):
        a = next((a for a in f['actors'] if a['id'] == actor_id), None)
        if a is None:
            break
        rows.append((f['time_s'], a))
        if now - f['time_s'] >= window - 1e-6:
            break
    return list(reversed(rows))


def _fit_motion(history, actor_id, window):
    rows = _history_for(history, actor_id, window)
    if len(rows) < 2 or rows[-1][0] - rows[0][0] < window - 1e-6:
        return None
    dt = rows[-1][0] - rows[0][0]
    body_change = sum(_angle(rows[i][1]['heading'] - rows[i - 1][1]['heading']) for i in range(1, len(rows)))
    velocity_angles = [math.atan2(a['vy'], a['vx']) for _, a in rows]
    velocity_change = sum(_angle(velocity_angles[i] - velocity_angles[i - 1]) for i in range(1, len(rows)))
    all_moving = all(a['speed_mps'] >= .5 for _, a in rows)
    return dict(acceleration=(rows[-1][1]['speed_mps'] - rows[0][1]['speed_mps']) / dt,
                velocity_turn_rate=velocity_change / dt if all_moving else body_change / dt,
                body_turn_rate=body_change / dt, history_start_s=rows[0][0], history_end_s=rows[-1][0],
                velocity_direction_fit_available=all_moving)


def _static_lanes(geometry):
    if geometry is None:
        return []
    if not isinstance(geometry, list):
        raise ValueError('Static geometry must be an explicit source-bound polyline list')
    lanes = []
    for i, g in enumerate(geometry):
        if not isinstance(g, dict) or set(g) - {'kind', 'points', 'polygon'}:
            raise ValueError('Only static kind/points/polygon fields are accepted')
        if 'LANE' not in str(g.get('kind', '')) or g.get('polygon') is True:
            continue
        points = [(_num(p[0]), _num(p[1])) for p in g.get('points', [])]
        clean = [p for j, p in enumerate(points) if j == 0 or math.dist(p, points[j - 1]) > 1e-8]
        if len(clean) > 1:
            lengths = [0.]
            for a, b in zip(clean, clean[1:]):
                lengths.append(lengths[-1] + math.dist(a, b))
            segment_heading=[math.atan2(b[1]-a[1],b[0]-a[0]) for a,b in zip(clean,clean[1:])]
            vertex_heading=[segment_heading[0]]
            for before,after in zip(segment_heading,segment_heading[1:]):
                vertex_heading.append(before+.5*_angle(after-before))
            vertex_heading.append(segment_heading[-1])
            turn_per_m=max(abs(_angle(vertex_heading[j+1]-vertex_heading[j]))/(lengths[j+1]-lengths[j]) for j in range(len(clean)-1))
            lanes.append(dict(source_geometry_index=i, points=clean, cumulative=lengths,
                              vertex_heading=vertex_heading,max_turn_per_m=turn_per_m,
                              bbox=(min(p[0] for p in clean),min(p[1] for p in clean),max(p[0] for p in clean),max(p[1] for p in clean))))
    return lanes


def _lane_match(actor, lane):
    points = lane['points'];best = None
    lowx,lowy,highx,highy=lane['bbox'];margin=P['lane_match_max_distance_m']
    if actor['x']<lowx-margin or actor['x']>highx+margin or actor['y']<lowy-margin or actor['y']>highy+margin:
        return None
    direction = math.atan2(actor['vy'], actor['vx']) if actor['speed_mps'] >= .5 else actor['heading']
    for j, (a, b) in enumerate(zip(points, points[1:])):
        dx, dy = b[0] - a[0], b[1] - a[1];length = math.hypot(dx, dy)
        f = max(0., min(1., ((actor['x'] - a[0]) * dx + (actor['y'] - a[1]) * dy) / length ** 2))
        x, y = a[0] + f * dx, a[1] + f * dy;heading = math.atan2(dy, dx)
        distance = math.hypot(actor['x'] - x, actor['y'] - y)
        angle = abs(_angle(direction - heading))
        if distance <= P['lane_match_max_distance_m'] and angle <= math.radians(P['lane_match_max_angle_deg']):
            smooth=lane['vertex_heading'][j]+f*_angle(lane['vertex_heading'][j+1]-lane['vertex_heading'][j])
            record = dict(distance=distance, angle=angle, s=lane['cumulative'][j] + f * length,
                          dx=actor['x'] - x, dy=actor['y'] - y, heading=smooth, lane=lane)
            if best is None or (distance, angle) < (best['distance'], best['angle']):
                best = record
    return best


def _lane_position(match, s):
    lane = match['lane'];lengths = lane['cumulative'];points = lane['points']
    if s > lengths[-1] + EPS:
        return None
    i = 0
    while i < len(points) - 2 and lengths[i + 1] < s:
        i += 1
    a, b = points[i], points[i + 1];f = (s - lengths[i]) / (lengths[i + 1] - lengths[i])
    h=lane['vertex_heading'][i]+f*_angle(lane['vertex_heading'][i+1]-lane['vertex_heading'][i]);turn = _angle(h - match['heading'])
    ox = match['dx'] * math.cos(turn) - match['dy'] * math.sin(turn)
    oy = match['dx'] * math.sin(turn) + match['dy'] * math.cos(turn)
    return a[0] + f * (b[0] - a[0]) + ox, a[1] + f * (b[1] - a[1]) + oy, h


def _hypotheses(history, actor, lanes):
    out = [dict(id='current_velocity', type='kinematic', acceleration=0., velocity_turn_rate=0., body_turn_rate=0.)]
    for w in P['history_windows_s']:
        fit = _fit_motion(history, actor['id'], w)
        if fit:
            out.append(dict(id='past_%.1fs_turn_acceleration' % w, type='kinematic', **fit))
    matches = [m for lane in lanes if (m := _lane_match(actor, lane)) is not None]
    matches.sort(key=lambda m: (m['distance'], m['angle'], m['lane']['source_geometry_index']))
    truncated = len(matches) > P['maximum_lane_hypotheses']
    for m in matches[:P['maximum_lane_hypotheses']]:
        out.append(dict(id='static_lane_%d' % m['lane']['source_geometry_index'], type='lane',
                        acceleration=0., match=m, body_offset=_angle(actor['heading'] - m['heading'])))
    history_ok = _fit_motion(history, actor['id'], P['minimum_history_s']) is not None
    return out, dict(history_complete=history_ok, lane_matches_found=len(matches), lane_set_truncated=truncated,
                     static_lane_hypotheses_used=min(len(matches), P['maximum_lane_hypotheses']))


def _travel(v, acceleration, t):
    if acceleration < 0 and t > v / -acceleration:
        t = v / -acceleration
    return v * t + .5 * acceleration * t * t


def _trajectory(actor, hyp, forced_acceleration=None):
    h = P['forecast_horizon_s'];step = P['forecast_sample_dt_s'];n = round(h / step)
    acc = hyp['acceleration'] if forced_acceleration is None else forced_acceleration
    speed = actor['speed_mps'];direction = math.atan2(actor['vy'], actor['vx']) if speed > EPS else actor['heading']
    out=[];x=actor['x'];y=actor['y'];previous_t=0.;complete=True
    for j in range(n + 1):
        t=j*step
        if hyp['type']=='lane':
            p=_lane_position(hyp['match'],hyp['match']['s']+_travel(speed,acc,t))
            if p is None:complete=False;break
            x,y,heading=p;body=heading+hyp['body_offset']
        else:
            # Midpoint integration of the declared turn/acceleration model.
            # Between-sample motion bounds below include this integration's
            # bounded displacement; this is not an actuator feasibility model.
            if j:
                middle=(previous_t+t)/2;travel=_travel(speed,acc,t)-_travel(speed,acc,previous_t)
                theta=direction+hyp['velocity_turn_rate']*middle
                x+=travel*math.cos(theta);y+=travel*math.sin(theta)
            body=actor['heading']+hyp['body_turn_rate']*t
        out.append(dict(actor,x=x,y=y,heading=body,speed_mps=max(0.,speed+acc*t),time_offset_s=t))
        previous_t=t
    maximum_speed=max((p['speed_mps'] for p in out),default=0.)
    radius=.5*math.hypot(actor['length'],actor['width'])
    if hyp['type']=='lane':
        # Centerline positions are continuous; body heading is interpolated
        # continuously between vertex tangent averages. Rotation of the
        # source lateral offset is included in the point-motion bound.
        offset=math.hypot(hyp['match']['dx'],hyp['match']['dy'])
        continuous_bound=maximum_speed*(1.+(radius+offset)*hyp['match']['lane']['max_turn_per_m'])
    else:
        continuous_bound=maximum_speed+radius*abs(hyp.get('body_turn_rate',0.))
    return dict(points=out,complete=complete,model=hyp['id'],max_body_point_speed_mps=continuous_bound,
                continuous_body_bound_available=True)


def _pair_evidence(ego_traj,actor_traj):
    pairs=list(zip(ego_traj['points'],actor_traj['points']))
    if not pairs:
        return dict(complete=False,sampled_overlap=False,certified_separated=False,min_sample_clearance_lower_bound_m=None,lower_clearance_bound_m=None)
    gaps=[];overlap=[]
    for e,a in pairs:
        # Center-distance minus circumscribed radii is a conservative cheap
        # lower bound; exact polygon distance is needed only near bodies.
        bound=math.hypot(e['x']-a['x'],e['y']-a['y'])-.5*(math.hypot(e['length'],e['width'])+math.hypot(a['length'],a['width']))
        if bound>2.:
            gaps.append(bound);overlap.append(False)
        else:
            gaps.append(_distance(e,a));overlap.append(_signed_sat_gap(e,a)<=EPS)
    complete=ego_traj['complete'] and actor_traj['complete'] and len(pairs)==round(P['forecast_horizon_s']/P['forecast_sample_dt_s'])+1
    bound_available=ego_traj['continuous_body_bound_available'] and actor_traj['continuous_body_bound_available']
    margin=.5*P['forecast_sample_dt_s']*(ego_traj['max_body_point_speed_mps']+actor_traj['max_body_point_speed_mps'])
    lower=min(gaps)-margin if complete and bound_available else None
    first=next((p[0]['time_offset_s'] for p,v in zip(pairs,overlap) if v),None)
    return dict(complete=complete,sampled_overlap=any(overlap),certified_separated=bool(lower is not None and lower>EPS),
                min_sample_clearance_lower_bound_m=min(gaps),lower_clearance_bound_m=lower,first_sampled_overlap_offset_s=first,
                between_sample_certificate_available=bound_available)


def _aggregate(pairs):
    return dict(pair_count=len(pairs),all_complete=bool(pairs) and all(p['complete'] for p in pairs),
                any_sampled_overlap=any(p['sampled_overlap'] for p in pairs),
                every_pair_sampled_overlap=bool(pairs) and all(p['sampled_overlap'] for p in pairs),
                all_pairs_certified_separated=bool(pairs) and all(p['certified_separated'] for p in pairs),
                min_sample_clearance_lower_bound_m=min((p['min_sample_clearance_lower_bound_m'] for p in pairs if p['min_sample_clearance_lower_bound_m'] is not None),default=None),
                min_clearance_lower_bound_m=min((p['lower_clearance_bound_m'] for p in pairs if p['lower_clearance_bound_m'] is not None),default=None),
                certificate_incomplete=any(not p.get('between_sample_certificate_available',False) for p in pairs))


def _reach(actor,hypotheses,*,ego_actions=False):
    choices=[]
    for h in hypotheses:
        accelerations=[h['acceleration']]
        if ego_actions:
            accelerations += [a for a in P['actions_acceleration_mps2'].values() if a is not None]
        travel=max(_travel(actor['speed_mps'],a,P['forecast_horizon_s']) for a in accelerations)
        # Carrying the observed lateral offset around a curved centerline
        # can move the center by at most twice its offset magnitude.
        # Full match-distance bound covers omitted lane matches, not only
        # the nearest retained lane in the fixed computational cap.
        offset=2.*P['lane_match_max_distance_m'] if h['type']=='lane' else 0.
        choices.append(travel+offset)
    return max(choices,default=0.)


def evaluate_prefix(history, static_geometry=None, *, current_time_s):
    """Evaluate a physical prefix. Extra fields and future data are rejected."""
    history=_validate(history,current_time_s)
    return _evaluate(history,_static_lanes(static_geometry))


def _evaluate(history,lanes):
    frame=history[-1];now=frame['time_s'];ego=next(a for a in frame['actors'] if a['ego'])
    ego_h,ego_support=_hypotheses(history,ego,lanes)
    ego_nominal=[_trajectory(ego,h) for h in ego_h]
    actors=[a for a in frame['actors'] if not a['ego']]
    actor_cache={};relevant_actors=[];far_certificates=[];candidates=[];uncertain_context=[]
    all_present_motion_support_complete=ego_support['history_complete'] and not ego_support['lane_set_truncated']
    for actor in actors:
        gap=_distance(ego,actor)
        past=_history_for(history,actor['id'],P['minimum_history_s'])
        previous_ego=None;previous_actor=None
        if past and now-past[0][0]>=P['minimum_history_s']-1e-6:
            previous_actor=past[0][1]
            previous_ego=next((a for f in history if abs(f['time_s']-past[0][0])<1e-6 for a in f['actors'] if a['ego']),None)
        closing=(_distance(previous_ego,previous_actor)-gap)/(now-past[0][0]) if previous_ego else None
        # A center reachability screen only skips pairs that cannot enter the
        # declared horizon with current/observed speed and acceleration bounds.
        ah,asupport=_hypotheses(history,actor,lanes)
        all_present_motion_support_complete &= asupport['history_complete'] and not asupport['lane_set_truncated']
        actor_trajs=[_trajectory(actor,h) for h in ah]
        radius=.5*(math.hypot(ego['length'],ego['width'])+math.hypot(actor['length'],actor['width']))
        ego_reach=_reach(ego,ego_h,ego_actions=True);actor_reach=_reach(actor,ah)
        reach_clearance=math.hypot(ego['x']-actor['x'],ego['y']-actor['y'])-radius-ego_reach-actor_reach
        if gap>P['observed_near_gap_m'] and reach_clearance>EPS:
            far_certificates.append(dict(actor_id=actor['id'],all_declared_actions_reachability_clearance_lower_bound_m=reach_clearance))
            continue
        actor_cache[actor['id']]=(ah,asupport,actor_trajs);relevant_actors.append(actor['id'])
        pair_rows=[]
        for e in ego_nominal:
            for a in actor_trajs:
                pair_rows.append(dict(ego_hypothesis=e['model'],actor_hypothesis=a['model'],**_pair_evidence(e,a)))
        aggregate=_aggregate(pair_rows)
        observed_near=gap<=P['observed_near_gap_m']+EPS
        sampled_overlap=aggregate['any_sampled_overlap']
        unresolved_between_samples=any(p['complete'] and not p['sampled_overlap'] and not p['certified_separated'] for p in pair_rows)
        hypothesis_set_truncated=ego_support['lane_set_truncated'] or asupport['lane_set_truncated']
        incomplete_hypothesis=not aggregate['all_complete'] or hypothesis_set_truncated
        potential_motion_interaction=sampled_overlap or unresolved_between_samples or hypothesis_set_truncated
        if not observed_near and not potential_motion_interaction:
            if incomplete_hypothesis:
                uncertain_context.append(dict(actor_id=actor['id'],observed_gap_m=gap,
                    reason='Incomplete close hypothesis without observed near-distance or sampled/potential overlap; retained as uncertainty, not an interaction event.',
                    nominal=aggregate))
            continue
        actions={}
        for name,acc in P['actions_acceleration_mps2'].items():
            action_ego=ego_nominal if acc is None else [_trajectory(ego,h,acc) for h in ego_h]
            local=[_pair_evidence(e,a) for e in action_ego for a in actor_trajs]
            actions[name]=_aggregate(local)
        complete=ego_support['history_complete'] and asupport['history_complete'] and not ego_support['lane_set_truncated'] and not asupport['lane_set_truncated'] and aggregate['all_complete']
        nominal_unsafe=aggregate['every_pair_sampled_overlap']
        alternative_clear=[name for name,a in actions.items() if complete and name!='continue_observed_motion' and a['all_pairs_certified_separated']]
        if not complete:state='candidate_with_incomplete_motion_or_lane_hypotheses'
        elif aggregate['all_pairs_certified_separated'] and observed_near:state='observed_near_but_declared_forecasts_separated'
        elif aggregate['all_pairs_certified_separated']:state='declared_forecasts_separated'
        else:state='forecast_or_action_family_disagreement'
        reasons=[]
        if observed_near:reasons.append('observed_near')
        if sampled_overlap:reasons.append('sampled_forecast_overlap')
        if unresolved_between_samples:reasons.append('unresolved_between_samples_not_confirmed_overlap')
        if incomplete_hypothesis:reasons.append('incomplete_forecast_hypothesis_not_confirmed_overlap')
        if hypothesis_set_truncated:reasons.append('hypothesis_set_truncated_unresolved_not_confirmed_overlap')
        candidates.append(dict(actor_id=actor['id'],observed_gap_m=gap,observed_obb_overlap=_signed_sat_gap(ego,actor)<=EPS,
            observed_closing_mps=closing,observed_near=observed_near,potential_motion_interaction=potential_motion_interaction,
            sampled_forecast_overlap=sampled_overlap,unresolved_between_samples=unresolved_between_samples,
            incomplete_forecast_hypothesis=incomplete_hypothesis,hypothesis_set_truncated=hypothesis_set_truncated,candidate_reasons=reasons,
            state=state,model_conditional_action_need=False,ability_defect_admissible=False,
            nominal=aggregate,nominal_pair_evidence=pair_rows,local_pair_actions=actions,
            locally_clear_alternatives=alternative_clear,local_need_prerequisites_complete=complete,
            all_nominal_pairs_sampled_overlap=nominal_unsafe,
            ego_motion_support=ego_support,actor_motion_support=asupport,
            limitations=['Finite uncalibrated motion/action hypotheses, not probability or response obligation.',
                         'A lane endpoint before the horizon remains incomplete; static lane continuations are hypotheses, not intent truth.',
                         'An observed near interaction is retained even when forecast/action scoring is unresolved.']))
    scene_actions={}
    scene_support_complete=all_present_motion_support_complete
    for aid in relevant_actors:
        _,support,_=actor_cache[aid]
        scene_support_complete &= support['history_complete'] and not support['lane_set_truncated']
    if candidates:
        for name,acc in P['actions_acceleration_mps2'].items():
            action_ego=ego_nominal if acc is None else [_trajectory(ego,h,acc) for h in ego_h]
            all_pairs=[];per_actor={}
            for aid in relevant_actors:
                actor_trajs=actor_cache[aid][2]
                local=[_pair_evidence(e,a) for e in action_ego for a in actor_trajs]
                per_actor[aid]=_aggregate(local);all_pairs.extend(local)
            subset=_aggregate(all_pairs)
            retained_clear=subset['all_pairs_certified_separated']
            subset['retained_subset_pairs_certified_separated']=retained_clear
            subset['all_pairs_certified_separated']=bool(retained_clear and subset['all_complete'] and scene_support_complete)
            scene_actions[name]=dict(subset,per_actor=per_actor,
                full_present_actor_motion_support_complete=bool(scene_support_complete),
                far_actor_reachability_certificates=far_certificates,
                scope='All present actors: finite hypotheses for relevant actors plus conservative reachability separation for far actors. Not legal or actuator feasibility.')
        safe_scene_actions=[name for name,a in scene_actions.items() if scene_support_complete and name!='continue_observed_motion' and a['all_pairs_certified_separated']]
        for c in candidates:
            c['scene_clear_alternatives']=safe_scene_actions
            c['model_conditional_action_need']=bool(scene_support_complete and c['local_need_prerequisites_complete'] and c['all_nominal_pairs_sampled_overlap'] and safe_scene_actions)
            if c['model_conditional_action_need']:c['state']='model_conditional_action_need'
    return dict(schema='behavior_diagnostics.v6.prefix_event_frame.v1',state_index=frame['state_index'],time_s=now,
                present_actor_ids=[a['id'] for a in actors],candidates=candidates,
                scene_actions=scene_actions,scene_motion_support_complete=bool(scene_support_complete),
                far_actor_reachability_certificates=far_certificates,
                unresolved_hypothesis_context=uncertain_context,
                ability_defect_admissible=False,archived_outcomes_used=False,future_frames_used=False)


def stream_episode(physical_frames, static_geometry=None, *, evaluation_start_s=2.2):
    """Sequentially evaluate prefixes; future rows never reach _evaluate.

    The caller must explicitly strip scene packets down to physical_frames and
    static_geometry. Original metrics/outcomes are not accepted by this API.
    """
    lanes=_static_lanes(static_geometry);history=[];results=[];open_events={};events=[]
    def runs(indices):
        out=[]
        for i in indices:
            if out and i==out[-1]['last_state_index']+1:
                out[-1]['last_state_index']=i;out[-1]['end_s']=i*P['native_dt_s'];out[-1]['native_sample_count']+=1
            else:out.append(dict(first_state_index=i,last_state_index=i,start_s=i*P['native_dt_s'],end_s=i*P['native_dt_s'],native_sample_count=1))
        return out
    def close(actor_id,reason):
        e=open_events.pop(actor_id);e['termination']=reason
        e['active_runs']=runs(e['active_state_indices']);e['observed_near_runs']=runs(e['observed_near_state_indices'])
        e['model_conditional_need_runs']=runs(e['model_conditional_need_state_indices'])
        e['span_is_not_continuous_support']=True
        e['supported_adjacent_native_interval_count']=sum(b==a+1 for a,b in zip(e['active_state_indices'],e['active_state_indices'][1:]))
        events.append(e)
    max_history=max(P['history_windows_s'])+P['native_dt_s']
    for physical in physical_frames:
        # Validation receives only the prefix accumulated so far.
        if history:
            proposed=[history[-1],physical]
        else:proposed=[physical]
        valid=_validate(proposed,physical['time_s'])[-1]
        history.append(valid)
        history=[f for f in history if f['time_s']>=valid['time_s']-max_history-1e-6]
        if valid['time_s']<evaluation_start_s-1e-6:continue
        row=_evaluate(history,lanes);results.append(row)
        present=set(row['present_actor_ids']);active=set()
        for c in row['candidates']:
            aid=c['actor_id'];active.add(aid)
            if aid not in open_events:
                open_events[aid]=dict(actor_id=aid,start_s=row['time_s'],end_s=row['time_s'],
                     first_state_index=row['state_index'],last_state_index=row['state_index'],minimum_observed_gap_m=c['observed_gap_m'],
                     observed_near_frames=0,model_conditional_need_frames=0,candidate_frames=0,states=[],
                     active_state_indices=[],inactive_grace_state_indices=[],observed_near_state_indices=[],model_conditional_need_state_indices=[])
            e=open_events[aid];e['end_s']=row['time_s'];e['last_state_index']=row['state_index'];e['minimum_observed_gap_m']=min(e['minimum_observed_gap_m'],c['observed_gap_m'])
            e['observed_near_frames']+=int(c['observed_near']);e['model_conditional_need_frames']+=int(c['model_conditional_action_need']);e['candidate_frames']+=1
            e['active_state_indices'].append(row['state_index'])
            if c['observed_near']:e['observed_near_state_indices'].append(row['state_index'])
            if c['model_conditional_action_need']:e['model_conditional_need_state_indices'].append(row['state_index'])
            if c['state'] not in e['states']:e['states'].append(c['state'])
        for aid in list(open_events):
            if aid not in present:close(aid,'actor_observation_lost')
            elif aid not in active:
                open_events[aid]['inactive_grace_state_indices'].append(row['state_index'])
                if row['time_s']-open_events[aid]['end_s']>P['candidate_release_grace_s']-1e-6:close(aid,'candidate_evidence_released')
    for aid in list(open_events):close(aid,'actual_observation_ended')
    return dict(schema='behavior_diagnostics.v6.prefix_event_episode.v1',parameters=parameters(),source_manifest=source_manifest(),
                evaluation_start_s=evaluation_start_s,frame_evidence=results,events=sorted(events,key=lambda e:(e['start_s'],e['actor_id'])),
                new_simulations=0,archived_outcomes_used=False,future_frames_used=False,ability_defect_admissible=False)
