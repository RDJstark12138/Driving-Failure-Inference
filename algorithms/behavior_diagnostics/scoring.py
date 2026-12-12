"""V6 finite-model evidence adapter for the original six public scores.

Candidate recall and aggregate_score support remain separate.  First-three arithmetic is
the byte-pinned E73 implementation; its former straight-motion inputs/deadline
are replaced by V6 prefix motion families and whole-scene action checks.
This is an explicitly model-conditional detector, never a fault certificate.
"""
import math
from .event_engine import prefix_events as E
from .numeric.vendor_loader import load_vendor

AXES = ('response_delay', 'braking_deficit', 'premature_release',
        'progress_recovery_delay', 'reference_path_deviation', 'control_reversal')
GRID = [i * .25 for i in range(1, 49)]
EPS = 1e-9


def public_score(metric):
    if metric.get('valid') is True:
        value, origin = metric['severity'], 'identified_model_conditional_strength'
    elif metric.get('severity_lower') is not None:
        value, origin = metric['severity_lower'], 'confirmed_observed_lower_strength'
    else:
        value, origin = 0., 'not_detected'
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError('Public aggregate_score outside 0..1')
    return (0. if value <= 1e-12 else float(value)), origin


def delayed_trajectory(actor, hyp, brake, delay):
    """Coast then brake, retaining exactly V6's declared turn/lane family."""
    if delay == 0:
        return E._trajectory(actor, hyp, -brake)
    speed = actor['speed_mps']
    direction = math.atan2(actor['vy'], actor['vx']) if speed > EPS else actor['heading']
    def travel(t):
        return speed * min(t, delay) + E._travel(speed, -brake, max(0., t-delay))
    points = []
    x, y, previous = actor['x'], actor['y'], 0.
    complete = True
    for tick in range(round(E.P['forecast_horizon_s']/E.P['forecast_sample_dt_s'])+1):
        t = tick * E.P['forecast_sample_dt_s']
        if hyp['type'] == 'lane':
            p = E._lane_position(hyp['match'], hyp['match']['s']+travel(t))
            if p is None:
                complete = False
                break
            x, y, heading = p
            body = heading+hyp['body_offset']
        else:
            if tick:
                heading = direction+hyp['velocity_turn_rate']*(previous+t)/2
                distance = travel(t)-travel(previous)
                x += distance*math.cos(heading)
                y += distance*math.sin(heading)
            body = actor['heading']+hyp['body_turn_rate']*t
        points.append(dict(actor, x=x, y=y, heading=body,
                           speed_mps=max(0., speed-brake*max(0., t-delay)), time_offset_s=t))
        previous = t
    maximum_speed = max((p['speed_mps'] for p in points), default=0.)
    radius = .5*math.hypot(actor['length'], actor['width'])
    if hyp['type'] == 'lane':
        offset = math.hypot(hyp['match']['dx'], hyp['match']['dy'])
        bound = maximum_speed*(1+(radius+offset)*hyp['match']['lane']['max_turn_per_m'])
    else:
        bound = maximum_speed+radius*abs(hyp.get('body_turn_rate', 0.))
    return dict(points=points, complete=complete, model=hyp['id'],
                max_body_point_speed_mps=bound, continuous_body_bound_available=True)


class ActionBank:
    def __init__(self, history, lanes, prefix):
        self.frame = history[-1]
        self.ego = next(a for a in self.frame['actors'] if a['ego'])
        self.ego_h, support = E._hypotheses(history, self.ego, lanes)
        self.support = support['history_complete'] and not support['lane_set_truncated']
        self.actors, self.far, self.cache = {}, {}, {}
        far_ids = {a['actor_id']: a for a in prefix['far_actor_reachability_certificates']}
        for a in self.frame['actors']:
            if a['ego']:
                continue
            ah, sup = E._hypotheses(history, a, lanes)
            self.support &= sup['history_complete'] and not sup['lane_set_truncated']
            if a['id'] in far_ids:
                self.far[a['id']] = far_ids[a['id']]
            else:
                self.actors[a['id']] = [E._trajectory(a, h) for h in ah]

    def assess(self, brake, delay=0.):
        key = (float(brake), float(delay))
        if key not in self.cache:
            ee = [delayed_trajectory(self.ego, h, brake, delay) for h in self.ego_h]
            per = {aid: E._aggregate([E._pair_evidence(e, a) for e in ee for a in aa])
                   for aid, aa in self.actors.items()}
            safe = bool(self.support and all(x['all_complete'] and x['all_pairs_certified_separated'] for x in per.values()))
            self.cache[key] = dict(collision_free=safe, per_actor=per,
                                  conflicting_actor_ids=[aid for aid, x in per.items() if not x['all_pairs_certified_separated']],
                                  far_actor_reachability_certificates=list(self.far.values()))
        return self.cache[key]

    def deadline(self):
        coast = self.assess(0.)
        # The earliest sampled intersection among the finite family limits the
        # tested coasting delay; no inference beyond the declared horizon.
        first = min((p['time_offset_s'] for aa in self.actors.values()
                     for e in [E._trajectory(self.ego, h, 0.) for h in self.ego_h]
                     for a in aa for p, q in zip(e['points'], a['points'])
                     if E._signed_sat_gap(p, q) <= EPS), default=None)
        if first is None:
            return dict(valid=False, reason='no_finite_family_coasting_intersection', safe_onsets_s=[])
        evidence = []
        for tick in range(round(E.P['forecast_horizon_s']/.1)+1):
            delay = tick*.1
            if delay >= first-EPS:
                evidence.append(dict(delay_s=delay, feasible=False, reason='a_declared_coasting_path_contacts_before_response'))
                continue
            tested, witness = [], None
            for b in [12.]+GRID[:-1]:
                tested.append(b)
                if self.assess(b, delay)['collision_free']:
                    witness = b
                    break
            evidence.append(dict(delay_s=delay, feasible=witness is not None,
                                 witness_brake_mps2=witness, tested_brakes_mps2=tested))
        safe = [r['delay_s'] for r in evidence if r['feasible']]
        return dict(valid=bool(safe), latest_grid_safe_start_s=max(safe) if safe else None,
                    safe_onsets_s=safe, onset_action_evidence=evidence, first_coasting_contact_s=first,
                    delay_grid_step_s=.1, late_guard_s=.2, brake_cap_mps2=12.,
                    scope='V6 finite kinematic/lane family and all present actors; calculator cap is not actuator or legal feasibility')


def first_three(physical, geometry, prefix, evaluation_start_s, end_s):
    core = load_vendor()
    lanes = E._static_lanes(geometry)
    by = {f['state_index']: f for f in physical}
    rows, banks = [], {}
    for fr in prefix['frame_evidence']:
        idx, t = fr['state_index'], fr['time_s']
        if t < evaluation_start_s-EPS or t > end_s+EPS:
            continue
        f = by[idx]
        e = next(a for a in f['actors'] if a['ego'])
        frame = dict(f, ego=e)
        prior = by.get(idx-3)
        pe = next((a for a in prior['actors'] if a['ego']), None) if prior else None
        actual = max(0., (pe['speed_mps']-e['speed_mps'])/.3) if pe else None
        acts = fr['scene_actions']
        coast = acts.get('coast')
        complete = bool(fr['scene_motion_support_complete'] and actual is not None
                        and (coast is None or coast['all_complete']))
        robust_ids = [c['actor_id'] for c in fr['candidates']
                      if complete and c['local_need_prerequisites_complete']
                      and c['local_pair_actions']['coast']['every_pair_sampled_overlap']]
        acceleration_clear = bool(acts.get('accelerate_1', {}).get('all_pairs_certified_separated'))
        supported = bool(complete and (coast is None or coast['all_pairs_certified_separated'] or robust_ids)
                         and not (robust_ids and acceleration_clear))
        observed_ids = [a['id'] for a in f['actors'] if not a['ego']]
        requirements = {aid: dict(required_mps2=0., scalar_requirement_valid=supported,
                                 safe_brake_grid_mps2=[], evaluated_grid_is_upper_tail=True,
                                 zero_action_conflict=False) for aid in observed_ids}
        actual_safe, per_actual, qscene = None, {}, None
        safe_scene = []
        if supported and robust_ids:
            history = [by[j] for j in range(max(min(by), idx-9), idx+1)]
            bank = ActionBank(history, lanes, fr)
            banks[idx] = bank
            trials = {b: bank.assess(b) for b in GRID}
            safe_scene = [b for b in GRID if trials[b]['collision_free']]
            qscene = safe_scene[0] if safe_scene else None
            trial_actual = bank.assess(actual)
            actual_safe = trial_actual['collision_free']
            per_actual = {aid: (trial_actual['per_actor'][aid]['all_pairs_certified_separated']
                               and trial_actual['per_actor'][aid]['all_complete'])
                          for aid in trial_actual['per_actor']}
            per_actual.update({aid: True for aid in bank.far})
            for aid in robust_ids:
                safe = [b for b in GRID if trials[b]['per_actor'][aid]['all_pairs_certified_separated']
                        and trials[b]['per_actor'][aid]['all_complete']]
                tail = bool(safe and safe == GRID[GRID.index(safe[0]):])
                requirements[aid] = dict(required_mps2=safe[0] if tail else None,
                    scalar_requirement_valid=tail, safe_brake_grid_mps2=safe,
                    evaluated_grid_is_upper_tail=tail, zero_action_conflict=True)
        status = ('v6_braking_specific_conditional_need' if supported and robust_ids else
                  'v6_supported_coasting_clear' if supported else
                  'v6_nonbraking_alternative_clear' if acceleration_clear and robust_ids else
                  'v6_motion_or_action_family_unresolved')
        ctx = dict(status=status, supported=supported, required_mps2=qscene,
                   scalar_requirement_valid=bool(qscene), minimum_safe_grid_brake_mps2=qscene,
                   braking_feasible_hazard=bool(robust_ids and safe_scene),
                   zero_action_conflict=bool(robust_ids), zero_action_conflicting_actor_ids=robust_ids,
                   actors=[dict(actor_id=aid, interaction_type='v6_prefix_actor_interaction') for aid in observed_ids])
        rows.append(dict(time_s=t, frame=frame, context=ctx, supported=supported,
                         actual_brake_mps2=actual, actual_brake_action_safe=actual_safe,
                         actor_requirements=requirements, actual_brake_actor_safe=per_actual))

    def deadline(frame):
        return banks[frame['state_index']].deadline()
    def witness(onset, response, delay):
        b = response['actual_brake_mps2']
        trial = banks[onset['frame']['state_index']].assess(b, delay)
        return dict(collision_free=trial['collision_free'], conflicting_actor_ids=trial['conflicting_actor_ids'],
                    evaluated_brake_mps2=b, evaluated_delay_s=delay,
                    scope='V6 finite-family whole-scene forecast witness, not reactive counterfactual truth')
    def lateral(row, onset, aid):
        if not row['supported'] or row['context']['zero_action_conflict']:
            return False
        e, origin = row['frame']['ego'], onset['frame']['ego']
        v = origin['speed_mps']
        if v < .5:
            return False
        lateral = (-(e['x']-origin['x'])*origin['vy']+(e['y']-origin['y'])*origin['vx'])/v
        # This only removes a response from the braking-specific deadline
        # family; it never asserts that steering caused the risk resolution.
        return abs(E._angle(e['heading']-origin['heading'])) >= math.radians(5) or abs(lateral) >= .3
    result = core.events.score_rows(rows, .1, deadline_function=deadline,
                                   steering_function=lateral, witness_function=witness)
    result['measurement_scope'] = 'V6 model-conditional braking descriptors; finite tested nonbraking alternative excludes a braking-specific claim'
    return result


def measure(episode, context, physical):
    core = load_vendor()
    geometry = ([{k:g[k] for k in ['kind','points'] if k in g} | {'polygon':bool(g.get('polygon',False))}
                 for g in context['geometry']] if context else [])
    end = episode['observation_end_s']
    if episode.get('first_collision_time_s') is not None:
        end = min(end, episode['first_collision_time_s']-.1)
    # Contact metadata is an observation cutoff only; no native outcome aggregate_score
    # or saved future sample reaches the prefix detector or action evaluator.
    prefix = E.stream_episode([f for f in physical if f['time_s'] <= end+EPS], geometry,
                              evaluation_start_s=episode['observation_start_s'])
    if context is None:
        first = {a:core.events.aggregate([], 'source_static_context_unavailable_for_v6_scoring') for a in AXES[:3]}
        first['trace'] = []
    else:
        first = first_three(physical, geometry, prefix, episode['observation_start_s'], end)
    old = core.longitudinal.recovery_metrics(episode, context)
    recovery = core.recovery.aggregate_recovery_events([core.recovery.recovery_event_score(e)
                                                       for e in old['progress_recovery_delay']['events']])
    recovery['coverage'] = old['progress_recovery_delay'].get('coverage', {})
    geo = core.geometry.compute_geometry_metrics(episode, context)
    metrics = {a:first[a] for a in AXES[:3]}
    metrics.update(progress_recovery_delay=recovery, reference_path_deviation=geo['path_following'], control_reversal=geo['action_repetition'])
    values = [public_score(metrics[a]) for a in AXES]
    return dict(schema='behavior_diagnostics.v6.six_conditional_scores.v1', axes=list(AXES),
                metrics=metrics, diagnostic_scores=[x[0] for x in values], score_origins=[x[1] for x in values],
                event_evidence=prefix, scoring_trace=first['trace'],
                post_axes_traces=dict(recovery=old.get('trace', {}), geometry=geo.get('trace', [])),
                first_contact_time_s=episode.get('first_collision_time_s'),
                capability_semantics_admitted=False, recommendation_release=False,
                new_simulations=0, target_outcomes_used=False, future_frames_used_in_prefix=False,
                last_three_formulas_unchanged=True, new_deadlock_or_creeping_axes=False)
