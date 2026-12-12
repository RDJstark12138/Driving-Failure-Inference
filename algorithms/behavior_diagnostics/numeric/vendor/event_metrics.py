"""Event-level descriptive timing/strength under the v5 motion-action model.

Global native state forecasts do not establish sensor visibility or internal
perception latency. Scores refer to an explicit finite action family and grid.
"""
import math
import numpy as np
from . import context_geometry as cg

PARAMETERS = dict(demand_sustain_s=.3, minimum_grid_brake_mps2=.25,
    response_brake_mps2=.05, response_sustain_s=.3, minimum_onset_speed_mps=.5,
    effective_response_min_brake_mps2=.05,
    deadline_step_s=.1, deadline_guard_s=.2, late_excess_scale_s=1.,
    strength_window_after_response_s=3., release_fraction=.5,
    release_min_drop_mps2=.05, release_relative_drop_fraction=.5, release_sustain_s=.3, release_scale_s=1.5,
    steering_heading_rad=math.radians(5), steering_lateral_m=.3)

def angle(a,b):
    return abs(math.atan2(math.sin(a-b),math.cos(a-b)))

def first_run(mask,n):
    count=0
    for i,value in enumerate(mask):
        count=count+1 if value else 0
        if count>=n:return i-n+1
    return None

def aggregate(events,empty_reason):
    if not events:
        return dict(severity=None,valid=False,severity_lower=None,severity_upper=None,
                    raw_event_censored=False,event_count=0,events=[],reason=empty_reason)
    known=all(e.get('valid') for e in events)
    bounded=all(e.get('severity_lower') is not None and e.get('severity_upper') is not None for e in events)
    return dict(severity=math.fsum(e['severity'] for e in events)/len(events) if known else None,
        valid=known,severity_lower=math.fsum(e['severity_lower'] for e in events)/len(events) if bounded else None,
        severity_upper=math.fsum(e['severity_upper'] for e in events)/len(events) if bounded else None,
        raw_event_censored=any(e.get('raw_event_censored',False) for e in events),
        event_count=len(events),point_event_count=sum(bool(e.get('valid')) for e in events),
        events=events,reason='identified_event_mean' if known else 'partially_identified_event_set')

def point(base,value,reason,**extra):
    value=float(value)
    if not 0<=value<=1:raise ValueError('normalized point outside0..1')
    return dict(base,severity=value,valid=True,severity_lower=value,severity_upper=value,reason=reason,**extra)

def unknown(base,reason,lower=None,upper=None,**extra):
    return dict(base,severity=None,valid=False,severity_lower=lower,severity_upper=upper,reason=reason,**extra)

def onset_deadline(frame):
    """Existence of a safe tested brake after each tested coasting delay.

    A safe witness establishes grid feasibility at that delay; no monotonicity
    in braking strength or onset time is assumed.12m/s² is a calculator cap,
    not a certified actuator capability. The0.2s guard exceeds time-grid steps.
    """
    ego=frame['ego'];actors=frame['actors'];h=cg.DEFAULT_PARAMETERS['horizon_s']
    zero=cg.action_scene(ego,actors,0,h,diagnostics=False)
    first=min((a['first_contact_s'] for a in zero['actors'] if a['collision_event']),default=None)
    if first is None:return dict(valid=False,reason='onset_has_no_continuation_conflict',safe_onsets_s=[])
    brakes=[12.]+[i*.25 for i in range(1,48)]
    evidence=[]
    for tick in range(round(h/PARAMETERS['deadline_step_s'])+1):
        delay=tick*PARAMETERS['deadline_step_s'];tested=[];witness=None
        if delay>=first-1e-9:
            evidence.append(dict(delay_s=delay,feasible=False,reason='coasting_contacts_before_brake',tested_brakes_mps2=[]));continue
        for brake in brakes:
            trial=cg.action_scene(ego,actors,brake,h,reaction_delay_s=delay,diagnostics=False)
            tested.append(brake)
            if trial['collision_free']:witness=brake;break
        evidence.append(dict(delay_s=delay,feasible=witness is not None,witness_brake_mps2=witness,
                             tested_brakes_mps2=tested,complete_brake_grid=witness is None))
    safe=[r['delay_s'] for r in evidence if r['feasible']]
    return dict(valid=bool(safe),latest_grid_safe_start_s=max(safe) if safe else None,
        safe_onsets_s=safe,delay_grid_step_s=PARAMETERS['deadline_step_s'],
        late_guard_s=PARAMETERS['deadline_guard_s'],brake_cap_mps2=12.,
        first_coasting_contact_s=first,onset_action_evidence=evidence,
        scope='Frozen current-state forecast and tested brake family; not a visibility or legal-action deadline')

def build_trace(episode):
    frames=episode['frames'];by={round(f['time_s'],7):f for f in frames}
    start,end=episode['observation_start_s'],episode['observation_end_s'];contact=episode.get('first_collision_time_s')
    rows=[]
    for frame in frames:
        t=frame['time_s']
        if t<start-1e-8 or t>end+1e-8 or (contact is not None and t>=contact-1e-8):continue
        past=by.get(round(t-.3,7));ctx=cg.evaluate_frame(frame,past)
        actual=max(0.,(past['ego']['speed_mps']-frame['ego']['speed_mps'])/.3) if past else None
        critical=[a for a in ctx['actors'] if a['actor_id'] in ctx['zero_action_conflicting_actor_ids']]
        history=bool(past) and all(a['heading_history_status']=='observed_exact_window' for a in critical)
        supported=ctx['supported'] and history
        safe_actual=None;actor_safe={}
        if supported and actual is not None and ctx['zero_action_conflict']:
            action=cg.action_scene(frame['ego'],frame['actors'],actual,diagnostics=False)
            safe_actual=action['collision_free'];actor_safe={a['actor_id']:not a['collision_event'] for a in action['actors']}
        requirements={}
        for actor in ctx['actors']:
            aid=actor['actor_id'];conflict=actor['zero_action']['collision_event']
            safe=[a['deceleration_mps2'] for a in ctx['candidate_action_conflicts'] if aid not in a['conflicting_actor_ids']]
            tested=ctx['tested_brake_grid_mps2']
            tail=bool(ctx['safe_brake_grid_complete'] and safe and safe[-1]==tested[-1]
                      and safe==tested[tested.index(safe[0]):])
            known=supported and (not conflict or tail)
            requirements[aid]=dict(required_mps2=(safe[0] if safe else None) if known else None,
                scalar_requirement_valid=known,safe_brake_grid_mps2=safe,
                evaluated_grid_is_upper_tail=tail,zero_action_conflict=conflict)
        rows.append(dict(time_s=t,frame=frame,context=ctx,supported=supported,
                         actual_brake_mps2=actual,actual_brake_action_safe=safe_actual,
                         actor_requirements=requirements,actual_brake_actor_safe=actor_safe))
    return rows

def event_windows(rows,dt):
    n=round(PARAMETERS['demand_sustain_s']/dt)
    ids=sorted({aid for r in rows for aid in r['context']['zero_action_conflicting_actor_ids']})
    events=[]
    for aid in ids:
        def onset_ok(r):
            c=r['context'];b=c['minimum_safe_grid_brake_mps2']
            return r['supported'] and c['braking_feasible_hazard'] and b is not None and b>=PARAMETERS['minimum_grid_brake_mps2'] and aid in c['zero_action_conflicting_actor_ids']
        i=0
        while i<len(rows):
            initial=set(rows[i]['context']['zero_action_conflicting_actor_ids'])
            if i+n>len(rows) or not onset_ok(rows[i]) or not all(
                r['supported'] and aid in r['context']['zero_action_conflicting_actor_ids']
                and set(r['context']['zero_action_conflicting_actor_ids']).issubset(initial)
                for r in rows[i:i+n]):i+=1;continue
            a=i;j=i+n;clear=0;termination='observation_ended'
            while j<len(rows):
                r=rows[j]
                if not r['supported']:
                    termination='motion_or_history_support_lost';break
                if not set(r['context']['zero_action_conflicting_actor_ids']).issubset(initial):
                    termination='new_joint_constraint_entered';break
                observed={x['actor_id'] for x in r['context']['actors']}
                if aid not in observed:termination='actor_observation_lost';break
                clear=clear+1 if aid not in r['context']['zero_action_conflicting_actor_ids'] else 0
                j+=1
                if clear>=n:termination='predicted_conflict_cleared';break
            previous=rows[max(0,a-n):a]
            known_clear=[r['supported'] and (
                aid not in r['context']['zero_action_conflicting_actor_ids'] or
                (r['context']['braking_feasible_hazard'] and r['context']['minimum_safe_grid_brake_mps2'] is not None
                 and r['context']['minimum_safe_grid_brake_mps2']<PARAMETERS['minimum_grid_brake_mps2'])) for r in previous]
            events.append(dict(actor_id=aid,start_index=a,end_index=j,termination=termination,
                               onset_left_truncated=len(previous)<n or not all(known_clear)))
            i=max(j,a+n)
    return sorted(events,key=lambda e:(rows[e['start_index']]['time_s'],e['actor_id']))

def steering_resolution(row,onset,actor_id):
    """Observable lateral change plus conflict removal; never internal intent."""
    if not row['supported'] or row['context']['zero_action_conflict']:return False
    e=row['frame']['ego'];origin=onset['frame']['ego']
    speed=origin['speed_mps']
    if speed<.5:return False
    u=(origin['vx']/speed,origin['vy']/speed);v=(-u[1],u[0])
    dx,dy=e['x']-origin['x'],e['y']-origin['y'];along=dx*u[0]+dy*u[1];lateral=dx*v[0]+dy*v[1]
    if angle(e['heading'],origin['heading'])<PARAMETERS['steering_heading_rad'] and abs(lateral)<PARAMETERS['steering_lateral_m']:return False
    actor=next((a for a in row['frame']['actors'] if a['id']==actor_id),None)
    if actor is None:return False
    virtual=dict(e,x=origin['x']+along*u[0],y=origin['y']+along*u[1])
    return cg.action_pair(virtual,actor,0,velocity_direction_override=u,diagnostics=False)['collision_event']

def observed_brake_witness(onset,response_row,delay):
    frame=onset['frame']
    trial=cg.action_scene(frame['ego'],frame['actors'],response_row['actual_brake_mps2'],
                          reaction_delay_s=delay,diagnostics=False)
    return dict(collision_free=trial['collision_free'],conflicting_actor_ids=trial['conflicting_actor_ids'],
                evaluated_brake_mps2=response_row['actual_brake_mps2'],evaluated_delay_s=delay,
                scope='Exact continuous geometry for the observed magnitude/onset in the frozen initial forecast; not actual counterfactual ground truth')

def score_rows(rows,dt=.1,deadline_function=onset_deadline,steering_function=steering_resolution,
               witness_function=observed_brake_witness):
    delay_events=[];force_events=[];release_events=[]
    n=round(PARAMETERS['response_sustain_s']/dt)
    for window in event_windows(rows,dt):
        a,b=window['start_index'],window['end_index'];seq=rows[a:b]
        if not seq:continue
        onset=seq[0];aid=window['actor_id'];t0=onset['time_s']
        actor=next(x for x in onset['context']['actors'] if x['actor_id']==aid)
        base=dict(actor_id=aid,interaction_type=actor['interaction_type'],start_s=t0,end_s=seq[-1]['time_s'],
                  termination=window['termination'],raw_event_censored=False,
                  support_window_censored=window['termination']!='predicted_conflict_cleared',
                  scope='Global-state local counterfactual motion model; not internal perception latency',
                  onset_left_truncated=window['onset_left_truncated'],
                  response_clock='Elapsed time from the first supported predicted-risk snapshot, not a proven true physical/visible event onset',
                  associated_actor_ids_at_onset=onset['context']['zero_action_conflicting_actor_ids'],
                  constraint_scope='All observed actors jointly constrain action feasibility; focus actor is not necessarily the sole cause')
        deadline=deadline_function(onset['frame']);base['deadline']=deadline
        # Initiation and effectiveness are separate: an observable weak brake
        # is a response even if it is not sufficient. Strength is scored below.
        brake=[r['actual_brake_mps2'] is not None and r['actual_brake_mps2']>=PARAMETERS['response_brake_mps2'] for r in seq]
        # A braking initiation followed by remaining stopped continues its response.
        for j in range(1,len(brake)):
            if brake[j-1] and seq[j]['frame']['ego']['speed_mps']<.5:brake[j]=True
        bi=first_run(brake,n)
        steer=[steering_function(r,onset,aid) for r in seq];si=first_run(steer,n)
        response=min([j for j in [bi,si] if j is not None],default=None)
        mode='braking' if response is not None and bi==response else 'lateral_conflict_resolution' if response is not None else None
        if onset['frame']['ego']['speed_mps']<PARAMETERS['minimum_onset_speed_mps']:
            delay_events.append(unknown(base,'onset_already_near_stopped'))
        elif not deadline.get('valid'):
            delay_events.append(unknown(base,'no_verified_safe_onset_on_action_grid'))
        elif response is not None:
            raw=seq[response]['time_s']-t0
            more=dict(response_s=seq[response]['time_s'],raw_delay_s=raw,response_mode=mode,
                      response_detector='Native past0.3s deceleration>=0.05m/s2 sustained0.3s; initiation is not adequacy',
                      response_action_globally_clear=seq[response]['actual_brake_action_safe'])
            if mode!='braking':
                delay_events.append(unknown(base,'lateral_response_outside_braking_deadline_family',**more))
            elif seq[response]['actual_brake_mps2']>cg.DEFAULT_PARAMETERS['max_brake_mps2']:
                delay_events.append(unknown(base,'observed_brake_exceeds_reference_action_cap',**more))
            else:
                witness=witness_function(onset,seq[response],raw)
                excess=max(0.,raw-deadline['latest_grid_safe_start_s']-PARAMETERS['deadline_guard_s'])
                value=0. if witness['collision_free'] else min(1.,excess/PARAMETERS['late_excess_scale_s'])
                delay_events.append(point(base,value,'exact_observed_action_is_a_safe_forecast_witness' if witness['collision_free'] else 'response_relative_to_frozen_brake_onset_grid',
                    late_excess_s=0. if witness['collision_free'] else excess,observed_action_forecast_witness=witness,
                    zero_score_does_not_certify_actual_safety=True,**more))
        elif window['termination']=='predicted_conflict_cleared':
            delay_events.append(unknown(base,'forecast_cleared_without_observed_ego_response',raw_event_censored=True,observed_unresponded_s=seq[-1]['time_s']-t0))
        else:
            lower=max(0.,seq[-1]['time_s']-t0-deadline['latest_grid_safe_start_s']-PARAMETERS['deadline_guard_s'])
            aggregate_score=min(1.,lower/PARAMETERS['late_excess_scale_s'])
            if aggregate_score==1:delay_events.append(point(base,1.,'no_response_past_grid_deadline_and_saturation',raw_event_censored=True,late_excess_lower_s=lower))
            else:delay_events.append(unknown(base,'response_right_censored',aggregate_score,1.,raw_event_censored=True,late_excess_lower_s=lower))

        # Strength has its own clock after a sustained braking response, avoiding
        # charging the pre-response waiting period to two axes.
        if bi is not None:
            response_t=seq[bi]['time_s'];end_t=response_t+PARAMETERS['strength_window_after_response_s']
            part=[r for r in seq[bi:] if r['time_s']<=end_t+1e-8]
            complete=window['termination']=='predicted_conflict_cleared' or (part and part[-1]['time_s']>=end_t-dt-1e-8)
            demand=[];deficit=[];supported=[]
            for r in part:
                c=r['context'];local=r['actor_requirements'][aid];q=local['required_mps2']
                if aid not in c['zero_action_conflicting_actor_ids']:
                    q=0.;ok=r['supported']
                else:
                    ok=r['supported'] and local['scalar_requirement_valid'] and q is not None
                    if ok and r['actual_brake_actor_safe'].get(aid) is False and r['actual_brake_mps2']>=q:
                        # Evaluated grid ordering cannot certify a stronger
                        # actual action. A rear/crossing conflict can make
                        # greater braking unsafe; this is not a weak-brake0.
                        ok=False
                supported.append(ok)
                if ok:
                    demand.append(q*dt)
                    # Exact evaluation of the actual braking value prevents
                    # grid rounding from labeling an already-clear action weak.
                    deficit.append(0. if r['actual_brake_actor_safe'].get(aid) is True else max(0.,q-r['actual_brake_mps2'])*dt)
            den=math.fsum(demand);num=math.fsum(deficit)
            extra=dict(response_s=response_t,observed_required_mps=den,observed_deficit_mps=num,
                       modeled_grid_step_mps2=.25,window_complete=bool(complete),known_frames=sum(supported),window_frames=len(part),
                       requirement_scope='focus actor action grid and exact actual-action safety; not another actor global requirement')
            if complete and all(supported) and den>1e-9:
                force_events.append(point(base,num/den,'post_response_grid_relative_braking_deficit',**extra))
            else:force_events.append(unknown(base,'strength_window_or_scalar_action_order_unsupported',raw_event_censored=not bool(complete),**extra))

        sufficient=[]
        for r in seq:
            c=r['context'];local=r['actor_requirements'][aid];q=local['required_mps2']
            sufficient.append(bool(r['supported'] and local['scalar_requirement_valid'] and q is not None and q>=PARAMETERS['minimum_grid_brake_mps2']
                and r['actual_brake_mps2'] is not None and r['actual_brake_mps2']>=PARAMETERS['effective_response_min_brake_mps2']
                and r['actual_brake_actor_safe'].get(aid) is True))
        enough=first_run(sufficient,n);release=None
        if enough is not None:
            for j in range(enough+n,len(seq)-n+1):
                prior=math.fsum(r['actual_brake_mps2'] for r in seq[max(enough,j-n):j])/min(n,j-enough)
                flags=[]
                for r in seq[j:j+n]:
                    c=r['context'];local=r['actor_requirements'][aid];q=local['required_mps2'];act=r['actual_brake_mps2']
                    drop=max(PARAMETERS['release_min_drop_mps2'],PARAMETERS['release_relative_drop_fraction']*prior)
                    flags.append(r['supported'] and aid in c['zero_action_conflicting_actor_ids'] and local['scalar_requirement_valid'] and q is not None and q>=PARAMETERS['minimum_grid_brake_mps2']
                        and act is not None and act<.5*q and prior-act>=drop and r['actual_brake_actor_safe'].get(aid) is False)
                if all(flags):release=j;break
            if release is None:
                if window['termination']=='predicted_conflict_cleared':release_events.append(point(base,0.,'sufficient_braking_without_premature_release'))
                else:release_events.append(unknown(base,'release_absence_not_fully_observed',raw_event_censored=True))
            else:
                k=release;weak_frames=0;restored=0;cleared=0;done=False;resolution='observation_or_demand_support_ended'
                resolution_s=seq[-1]['time_s']
                while k<len(seq):
                    r=seq[k];c=r['context'];local=r['actor_requirements'][aid];q=local['required_mps2']
                    if not r['supported']:break
                    need=aid in c['zero_action_conflicting_actor_ids']
                    if need and (not local['scalar_requirement_valid'] or q is None):break
                    need=need and q>=PARAMETERS['minimum_grid_brake_mps2']
                    weak=need and r['actual_brake_actor_safe'].get(aid) is False and r['actual_brake_mps2']<.5*q
                    weak_frames+=bool(weak)
                    restored=restored+1 if need and r['actual_brake_actor_safe'].get(aid) is True else 0
                    cleared=cleared+1 if not need else 0
                    if restored>=n or cleared>=n:
                        done=True;resolution='sustained_safe_braking_restored' if restored>=n else 'sustained_demand_clearance'
                        resolution_s=seq[k-n+1]['time_s'];break
                    k+=1
                # Count only the observed weak-and-unsafe condition, rather than
                # charging subsequent restored braking to an earlier withdrawal.
                duration=weak_frames*dt;value=min(1.,duration/PARAMETERS['release_scale_s'])
                extra=dict(release_s=seq[release]['time_s'],early_duration_s=duration,
                           release_window_end_s=resolution_s,release_resolution=resolution,
                           release_selection='first_sustained_withdrawal_in_this_linked_hazard; full trace retained',
                           duration_definition='observed frames with continuing demand and weak unsafe brake until sustained restoration/clearance')
                if done or value==1:release_events.append(point(base,value,'braking_released_with_remaining_predicted_demand',raw_event_censored=not done,**extra))
                else:release_events.append(unknown(base,'remaining_demand_duration_censored',value,1.,raw_event_censored=True,**extra))
    return dict(response_delay=aggregate(delay_events,'no_supported_brake_feasible_risk_event'),
                braking_deficit=aggregate(force_events,'no_supported_post_braking_window'),
                premature_release=aggregate(release_events,'no_supported_prior_sufficient_braking'),
                trace=[dict(time_s=r['time_s'],supported=r['supported'],status=r['context']['status'],
                    actual_brake_mps2=r['actual_brake_mps2'],actual_brake_action_safe=r['actual_brake_action_safe'],
                    required_mps2=r['context']['required_mps2'],zero_action_conflicting_actor_ids=r['context']['zero_action_conflicting_actor_ids'],
                    scalar_requirement_valid=r['context']['scalar_requirement_valid'],braking_feasible_hazard=r['context']['braking_feasible_hazard'],
                    actor_requirements=r['actor_requirements'],actual_brake_actor_safe=r['actual_brake_actor_safe']) for r in rows])

def compute_event_metrics(episode):
    return score_rows(build_trace(episode),episode['dt'])
