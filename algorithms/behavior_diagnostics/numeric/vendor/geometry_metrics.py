"""Continuous, conservative geometry/oscillation descriptors on verified old20 replays.

This module never reads target labels. Source hash authentication is the caller's
responsibility; this core checks the declared binding and coordinate contract.
Path output is explicitly reference-relative, not a legal/drivable-area oracle.
"""
from __future__ import annotations
import math
import numpy as np

VERSION = 'behavior_diagnostics_geometry_reference_and_cancellation_v3'
PARAMS = dict(
    corridor_half_width_m=0.75, heading_tolerance_rad=math.radians(15),
    path_lateral_scale_m=1.0, path_heading_scale_rad=math.radians(30),
    junction_radius_m=10.0, junction_angle_rad=math.radians(25),
    path_obstacle_radius_m=4.0, repetition_obstacle_radius_m=3.0,
    interaction_horizon_s=3.0, interaction_surface_margin_m=1.0,
    goal_remaining_m=5.0, minimum_path_length_m=5.0,
    minimum_repetition_duration_s=2.0, minimum_repetition_length_m=3.0,
    repetition_straight_curvature_per_m=0.025,
    repetition_speed_reversal_mps=0.4, repetition_lateral_reversal_m=0.25,
    repetition_speed_scale_mps=1.0, repetition_lateral_scale_m=0.5,
    repetition_minimum_reversals=2, repetition_lead_range_m=60.0,
    repetition_stop_split_mps=0.5, smoothing_window_frames=5,
)
EPS=1e-9


def angle_difference(a,b):
    return np.arctan2(np.sin(np.asarray(a)-np.asarray(b)),np.cos(np.asarray(a)-np.asarray(b)))


def _invalid(reason, **raw):
    return dict(valid=False, severity=None, reason=reason, raw=raw, events=[],
                version=VERSION, applicability='unknown', censored=False)


def _mean_filter(x, window):
    x=np.asarray(x,float)
    # Median removes isolated state noise but does not inflate the endpoints.
    h=window//2
    return np.array([np.median(x[max(0,i-h):min(len(x),i+h+1)]) for i in range(len(x))])


def _route(context):
    points=np.asarray(context.get('reference_route',context.get('route_polyline',[])),float)
    if points.ndim!=2 or points.shape[1]!=2 or len(points)<2 or not np.isfinite(points).all():
        raise ValueError('invalid_reference_route')
    points=points[np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-6]]
    if len(points)<2:raise ValueError('degenerate_reference_route')
    # Fixed 1 m route resampling creates a stable tangent and curvature field;
    # this is geometry preprocessing, never fitted to a model's driven path.
    seg=np.linalg.norm(np.diff(points,axis=0),axis=1);arc=np.r_[0,np.cumsum(seg)]
    query=np.unique(np.r_[np.arange(0,arc[-1],1.0),arc[-1]])
    route=np.column_stack([np.interp(query,arc,points[:,j]) for j in range(2)])
    d=np.diff(route,axis=0);lens=np.linalg.norm(d,axis=1)
    heading=np.unwrap(np.arctan2(d[:,1],d[:,0]))
    smooth=np.convolve(np.pad(heading,(2,2),mode='edge'),np.ones(5)/5,mode='valid')
    mid=(query[:-1]+query[1:])/2
    curvature=np.gradient(smooth,mid) if len(mid)>1 else np.zeros_like(mid)
    return route,query,lens,smooth,curvature


def project_points(points, context):
    """Nearest source-reference segment projection; expose jumps for exclusion."""
    route,arc,lens,head,kappa=_route(context)
    points=np.asarray(points,float);a=route[:-1];d=np.diff(route,axis=0)
    q=np.clip(np.einsum('nsi,si->ns',points[:,None,:]-a[None,:,:],d)/(lens*lens)[None,:],0,1)
    foot=a[None,:,:]+q[:,:,None]*d[None,:,:]
    delta=points[:,None,:]-foot
    dist2=np.sum(delta*delta,axis=2);ix=np.argmin(dist2,axis=1)
    near=delta[np.arange(len(points)),ix];normals=np.column_stack([-np.sin(head[ix]),np.cos(head[ix])])
    return dict(along=arc[ix]+q[np.arange(len(points)),ix]*lens[ix],
                lateral=np.sum(near*normals,axis=1), distance=np.sqrt(dist2[np.arange(len(points)),ix]),
                heading=head[ix], curvature=kappa[ix], remaining=arc[-1]-(arc[ix]+q[np.arange(len(points)),ix]*lens[ix]),
                route_length=float(arc[-1]),segment_index=ix)


def _extract(episode):
    if 'frames' not in episode:raise ValueError('frames_schema_required')
    start=float(episode['observation_start_s']);end=float(episode['observation_end_s'])
    collision_event=episode.get('first_collision_time_s')
    frames=[f for f in episode['frames'] if start-EPS<=float(f['time_s'])<=end+EPS
            and (collision_event is None or float(f['time_s'])<float(collision_event)-EPS)]
    if len(frames)<2:raise ValueError('insufficient_precontact_observation')
    t=np.array([f['time_s'] for f in frames],float);dt=float(episode['dt'])
    if not np.allclose(np.diff(t),dt,atol=1e-7):raise ValueError('nonuniform_or_missing_frames')
    p=np.array([[f['ego']['x'],f['ego']['y']] for f in frames],float)
    v=np.array([[f['ego']['vx'],f['ego']['vy']] for f in frames],float)
    h=np.array([f['ego']['heading'] for f in frames],float)
    if not(np.isfinite(p).all() and np.isfinite(v).all() and np.isfinite(h).all()):raise ValueError('nonfinite_ego')
    return frames,t,p,v,h


def _external_eligibility(frames,p,heading,projection,context,params):
    n=len(frames);near=np.full(n,np.inf);junction=np.zeros(n,bool);conflict=np.zeros(n,bool);following=np.zeros(n,bool)
    cfg_h=params['interaction_horizon_s']
    for i,f in enumerate(frames):
        for actor in f['actors']:
            if actor.get('ego') or actor['id']==f['ego']['id']:continue
            # Nearby objects can justify a route offset or an action reversal.
            dist=math.hypot(float(actor['x'])-p[i,0],float(actor['y'])-p[i,1])
            gap=max(0.,dist-0.5*math.hypot(float(actor['length']),float(actor['width']))
                    -0.5*math.hypot(float(f['ego']['length']),float(f['ego']['width'])))
            near[i]=min(near[i],gap)
            # Only prospective physical interactions constrain free-motion
            # interpretation. Adjacent/opposite traffic is not automatically
            # an excuse for own oscillations merely because it is nearby.
            rel=np.array([float(actor['x'])-p[i,0],float(actor['y'])-p[i,1]])
            dv=np.array([float(actor.get('vx',0))-float(f['ego']['vx']),float(actor.get('vy',0))-float(f['ego']['vy'])])
            tt=float(np.clip(-np.dot(rel,dv)/max(np.dot(dv,dv),EPS),0,cfg_h))
            closest=float(np.linalg.norm(rel+dv*tt))
            radius=.5*math.hypot(float(actor['length']),float(actor['width']))+.5*math.hypot(float(f['ego']['length']),float(f['ego']['width']))
            conflict[i] |= closest < radius+params['interaction_surface_margin_m']
            ego_h=float(f['ego']['heading']);c=math.cos(ego_h);ss=math.sin(ego_h)
            longitudinal=rel[0]*c+rel[1]*ss;lateral=-rel[0]*ss+rel[1]*c
            heading_diff=abs(float(angle_difference(float(actor.get('heading',ego_h)),ego_h)))
            # Following traffic has a changing desired speed/gap even when it
            # is not an imminent constant-velocity collision_event. It is outside
            # this first free-flow repetition descriptor, not declared unsafe.
            following[i] |= (0<longitudinal<=params['repetition_lead_range_m'] and
                abs(lateral)<=(float(actor['width'])+float(f['ego']['width']))/2+.4 and
                heading_diff<=math.radians(20))
    lanes=context.get('lane_segments',[])
    if not lanes:raise ValueError('missing_lane_topology')
    a=np.asarray([x['start'] for x in lanes],float);b=np.asarray([x['end'] for x in lanes],float)
    d=b-a;den=np.sum(d*d,axis=1);good=den>1e-10
    a=a[good];d=d[good];den=den[good]
    branch=np.asarray([bool(x.get('declared_branch',False)) for x in lanes])[good]
    lane_h=np.arctan2(d[:,1],d[:,0])
    # Bound memory on 500x1000 lane-segment maps.
    for lo in range(0,n,128):
        pts=p[lo:lo+128];q=np.clip(np.einsum('nsi,si->ns',pts[:,None,:]-a[None,:,:],d)/den[None,:],0,1)
        dist=np.linalg.norm(pts[:,None,:]-a[None,:,:]-q[:,:,None]*d[None,:,:],axis=2)
        diff=np.abs(angle_difference(projection['heading'][lo:lo+128,None],lane_h[None,:]))
        diff=np.minimum(diff,math.pi-diff)
        junction[lo:lo+128]=np.any((dist<=params['junction_radius_m']) & ((diff>params['junction_angle_rad'])|branch[None,:]),axis=1)
    # An implausible nearest-segment jump invalidates both neighboring samples.
    jump=np.zeros(n,bool)
    along=projection['along'];step=np.linalg.norm(np.diff(p,axis=0),axis=1)
    bad=np.abs(np.diff(along))>step+2.0
    jump[:-1]|=bad;jump[1:]|=bad
    return near,junction,jump,conflict,following


def _runs(mask):
    mask=np.asarray(mask,bool);bound=np.flatnonzero(np.r_[False,mask,False][1:] != np.r_[False,mask,False][:-1])
    return list(zip(bound[::2],bound[1::2]))


def cancellation_amount(values, reversal_threshold):
    """Hysteretic turning points; subthreshold returns do not accumulate TV."""
    x=np.asarray(values,float)
    if len(x)<2:return dict(amount=0., reversals=0,filtered_path=x.tolist())
    if not np.isfinite(x).all() or reversal_threshold<=0:raise ValueError('invalid_cancellation_input')
    points=[float(x[0])];anchor=float(x[0]);extreme=anchor;direction=0
    for value in x[1:]:
        value=float(value)
        if direction==0:
            if abs(value-anchor)>=reversal_threshold:
                direction=1 if value>anchor else -1;extreme=value
        elif direction==1:
            if value>extreme:extreme=value
            elif extreme-value>=reversal_threshold:
                points.append(extreme);direction=-1;extreme=value
        else:
            if value<extreme:extreme=value
            elif value-extreme>=reversal_threshold:
                points.append(extreme);direction=1;extreme=value
    if direction!=0:points.append(extreme)
    if len(points)<2:return dict(amount=0.,reversals=0,filtered_path=points)
    tv=float(np.abs(np.diff(points)).sum());net=abs(points[-1]-points[0])
    return dict(amount=max(0.,(tv-net)/2),reversals=max(0,len(points)-2),filtered_path=points)


def compute_geometry_metrics(episode,context,params=None, *, include_path_contributions=False):
    """Return path_following/action_repetition with raw evidence and masks.

    Source context is admitted only after same scene/SHA and source-world frame
    checks. A valid zero means the evaluated narrow-domain windows were measured;
    excluded junction/obstacle windows remain unknown rather than scored safe.
    """
    cfg=dict(PARAMS)
    if params:cfg.update(params)
    unknown=lambda reason:dict(path_following=_invalid(reason),action_repetition=_invalid(reason),version=VERSION,parameters=cfg)
    if not context or context.get('source_verification')!='file_hash_verified' or context.get('behavior_diagnostics_source_binding_verified') is not True:return unknown('exact_source_context_unavailable')
    if context.get('scene_id')!=episode.get('scene_id') or context.get('source_sha256')!=episode.get('declared_source_sha256'):
        raise ValueError('source_scene_or_sha_binding_mismatch')
    if context.get('coordinate_frame')!='source_world_meters' or episode.get('coordinate_frame')!='source_world_meters':
        raise ValueError('source_world_coordinate_contract_required_no_implicit_translation')
    try:
        frames,t,p,v,h=_extract(episode);projection=project_points(p,context)
        near,junction,jump,conflict,following=_external_eligibility(frames,p,h,projection,context,cfg)
    except ValueError as e:return unknown(str(e))
    speed=np.linalg.norm(v,axis=1);ds=np.r_[0.,np.linalg.norm(np.diff(p,axis=0),axis=1)]
    # Given navigation reference fixes the requested connection across a
    # junction; traffic priority is irrelevant to this narrow geometry aggregate_score.
    # Cross-lane presence remains an evidence flag, not a failure predicate.
    base=(projection['remaining']>=cfg['goal_remaining_m']) & ~jump & ~conflict
    pathmask=base & (near>cfg['path_obstacle_radius_m'])
    # Do not integrate a step crossing an unknown/excluded preceding sample.
    pairmask=pathmask & np.r_[False,pathmask[:-1]] & (ds>1e-6)
    length=float(ds[pairmask].sum());total_length=float(ds.sum())
    path=_invalid('insufficient_eligible_driven_length',eligible_length_m=length,observed_driven_length_m=total_length)
    lat=np.maximum(np.abs(projection['lateral'])-cfg['corridor_half_width_m'],0.)
    angle=np.maximum(np.abs(angle_difference(h,projection['heading']))-cfg['heading_tolerance_rad'],0.)
    residual=.5*lat/cfg['path_lateral_scale_m']+.5*angle/cfg['path_heading_scale_rad']
    if length>=cfg['minimum_path_length_m']:
        value=float(np.sum(residual[pairmask]*ds[pairmask])/length)
        events=[]
        for a,b in _runs(pathmask):
            local=np.arange(a,b);w=ds[local];w[0]=0
            if w.sum()<1.:continue
            j=float(np.sum(residual[local]*w)/w.sum())
            events.append(dict(start_s=float(t[a]),end_s=float(t[b-1]),driven_length_m=float(w.sum()),
                               raw_residual=j,severity=j/(1+j)))
        path=dict(valid=True,severity=value/(1+value),reason='measured_reference_relative_narrow_domain',
            applicability='yes',censored=False,version=VERSION,
            raw=dict(geometry_residual=value,eligible_length_m=length,observed_driven_length_m=total_length,
                     eligible_distance_fraction=length/max(total_length,EPS),
                     mean_excess_lateral_m=float(np.sum(lat[pairmask]*ds[pairmask])/length),
                     mean_excess_heading_rad=float(np.sum(angle[pairmask]*ds[pairmask])/length)),
            events=events,worst_event=max(events,key=lambda x:x['severity']) if events else None,
            scope='fixed source-reference corridor descriptor; prospective interactions, close obstacles and route end excluded; source navigation reference, not legal-path proof')
    if include_path_contributions:
        # Positive adjacent steps are exactly the terms entering the path score.
        # The legacy event export filters short runs independently of scoring.
        windows = []
        if path['valid']:
            for a, b in _runs(pairmask & (residual > 0)):
                distance = float(ds[a:b].sum())
                numerator = float(np.sum(residual[a:b] * ds[a:b]))
                windows.append(dict(start_s=float(t[a-1]), end_s=float(t[b-1]),
                                    driven_length_m=distance,
                                    weighted_residual_contribution=numerator,
                                    contribution_to_geometry_residual=numerator/length))
        path['contributing_windows'] = windows
    # Repetition is deliberately restricted to stable, relatively straight,
    # unimpeded external geometry. Stops are removed, so stop->go transitions
    # are not merged; each moving run still retains all its own reversals.
    repmask=base & ~following & (near>cfg['repetition_obstacle_radius_m']) & (np.abs(projection['curvature'])<=cfg['repetition_straight_curvature_per_m']) & (speed>=cfg['repetition_stop_split_mps'])
    rep_events=[];eligible_duration=0.
    for a,b in _runs(repmask):
        duration=float(t[b-1]-t[a]);length_run=float(ds[a+1:b].sum())
        if duration<cfg['minimum_repetition_duration_s']-EPS or length_run<cfg['minimum_repetition_length_m']:continue
        # Do not place a normal bending-road speed adjustment into one phase.
        if np.ptp(projection['heading'][a:b])>math.radians(15):continue
        sv=_mean_filter(speed[a:b],int(cfg['smoothing_window_frames']))
        sl=_mean_filter(projection['lateral'][a:b],int(cfg['smoothing_window_frames']))
        cv=cancellation_amount(sv,cfg['repetition_speed_reversal_mps'])
        cl=cancellation_amount(sl,cfg['repetition_lateral_reversal_m'])
        cv_amount=cv['amount'] if cv['reversals']>=cfg['repetition_minimum_reversals'] else 0.
        cl_amount=cl['amount'] if cl['reversals']>=cfg['repetition_minimum_reversals'] else 0.
        j=.5*cv_amount/cfg['repetition_speed_scale_mps']+.5*cl_amount/cfg['repetition_lateral_scale_m']
        rep_events.append(dict(start_s=float(t[a]),end_s=float(t[b-1]),duration_s=duration,
            driven_length_m=length_run,speed_cancellation_mps=cv_amount,lateral_cancellation_m=cl_amount,
            single_reversal_inclusive_speed_cancellation_mps=cv['amount'],single_reversal_inclusive_lateral_cancellation_m=cl['amount'],
            longitudinal_reversals=cv['reversals'],lateral_reversals=cl['reversals'],
            raw_residual=j,severity=j/(1+j)))
        eligible_duration+=duration
    repetition=_invalid('no_stable_external_context_window',eligible_duration_s=0.)
    if rep_events:
        # Event-duration weighted raw amount per duration removes dependence on
        # arbitrary run concatenation, while scales retain physical magnitude.
        weighted=float(sum(x['raw_residual'] for x in rep_events))
        total=weighted/max(eligible_duration/cfg['minimum_repetition_duration_s'],1.)
        repetition=dict(valid=True,severity=total/(1+total),reason='measured_stable_external_context_cancellation',
            applicability='yes',censored=False,version=VERSION,
            raw=dict(repetition_residual=total,eligible_duration_s=eligible_duration,
                observed_duration_s=float(t[-1]-t[0]),eligible_time_fraction=eligible_duration/max(float(t[-1]-t[0]),EPS),
                speed_cancellation_mps=float(sum(e['speed_cancellation_mps'] for e in rep_events)),
                lateral_cancellation_m=float(sum(e['lateral_cancellation_m'] for e in rep_events))),
            events=rep_events,worst_event=max(rep_events,key=lambda x:x['severity']))
    trace=[dict(time_s=float(t[i]),along_m=float(projection['along'][i]),lateral_m=float(projection['lateral'][i]),
                heading_error_rad=float(angle_difference(h[i],projection['heading'][i])),curvature_per_m=float(projection['curvature'][i]),
                nearest_object_surface_gap_m=None if not np.isfinite(near[i]) else float(near[i]),
                cross_lane_or_branch_nearby=bool(junction[i]),interaction_excluded=bool(conflict[i]),following_context_excluded=bool(following[i]),path_eligible=bool(pathmask[i]),repetition_eligible=bool(repmask[i]),
                path_residual=float(residual[i]),speed_mps=float(speed[i])) for i in range(len(t))]
    return dict(path_following=path,action_repetition=repetition,trace=trace,version=VERSION,parameters=cfg,
        source_sha256=context['source_sha256'],reference_route_scope=context.get('route_scope','unspecified'))
