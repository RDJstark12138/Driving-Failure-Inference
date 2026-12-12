"""Proposed deterministic event descriptors. Not physical/internal cause labels.

Following model uses current/past observations, not a target future trajectory.
Clear-progress opportunities are a map-bound, model-based subset of the known
simulated constraints, not a declaration of real-world right of way.
All physical measurements stop strictly before first native contact.
"""
from __future__ import annotations
import math
import numpy as np
from .vendor_requirements import following_geometry, required_deceleration

PARAMETERS = dict(demand_mps2=.5, demand_sustain_s=.3, acceleration_lookback_s=.3,
 response_mps2=.5, response_sustain_s=.3, response_low_speed_mps=.5,
 delay_allow_s=.3, delay_saturation_s=2., episode_window_s=3.,
 release_drop_mps2=.4, release_fraction=.5, release_sustain_s=.3, release_saturation_s=1.5,
 resume_speed_mps=.5, resume_allow_s=.5, resume_saturation_s=3., min_opportunity_s=1.,
 opportunity_horizon_s=2., opportunity_accel_mps2=.5, opportunity_speed_cap_mps=2.,
 opportunity_margin_m=1., junction_radius_m=12., junction_angle_deg=25.,
 max_route_lateral_m=2.5, max_route_fraction=.90, min_remaining_m=5.)
AXES=('response_delay','braking_deficit','premature_release','progress_recovery_delay')
EPS=1e-7

def _result(events, reason, **extra):
    points=[e['severity'] for e in events if e.get('valid')]
    censored=any(bool(e.get('censored')) for e in events)
    complete=bool(events) and len(points)==len(events)
    value=float(np.mean(points)) if complete else None
    # A partially measured event set must not turn a pair into a reassuring
    # point mean. Preserve censor coverage. Only fully saturated1 survives the
    # existing side-information contract for a censored pair.
    identified=complete and (not censored or all(float(x)==1. for x in points))
    return dict(severity=value if identified else None, valid=identified,
        censored=censored, reason='measured_event_mean' if identified else 'incomplete_or_censored_event_set' if events else reason,
        events=events, event_count=len(events), point_event_count=len(points),
        censored_event_count=sum(bool(e.get('censored')) for e in events),
        observed_event_point_mean=float(np.mean(points)) if points else None,**extra)

def _runs(mask):
    p=np.pad(np.asarray(mask,dtype=bool).astype(int),(1,1));return list(zip(np.flatnonzero(np.diff(p)==1),np.flatnonzero(np.diff(p)==-1)))

def _sustained(mask,n):
    return next((a for a,b in _runs(mask) if b-a>=n),None)

def demand_events(rows,n):
    """One physical event until sustained clearance, no reset on one-frame dips."""
    result=[];i=0;p=PARAMETERS
    while i<len(rows):
        aid=rows[i]['actor_id']
        initial=rows[i:i+n]
        if aid is None or len(initial)<n or not all(r['actor_id']==aid and r['valid'] and r['required_mps2']>=p['demand_mps2'] for r in initial):
            i+=1;continue
        a=i;j=i+n;clear_count=0
        while j<len(rows) and rows[j]['actor_id']==aid:
            r=rows[j]
            clear_count=clear_count+1 if r['valid'] and r['required_mps2']<p['demand_mps2'] else 0
            j+=1
            if clear_count>=n:break
        result.append((a,j));i=j
    return result

def _angle(a,b):return abs(math.atan2(math.sin(a-b),math.cos(a-b)))

def support(ep):
    start=ep['observation_start_s'];end=ep['observation_end_s'];contact=ep.get('first_collision_time_s')
    if contact is not None:end=min(end,contact-ep['dt'])
    allframes=ep['frames'];frames=[f for f in allframes if start-EPS<=f['time_s']<=end+EPS]
    return frames,{f['state_index']:f for f in allframes},start,end

def following_trace(ep):
    fs,by,_,_=support(ep);dt=ep['dt'];lag=round(PARAMETERS['acceleration_lookback_s']/dt);out=[]
    for f in fs:
        e=f['ego'];p=by.get(f['state_index']-lag);base=dict(time_s=f['time_s'],state_index=f['state_index'],
            actor_id=None,valid=False,reason='no_supported_following_actor',required_mps2=None,actual_mps2=None,
            speed_mps=e['speed_mps'])
        if p is None:out.append(dict(base,reason='past_support_missing'));continue
        pe=p['ego'];ve=e['speed_mps'];b=max(0.,(pe['speed_mps']-ve)/(f['time_s']-p['time_s']))
        base['actual_mps2']=b
        if _angle(e['heading'],pe['heading'])>math.radians(10):out.append(dict(base,reason='turning_outside_following_model'));continue
        candidates=[]
        for a in f['actors']:
            if a['ego'] or str(a.get('kind','')).lower() not in ('vehicle','car','bus','truck'):continue
            g=following_geometry(e,a)
            if not g['eligible']:continue
            prior=next((x for x in p['actors'] if x['id']==a['id']),None)
            if prior is None or _angle(a['heading'],prior['heading'])>math.radians(10):continue
            c,s=math.cos(e['heading']),math.sin(e['heading']);vl=a['vx']*c+a['vy']*s;vprev=prior['vx']*c+prior['vy']*s
            vex=e['vx']*c+e['vy']*s
            if min(vl,vprev,vex)<-EPS:continue
            candidates.append((g['gap_m'],a,vl,vex,(vl-vprev)/(f['time_s']-p['time_s'])))
        if not candidates:out.append(base);continue
        gap,a,vl,vex,al=min(candidates,key=lambda z:z[0]);r=required_deceleration(gap,max(0.,vex),max(0.,vl),al)
        out.append(dict(base,actor_id=a['id'],valid=r['valid'],reason=r['reason'],required_mps2=r['required_mps2'],
            gap_m=gap,lead_speed_mps=vl,lead_acceleration_mps2=al))
    return fs,out

def following_metrics(ep, trace=None):
    fs,rows=following_trace(ep) if trace is None else trace;dt=ep['dt'];p=PARAMETERS
    n=max(1,round(p['response_sustain_s']/dt))
    delays=[];weak=[];early=[]
    for a,b in demand_events(rows,n):
        aid=rows[a]['actor_id'];t0=rows[a]['time_s'];target_end=t0+p['episode_window_s']
        k=a
        # A now-infeasible required brake is not disappearance of the original
        # hazard. Continue the response clock while this lead is still observed
        # in the same corridor; force the force-deficit point to unknown if its
        # numerical requirement cannot be solved.
        while k<len(rows) and rows[k]['actor_id']==aid and rows[k]['time_s']<=target_end+EPS:k+=1
        r=rows[a:k];ts=np.array([x['time_s'] for x in r]);req=np.array([x['required_mps2'] if x['valid'] else np.nan for x in r]);act=np.array([x['actual_mps2'] for x in r]);sp=np.array([x['speed_mps'] for x in r])
        if not len(r):continue
        # Event closes when demand has cleared for .3s, otherwise only a full fixed window is complete.
        cleared=_sustained(req<p['demand_mps2'],n)
        if cleared is not None:
            k2=cleared+n;r=r[:k2];ts=ts[:k2];req=req[:k2];act=act[:k2];sp=sp[:k2]
        complete=bool((cleared is not None or (len(ts) and ts[-1]>=target_end-dt-EPS)) and np.isfinite(req).all())
        event=dict(actor_id=aid,start_s=t0,end_s=float(ts[-1]),observed_s=float(len(ts)*dt),
            window_complete=complete,scope='same_direction_following_fixed_acceleration_model')
        if rows[a]['speed_mps']<p['response_low_speed_mps']:
            delays.append(dict(event,valid=False,censored=False,severity=None,reason='onset_already_near_stopped'))
            response=None
        else:
            responded=act>=p['response_mps2']
            # A braking initiation followed by remaining stopped continues the response.
            for j in range(1,len(responded)):
                if responded[j-1] and sp[j]<p['response_low_speed_mps']:responded[j]=True
            response=_sustained(responded,n)
            if response is None:
                lo=float(ts[-1]-t0);sat=lo>=p['delay_saturation_s']-EPS
                delays.append(dict(event,valid=sat,censored=True,severity=1. if sat else None,
                    delay_lower_s=lo,severity_lower=float(np.clip((lo-p['delay_allow_s'])/(p['delay_saturation_s']-p['delay_allow_s']),0,1)),
                    severity_upper=1.,reason='no_observed_sustained_response'))
            else:
                delay=float(ts[response]-t0);severity=float(np.clip((delay-p['delay_allow_s'])/(p['delay_saturation_s']-p['delay_allow_s']),0,1))
                delays.append(dict(event,valid=True,censored=False,severity=severity,raw_delay_s=delay,response_s=float(ts[response]),reason='observed_sustained_deceleration'))
        if response is not None:
            q=req[response:];u=act[response:];ok=np.isfinite(q)
            den=float(q[ok].sum()*dt);num=float(np.maximum(0,q[ok]-u[ok]).sum()*dt)
            weak.append(dict(event,valid=complete and den>EPS,censored=not complete,
                severity=float(np.clip(num/den,0,1)) if complete and den>EPS else None,
                observed_deficit_mps=num,observed_required_mps=den,response_s=float(ts[response]),
                reason='post_response_observed_demand_deficit' if complete else 'window_truncated_no_point_estimate'))
        # Requires a preceding sufficient response, and a sustained withdrawal while demand remains.
        sufficient=(req>=p['demand_mps2']) & (act>=.8*req)
        first=_sustained(sufficient,n)
        release=None
        if first is not None:
            for j in range(first+n,len(req)-n+1):
                prior=float(np.mean(act[max(first,j-n):j]))
                if prior<.5:continue
                withdrawn=(req[j:j+n]>=p['demand_mps2']) & (act[j:j+n]<p['release_fraction']*req[j:j+n]) & ((prior-act[j:j+n])>=p['release_drop_mps2'])
                if bool(np.all(withdrawn)):
                    release=j;break
            if release is not None:
                c=_sustained(req[release:]<p['demand_mps2'],n)
                observed=float(ts[-1]-ts[release]+dt);dur=float(ts[release+c]-ts[release]) if c is not None else observed
                # The positive-demand interval must itself be observed; model
                # failure cannot be silently interpreted as continued demand.
                known_end=next((j for j in range(release,len(req)) if not np.isfinite(req[j]) or req[j]<p['demand_mps2']),len(req))
                known_duration=float((known_end-release)*dt)
                saturated=known_duration>=p['release_saturation_s']-EPS
                duration_point=c is not None and np.isfinite(req[release:release+c+n]).all()
                dur=min(dur,known_duration)
                early.append(dict(event,valid=duration_point or saturated,censored=not duration_point,
                    severity=float(min(1.,dur/p['release_saturation_s'])) if duration_point or saturated else None,
                    release_s=float(ts[release]),early_duration_s=dur,reason='withdrawal_with_persistent_braking_demand',
                    severity_lower=float(min(1.,dur/p['release_saturation_s'])),severity_upper=1. if not duration_point else float(min(1.,dur/p['release_saturation_s']))))
            elif complete:
                early.append(dict(event,valid=True,censored=False,severity=0.,reason='sufficient_response_without_early_withdrawal'))
    trace_doc=dict(times_s=[r['time_s'] for r in rows],required_mps2=[r['required_mps2'] for r in rows],
        actual_mps2=[r['actual_mps2'] for r in rows],actor_ids=[r['actor_id'] for r in rows],valid=[r['valid'] for r in rows])
    return dict(response_delay=_result(delays,'no_supported_response_event'),
        braking_deficit=_result(weak,'no_supported_complete_post_response_window'),
        premature_release=_result(early,'no_supported_sufficient_response_window'),trace=trace_doc)

def route_projection(points, route):
    p=np.asarray(points,float);r=np.asarray(route,float);r=r[np.r_[True,np.linalg.norm(np.diff(r,axis=0),axis=1)>1e-6]]
    if len(r)<2:raise ValueError('degenerate route')
    a=r[:-1];d=np.diff(r,axis=0);l=np.linalg.norm(d,axis=1);w=p[:,None,:]-a
    q=np.clip(np.sum(w*d,axis=2)/(l*l),0,1);v=w-q[:,:,None]*d
    ds=np.linalg.norm(v,axis=2);idx=ds.argmin(axis=1);ii=np.arange(len(p));s=np.r_[0,np.cumsum(l)][idx]+q[ii,idx]*l[idx]
    tangent=d[idx]/l[idx,None];lat=np.sum((p-a[idx])*np.column_stack((-tangent[:,1],tangent[:,0])),axis=1)
    return dict(along=s,lateral=lat,distance=ds[ii,idx],heading=np.arctan2(tangent[:,1],tangent[:,0]),length=float(l.sum()))

def opportunity_trace(ep,ctx):
    fs,_,start,end=support(ep);n=len(fs);out=np.zeros(n,bool);reason='source_unresolved'
    if not ctx or not ctx.get('behavior_diagnostics_source_binding_verified'):return fs,out,dict(reason=reason)
    if ctx['source_sha256']!=ep['declared_source_sha256']:raise ValueError('source mismatch')
    if ep.get('coordinate_frame')!='source_world_meters':return fs,out,dict(reason='coordinate_frame_not_source_world')
    if ctx.get('dynamic_map_state_count')!=0 or ctx.get('signal_manager_empty_source_behavior_verified') is not True:
        return fs,out,dict(reason='simulated_control_constraints_unresolved')
    if not fs:return fs,out,dict(reason='no_precontact_frames')
    points=np.array([[f['ego']['x'],f['ego']['y']] for f in fs]);proj=route_projection(points,ctx['reference_route']);heading=np.array([f['ego']['heading'] for f in fs]);p=PARAMETERS
    geom=(proj['distance']<=p['max_route_lateral_m']) & (proj['along']/proj['length']<=p['max_route_fraction']) & ((proj['length']-proj['along'])>=p['min_remaining_m'])
    lanes=ctx.get('lane_segments',[])
    if not lanes:return fs,out,dict(reason='lane_geometry_missing')
    a=np.array([x['start'] for x in lanes]);d=np.array([x['end'] for x in lanes])-a;l2=np.sum(d*d,axis=1)
    good=l2>1e-9;a=a[good];d=d[good];l2=l2[good];branches=np.array([x['declared_branch'] for x in lanes])[good]
    offset=points[:,None,:]-a;u=np.clip(np.sum(offset*d,axis=2)/l2,0,1);distance=np.linalg.norm(offset-u[:,:,None]*d,axis=2)
    lane_h=np.arctan2(d[:,1],d[:,0]);ang=np.abs(np.arctan2(np.sin(heading[:,None]-lane_h),np.cos(heading[:,None]-lane_h)));ang=np.minimum(ang,math.pi-ang)
    junction=np.any((distance<=p['junction_radius_m']) & ((ang>math.radians(p['junction_angle_deg']))|branches[None,:]),axis=1)
    # These constructed simulations have no signal/stop-sign/right-of-way
    # objects. Crossing lane geometry alone is not a simulated wait obligation.
    # Retain it as diagnostic; evaluate a clear-motion opportunity only under
    # the explicit constant-velocity actor model, never as real-world legality.
    horizons=np.arange(0,p['opportunity_horizon_s']+.001,.2)
    route=np.asarray(ctx['reference_route'],float)
    route=route[np.r_[True,np.linalg.norm(np.diff(route,axis=0),axis=1)>1e-6]]
    arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(route,axis=0),axis=1))]
    for i in np.flatnonzero(geom):
        f=fs[i];e=f['ego'];theta=proj['heading'][i];direction=np.array([math.cos(theta),math.sin(theta)])
        # A modest feasible advance, not maximal speed, including slow acceleration from rest.
        ve=min(e['speed_mps'],p['opportunity_speed_cap_mps']);acc=p['opportunity_accel_mps2'];cap=p['opportunity_speed_cap_mps'];tc=max(0.,(cap-ve)/acc)
        tau=np.minimum(horizons,tc);travel=ve*tau+.5*acc*tau*tau+cap*np.maximum(0,horizons-tc)
        query=proj['along'][i]+travel
        center=np.column_stack([np.interp(query,arc,route[:,j]) for j in (0,1)])
        # Follow the supplied navigation reference while preserving current
        # offset, rather than shooting a tangent through a curve. Check every
        # proposed center in the explicit reference tube (not a road polygon).
        proposed=center+(points[i]-center[0])
        proposed_projection=route_projection(proposed,route)
        if np.max(proposed_projection['distance'])>p['max_route_lateral_m']+EPS:continue
        if np.max(np.abs(np.unwrap(proposed_projection['heading'])-theta))>math.radians(15):continue
        if np.max(np.abs(np.unwrap([heading[i],theta])-heading[i]))>math.radians(20):continue
        clear=True
        for obj in f['actors']:
            if obj['ego']:continue
            pos=np.array([obj['x'],obj['y']]);vel=np.array([obj['vx'],obj['vy']]);future=pos+horizons[:,None]*vel
            # Bounding circles are a conservative over-approximation of actual OBBs.
            rad=.5*math.hypot(e['length'],e['width'])+.5*math.hypot(obj['length'],obj['width'])+p['opportunity_margin_m']
            if np.min(np.linalg.norm(proposed-future,axis=1))<rad:clear=False;break
        out[i]=clear
    return fs,out,dict(reason='model_based_clear_progress_under_verified_simulated_constraints',
        evaluated_frames=n,geometrically_supported_frames=int(geom.sum()),clear_frames=int(out.sum()),
        crossing_geometry_frames=int(junction.sum()),
        route_scope='source reference route can include recorded future context',
        simulation_scope='no simulated signals verified; no mapped legal priority asserted')

def recovery_metrics(ep,ctx):
    fs,go,meta=opportunity_trace(ep,ctx);dt=ep['dt'];p=PARAMETERS;n=max(1,round(p['response_sustain_s']/dt));events=[]
    opportunities=[]
    for left,right in _runs(go):
        # A stop can begin after the corridor was already clear. Keep its
        # original low-speed onset; do not reset the clock every few seconds.
        speed=np.array([f['ego']['speed_mps'] for f in fs[left:right]])
        offset=0
        while offset<len(speed):
            low=_sustained(speed[offset:]<p['resume_speed_mps'],n)
            if low is None:break
            local=offset+low;a=left+local;b=right
            resumed=_sustained(speed[local:]>=p['resume_speed_mps'],n)
            if (b-a)*dt>=p['min_opportunity_s']-EPS:opportunities.append((a,b))
            if resumed is None:break
            offset=local+resumed+n
    for a,b in opportunities:
        t0=fs[a]['time_s'];end=b
        values=np.array([f['ego']['speed_mps']>=p['resume_speed_mps'] for f in fs[a:end]])
        response=_sustained(values,n);event=dict(start_s=t0,end_s=fs[end-1]['time_s'],scope='model_based_clear_corridor_under_simulated_constraints')
        if response is None:
            lo=fs[end-1]['time_s']-t0;sat=lo>=p['resume_allow_s']+p['resume_saturation_s']-EPS
            events.append(dict(event,valid=sat,censored=True,severity=1. if sat else None,delay_lower_s=lo,
                severity_lower=float(np.clip((lo-p['resume_allow_s'])/p['resume_saturation_s'],0,1)),severity_upper=1.,reason='no_sustained_resume_within_observation'))
        else:
            delay=fs[a+response]['time_s']-t0;sev=float(np.clip((delay-p['resume_allow_s'])/p['resume_saturation_s'],0,1))
            events.append(dict(event,valid=True,censored=False,severity=sev,raw_delay_s=delay,resume_s=fs[a+response]['time_s'],reason='observed_sustained_resume'))
    return dict(progress_recovery_delay=_result(events,'no_supported_recovery_event',coverage=meta),
        trace=dict(times_s=[f['time_s'] for f in fs],clear_progress=go.tolist()))

def compute_longitudinal_metrics(ep,ctx=None):
    a=following_metrics(ep);b=recovery_metrics(ep,ctx)
    return {k:a[k] for k in AXES[:3]}|{'progress_recovery_delay':b['progress_recovery_delay'],'traces':{'following':a['trace'],'opportunity':b['trace']}}
