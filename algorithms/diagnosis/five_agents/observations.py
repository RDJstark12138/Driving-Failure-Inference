"""Shared replay measurements, used on target and reference runs."""
import math

def observe(frames, quality, native_first, offset):
    geometry=[(e['time_s']-offset,a['id']) for e in quality['collision_audit'].get('geometric_events',[]) for a in e['actors']]
    previous={}
    runs={}
    encounters={}
    low_start=None
    longest=[0,0]
    for f in frames:
        t=f['time_s']
        actors=f['actors']
        ego=next((a for a in actors if a['ego']),None)
        if ego is None:
            previous={}; runs={}; low_start=None
            continue
        c,s=math.cos(ego['heading']),math.sin(ego['heading'])
        xy=(ego['x'],ego['y'])
        def velocity(a):
            p=previous.get(a['id'])
            if not p or not 0<t-p[0]<0.201:return None
            return (a['x']-p[1])/(t-p[0]),(a['y']-p[2])/(t-p[0])
        ev=velocity(ego)
        if ev and math.hypot(*ev)<0.5:
            if low_start is None:low_start=t
            if t-low_start>longest[1]-longest[0]:longest=[low_start,t]
        else:low_start=None
        new={}
        if (native_first is None or t<native_first) and ev is not None:
            for a in actors:
                v=velocity(a)
                if a['ego'] or a['kind'].lower()!='vehicle' or not v:continue
                x,y=a['x']-xy[0],a['y']-xy[1]
                front=c*x+s*y
                dist=math.hypot(x,y)
                speed=math.hypot(*v)
                conditions={'front':front>0 and front<=10 and abs(-s*x+c*y)<=2.2 and speed<0.5,
                            'cross':front>0 and dist<=15 and speed>=1 and abs(c*v[0]+s*v[1])<=0.5*speed and previous[a['id']][3]-dist>=0.01}
                for typ,ok in conditions.items():
                    if not ok or typ in encounters:continue
                    key=(typ,a['id'])
                    start,entry=runs.get(key,(t,math.hypot(*ev)))
                    new[key]=(start,entry)
                    if t-start+1e-7 < (1 if typ=='front' else 0.5) or (typ=='front' and entry<1):continue
                    hits=[round(h,2) for h,i in geometry if i==a['id'] and t-1e-7<=h<=t+3+1e-7]
                    encounters[typ]=dict(actor=a['id'],start=round(start,2),confirmed=round(t,2),first_hit=min(hits) if hits else None,
                                         speed_drop=round(entry-math.hypot(*ev),2),slowed=entry-math.hypot(*ev)>=1)
        runs=new
        previous={a['id']:(t,a['x'],a['y'],math.hypot(a['x']-xy[0],a['y']-xy[1])) for a in actors}
    return dict(longest=[round(v,2) for v in longest],encounters=encounters)

def signature(q,frames,first,offset):
    obs=observe(frames,q,first,offset)
    scores={i['id']:i['value'] for i in q['components']}
    scores['driving_quality_score']=q.get('total_score')
    subs={}
    for k,values in q['details'].items():
        for d in values if isinstance(values,list) else []:
            if d['name'].endswith('within_bounds') or d['name']=='min_time_to_collision':subs[d['name']]=d['value']
    return dict(**obs,scores=scores,sub=subs,arrived=q['arrival']['status'],first=first)

def motion_note(frames,anchor):
    """Movement in the two seconds leading up to a replay anchor."""
    stop=min(range(len(frames)),key=lambda i:abs(frames[i]['time_s']-anchor))
    start=min(range(stop+1),key=lambda i:abs(frames[i]['time_s']-anchor+2))
    if stop-start<2:return None
    def ego(f):return next(x for x in f['actors'] if x['ego'])
    def speed(i):
        f,g=frames[i],frames[i-1];a,b=ego(f),ego(g)
        return math.hypot(a['x']-b['x'],a['y']-b['y'])/(f['time_s']-g['time_s'])
    i=max(start,1)
    main=ego(frames[stop])
    around=[(math.hypot(a['x']-main['x'],a['y']-main['y']),a) for a in frames[stop]['actors'] if not a['ego']]
    nearest=min(around,key=lambda x:x[0]) if around else None
    return dict(start=round(frames[i]['time_s'],1),end=round(frames[stop]['time_s'],1),initial=round(speed(i),2),final=round(speed(stop),2),
                nearest=None if nearest is None else dict(id=nearest[1]['id'],kind=nearest[1]['kind'],distance=round(nearest[0],2)))
