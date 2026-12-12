"""Select supported model findings and retrieve a separate set of reference cases for each."""
import math
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from .observations import signature

LABELS={'straight':'直行','left':'左转','right':'右转','uturn':'掉头','low':'低流量','medium':'中流量','high':'高流量',
        'flow':'常规交通','vehicle':'车辆交互','pedestrian':'行人场景组','ebike':'电动自行车场景组','mixed':'混合交通'}
METRICS={'comfort':('运动舒适性未通过','ego_is_comfortable'),'collision':('责任碰撞规避未通过','no_ego_at_fault_collisions'),
         'ttc':('预测碰撞时间裕度不足','time_to_collision_within_bound'),'road':('驶出可行驶区域','drivable_area_compliance'),
         'direction':('行驶方向不合规','driving_direction_compliance'),'progress':('最低通行进度未达标','ego_is_making_progress')}
NAMES={k:v[0] for k,v in METRICS.items()}
NAMES.update(slow='持续低速且未到达',front='接近前方低速车辆后发生接触',cross='横向来车接近后发生接触')
def event(f,k):
    if k in METRICS:
        value=f['scores'].get(METRICS[k][1])
        return None if value not in (0,1) else value==0
    if k=='slow':
        return None if f['arrived'] not in ('reached','not_reached') else f['arrived']=='not_reached' and f['longest'][1]-f['longest'][0]>=10-1e-6
    e=f['encounters'].get(k)
    return bool(e and e['first_hit'] is not None)

def threshold(flags):
    return len(flags)>=10 and sum(flags)>=3 and sum(flags)/len(flags)>=.3

def conditions(target,key):
    valid={s:r for s,r in target.items() if event(r,key) is not None and (key not in ('front','cross') or key in r['encounters'])}
    groups={'全部':list(valid)}
    for dim in ('task','family','density'):
        for v in sorted({r[dim] for r in valid.values()}):
            groups[LABELS.get(v,v)]=[s for s,r in valid.items() if r[dim]==v]
    # Compare metrics under observed interactions, in addition to traffic metadata.
    # Preserve the ordinary task comparison when it already reaches the evidence gate.
    if key not in ('front','cross'):
        for k,lab in [('front','接近前方低速车辆'),('cross','横向来车接近')]:
            groups[lab]=[s for s,r in valid.items() if k in r['encounters']]
    stats=[]
    for label,ids in groups.items():
        flags=[event(valid[s],key) for s in ids]
        if flags:stats.append(dict(label=label,n=len(ids),bad=sum(flags),eligible=threshold(flags),ids=ids))
    return stats

def select(target):
    findings=[];audit={}
    for key,name in NAMES.items():
        groups=conditions(target,key)
        audit[key]=[{k:v for k,v in g.items() if k!='ids'} for g in groups]
        passed=[g for g in groups if g['eligible']]
        if not passed:continue
        ordinary=[g for g in passed if g['label'] not in ('接近前方低速车辆','横向来车接近')]
        if ordinary:passed=ordinary
        allgroup=groups[0]
        def lower(g):
            n=g['n'];p=g['bad']/n;z=1.96
            return (p+z*z/(2*n)-z*math.sqrt(p*(1-p)/n+z*z/(4*n*n)))/(1+z*z/n)
        sub=[g for g in passed if g['label']!='全部']
        best=max(sub,key=lower) if sub else allgroup
        # Prefer a repeatable broad finding. Use a narrower supported stratum for marked enrichment.
        focus=best if not allgroup['eligible'] or (best['bad']/best['n']>=allgroup['bad']/allgroup['n']+.15 and lower(best)>lower(allgroup)) else allgroup
        findings.append(dict(key=key,title=name,group=focus['label'],ids=focus['ids'],n=focus['n'],bad=focus['bad'],
                     overall=[allgroup['bad'],allgroup['n']],groups=audit[key]))
    return findings,audit

def rank(f,target,reference,meta,cube):
    key=f['key'];ids=f['ids'];real=[event(target[s],key) for s in ids]
    out=[]
    for i,cid in enumerate(meta['case_ids']):
        rows=reference.get(cid,{})
        if any(s not in rows for s in ids):continue
        h=[event(rows[s],key) for s in ids]
        if any(v is None for v in h) or not threshold(h):continue
        if key in METRICS:
            metric=METRICS[key][1]
            j=meta['metrics'].index(metric)
            values=[cube[i,meta['scene_ids'].index(s),j] for s in ids]
            if any(not math.isfinite(v) or abs(v-rows[s]['scores'][metric])>1e-6 for v,s in zip(values,ids)):
                continue
        joint=[s for s,a,b in zip(ids,real,h) if a and b]
        if not joint:continue
        missed=sum(a and not b for a,b in zip(real,h)); extra=sum(b and not a for a,b in zip(real,h))
        rates=[v/d for v,d in ((missed,sum(real)),(extra,len(real)-sum(real))) if d]
        distance=sum(rates)/len(rates)
        def similarity(s):
            a=target[s];b=rows[s]
            if key=='comfort':
                common=sum(x in b['sub'] and y==b['sub'][x]==0 for x,y in a['sub'].items() if x.endswith('within_bounds'))
                # Prefer an example with a common measured acceleration/jerk failure.
                factor=-common
            elif key=='slow':factor=abs((a['longest'][1]-a['longest'][0])-(b['longest'][1]-b['longest'][0]))
            elif key=='ttc':
                factor=(a['first'] is not None)+(b['first'] is not None)
            else:factor=0
            return (factor,a['arrived']!=b['arrived'],s)
        example=min(joint,key=similarity)
        out.append(dict(case=cid,display=meta.get('display_names',{}).get(cid,cid),distance=distance,shared=len(joint),missed=missed,extra=extra,n=len(ids),case_bad=sum(h),example=example))
    out.sort(key=lambda r:(r['distance'],-r['shared'],r['case']))
    return out
