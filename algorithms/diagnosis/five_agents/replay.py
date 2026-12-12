import html,json,math
from pathlib import Path
from statistics import mean
from .measurements import event,METRICS
ROOT=Path(__file__).resolve().parent
esc=html.escape
def evidence(key,row):
    possible=lambda name:row['sub'].get('abs_ego_'+name+'_within_bounds')
    if key=='comfort':
        names=[label for k,label in [('lon_acceleration','纵向加速度'),('lon_jerk','纵向加速度变化率'),('lat_acceleration','横向加速度'),('yaw_rate','横摆角速度'),('yaw_acceleration','横摆角加速度'),('jerk','总加速度变化率')] if possible(k)==0]
        return '、'.join(names)+'超限' if names else '舒适性评分未通过'
    if key in ('front','cross'):
        e=row['encounters'][key]
        return f"{e['actor']}，{e['start']:.1f}秒开始接近，{e['confirmed']:.1f}秒确认，{e['first_hit']:.1f}秒同车接触"
    if key=='slow':
        a,b=row['longest'];return f'{a:.1f}–{b:.1f}秒持续低速，最终未到达'
    if key=='ttc':
        value=row['sub'].get('min_time_to_collision')
        return (f'最低预测碰撞时间 {value:.1f}秒' if isinstance(value,(float,int)) else '碰撞时间裕度未通过')+('，有原生碰撞标记' if row['first'] is not None else '，无原生碰撞标记')
    if key=='collision':
        return ('首次原生碰撞标记 %.1f秒'%row['first'] if row['first'] is not None else '责任碰撞规避评分未通过')+('，最终到达' if row['arrived']=='reached' else '，最终未到达')
    if key=='progress':
        ratio=row['scores'].get('ego_progress_along_expert_route')
        return '最低进度未达标'+(f'，参考路线推进率 {100*ratio:.1f}%' if ratio is not None else '')
    return '该项实测未通过'
def clip(folder,key,case,sid,row,player):
    frames=player['frames'];path=folder/'回放'/f'{key}-{case}-{sid}.html'
    anchor=None;actor=None
    if key in ('front','cross'):
        e=row['encounters'][key];anchor=e['first_hit'];actor=e['actor'];label='同车接触'
    elif key=='slow':anchor=row['longest'][0];label='进入长时间低速'
    elif key=='collision' and row['first'] is not None:anchor=row['first'];label='原生首碰'
    elif key=='road' and row.get('offroad') is not None:anchor=row['offroad'];label='首次越界'
    else:label='回放起点'
    index=min(range(len(frames)),key=lambda i:abs(frames[i]['time_s']-anchor)) if anchor is not None else 0
    track=[next((a['x'],a['y']) for a in f['actors'] if a['ego']) for f in frames]
    xs,ys=zip(*track)
    events=[{'label':label,'index':index}]
    if key=='slow':
        events.append({'label':'低速片段结束','index':min(range(len(frames)),key=lambda i:abs(frames[i]['time_s']-row['longest'][1]))})
    data=dict(frames=frames,geometry=player.get('geometry',[]),dt=player.get('dt') or player['timing']['dt'],ego=track,
              anchor=index,events=events,counterpart=actor,bounds=[min(xs)-15,min(ys)-15,max(xs)+15,max(ys)+15],
              label=f'{case} · {sid}',summary=evidence(key,row),note='各模型按自身回放时钟显示。'+('整场评分，播放从首帧开始。' if anchor is None else '打开后定位到事件；按“播放关键片段”回看片段。'))
    template=(ROOT/'player_template.html').read_text()
    template=template.replace('(ms-startMs)/1000','Math.max(0,ms-startMs)/1000')
    if anchor is None:
        template=template.replace('播放关键片段','播放全程').replace("pos=clipStart;begin(clipEnd)","pos=0;begin(frames.length-1)").replace("frames[clipEnd].time_s.toFixed(1)","frames[frames.length-1].time_s.toFixed(1)")
    path.parent.mkdir(exist_ok=True)
    path.write_text(template.replace('__BUNDLE__',json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(',',':')).replace('</','<\\/')))
    return str(path.relative_to(folder))

def facts_for(f,target):
    k=f['key'];rows=[target[s] for s in f['ids']];bad=[r for r in rows if event(r,k)]
    data=dict(发现=f['title'],分组=f['group'],分组异常=[f['bad'],f['n']],总异常和可评价数=f['overall'],
              分组明细=[(g['label'],g['bad'],g['n']) for g in f['groups']],分组异常中到达=sum(r['arrived']=='reached' for r in bad))
    if k=='comfort':
        data['组内子项超限场数']={m:sum(r['sub'].get(m)==0 for r in rows) for m in rows[0]['sub'] if m.endswith('within_bounds')}
    if k=='ttc':data['分组异常中责任碰撞规避通过']=sum(r['scores']['no_ego_at_fault_collisions']==1 for r in bad)
    if k=='progress':data['分组异常中同时长低速且未达']=sum(event(r,'slow') for r in bad)
    if k=='slow':data['分组异常中无原生碰撞标记']=sum(r['first'] is None for r in bad)
    if k in ('front','cross'):
        data['分组内首段速度下降至少1米每秒']=sum(r['encounters'][k]['slowed'] for r in rows)
        data['其中发生同车接触']=sum(r['encounters'][k]['slowed'] for r in bad)
    return data

