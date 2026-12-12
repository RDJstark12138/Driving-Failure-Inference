"""Select the controlled interval, preserving one physical boundary state.

All stamps remain on the original recording clock. The first retained frame is
an initial condition, not an evaluated action. No warmup event is inherited.
"""
from copy import deepcopy
import numpy as np


def controlled_inputs(inputs):
    if inputs.get('evaluation_scope', {}).get('id') == 'model_controlled':
        return inputs
    result = dict(inputs)
    raw = inputs.get('raw_frames', inputs['frames'])
    first = inputs.get('takeover_frame')
    if first is None:
        stages = [f.get('closed_loop_stage', f.get('metrics', {}).get('closed_loop_stage')) for f in raw]
        first = next((i for i, stage in enumerate(stages) if stage in ('inference', 'controlled', 'model')), None)
        if first is None and any(stage == 'warmup' for stage in stages):
            raise ValueError('录制中没有模型接管后的动作，不能评价目标模型。')
        if first is None:
            if inputs.get('requires_takeover_marker'):
                raise ValueError('学习模型录像缺少接管标记，不能把预热计为模型表现。')
            first = 1  # A controller active from reset: frame 0 is its initial state.
    if type(first) is not int or not 0 <= first < len(raw):
        raise ValueError('模型接管帧无效。')
    first = max(first, 1)
    anchor = first - 1
    selected = deepcopy(raw[anchor:])
    if len(selected) < 16:
        raise ValueError('接管后的轨迹不足 16 帧，不能计算完整驾驶质量。')
    selected[0]['metrics'] = dict(selected[0].get('metrics', {}))
    for event in ('collision', 'out_of_road', 'arrive_dest'):
        selected[0]['metrics'][event] = False
    selected[0]['done'] = False
    start = float(selected[0]['stamp'])
    stamps = np.asarray([f['stamp'] for f in selected], float)
    grid = np.arange(int((stamps[-1]-start)/.1+1e-5)+1)*.1 + start
    right = np.minimum(np.searchsorted(stamps, grid), len(stamps)-1)
    left = np.maximum(right-1, 0)
    indices = np.where(abs(stamps[left]-grid) <= abs(stamps[right]-grid)+1e-9, left, right)
    if len(set(indices)) != len(indices) or np.max(abs(stamps[indices]-grid)) > .051:
        raise ValueError('接管后录制不能对齐至 10 Hz。')
    # Reference and ego use the same episode clock. Keep the goal, remove only
    # the historical prefix for progress evaluation. Arrival geometry stays full-route.
    reference = np.asarray(inputs['reference'])
    offset_s = start - float(raw[0]['stamp'])
    offset = int(round(offset_s/.1))
    if offset >= len(reference)-2:
        raise ValueError('模型接管时参考路线已结束，无法评价剩余任务。')
    arrivals = [dict(stamp=f['stamp'], xy=[f['ego']['x'], f['ego']['y']],
                     out_of_road=bool(f.get('metrics', {}).get('out_of_road')),
                     arrive_dest=bool(f.get('metrics', {}).get('arrive_dest')),
                     done=bool(f.get('done'))) for f in selected]
    # Imported replay adapters may carry terminal flags in a separate stream.
    old_arrivals = {round(float(a['stamp']), 6): a for a in inputs.get('arrival_observations', [])}
    for a in arrivals[1:]:
        old = old_arrivals.get(round(float(a['stamp']), 6), {})
        a['done'] = bool(old.get('done', a['done']))
    from .road_compliance import audit_road_events
    offroad, road_audit = audit_road_events(inputs['features'], inputs.get('dataset'), inputs['offset'], arrivals)
    collisions = [f['stamp'] for f in selected[1:] if f.get('metrics', {}).get('collision')]
    result.update(frames=[selected[int(i)] for i in indices], raw_frames=selected,
                  sample_grid=grid-start, reference=reference[offset:],
                  native_collision=bool(collisions), native_collision_frames=len(collisions),
                  native_collision_first_stamp_s=float(collisions[0])-start if collisions else None,
                  native_offroad=offroad, road_audit=road_audit,
                  arrival_observations=arrivals,
                  arrival_reference=reference.copy(),
                  arrival_reference_offset_s=offset_s,
                  arrival_history=[dict(stamp=f['stamp'],xy=[f['ego']['x'],f['ego']['y']]) for f in raw[:anchor]],
                  recorded_frames=len(selected),
                  evaluation_scope=dict(id='model_controlled', takeover_frame=first,
                      first_controlled_stamp_s=float(raw[first]['stamp']),
                      boundary_frame=anchor, time_origin_s=start,
                      excluded_frames=anchor, controlled_frames=len(raw)-first,
                      original_recorded_frames=len(raw), reference_offset_s=offset_s,
                      arrival_policy='full_route_finish_post_takeover_clock_v1',
                      warmup_events={k: sum(bool(f.get('metrics', {}).get(k)) for f in raw[:first])
                                     for k in ('collision', 'out_of_road', 'arrive_dest')}))
    return result
