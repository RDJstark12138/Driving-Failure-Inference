"""Load actual recorded actors, saved road geometry and an independent reference."""
import json
import math
from pathlib import Path
import numpy as np
from shapely.geometry import LineString

from head_engine.maps.io import read_pickle
from head_recording import RecordingReader


def load_inputs(recording):
    recording = Path(recording)
    reader = RecordingReader(recording)
    try:
        if reader.manifest.get('dropped_records', 0):
            raise ValueError('录制丢帧，无法完整评测。')
        if not reader.manifest.get('complete'):
            raise ValueError('录制尚未结束。')
        frames = []
        offroad = False
        native_collision_frames = 0
        native_collision_first_stamp_s = None
        road_observations = []
        for index in range(len(reader)):
            frame = reader.read(index)['snapshot'].get('frame')
            if not frame:
                continue
            metrics = frame.get('metrics', {})
            if type(metrics.get('out_of_road')) is not bool:
                raise ValueError('录制缺少原生驶离道路事件，无法计算道路合规分。')
            offroad |= bool(metrics.get('out_of_road'))
            stamp = float(frame['stamp'])
            if not math.isfinite(stamp):
                raise ValueError('录制时间无效。')
            if frames and stamp <= float(frames[-1]['stamp']):
                raise ValueError('录制时间必须严格递增。')
            if frames and stamp - float(frames[-1]['stamp']) > .201:
                raise ValueError('录制存在超过 0.2 秒的状态缺口。')
            if metrics.get('collision'):
                native_collision_frames += 1
                if native_collision_first_stamp_s is None:
                    native_collision_first_stamp_s = stamp
            road_observations.append(dict(stamp=stamp,
                xy=[frame['ego']['x'], frame['ego']['y']], out_of_road=metrics['out_of_road'],
                done=bool(frame.get('done')), arrive_dest=bool(metrics.get('arrive_dest'))))
            frames.append(frame)
        if not frames:
            raise ValueError('录制没有主车状态。')
        # Metrics use a fixed 10 Hz sampling grid, matching the uploaded protocol.
        stamps = np.asarray([frame['stamp'] for frame in frames], float)
        grid = np.arange(int((stamps[-1]-stamps[0])/.1+1e-5)+1)*.1+stamps[0]
        indices = np.searchsorted(stamps, grid)
        indices = np.minimum(indices, len(stamps)-1)
        left = np.maximum(indices-1, 0)
        # Resolve midpoint ties consistently toward the earlier observation.
        # Floating-point noise must not reuse .15 s for both .1 and .2 s.
        indices = np.where(np.abs(stamps[left]-grid)<=np.abs(stamps[indices]-grid)+1e-9,left,indices)
        if np.max(np.abs(stamps[indices]-grid)) > .051:
            raise ValueError('轨迹时间无法对齐至 10 Hz。')
        if len(grid) < 16:
            raise ValueError('有效轨迹不足 16 帧（约 1.5 秒），无法计算完整评测。')
        if len(set(indices)) != len(indices):
            raise ValueError('录制频率不足，不能重复使用同一帧充当 10 Hz 状态。')
        raw_frames = frames
        for frame in raw_frames:
            stage = frame.get('closed_loop_stage') or frame.get('metrics', {}).get('closed_loop_stage')
            if stage: frame['closed_loop_stage'] = stage
        frames = [frames[int(index)] for index in indices]
        folder = recording.parent
        if not (folder/'scene.json').is_file():
            raise ValueError('该运行缺少保存的仿真道路和带时间参考轨迹，无法计算完整驾驶评测。')
        scene = json.loads((folder/'scene.json').read_text())
        reference_source = ''
        if scene.get('format') == 'head-engine-rule-scene':
            raw = read_pickle((folder/scene['dataset']/scene['dataset_file']).read_bytes())
            track = raw['tracks'][raw['metadata']['sdc_id']]['state']
            valid = np.asarray(track['valid'], bool).reshape(-1)
            if not valid.all():
                raise ValueError('原始主车参考轨迹存在无效帧。')
            reference = np.asarray(track['position'], float)[:, :2]
            offset = np.asarray(frames[0].get('metrics', {}).get('coordinate_origin_shift'), float)
            if offset.shape != (2,) or not np.isfinite(offset).all():
                raise ValueError('录制缺少原始数据集到仿真地图的坐标平移。')
            reference = reference + offset
            if not np.allclose(reference[0], [frames[0]['ego']['x'], frames[0]['ego']['y']], atol=.03, rtol=0):
                raise ValueError('录制主车初态与保存的参考轨迹不一致。')
            features = raw['map_features']
            reference_source = 'saved_dataset_ego_trajectory'
        else:
            raw = read_pickle((folder/scene['map']).read_bytes())
            features, offset = raw['map_features'], np.zeros(2)
            route = json.loads((folder/scene['reference_route']).read_text())
            line = LineString(np.column_stack([route['x_reference_vector'], route['y_reference_vector']]))
            speed = float(scene['target_speed'])
            if not math.isfinite(speed) or speed <= 0:
                raise ValueError('参考路线缺少有效的目标速度。')
            distances = np.minimum(np.arange(math.ceil(line.length/speed/.1)+1)*speed*.1, line.length)
            reference = np.asarray([[line.interpolate(distance).x, line.interpolate(distance).y] for distance in distances])
            reference_source = 'saved_route_with_configured_target_speed'
        if len(reference) < 2 or not np.isfinite(reference).all():
            raise ValueError('参考轨迹无效。')
        from .road_compliance import audit_road_events
        recorded_offroad = offroad
        offroad, road_audit = audit_road_events(features, raw.get('metadata', {}).get('dataset'),
                                              offset, road_observations)
        return dict(frames=frames, raw_frames=raw_frames, sample_grid=grid-stamps[0],
                    features=features, offset=offset, reference=reference,
                    dataset=raw.get('metadata', {}).get('dataset'),
                    reference_source=reference_source, native_collision=bool(native_collision_frames),
                    native_collision_frames=native_collision_frames,
                    native_collision_first_stamp_s=native_collision_first_stamp_s, native_offroad=offroad,
                    recorded_native_offroad=recorded_offroad, road_audit=road_audit,
                    arrival_observations=road_observations,
                    recorded_frames=len(reader), end_reason=reader.manifest.get('end_reason'),
                    runtime_error=reader.manifest.get('runtime_error'))
    finally:
        reader.close()
