"""HEAD metrics for recorded east/west-campus scenes and declared result imports.

Recorded checks describe the supplied trajectory, not an unexecuted target policy.
Native road_departure_event/arrival events cannot be inferred reliably from a route drawing and
remain unavailable until a simulator supplies them. No unavailable value is zeroed.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from .native_boundary import PERFORMANCE_METRICS, normalize_native_event_type


METRIC_KEYS = PERFORMANCE_METRICS
_EVALUATION = Path(__file__).resolve().parent / "evaluation"


def _head_module(name: str):
    path = _EVALUATION / (name + ".py")
    spec = importlib.util.spec_from_file_location("_autodiagnose_head_" + name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"HEAD evaluation source is unavailable: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_metrics = _head_module("closed_loop_metrics")
_scores = _head_module("compute_puffer_nuplan_style_scores")
_SOURCE_HASHES = {
    name: hashlib.sha256((_EVALUATION / name).read_bytes()).hexdigest()
    for name in ("closed_loop_metrics.py", "compute_puffer_nuplan_style_scores.py")
}


def protocol_metadata(dt: float = 0.1) -> dict[str, Any]:
    """Return the actual imported HEAD thresholds, formula, and source pins."""
    return {
        "version": "autodiagnose_recorded_check_v1",
        "head_metrics": _metrics.metric_metadata(dt),
        "aggregate_score_formula_version": _scores.FORMULA_VERSION,
        "aggregate_score_weights": dict(_scores.WEIGHTS),
        "aggregate_score_formula": "(1-collision_event)*(1-road_departure_event)*(5*destination_reached+5*ttc_pass+2*comfort_pass)/12",
        "metric_order": list(METRIC_KEYS),
        "source_sha256": dict(_SOURCE_HASHES),
        "scope": "all_valid_recorded_frames; no policy takeover or simulated rollout",
        "unavailable": ["road_departure_event", "destination_reached", "aggregate_score"],
    }


def _number(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        return _number(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _actor_type(value: Any) -> int:
    if value in (1, "1", "VEHICLE", "vehicle", "CAR", "car"):
        return 1
    if value in (2, "2", "PEDESTRIAN", "pedestrian"):
        return 2
    if value in (3, "3", "CYCLIST", "cyclist", "bicycle"):
        return 3
    return 0


def _states(scene: dict[str, Any]):
    actors = scene.get("actors") or []
    ego_slots = [i for i, actor in enumerate(actors) if actor.get("is_ego")]
    if len(ego_slots) != 1:
        raise ValueError("场景必须包含且仅包含一辆明确标记的自车。")
    count = len(actors)
    total = int(scene.get("length") or max(len(actor.get("positions", [])) for actor in actors))
    dt = _number(scene.get("dt"))
    if dt is None or not 0 < dt <= 10:
        raise ValueError("场景 dt 必须是 0 至 10 秒之间的有限正数。")
    if not 1 <= total <= 100000:
        raise ValueError("场景帧数必须在 1 至 100000 之间。")
    # Never invent motion from missing velocity/heading. An incomplete state is invalid.
    frames = []
    for frame_index in range(total):
        frame = {
            name: np.zeros(count, dtype=bool if name in ("valid", "stopped") else np.float64)
            for name in _metrics.STATE_FIELDS
        }
        for slot, actor in enumerate(actors):
            frame["id"][slot] = slot
            frame["type"][slot] = _actor_type(actor.get("type"))
            for field in ("length", "width"):
                raw = actor.get(field)
                if isinstance(raw, (tuple, list)):
                    raw = raw[frame_index] if frame_index < len(raw) else None
                frame[field][slot] = _number(raw) or 0.0
            positions, velocities = actor.get("positions", []), actor.get("velocities", [])
            headings, valid = actor.get("headings", []), actor.get("valid", [])
            complete = all(frame_index < len(values) for values in (positions, velocities, headings, valid))
            if not complete or not bool(valid[frame_index]):
                continue
            position, velocity = positions[frame_index], velocities[frame_index]
            if not isinstance(position, (list, tuple)) or len(position) < 2:
                continue
            if not isinstance(velocity, (list, tuple)) or len(velocity) < 2:
                continue
            values = [*position[:2], *velocity[:2], headings[frame_index]]
            if any(_number(value) is None for value in values):
                continue
            if frame["length"][slot] <= 0 or frame["width"][slot] <= 0:
                continue
            frame["x"][slot], frame["y"][slot] = position[:2]
            frame["vx"][slot], frame["vy"][slot] = velocity[:2]
            frame["heading"][slot] = headings[frame_index]
            frame["valid"][slot] = True
        frames.append(frame)
    return actors, frames, ego_slots[0], dt


def _boxes_overlap(first: dict, second: dict, i: int, j: int) -> bool:
    delta = np.array([second["x"][j] - first["x"][i], second["y"][j] - first["y"][i]])
    a, b = first["heading"][i], second["heading"][j]
    first_axes = (np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)]))
    second_axes = (np.array([math.cos(b), math.sin(b)]), np.array([-math.sin(b), math.cos(b)]))
    for axis in (*first_axes, *second_axes):
        radius_first = 0.5 * (
            first["length"][i] * abs(float(first_axes[0] @ axis))
            + first["width"][i] * abs(float(first_axes[1] @ axis))
        )
        radius_second = 0.5 * (
            second["length"][j] * abs(float(second_axes[0] @ axis))
            + second["width"][j] * abs(float(second_axes[1] @ axis))
        )
        if abs(float(delta @ axis)) > radius_first + radius_second:
            return False
    return True


def evaluate_recorded_scene(scene: dict[str, Any]) -> dict[str, Any]:
    """Compute actual HEAD TTC/comfort on log states; do not claim target metrics."""
    actors, frames, ego, dt = _states(scene)
    count, total = len(actors), len(frames)
    focal = np.zeros(count, dtype=bool)
    focal[ego] = True
    row = _metrics.compute_closed_loop_metric_rows(frames, [0, count], dt, focal_mask=focal)[0]
    stacked = {name: np.stack([frame[name] for frame in frames]) for name in _metrics.STATE_FIELDS}
    valid = stacked["valid"].astype(bool)
    comfort = _metrics._comfort_results(
        stacked["vx"], stacked["vy"], stacked["heading"], stacked["id"],
        stacked["respawn_count"], valid, stacked["stopped"].astype(bool), stacked["type"], dt,
    )
    comfort_valid, comfort_checks, _, component_checks, _, _ = comfort
    performance_metrics = dict.fromkeys(METRIC_KEYS)
    performance_metrics["ttc_pass"] = float(row["ttc_within_bound_rate"]) if row["ttc_metric_agents"] else None
    performance_metrics["comfort_pass"] = float(row["comfortable_rate"]) if row["comfort_metric_agents"] else None
    ego_valid = valid[:, ego]
    events, ttc_curve, collision_frames = [], [], []
    active_collisions: set[int] = set()
    previous_ttc_fail = previous_comfort_fail = False
    for index, frame in enumerate(frames):
        ttc_value = None
        if frame["valid"][ego] and frame["type"][ego] == _metrics.VEHICLE_TYPE:
            indices = np.flatnonzero(frame["valid"])
            ttc_values = _metrics._directed_frame_ttc(
                np.column_stack((frame["x"][indices], frame["y"][indices])),
                np.column_stack((frame["vx"][indices], frame["vy"][indices])),
                frame["heading"][indices], frame["length"][indices], frame["width"][indices],
            )
            ttc_value = float(ttc_values[int(np.flatnonzero(indices == ego)[0])])
        ttc_curve.append(ttc_value)
        position = [float(frame["x"][ego]), float(frame["y"][ego])] if frame["valid"][ego] else None
        colliding = {
            slot for slot in range(count)
            if slot != ego and frame["valid"][ego] and frame["valid"][slot]
            and _boxes_overlap(frame, frame, ego, slot)
        }
        if colliding:
            collision_frames.append(index)
        for other in sorted(colliding - active_collisions):
            events.append({
                "type": "collision_event", "frame": index, "time_s": index * dt,
                "position": position, "actors": [actors[ego]["id"], actors[other]["id"]],
                "source": "recorded_oriented_box_overlap", "evidence": {
                    "geometry": "oriented_rectangles", "scope": "recorded trajectory",
                    "note": "日志帧包围盒相交；不是目标模型闭环碰撞事件。",
                },
            })
        active_collisions = colliding
        ttc_fail = ttc_value is not None and ttc_value < _metrics.TTC_THRESHOLD_SECONDS
        if ttc_fail and not previous_ttc_fail:
            events.append({
                "type": "ttc", "frame": index, "time_s": index * dt, "position": position,
                "actors": [actors[ego]["id"]], "source": "HEAD.closed_loop_metrics_v2",
                "evidence": {"ttc_seconds": ttc_value, "threshold_seconds": _metrics.TTC_THRESHOLD_SECONDS},
            })
        previous_ttc_fail = ttc_fail
        comfort_fail = bool(comfort_valid[index, ego] and not comfort_checks[index, ego])
        if comfort_fail and not previous_comfort_fail:
            failed = [name for name, check in component_checks.items() if not check[index, ego]]
            events.append({
                "type": "comfort", "frame": index, "time_s": index * dt, "position": position,
                "actors": [actors[ego]["id"]], "source": "HEAD.closed_loop_metrics_v2",
                "evidence": {"failed_components": failed, "thresholds": dict(_metrics.COMFORT_THRESHOLDS)},
            })
        previous_comfort_fail = comfort_fail
    if np.any(ego_valid):
        performance_metrics["collision_event"] = float(bool(collision_frames))
    time = np.arange(total, dtype=float) * dt
    speed = np.hypot(stacked["vx"][:, ego], stacked["vy"][:, ego])
    speed[~ego_valid] = np.nan
    validities = {
        "aggregate_score": {"valid": False, "reason": "缺少原生越界与到达终点事件，综合分不可计算。"},
        "collision_event": {"valid": performance_metrics["collision_event"] is not None, "reason": "仅检查实际记录轨迹的包围盒重叠。", "frames": int(np.sum(ego_valid))},
        "road_departure_event": {"valid": False, "reason": "地图线段不能替代仿真器原生 road_departure_event 事件。"},
        "destination_reached": {"valid": False, "reason": "日志走到末帧不能替代原生 arrive_dest 事件。"},
        "ttc_pass": {"valid": performance_metrics["ttc_pass"] is not None, "frames": int(row["ttc_metric_frames"])},
        "comfort_pass": {"valid": performance_metrics["comfort_pass"] is not None, "frames": int(row["comfort_metric_frames"]), "reason": "短轨迹或无效状态可能不足以计算平滑导数。"},
    }
    return _jsonable({
        "id": "logcheck-" + str(scene["id"]), "scene_id": scene["id"], "map_id": scene["map_id"],
        "model_id": "recorded_log", "model_version": "source-trajectory", "source_kind": "recorded_trajectory_check",
        "status": "completed" if np.any(ego_valid) else "no_valid_ego_frames",
        "performance_metrics": performance_metrics, "validity": validities, "frames": int(np.sum(ego_valid)), "total_frames": total,
        "events": events, "curves": {"time": time, "ttc": ttc_curve, "speed": speed,
            "comfort_valid": comfort_valid[:, ego], "comfort_pass": [bool(comfort_checks[i, ego]) if comfort_valid[i, ego] else None for i in range(total)]},
        "details": {"head_metric_row": row, "collision_frame_count": len(collision_frames),
            "collision_frames": collision_frames, "ego_id": actors[ego]["id"], "duration_s": max(0, total - 1) * dt},
        "protocol": protocol_metadata(dt),
        "source_note": "真实记录轨迹检查，复用 HEAD TTC/舒适性代码。未运行目标模型，不能作为目标闭环评测成绩。",
    })


def _identity(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > 160:
        raise ValueError(f"{field} 必须是 1 至 160 字符的非空字符串。")
    if any(ord(char) < 32 for char in value):
        raise ValueError(f"{field} 不得包含控制字符。")
    return value.strip()


def parse_import(payload: dict[str, Any], scene_ids) -> list[dict[str, Any]]:
    """Validate declared external HEAD results; imports are not verified simulation.

    Format: {model_id, model_version, protocol:{version,...}, records:[
      {scene_id, map_id?, performance_metrics:{all six keys, null permitted}, events?:[]}]}.
    Every available non-aggregate_score metric must be 0 or 1. Scores use the actual HEAD
    formula and cannot be supplied when a prerequisite is unavailable.
    """
    if not isinstance(payload, dict):
        raise ValueError("导入内容必须是包含模型、协议和 records 的 JSON 对象。")
    model_id = _identity(payload.get("model_id"), "model_id")
    if model_id == "recorded_log":
        raise ValueError("recorded_log 保留给源轨迹检查，请声明真实目标模型。")
    model_version = _identity(payload.get("model_version"), "model_version")
    protocol = payload.get("protocol")
    if isinstance(protocol, str):
        protocol = {"version": _identity(protocol, "protocol")}
    if not isinstance(protocol, dict):
        raise ValueError("必须声明 protocol 及其 version。")
    _identity(protocol.get("version", protocol.get("protocol_version")), "protocol.version")
    rows = payload.get("records")
    if not isinstance(rows, list) or not rows or len(rows) > 10000:
        raise ValueError("records 必须包含 1 至 10000 条结果。")
    if isinstance(scene_ids, dict):
        known = set(scene_ids)
        scene_maps = {key: value.get("map_id") for key, value in scene_ids.items() if isinstance(value, dict)}
    else:
        known, scene_maps = set(scene_ids), {}
    output, seen = [], set()
    for index, raw in enumerate(rows):
        if not isinstance(raw, dict):
            raise ValueError(f"records[{index}] 必须是对象。")
        scene_id = _identity(raw.get("scene_id"), "scene_id")
        if scene_id not in known:
            raise ValueError(f"未知场景：{scene_id}")
        if scene_id in seen:
            raise ValueError(f"同次导入不得重复场景：{scene_id}")
        seen.add(scene_id)
        metric_values = raw.get("performance_metrics")
        if not isinstance(metric_values, dict) or set(metric_values) != set(METRIC_KEYS):
            raise ValueError(f"场景 {scene_id} 的 performance_metrics 必须恰好包含六项指标。")
        checked = {}
        for key in METRIC_KEYS:
            value = metric_values[key]
            if value is None:
                checked[key] = None
                continue
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise ValueError(f"{scene_id}.{key} 必须是数值或 null。")
            numeric = _number(value)
            if numeric is None or not 0 <= numeric <= 1 or (key != "aggregate_score" and numeric not in (0, 1)):
                raise ValueError(f"{scene_id}.{key} 超出定义范围。")
            checked[key] = numeric
        required = ("collision_event", "road_departure_event", "destination_reached", "ttc_pass", "comfort_pass")
        formula_score = None
        if all(checked[key] is not None for key in required):
            scored = _scores.score_scenario({
                "collision_rate": checked["collision_event"], "offroad_rate": checked["road_departure_event"],
                "completion_rate": checked["destination_reached"], "ttc_within_bound_rate": checked["ttc_pass"],
                "comfortable_rate": checked["comfort_pass"],
            })
            formula_score = scored[_scores.FORMULA_VERSION]
        if checked["aggregate_score"] is not None and (formula_score is None or abs(checked["aggregate_score"] - formula_score) > 1e-5):
            raise ValueError(f"{scene_id}.aggregate_score 缺少有效前提或与 HEAD strict 公式不符。")
        map_id = raw.get("map_id") or scene_maps.get(scene_id)
        if map_id and scene_maps.get(scene_id) and map_id != scene_maps[scene_id]:
            raise ValueError(f"{scene_id} 的 map_id 与当前场景不一致。")
        supplied_events = raw.get("events", [])
        if not isinstance(supplied_events, list) or len(supplied_events) > 10000:
            raise ValueError(f"{scene_id}.events 必须是数组，最多 10000 条。")
        events = []
        for event in supplied_events:
            event_type = normalize_native_event_type(event.get("type")) if isinstance(event, dict) else None
            if event_type not in ("collision_event", "road_departure_event", "destination_reached", "ttc", "comfort"):
                raise ValueError(f"{scene_id}.events 中的事件类型不受支持。")
            clean = {key: event[key] for key in ("type", "frame", "time_s", "position", "actors", "evidence") if key in event}
            clean["type"] = event_type
            for key in ("frame", "time_s"):
                if key in clean and (_number(clean[key]) is None or float(clean[key]) < 0):
                    raise ValueError(f"{scene_id}.events.{key} 必须是非负有限数。")
            if "position" in clean and (not isinstance(clean["position"], list) or len(clean["position"]) != 2 or any(_number(x) is None for x in clean["position"])):
                raise ValueError(f"{scene_id}.events.position 必须是两个有限坐标。")
            clean["source"] = "user_declared_import"
            events.append(clean)
        record_id = hashlib.sha256(json.dumps([model_id, model_version, scene_id, protocol, checked], sort_keys=True, allow_nan=False).encode()).hexdigest()[:16]
        output.append({
            "id": "import-" + record_id, "scene_id": scene_id, "map_id": map_id,
            "model_id": model_id, "model_version": model_version, "source_kind": "imported_target_results",
            "status": "imported", "performance_metrics": checked,
            "validity": {key: {"valid": checked[key] is not None, "source": "declared_external_result"} for key in METRIC_KEYS},
            "frames": raw.get("frames"), "total_frames": raw.get("total_frames"), "events": events, "curves": {},
            "details": {"computed_head_score": formula_score, "provenance_verified": False}, "protocol": protocol,
            "source_note": "外部导入的目标成绩；仅完成格式与公式核验，未核验真实仿真执行及文件来源。",
        })
    return _jsonable(output)


def analyze_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate only compatible source/model/protocol groups and trace observations."""
    groups: dict[str, list] = {}
    defects = []
    for record in records:
        # Coordinate translations vary by scene but do not change scoring or
        # model/controller settings. Keep them in each record, not group keys.
        protocol = {key: value for key, value in record.get("protocol", {}).items()
                    if key not in {"simulator_to_source_translation"}}
        signature = [record.get("source_kind"), record.get("model_id"), record.get("model_version"), protocol]
        key = hashlib.sha256(json.dumps(signature, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:12]
        groups.setdefault(key, []).append(record)
        performance_metrics = record.get("performance_metrics", {})
        failures = {
            "collision_event": performance_metrics.get("collision_event") == 1,
            "road_departure_event": performance_metrics.get("road_departure_event") == 1,
            "ttc": performance_metrics.get("ttc_pass") == 0,
            "comfort": performance_metrics.get("comfort_pass") == 0,
        }
        for kind, failed in failures.items():
            if not failed:
                continue
            evidence = [event for event in record.get("events", []) if event.get("type") == kind]
            defects.append({
                "id": str(record["id"]) + "-" + kind, "record_id": record["id"], "scene_id": record["scene_id"],
                "map_id": record.get("map_id"), "type": kind, "model_id": record.get("model_id"),
                "model_version": record.get("model_version"), "source_kind": record.get("source_kind"),
                "status": {"recorded_trajectory_check": "recorded_observation", "target_closed_loop": "target_closed_loop_observation"}.get(record.get("source_kind"), "imported_observation"),
                "evidence": evidence, "event_count": len(evidence),
                "note": "观测到的失效表现，不推断因果或可迁移能力弱点。",
            })
    summarized = []
    for key, members in groups.items():
        means, denominators = {}, {}
        for metric in METRIC_KEYS:
            values = [record.get("performance_metrics", {}).get(metric) for record in members]
            values = [float(value) for value in values if value is not None and _number(value) is not None]
            denominators[metric] = len(values)
            means[metric] = sum(values) / len(values) if values else None
        summarized.append({
            "id": key, "source_kind": members[0].get("source_kind"), "model_id": members[0].get("model_id"),
            "model_version": members[0].get("model_version"), "count": len(members),
            "performance_metrics": means, "valid_counts": denominators,
            "protocol": {name: value for name, value in members[0].get("protocol", {}).items()
                         if name not in {"simulator_to_source_translation"}},
        })
    single = summarized[0] if len(summarized) == 1 else None
    return {
        "count": len(records), "groups": summarized, "defects": defects, "defect_count": len(defects),
        "performance_metrics": single["performance_metrics"] if single else dict.fromkeys(METRIC_KEYS),
        "valid_counts": single["valid_counts"] if single else dict.fromkeys(METRIC_KEYS, 0),
        "aggregation": "equal mean across records within identical source/model/version/protocol groups",
        "source_note": "日志检查、真实目标闭环与声明导入成绩分组展示；缺失指标不补零；未到达终点本身不自动归类为驾驶缺陷。",
    }
