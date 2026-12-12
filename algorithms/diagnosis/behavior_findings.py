"""Behavioral findings from measured outcomes, with native timelines when required."""
from collections import Counter, defaultdict
from math import isclose

from ..quality import QUALITY_PROTOCOL
from .finding_rules import finite, gate, validate_rules

COLLISION = "no_ego_at_fault_collisions"
ROAD = "drivable_area_compliance"
PROGRESS = "ego_is_making_progress"
ROUTE = "ego_progress_along_expert_route"
ARRIVAL = "arrival_efficiency"
TASKS = {"straight": "直行", "left": "左转", "right": "右转", "uturn": "掉头"}
EPS = 1e-7


def _binary(value):
    return finite(value) and value in (0, 1)


def _example(row, note, time_s=None, **measurements):
    episode = (row.get("episode") or {}) if row.get("evidence_status") == "verified" else {}
    return {"id": row["scene_id"], "url": episode.get("replay_ref"), "time_s": time_s,
            "note": note, **measurements}


def _observed_time(episode, name):
    event = episode.get("events", {}).get(name) or {}
    timing = episode["timing"]
    t, i = event.get("time_s"), event.get("frame")
    if (event.get("status") == "observed" and event.get("source") and finite(t)
            and type(i) is int and timing["origin_frame"] <= i < timing["native_length"]
            and isclose(t, (i - timing["origin_frame"]) * timing["dt_s"], abs_tol=EPS)):
        return t
    return None


def _native(row):
    """Verify that trajectory windows and outcomes refer to the controlled interval."""
    episode = row.get("episode") or {}
    quality = episode.get("quality_report") or {}
    if (row.get("evidence_status") != "verified" or episode.get("id") != row["scene_id"]
            or not episode.get("replay_ref") or quality.get("protocol_id") != QUALITY_PROTOCOL
            or quality.get("evaluation_scope", {}).get("id") != "model_controlled"):
        return None
    timing = episode.get("timing") or {}
    origin, length, dt = (timing.get(k) for k in ("origin_frame", "native_length", "dt_s"))
    if type(origin) is not int or type(length) is not int or not 0 <= origin < length or not finite(dt) or dt <= 0:
        return None
    end = (length - 1 - origin) * dt
    windows = episode.get("low_windows_10s_s")
    # An empty list is a measured absence. A missing window series is unknown.
    if not isinstance(windows, list):
        return None
    for bounds in windows:
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2 or not all(finite(t) for t in bounds)
                or not 0 <= bounds[0] <= bounds[1] <= end + EPS):
            return None
    arrival = quality.get("arrival", {}).get("status")
    route = row["metrics"].get(ROUTE)
    if arrival not in ("reached", "not_reached") or not finite(route) or not 0 <= route <= 1:
        return None
    return arrival, route, end, windows, quality.get("native_events", {}).get("collision")


def _longest_window(windows, after=0.0):
    # A window may straddle contact. Count only its part in the requested interval.
    qualified = [(max(start, after), end) for start, end in windows
                 if end - max(start, after) >= 10 - EPS]
    return max(qualified, key=lambda w: w[1] - w[0], default=None)


def _add(tags, packet, rules, pattern, task, dimension, title, condition, definition, metrics,
         cohort, examples, contrasts, evidence_type, joint_scores=None, outcome_comparison=""):
    if gate(len(examples), len(cohort), rules):
        return
    observed = f"{condition}共 {len(cohort)} 场，其中 {len(examples)} 场{definition}。"
    example = examples[0]
    if pattern == "road_progress_compound":
        observed += (f"另有 {joint_scores[0, 1]} 场仅可行驶区域合规未通过，"
                     f"{joint_scores[1, 0]} 场仅最低通行进度未通过，{joint_scores[1, 1]} 场两项均通过。"
                     f"场景 {example['id']} 的两项实测评分均为 0。")
    else:
        start, end = example["window_s"]
        contact = (f"在 {example['collision_time_s']:.1f} 秒首次接触，"
                   if pattern == "post_contact_stall" else "")
        observed += (f"场景 {example['id']} 中，车辆{contact}在 {start:.1f} 至 {end:.1f} 秒持续低速，"
                     f"最终完成参考路线的 {example['route_progress']:.1%}。")
        if pattern == "post_contact_stall":
            observed += f"这 {len(cohort)} 场中有 {len(contrasts)} 场在接触后到达终点。"
    tags.append({
        "kind": "behavior_pattern", "pattern_id": pattern, "dimension": dimension, "maneuver": task,
        "id": f"{packet['id']}.pattern.{pattern}.{task or 'all'}",
        "text": title, "condition": condition, "definition": definition, "metric": metrics[0], "metrics": metrics,
        "support": observed + outcome_comparison,
        "numerator": len(examples), "denominator": len(cohort),
        "cohort_scene_ids": cohort, "examples": examples[:4], "contrasts": contrasts[:2],
        "scope": "model_controlled", "evidence_type": evidence_type, "match": None,
    })


def build_behavior_findings(packet, rows, metadata, rules):
    """Derive recurrent patterns within a single measured prefix. Missing data are excluded."""
    rules = validate_rules(rules)
    if packet.get("score_protocol") != QUALITY_PROTOCOL:
        return []
    route_threshold = rules["continuous_thresholds"][ROUTE]
    scene_metadata = metadata.get("items", []) if isinstance(metadata, dict) else metadata or []
    reference = {m["scene_id"]: m.get("maneuver") for m in scene_metadata}
    observed_ids = set()
    cohort, positive, controls = defaultdict(list), defaultdict(list), defaultdict(list)
    joint_scores = defaultdict(Counter)
    low_speed_at_arrival = Counter()
    control_tasks = {}
    for row in rows:
        scene = row["scene_id"]
        if scene in observed_ids or (type(packet.get("round")) is int
                and (type(row.get("round")) is not int or row["round"] > packet["round"])):
            raise ValueError("行为诊断需要当前轮次内不重复的实测场景。")
        observed_ids.add(scene)
        episode = row.get("episode") or {}
        native_task = episode.get("maneuver") if row.get("evidence_status") == "verified" else None
        task = native_task or reference.get(scene)
        if native_task and reference.get(scene) and native_task != reference[scene]:
            task = None
        values = row["metrics"]
        road, progress = values.get(ROAD), values.get(PROGRESS)
        key = ("road_progress_compound", task)
        if task in TASKS and _binary(road) and _binary(progress):
            cohort[key].append(scene)
            joint_scores[task][road, progress] += 1
            if road == progress == 0:
                positive[key].append(_example(row, "同场未满足可行驶区域和最低通行进度要求"))
            elif road == progress == 1:
                controls[key].append(_example(row, "同场道路合规且达到最低通行进度"))

        native = _native(row)
        if native is None:
            continue
        arrival, route, end, windows, collision_recorded = native
        fault = values.get(COLLISION)
        if collision_recorded is False and _binary(road) and road == 1 and _binary(fault) and fault == 1:
            key = ("low_speed_nonarrival", None)
            sustained = _longest_window(windows)
            if arrival == "reached" and end >= 10 - EPS:
                low_speed_at_arrival[sustained is not None] += 1
            if arrival == "not_reached" and end >= 10 - EPS:
                cohort[key].append(scene)
                if sustained and route < route_threshold:
                    positive[key].append(_example(row, "持续低速且未到达", sustained[0],
                                                  window_s=list(sustained), route_progress=route))
                    control_tasks[scene] = task
            elif arrival == "reached" and not sustained and route >= route_threshold:
                controls[key].append(_example(row, "到达终点且未出现连续十秒低速",
                                              _observed_time(episode, "completion"), route_progress=route))
                control_tasks[scene] = task

        contact = _observed_time(episode, "collision")
        if task not in TASKS or not _binary(fault) or fault != 0 or collision_recorded is not True or contact is None:
            continue
        reached_at = _observed_time(episode, "completion")
        if arrival == "reached" and (reached_at is None or reached_at <= contact):
            continue
        if arrival == "not_reached" and end - contact < 10 - EPS:
            continue
        key = ("post_contact_stall", task)
        cohort[key].append(scene)
        window = _longest_window(windows, after=contact)
        if window and arrival == "not_reached" and route < route_threshold:
            positive[key].append(_example(row, "首碰后持续低速且未到达", contact, window_s=list(window),
                                          collision_time_s=contact, route_progress=route))
        elif arrival == "reached":
            controls[key].append(_example(row, "记录首碰后仍到达终点", reached_at,
                                          collision_time_s=contact, arrival_time_s=reached_at, route_progress=route))

    expected = packet.get("stats", {}).get("cumulative", {}).get("selected_count")
    if expected is not None and expected != len(observed_ids):
        raise ValueError("行为诊断需要该轮次完整的已测场景。")
    tags = []
    key = ("low_speed_nonarrival", None)
    examples = positive[key]
    tasks = {control_tasks[r["id"]] for r in examples if control_tasks[r["id"]] in TASKS}
    comparable = [r for r in controls[key] if control_tasks[r["id"]] in tasks]
    completed = sum(low_speed_at_arrival.values())
    arrival_comparison = ""
    if completed:
        arrival_comparison = (f"同一测试中，另有 {completed} 场满足相同的无碰撞、道路合规和速度记录条件并到达终点，"
                              f"其中 {low_speed_at_arrival[True]} 场出现过上述持续低速时段。")
    _add(tags, packet, rules, *key, "无碰撞条件下的任务推进", "无碰撞时持续低速，最终未到达",
         "未到达且原生记录无碰撞、责任碰撞和道路合规项均通过，并有至少十秒有效速度记录的已测场景",
         f"车速连续至少 10 秒低于 0.5 米/秒，参考路线推进率低于 {route_threshold:.0%}",
         [ROUTE, ARRIVAL, COLLISION, ROAD], cohort[key], examples, comparable, "native_trajectory",
         outcome_comparison=arrival_comparison)
    for task, name in TASKS.items():
        key = ("post_contact_stall", task)
        _add(tags, packet, rules, *key, "碰撞后的行程恢复", f"{name}场景中首次接触后持续低速，最终未到达",
             f"记录到首碰且责任碰撞规避项未通过、可判定接触后结局的已测{name}场景",
             f"首碰之后车速连续至少 10 秒低于 0.5 米/秒，参考路线推进率低于 {route_threshold:.0%}，并且未到达终点",
             [COLLISION, ROUTE, ARRIVAL], cohort[key], positive[key], controls[key], "native_timeline")
        key = ("road_progress_compound", task)
        _add(tags, packet, rules, *key, "道路保持与任务推进", f"{name}场景中越界与推进不足并存",
             f"道路合规与最低通行进度两项均可评价的已测{name}场景",
             "既未满足可行驶区域要求，也未达到最低通行进度",
             [ROAD, PROGRESS], cohort[key], positive[key], controls[key], "joint_measured_scores",
             joint_scores=joint_scores[task])
    return tags
