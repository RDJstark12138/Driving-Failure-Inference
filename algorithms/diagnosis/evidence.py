"""Build a report from selected closed-loop episodes and same-scene case responses."""
from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from ..matrices.io import PERFORMANCE_METRICS
from ..quality import QUALITY_METRICS, QUALITY_BINARY, QUALITY_LABELS, QUALITY_FAILURE_LABELS
from ..simulation.native_boundary import normalize_native_event_type
from .labels import build_labels, native_outcome_labels

BEHAVIOR_NAMES = dict(zip((
    "interaction_risk_mitigation_shortfall", "low_speed_recovery_wait",
    "navigation_reference_path_deviation", "front_vehicle_passage_action",
), ("交互风险缓解不足", "低速通行恢复等待", "导航参考路径偏差", "前车通行主动程度")))
NATIVE_NAMES = dict(zip(PERFORMANCE_METRICS, ("综合得分", "碰撞", "越界", "未完成", "TTC 未通过", "舒适性未通过")))
METRIC_NAMES = {**NATIVE_NAMES, **BEHAVIOR_NAMES}
FAILURES = dict(zip(PERFORMANCE_METRICS[1:], (1, 1, 0, 0, 0)))
FAILURES.update({key: 0 for key in QUALITY_BINARY})
NATIVE_NAMES.update(QUALITY_LABELS)
METRIC_NAMES.update(QUALITY_LABELS)
METRIC_NAMES.update(QUALITY_FAILURE_LABELS)
EVENTS = {
    "collision": ("collision_event", 1, "首碰"),
    "offroad": ("road_departure_event", 1, "首次越界"),
    "completion": ("destination_reached", 1, "到达"),
    "ttc": ("ttc", 0, "首次低 TTC"),
    "comfort": ("comfort", 0, "首次舒适性超限"),
}
COMPONENTS = ("longitudinal_acceleration", "longitudinal_jerk")


def _point(value):
    if value is None or math.isnan(float(value)):
        return None
    value = float(value)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Metric values must be finite in [0,1] or unavailable")
    return value


def _low_speed_windows(replay, start, length, dt, end_frame):
    ego = [actor for actor in replay.get("actors", []) if actor.get("is_ego")]
    if len(ego) != 1:
        return None
    actor = ego[0]
    velocities, valid = actor.get("velocities", []), actor.get("valid", [])
    if len(velocities) < length or len(valid) < length:
        return None
    windows, begin = [], None
    for frame in range(start, end_frame + 2):
        if frame <= end_frame:
            if not valid[frame] or velocities[frame] is None:
                return None
            velocity = velocities[frame][:2]
            if len(velocity) != 2 or not all(math.isfinite(v) for v in velocity):
                return None
            if math.hypot(*velocity) < 0.5:
                if begin is None:
                    begin = frame
                continue
        if begin is not None:
            if (frame - 1 - begin) * dt >= 10.0 - 1e-9:
                windows.append([(begin - start) * dt, (frame - 1 - start) * dt])
            begin = None
    return windows


def episode_evidence(episode, *, replay_ref=None, maneuver=None, family=None, density=None, behavior=None):
    """Normalize an actual simulator episode. The report clock starts at takeover."""
    record = episode["record"]
    if record.get("status") not in ("completed", "no_takeover"):
        raise ValueError("Expected a completed episode or an observed no-takeover termination")
    if record.get("source_kind") != "target_closed_loop":
        raise ValueError("Target feedback requires a native closed-loop record")
    values = {key: _point(record["performance_metrics"].get(key)) for key in PERFORMANCE_METRICS}
    if any(values[key] not in (None, 0, 1) for key in FAILURES if key in values):
        raise ValueError("Original event and pass metrics must be binary")
    for key, row in record.get("validity", {}).items():
        if key in values and row.get("valid") is False:
            values[key] = None
    behavior = behavior or {}
    for key, result in behavior.items():
        if key not in BEHAVIOR_NAMES or not isinstance(result, Mapping):
            raise ValueError(f"Invalid behavior metric {key}")
        if "value" not in result or not isinstance(result.get("status"), str):
            raise ValueError(f"Behavior metric {key} requires value and status")
        value = _point(result["value"])
        if (result["status"] == "point") != (value is not None):
            raise ValueError(f"Behavior metric {key} must expose point values only")
        values[key] = value
    replay = episode.get("replay") or {}
    if replay.get("scene_id", record["scene_id"]) != record["scene_id"]:
        raise ValueError("Replay scene does not match episode")
    origin = replay.get("takeover_frame")
    length, dt = replay.get("length"), replay.get("dt")
    has_clock = (isinstance(origin, int) and not isinstance(origin, bool)
                 and isinstance(length, int) and 0 <= origin < length
                 and isinstance(dt, (int, float)) and math.isfinite(dt) and dt > 0)
    if not has_clock:
        origin, length, dt = None, None, None
    native_events = {}
    comfort_components = {}
    for name, (native_type, expected, label) in EVENTS.items():
        metric = {"ttc": "ttc_pass", "comfort": "comfort_pass"}.get(name, native_type)
        candidates = []
        if has_clock and values[metric] == expected:
            for event in record.get("events", []):
                frame = event.get("frame")
                if (normalize_native_event_type(event.get("type")) == native_type
                        and isinstance(frame, int) and not isinstance(frame, bool)
                        and origin <= frame < length):
                    candidates.append(event)
        first = min(candidates, key=lambda event: event["frame"], default=None)
        native_events[name] = {
            "label": label, "time_s": None if first is None else (first["frame"] - origin) * dt,
            "frame": None if first is None else first["frame"],
            "status": ("observed" if first else "unavailable" if values[metric] is None else
                       "time_unknown" if values[metric] == expected else "not_observed"),
            "source": None if first is None else first.get("source"),
        }
        if name == "comfort":
            for event in candidates:
                for component in event.get("evidence", {}).get("failed_components", ()):
                    if component in COMPONENTS:
                        moment = (event["frame"] - origin) * dt
                        comfort_components[component] = min(moment, comfort_components.get(component, moment))
    adverse_frames = [native_events[key]["frame"] for key in ("collision", "offroad")
                      if native_events[key]["frame"] is not None]
    low_windows = None
    if has_clock and all(values[key] == 0 for key in ("collision_event", "road_departure_event")):
        low_windows = _low_speed_windows(replay, origin, length, dt, min(adverse_frames, default=length - 1))
    match_values = {name: values[key] for name, key in zip(
        ("score", "collision", "offroad", "completion", "ttc_strict", "comfort_strict"), PERFORMANCE_METRICS)}
    return {
        "id": record["scene_id"], "replay_ref": replay_ref, "metrics": values, "values": match_values,
        "maneuver": maneuver, "family": family, "density": density, "events": native_events,
        "timing": {"origin_frame": origin, "native_length": length, "dt_s": dt},
        "low_windows_10s_s": low_windows,
        "pre_error_comfort_components_s": (
            comfort_components if values["comfort_pass"] == 1 or comfort_components else None),
        "behavior": behavior, "behavior_clock": "simulator_start",
    }


def _stats(rows, metrics):
    result = {}
    for key in metrics:
        values = [row["metrics"][key] for row in rows if row["metrics"].get(key) is not None]
        result[key] = {"evaluable": len(values), "unavailable": len(rows) - len(values),
                       "mean": math.fsum(values) / len(values) if values else None}
        if key in FAILURES:
            result[key]["failures"] = sum(value == FAILURES[key] for value in values)
    return {"selected_count": len(rows), "metrics": result}


def _matches(rows, cube, case_ids, metrics):
    indices = [row["scene_index"] for row in rows]
    names = dict(zip(PERFORMANCE_METRICS, ("score", "collision", "offroad", "completion", "ttc_strict", "comfort_strict")))
    result = []
    for column, metric in enumerate(metrics):
        target = np.array([row["metrics"].get(metric) for row in rows], dtype=float)
        details = []
        for case, reference in zip(case_ids, cube[:, indices, column]):
            common = np.isfinite(target) & np.isfinite(reference)
            truth, prediction = target[common], reference[common]
            mae, ber = None, None
            if len(truth):
                error = np.abs(truth - prediction)
                mae = float(error.mean())
                if metric in FAILURES and np.unique(truth).size == 2:
                    ber = float((error[truth == 0].mean() + error[truth == 1].mean()) / 2)
            details.append({"case_id": case, "evaluable": len(truth), "MAE": mae, "BER": ber})
        # Compare nearest cases only among those observed over the same complete target subset.
        target_count = int(np.isfinite(target).sum())
        comparable = [row for row in details if target_count and row["evaluable"] == target_count]
        criterion = "BER" if comparable and all(row["BER"] is not None for row in comparable) else "MAE"
        best = min((row[criterion] for row in comparable), default=None)
        result.append({"metric": names.get(metric, metric), "metric_id": metric, "criterion": criterion,
                       "value": best, "evaluated_scenes": target_count,
                       "cases": [row["case_id"] for row in comparable
                                 if math.isclose(row[criterion], best, rel_tol=0, abs_tol=1e-12)],
                       "case_results": details})
    return result


def _claims(packet):
    cumulative = packet["stats"]["cumulative"]
    batch = packet["stats"]["batch"]
    output = [{"id": packet["id"] + ".sample", "text": f"累计实测 {cumulative['selected_count']} 场。"}]
    for metric, value in cumulative["metrics"].items():
        if not value["evaluable"]:
            continue
        title = METRIC_NAMES.get(metric, metric)
        if "failures" in value:
            detail = f"{value['failures']}/{value['evaluable']} 场"
        else:
            detail = f"在 {value['evaluable']} 场可评价记录中均分 {value['mean']:.3f}"
        text = f"累计{title}{detail}。"
        current = batch["metrics"][metric]
        if current["evaluable"] and packet["round"] is not None:
            if "failures" in current:
                text = f"本轮{title} {current['failures']}/{current['evaluable']} 场。" + text
            else:
                text = f"本轮{title}在 {current['evaluable']} 场可评价记录中均分 {current['mean']:.3f}。" + text
        output.append({"id": packet["id"] + "." + metric, "text": text})
    for label in packet["tags"]:
        output.append({"id": label["id"] + ".support", "text": label["support"]})
    for match in packet["matches"]:
        if not match["cases"]:
            continue
        title = METRIC_NAMES.get(match["metric_id"], match["metric_id"])
        cases = "、".join(match["cases"][:4])
        output.append({"id": packet["id"] + ".match." + match["metric_id"],
                       "text": f"{title}在同场可评价成绩上接近 {cases}，{match['criterion']} 为 {match['value']:.3f}。"})
    for index, replay in enumerate(packet["replays"][:4]):
        moments = sorted((event["time_s"], event["label"]) for event in replay["events"].values()
                         if event["time_s"] is not None)
        if moments:
            description = "，".join(f"{time:.1f} 秒{label}" for time, label in moments)
            output.append({"id": f"{packet['id']}.replay.{index}",
                           "text": f"回放 {replay['id']} 记录到{description}。"})
    return output


def build_report(*, batches, episodes, case_cube, case_ids, scene_ids, metrics, report_id="diagnosis",
                 display_metrics=(), only_checkpoint=None):
    """Build checkpoint packets. Each batch carries the selected indices and measured feedback."""
    metrics = tuple(metrics)
    if not metrics or len(set(metrics)) != len(metrics) or any(key not in METRIC_NAMES for key in metrics):
        raise ValueError("Expected unique current performance or behavior metrics")
    if not case_ids or len(set(case_ids)) != len(case_ids) or len(set(scene_ids)) != len(scene_ids):
        raise ValueError("Expected unique case and scene IDs")
    cube = np.asarray(case_cube, dtype=float)
    if cube.shape != (len(case_ids), len(scene_ids), len(metrics)):
        raise ValueError("Case matrix axes disagree with the provided IDs")
    finite = cube[np.isfinite(cube)]
    if np.isinf(cube).any() or np.any((finite < 0) | (finite > 1)):
        raise ValueError("Case responses must be in [0,1] or missing")
    for column, metric in enumerate(metrics):
        if metric in FAILURES and not np.isin(cube[:, :, column][np.isfinite(cube[:, :, column])], (0, 1)).all():
            raise ValueError("Binary case responses must be 0, 1 or missing")
    if not batches:
        raise ValueError("At least one measured batch is required")
    if not isinstance(report_id, str) or not report_id.strip():
        raise ValueError("Expected a nonempty report ID")
    labels_metrics = tuple(dict.fromkeys((*metrics, *display_metrics)))
    completion_matrix = (
        cube[:, :, metrics.index("destination_reached")].astype(object)
        if "destination_reached" in metrics else np.full(cube.shape[:2], None, dtype=object))
    if "destination_reached" in metrics:
        completion_matrix[~np.isfinite(cube[:, :, metrics.index("destination_reached")])] = None
    rounds, seen, seen_ids = [], [], set()

    def packet(round_number, batch, next_selection):
        checkpoint = "final" if round_number is None else f"r{round_number:02}"
        output = {"id": f"{report_id}.{checkpoint}", "round": round_number,
                  "observed_scene_ids": [row["id"] for row in batch],
                  "stats": {"batch": _stats(batch, labels_metrics), "cumulative": _stats(seen, labels_metrics)},
                  "next": next_selection, "matches": _matches(seen, cube, case_ids, metrics)}
        if "driving_quality_score" in metrics:
            from .quality_labels import quality_labels
            from .behavior_findings import build_behavior_findings
            from .finding_rules import BEHAVIOR_TAXONOMY, report_resources

            output["score_protocol"] = "head_driving_quality_v2"
            output["evaluation_scope"] = "model_controlled"
            rules, metadata = report_resources()
            output["capability_taxonomy"] = BEHAVIOR_TAXONOMY
            output["metric_findings"] = [dict(label, kind="metric_finding", match=None)
                                         for label in quality_labels(output, seen)]
            observed = [{"scene_id": row["id"], "round": row["round"], "metrics": row["metrics"],
                         "episode": row, "evidence_status": "verified" if row.get("replay_ref") else "missing"}
                        for row in seen]
            output["tags"] = build_behavior_findings(output, observed, metadata, rules)
        else:
            output["tags"] = build_labels(output, seen, output["observed_scene_ids"], completion_matrix, case_ids)
        if "driving_quality_score" not in metrics and any(r.get("source", {}).get("validation") == "matches_head_native_recording" for r in seen):
            output["evidence_origin"] = "head_native"
            output["tags"] += native_outcome_labels(output, seen, set(output["observed_scene_ids"]), completion_matrix, case_ids)
        ordered = sorted(seen, key=lambda row: (row["id"] not in output["observed_scene_ids"],
                         -sum(event["time_s"] is not None for event in row["events"].values()), row["id"]))
        output["replays"] = [{key: row[key] for key in ("id", "replay_ref", "maneuver", "timing", "events", "behavior", "behavior_clock")}
                             for row in ordered if row["replay_ref"]][:8]
        output["claims"] = _claims(output)
        return output

    for number, record in enumerate(batches):
        indices, feedback = record["indices"], record["feedback"]
        if not indices or len(indices) != len(feedback):
            raise ValueError("Each measured batch needs one feedback row per selected scene")
        rows = []
        for index, measured in zip(indices, feedback):
            if type(index) is not int or not 0 <= index < len(scene_ids):
                raise ValueError("Invalid scene index")
            scene = scene_ids[index]
            if scene in seen_ids:
                raise ValueError(f"Scene selected more than once: {scene}")
            row = dict(episodes[scene], scene_index=index, round=number)
            if row["id"] != scene:
                raise ValueError(f"Episode scene ID mismatch: {scene}")
            vector = [_point(value) for value in measured]
            if vector != [row["metrics"].get(key) for key in metrics]:
                raise ValueError(f"Feedback does not match the selected episode: {scene}")
            rows.append(row)
            seen_ids.add(scene)
        seen.extend(rows)
        if only_checkpoint is None or only_checkpoint == number:
            rounds.append(packet(number, rows, record.get("next")))
    return {"schema": "autodiagnose.diagnosis.report.v1", "case_ids": list(case_ids),
            "metric_order": list(metrics), "rounds": rounds,
            "final": packet(None, [], None) if only_checkpoint in (None, "final") else None}
