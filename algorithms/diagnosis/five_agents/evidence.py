"""Read only the immutable input snapshot of one five-agent run."""
import gzip,hashlib,json,math,os
from pathlib import Path
from collections import Counter
from statistics import mean
from .measurements import LABELS,METRICS,conditions,event
DATA=Path(os.environ.get('DIAGNOSIS_EVIDENCE','evidence.json'))
def read(path):return json.loads(Path(path).read_text())
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def metric_summary(rows, metric):
    valid = [r["scores"].get(metric) for r in rows]
    values = [v for v in valid if isinstance(v, (int, float)) and math.isfinite(v)]
    return {
        "evaluable": len(values),
        "missing": len(valid) - len(values),
        "mean": mean(values) if values else None,
        "zeros": values.count(0),
        "ones": values.count(1),
    }


def summarize(rows):
    rows = list(rows)
    events = {}
    for key in [*METRICS, "slow", "front", "cross"]:
        eligible = [r for r in rows if key not in ("front", "cross") or key in r["encounters"]]
        flags = [event(r, key) for r in eligible if event(r, key) is not None]
        events[key] = {"failures": sum(flags), "evaluable": len(flags)}
    keys = sorted({key for row in rows for key in row["scores"]})
    return {
        "n": len(rows),
        "reached": sum(r["arrived"] == "reached" for r in rows),
        "not_reached": sum(r["arrived"] == "not_reached" for r in rows),
        "arrival_unknown": sum(r["arrived"] not in ("reached", "not_reached") for r in rows),
        "events": events,
        "metrics": {metric: metric_summary(rows, metric) for metric in keys},
    }


def overlaps(rows):
    """Keep temporal low-speed evidence separate from the final endpoint."""
    result = Counter()
    for row in rows:
        slow = bool(event(row, "slow"))
        collision = bool(event(row, "collision"))
        result["slow_and_collision" if slow and collision else
               "slow_without_collision" if slow else
               "collision_without_slow" if collision else "neither"] += 1
        if not slow:
            continue
        first = row["first"]
        if first is None:
            result["slow_no_native_contact"] += 1
        elif row["longest"][0] < first - 1e-7:
            result["longest_slow_started_before_native_contact"] += 1
        else:
            result["longest_slow_started_at_or_after_native_contact"] += 1
    return dict(result)


_snapshot = None


def snapshot():
    global _snapshot
    if _snapshot is None:
        _snapshot = read(DATA)
    return _snapshot


def overview():
    data = snapshot()
    result = {k: data[k] for k in ("scope", "overall", "groups", "comfort_components",
        "low_speed_collision_overlap", "low_speed_measurement_note", "native_long_low_speed_count") if k in data}
    result["findings"] = [{k: v for k, v in f.items() if k in (
        "key", "title", "group", "bad", "n", "overall")} for f in data["findings"].values()]
    return result


def compare_groups(dimension, metric):
    if dimension not in ("task", "family", "density", "interaction"):
        raise ValueError("dimension must be task, family, density, or interaction")
    data = snapshot()
    known = set(METRICS) | {"slow", "front", "cross", "arrival"}
    known.update(data["overall"]["metrics"])
    if metric not in known:
        raise ValueError("Unknown metric " + metric)
    rows = []
    for value, stats in data["groups"][dimension].items():
        summary = {"value": value, "label": LABELS.get(value, value), "total": stats["n"]}
        if metric == "arrival":
            summary.update(reached=stats["reached"], not_reached=stats["not_reached"], unknown=stats["arrival_unknown"])
        elif metric in stats["events"]:
            summary.update(stats["events"][metric])
        else:
            summary.update(stats["metrics"][metric])
        rows.append(summary)
    return {"dimension": dimension, "metric": metric, "groups": rows, "scope": data["scope"]}


def inspect_finding(finding_id):
    data = snapshot()
    if finding_id not in data["findings"]:
        raise ValueError("Unknown finding " + finding_id)
    finding = dict(data["findings"][finding_id])
    finding["non_anomalous_scene_summaries"] = [
        scene_summary(sid) for sid in finding["same_condition_non_anomalous_ids"][:6]
    ]
    return finding


def scene_summary(scene_id):
    data = snapshot()
    if scene_id not in data["scenes"]:
        raise ValueError("Scene is outside this measured cohort")
    return {"scene_id": scene_id, **data["scenes"][scene_id]}


def scene_trace(scene_id, start_s=0, end_s=60):
    """Expose a compact real trajectory window; no inferred controller state."""
    import gzip
    if not 0 <= start_s <= end_s:
        raise ValueError('Invalid time window')
    scene_summary(scene_id)
    cache = globals().get('_players')
    if cache is None:
        path = Path(os.environ.get('DIAGNOSIS_PLAYERS', DATA.parent / 'players.json.gz'))
        if not path.exists():
            return {'available': False, 'reason': '本快照未提供逐帧轨迹输入'}
        cache = json.loads(gzip.decompress(path.read_bytes()))
        globals()['_players'] = cache
    frames = cache[scene_id]['frames']
    rows = []
    for i, frame in enumerate(frames):
        t = frame['time_s']
        if i == 0 or not start_s <= t <= end_s:
            continue
        ego = next(a for a in frame['actors'] if a['ego'])
        prev = next(a for a in frames[i-1]['actors'] if a['ego'])
        speed = math.hypot(ego['x']-prev['x'], ego['y']-prev['y'])/(t-frames[i-1]['time_s'])
        co, si = math.cos(ego['heading']), math.sin(ego['heading'])
        nearby=[]
        for a in frame['actors']:
            if a['ego']:continue
            dx,dy=a['x']-ego['x'],a['y']-ego['y']
            nearby.append({'id':a['id'],'kind':a['kind'],'center_distance_m':round(math.hypot(dx,dy),2),
                          'forward_center_m':round(co*dx+si*dy,2),'lateral_center_m':round(-si*dx+co*dy,2)})
        nearby.sort(key=lambda a:a['center_distance_m'])
        rows.append({'time_s':t,'speed_m_s':round(speed,3),'x':round(ego['x'],2),'y':round(ego['y'],2),
                     'heading_rad':round(ego['heading'],3),'nearest_actors':nearby[:3]})
    step=max(1,len(rows)//18);samples=rows[::step]
    if rows and samples[-1]!=rows[-1]:samples.append(rows[-1])
    return {'available':True,'scene_id':scene_id,'window':[start_s,end_s],'samples':samples,
            'note':'速度由原生位置差分；距离为参与者中心距离，不能当作车身间隙。未包含模型内部感知、候选轨迹或控制指令。'}


def match_cases(finding_id):
    finding = inspect_finding(finding_id)
    return {
        "finding_id": finding_id, "execution": finding["case_matching_execution"],
        "eligible": finding["eligible_cases"], "tie_count": finding["ranking_tie_count"],
        "matches": finding["case_matches"],
    }


def validate_claim(finding_id, n, failures):
    """Recompute the requested group from per-scene observations, not the prose."""
    if type(n) is not int or type(failures) is not int:
        raise ValueError("Counts must be integers")
    data = snapshot()
    finding = data["findings"].get(finding_id)
    if finding is None:
        raise ValueError("Unknown finding " + finding_id)
    recomputed = next(g for g in conditions(data["scenes"], finding_id) if g["label"] == finding["group"])
    return {
        "finding_id": finding_id, "group": finding["group"],
        "valid": (recomputed["n"], recomputed["bad"]) == (n, failures),
        "expected_n": recomputed["n"], "expected_failures": recomputed["bad"],
        "supporting_scene_ids": [sid for sid in recomputed["ids"] if event(data["scenes"][sid], finding_id)],
        "same_condition_non_anomalous_ids": [sid for sid in recomputed["ids"] if event(data["scenes"][sid], finding_id) is False],
        "snapshot_sha256": digest(DATA),
    }


