"""Conditioned labels with same-scene evidence under the HEAD quality contract."""
from ..quality import QUALITY_BINARY, QUALITY_FAILURE_LABELS

def quality_labels(packet, rows):
    labels = []
    tasks = {"straight":"直行", "left":"左转", "right":"右转", "uturn":"掉头", None:"已测"}
    for task, title in tasks.items():
        group = [r for r in rows if r.get("maneuver") == task]
        for metric in sorted(QUALITY_BINARY):
            cohort = [r for r in group if r["metrics"].get(metric) is not None]
            bad = [r for r in cohort if r["metrics"][metric] == 0]
            if len(cohort) < 3 or len(bad) < 2: continue
            good = [r for r in cohort if r["metrics"][metric] == 1]
            match = next((m for m in packet["matches"] if m["metric_id"] == metric), None)
            def example(r):
                return {"id":r["id"], "url":r.get("replay_ref"), "time_s":None,
                        "note": "接管后" + QUALITY_FAILURE_LABELS[metric] if r in bad else "同项通过的已测对照"}
            labels.append({"id":packet["id"]+".quality."+str(task)+"."+metric,
                "text":title+"场景"+QUALITY_FAILURE_LABELS[metric], "metric":metric,
                "support":f"接管后累计已测{title}场景中，{len(bad)}/{len(cohort)} 场{QUALITY_FAILURE_LABELS[metric]}。",
                "numerator":len(bad), "denominator":len(cohort),
                "examples":[example(r) for r in bad[:4]], "contrasts":[example(r) for r in good[:2]],
                "match":None if not match else {k:match[k] for k in ('cases','criterion','value','evaluated_scenes')},
                "scope":"head_driving_quality_v2 / model_controlled"})
    return labels
