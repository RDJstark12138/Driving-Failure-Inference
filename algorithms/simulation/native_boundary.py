"""Translate native simulator/HEAD fields to AutoDiagnose performance names."""
from __future__ import annotations

PERFORMANCE_METRICS = (
    "aggregate_score", "collision_event", "road_departure_event",
    "destination_reached", "ttc_pass", "comfort_pass",
)

# These are native physics event labels, not public performance metric names.
# Historical HEAD recordings retain them even when the diagnostic schema changes.
_NATIVE_EVENT_NAMES = {
    "collision": "collision_event",
    "offroad": "road_departure_event",
    "completion": "destination_reached",
}


def normalize_native_event_type(value):
    """Return the canonical event name while accepting native recorded labels."""
    if not isinstance(value, str):
        return None
    return _NATIVE_EVENT_NAMES.get(value, value)


def native_event_flags(info):
    """Read unchanged MetaDrive event fields and expose canonical event names."""
    return {
        "collision_event": any(bool(info.get(key)) for key in (
            "crash_vehicle", "crash_object", "crash_human", "crash_building", "crash_sidewalk")),
        "road_departure_event": bool(info.get("out_of_road")),
        "destination_reached": bool(info.get("arrive_dest")),
    }


def performance_from_head_result(result, *, has_observations):
    """Convert HEAD EvaluationV2 rates without changing their numeric meaning."""
    metrics = dict.fromkeys(PERFORMANCE_METRICS)
    if not has_observations:
        return metrics
    row = result.get("metrics", {})
    metrics.update(
        collision_event=float(row.get("collision_rate", 0.0)),
        road_departure_event=float(row.get("offroad_rate", 0.0)),
        destination_reached=float(row.get("completion_rate", 0.0)),
    )
    metrics["ttc_pass"] = row.get("ttc_within_bound_rate") if result["validity"]["ttc"] else None
    metrics["comfort_pass"] = row.get("comfortable_rate") if result["validity"]["comfort"] else None
    metrics["aggregate_score"] = row.get("head_nuplan_style_strict_score")
    return metrics
