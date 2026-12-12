"""Measure four behavior axes from a single normalized native episode."""

from ...matrices import BEHAVIOR4_METRICS
from ..numeric.vendor.geometry_metrics import compute_geometry_metrics
from .front_action import measure_front_action
from .local_geometry import FrameSeries
from .recovery_wait import PARAMETERS, opportunity, support
from .risk_mitigation import measure_risk
from .source_context import source_context

SCHEMA = "autodiagnose.behavior4.v1"


def _measure_wait(episode, context):
    frames, _, _, _ = support(episode)
    if not context or not frames:
        return {"status": "unknown", "value": None, "events": []}
    if not context.get("lane_segments") or not context.get("reference_route"):
        return {
            "status": "unknown",
            "value": None,
            "events": [],
            "reason": "source_route_unavailable",
        }
    result = opportunity(
        episode,
        context,
        {"window_s": [frames[0]["time_s"], frames[-1]["time_s"]]},
        PARAMETERS,
        PARAMETERS["forecast_horizon_s"],
    )
    events = result["events"]
    if not events:
        return {
            "status": "unknown",
            "value": None,
            "events": [],
            "reason": result["status"],
        }
    censored = any(event["status"] != "measured" for event in events)
    delays = [
        (
            event["delay_s"]
            if event["status"] == "measured"
            else event["delay_lower_bound_s"]
        )
        for event in events
    ]
    worst = max(delays)
    score = worst / (worst + 2.0)
    if censored:
        return {
            "status": "censored",
            "value": None,
            "lower_bound": score,
            "upper_bound": 1.0,
            "events": events,
        }
    return {"status": "point", "value": score, "events": events}


def _measure_path(episode, context):
    path = compute_geometry_metrics(episode, context, include_path_contributions=True)[
        "path_following"
    ]
    if not path["valid"]:
        return {
            "status": "unknown",
            "value": None,
            "events": [],
            "reason": path["reason"],
        }
    status = "censored" if path["censored"] else "point"
    return {
        "status": status,
        "value": path["severity"] if status == "point" else None,
        "events": path["contributing_windows"],
        "observed": path["raw"],
    }


def measure_four(episode, context=None):
    """Evaluate the audited native 10 Hz formulas and retain observation status.

    Episode frames contain physical actor states, including the original
    pre-takeover frames. Route-based axes require source-bound map context.
    """
    if abs(episode["dt"] - 0.1) > 1e-8:
        raise ValueError("Behavior four metrics require the native 0.1 s clock")
    frames = episode["frames"]
    series = FrameSeries(frames, allow_gaps=False)
    start = episode["observation_start_s"]
    end = episode["observation_end_s"]
    contact = episode.get("first_collision_time_s")
    first_index, last_index = series.indices[0], series.indices[-1]
    if first_index != 0 or round(start / 0.1) < 10:
        raise ValueError(
            "Behavior four metrics require native warmup history from state 0"
        )
    if (
        abs(end - last_index * 0.1) > 1e-7
        or not 0 <= start <= end
        or abs(start - round(start / 0.1) * 0.1) > 1e-7
    ):
        raise ValueError("Behavior observation bounds must match native states")
    if contact is not None and (
        not 0 <= contact <= end or abs(contact - round(contact / 0.1) * 0.1) > 1e-7
    ):
        raise ValueError("Contact time must identify a native state")
    for frame in frames:
        ego = series.actor(frame["state_index"], series.ego_id)
        if any(frame["ego"].get(key) != ego[key] for key in ego):
            raise ValueError("Episode ego state differs from its physical actor entry")
    if context is not None:
        if (
            context.get("behavior_diagnostics_source_binding_verified") is not True
            or context.get("source_verification") != "file_hash_verified"
        ):
            context = None
        elif (
            context.get("scene_id") != episode["scene_id"]
            or context.get("source_sha256") != episode["declared_source_sha256"]
        ):
            raise ValueError(
                "Episode and source context do not describe the same scene bytes"
            )
    measurements = (
        measure_risk(series, start, end, contact),
        _measure_wait(episode, context),
        _measure_path(episode, context),
        measure_front_action(episode),
    )
    return {
        "schema": SCHEMA,
        "case_id": episode["case_id"],
        "scene_id": episode["scene_id"],
        "metrics": list(BEHAVIOR4_METRICS),
        "values": dict(zip(BEHAVIOR4_METRICS, measurements)),
        "observation_start_s": start,
        "observation_end_s": end,
        "first_collision_time_s": contact,
        "declared_source_sha256": episode.get("declared_source_sha256"),
        "replay_sha256": episode.get("replay_sha256"),
    }
