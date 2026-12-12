"""Low-speed recovery support and wait windows from the frozen local route model."""

from collections import Counter
import math
import numpy as np

EPS = 1e-7
PARAMETERS = {
    "native_dt_s": 0.1,
    "low_speed_mps_strictly_below": 0.5,
    "candidate_speed_caps_mps": [1.0, 1.5, 2.0],
    "candidate_acceleration_abs_mps2": 1.0,
    "forecast_horizon_s": 2.0,
    "sensitivity_forecast_horizon_s": 3.0,
    "support_s": 0.5,
    "recovery_progress_m": 0.5,
    "recovery_window_s": 0.5,
    "route_offset_max_m": 0.75,
    "ego_route_heading_max_deg": 20.0,
    "candidate_route_heading_change_max_deg": 15.0,
    "minimum_remaining_route_m": 5.0,
    "dynamic_bounding_circle_buffer_m": 0.5,
    "nonparallel_lane_angle_deg": 25.0,
    "nonparallel_lane_proximity_m": 0.75,
    "maximum_route_projection_jump_m_per_native_step": 1.0,
}


def support(ep):
    start = ep["observation_start_s"]
    end = ep["observation_end_s"]
    contact = ep.get("first_collision_time_s")
    if contact is not None:
        end = min(end, contact - ep["dt"])
    allframes = ep["frames"]
    frames = [f for f in allframes if start - EPS <= f["time_s"] <= end + EPS]
    return frames, {f["state_index"]: f for f in allframes}, start, end


def route_projection(points, route):
    p = np.asarray(points, float)
    r = np.asarray(route, float)
    r = r[np.r_[True, np.linalg.norm(np.diff(r, axis=0), axis=1) > 1e-6]]
    if len(r) < 2:
        raise ValueError("degenerate route")
    a = r[:-1]
    d = np.diff(r, axis=0)
    l = np.linalg.norm(d, axis=1)
    w = p[:, None, :] - a
    q = np.clip(np.sum(w * d, axis=2) / (l * l), 0, 1)
    v = w - q[:, :, None] * d
    ds = np.linalg.norm(v, axis=2)
    idx = ds.argmin(axis=1)
    ii = np.arange(len(p))
    s = np.r_[0, np.cumsum(l)][idx] + q[ii, idx] * l[idx]
    tangent = d[idx] / l[idx, None]
    lat = np.sum(
        (p - a[idx]) * np.column_stack((-tangent[:, 1], tangent[:, 0])), axis=1
    )
    return dict(
        along=s,
        lateral=lat,
        distance=ds[ii, idx],
        heading=np.arctan2(tangent[:, 1], tangent[:, 0]),
        length=float(l.sum()),
    )


def angle_delta(a, b):
    return np.abs(np.arctan2(np.sin(a - b), np.cos(a - b)))


def advance(speed, cap, accel, horizon):
    sign = 1.0 if cap >= speed else -1.0
    t_change = abs(cap - speed) / accel
    tau = np.minimum(horizon, t_change)
    return (
        speed * tau
        + 0.5 * sign * accel * tau * tau
        + cap * np.maximum(0, horizon - t_change)
    )


def opportunity(episode, context, clip, params, horizon_s):
    lo, hi = clip["window_s"]
    frames = [f for f in support(episode)[0] if lo - EPS <= f["time_s"] <= hi + EPS]
    dt = episode["dt"]
    times = np.array([f["time_s"] for f in frames])
    assert len(times) and np.allclose(np.diff(times), dt, rtol=0, atol=EPS)
    speed = np.array([f["ego"]["speed_mps"] for f in frames])
    if not (
        context.get("behavior_diagnostics_source_binding_verified") is True
        and context["source_sha256"] == episode["declared_source_sha256"]
        and context["coordinate_frame"]
        == episode["coordinate_frame"]
        == "source_world_meters"
        and context.get("dynamic_map_state_count") == 0
        and context.get("signal_manager_empty_source_behavior_verified") is True
    ):
        return {"status": "source_or_control_unresolved", "events": []}
    points = np.array([[f["ego"]["x"], f["ego"]["y"]] for f in frames])
    route = np.asarray(context["reference_route"], dtype=float)
    route = route[np.r_[True, np.linalg.norm(np.diff(route, axis=0), axis=1) > 1e-6]]
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
    projected = route_projection(points, route)
    along = projected["along"]
    lane_a = np.asarray([s["start"] for s in context["lane_segments"]], dtype=float)
    lane_d = (
        np.asarray([s["end"] for s in context["lane_segments"]], dtype=float) - lane_a
    )
    lane_len2 = (lane_d**2).sum(axis=1)
    active = lane_len2 > 1e-9
    lane_a, lane_d, lane_len2 = lane_a[active], lane_d[active], lane_len2[active]
    lane_heading = np.arctan2(lane_d[:, 1], lane_d[:, 0])
    horizon = np.arange(round(horizon_s / dt) + 1) * dt
    states = []
    for i, frame in enumerate(frames):
        ego = frame["ego"]
        tangent = projected["heading"][i]
        if (
            projected["distance"][i] > params["route_offset_max_m"]
            or angle_delta(tangent, ego["heading"])
            > math.radians(params["ego_route_heading_max_deg"])
            or arc[-1] - along[i] < params["minimum_remaining_route_m"]
            or (
                i > 0
                and abs(along[i] - along[i - 1])
                > params["maximum_route_projection_jump_m_per_native_step"]
            )
        ):
            states.append(dict(status="route_unsupported"))
            continue
        lane_angle = angle_delta(lane_heading, tangent)
        different = np.minimum(lane_angle, math.pi - lane_angle) > math.radians(
            params["nonparallel_lane_angle_deg"]
        )
        nearest = math.inf
        nearest_actor = None
        branch_ambiguous = False
        route_unknown = False
        for cap in params["candidate_speed_caps_mps"]:
            query = along[i] + advance(
                speed[i], cap, params["candidate_acceleration_abs_mps2"], horizon
            )
            if query[-1] > arc[-1] + EPS:
                route_unknown = True
                break
            candidate = np.column_stack(
                [np.interp(query, arc, route[:, j]) for j in (0, 1)]
            )
            candidate += points[i] - candidate[0]
            path_projection = route_projection(candidate, route)
            if max(path_projection["distance"]) > params[
                "route_offset_max_m"
            ] + EPS or max(
                angle_delta(path_projection["heading"], tangent)
            ) > math.radians(
                params["candidate_route_heading_change_max_deg"]
            ):
                route_unknown = True
                break
            # A nonparallel lane close to the proposed local channel makes the
            # simple single-channel recovery question unresolved.
            w = candidate[:, None, :] - lane_a[None, :, :]
            u = np.clip((w * lane_d).sum(axis=2) / lane_len2, 0.0, 1.0)
            distance = np.linalg.norm(w - u[:, :, None] * lane_d, axis=2)
            if np.any((distance < params["nonparallel_lane_proximity_m"]) & different):
                branch_ambiguous = True
            for actor in frame["actors"]:
                if actor["ego"]:
                    continue
                prediction = np.array([actor["x"], actor["y"]]) + horizon[
                    :, None
                ] * np.array([actor["vx"], actor["vy"]])
                radii = 0.5 * (
                    math.hypot(ego["length"], ego["width"])
                    + math.hypot(actor["length"], actor["width"])
                )
                gap = float(
                    np.min(np.linalg.norm(candidate - prediction, axis=1)) - radii
                )
                if gap < nearest:
                    nearest, nearest_actor = gap, actor["id"]
        if route_unknown:
            state = "candidate_route_unsupported"
        elif branch_ambiguous:
            state = "nonparallel_lane_near_candidate"
        elif nearest < params["dynamic_bounding_circle_buffer_m"]:
            state = "clearance_unconfirmed"
        else:
            state = "supported"
        states.append(
            dict(
                status=state,
                minimum_circle_gap_m=nearest if math.isfinite(nearest) else None,
                closest_actor=nearest_actor,
            )
        )
    duration_steps = round(params["support_s"] / dt)
    recovery_steps = round(params["recovery_window_s"] / dt)
    events = []
    i = 0
    while i < len(times):
        if states[i]["status"] != "supported":
            i += 1
            continue
        right = i
        while right + 1 < len(times) and states[right + 1]["status"] == "supported":
            right += 1
        j = i
        while j + duration_steps <= right:
            if speed[j] >= params["low_speed_mps_strictly_below"]:
                j += 1
                continue
            end = next(
                (
                    k
                    for k in range(j, right - recovery_steps + 1)
                    if along[k + recovery_steps] - along[k]
                    >= params["recovery_progress_m"] - EPS
                ),
                None,
            )
            event = {
                "start_s": float(times[j]),
                "initial_speed_mps": float(speed[j]),
                "clearance_supported_until_s": float(times[right]),
                "support_end_reason": (
                    "clip_or_observation_end"
                    if right + 1 == len(times)
                    else states[right + 1]["status"]
                ),
            }
            if end is None:
                last_test = right - recovery_steps
                event.update(
                    status="censored",
                    last_tested_recovery_window_start_s=float(times[last_test]),
                    delay_lower_bound_s=float(times[last_test] - times[j]),
                    along_progress_until_support_end_m=float(along[right] - along[j]),
                )
                events.append(event)
                break
            event.update(
                status="measured",
                recovery_window_start_s=float(times[end]),
                recovery_window_end_s=float(times[end + recovery_steps]),
                delay_s=float(times[end] - times[j]),
                progress_in_window_m=float(along[end + recovery_steps] - along[end]),
                maximum_progress_in_half_second_before_recovery_m=(
                    float(
                        max(along[k + recovery_steps] - along[k] for k in range(j, end))
                    )
                    if end > j
                    else None
                ),
            )
            events.append(event)
            j = end + recovery_steps
        i = right + 1
    return {
        "status": (
            "supported_events" if events else "no_supported_low_speed_opportunity"
        ),
        "native_observed_window_s": [float(times[0]), float(times[-1])],
        "evaluated_frames": len(frames),
        "support_frame_counts": dict(Counter(row["status"] for row in states)),
        "events": events,
        "trace": [
            dict(row, time_s=float(t), speed_mps=float(v), along_m=float(s))
            for row, t, v, s in zip(states, times, speed, along)
        ],
    }
