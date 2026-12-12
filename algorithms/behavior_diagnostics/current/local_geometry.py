"""Independent native-trajectory geometry and short local action comparisons.

This module does not produce capability scores.  Alternative ego paths are
kinematic references against *the recorded NPC paths from this same episode*.
They are not reactive counterfactual rollouts, legal-action certificates, or
online predictions.  Only past states determine a reference path's curvature.
"""

from __future__ import annotations

from functools import lru_cache
import math

NATIVE_DT_S = 0.1
EPS = 1e-9
DEFAULT_ACTIONS = {
    "brake_3": {"acceleration_mps2": -3.0},
    "brake_1p5": {"acceleration_mps2": -1.5},
    "coast": {"acceleration_mps2": 0.0},
    "accelerate_1": {"acceleration_mps2": 1.0},
}
PHYSICAL_KEYS = (
    "id",
    "ego",
    "x",
    "y",
    "vx",
    "vy",
    "speed_mps",
    "heading",
    "length",
    "width",
)


def _number(value, name):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError("%s must be finite numeric" % name)
    return float(value)


def angle_difference(a, b):
    return math.atan2(math.sin(a - b), math.cos(a - b))


def _actor(actor):
    result = {k: actor[k] for k in PHYSICAL_KEYS}
    if not isinstance(result["id"], str) or not result["id"]:
        raise ValueError("Actor identity must be a nonempty string")
    if type(result["ego"]) is not bool:
        raise ValueError("Actor ego role must be a boolean")
    for key in PHYSICAL_KEYS[2:]:
        result[key] = _number(result[key], key)
    if result["length"] <= 0 or result["width"] <= 0 or result["speed_mps"] < -EPS:
        raise ValueError("Invalid actor extent or speed")
    result["speed_mps"] = max(0.0, result["speed_mps"])
    if "kind" in actor:
        result["kind"] = actor["kind"]
    return result


@lru_cache(maxsize=131072)
def _box(x, y, heading, length, width):
    c, s = math.cos(heading), math.sin(heading)
    along, lateral = (c, s), (-s, c)
    hl, hw = length / 2.0, width / 2.0
    corners = tuple(
        (x + i * hl * c - j * hw * s, y + i * hl * s + j * hw * c)
        for i, j in ((1, 1), (1, -1), (-1, -1), (-1, 1))
    )
    return along, lateral, hl, hw, corners


def _point_box_squared(point, center, box):
    ux, uy = point[0] - center[0], point[1] - center[1]
    along, lateral, hl, hw = box[:4]
    dx = max(0.0, abs(ux * along[0] + uy * along[1]) - hl)
    dy = max(0.0, abs(ux * lateral[0] + uy * lateral[1]) - hw)
    return dx * dx + dy * dy


def pair_geometry(a, b):
    """Exact planar OBB separation at one sampled state.

    ``signed_sat_gap_m`` is the maximum separating-axis interval gap: positive
    means disjoint, negative means penetration depth on the minimum-translation
    axis.  Its positive value is NOT Euclidean distance.  ``gap_m`` separately
    computes exact Euclidean distance of the two filled rectangles, zero for
    contact/overlap.  Body orientation, not velocity direction, defines boxes.
    """
    aa = _box(a["x"], a["y"], a["heading"], a["length"], a["width"])
    bb = _box(b["x"], b["y"], b["heading"], b["length"], b["width"])
    dx, dy = b["x"] - a["x"], b["y"] - a["y"]
    signed = -float("inf")
    for axis in (aa[0], aa[1], bb[0], bb[1]):
        ra = aa[2] * abs(axis[0] * aa[0][0] + axis[1] * aa[0][1]) + aa[3] * abs(
            axis[0] * aa[1][0] + axis[1] * aa[1][1]
        )
        rb = bb[2] * abs(axis[0] * bb[0][0] + axis[1] * bb[0][1]) + bb[3] * abs(
            axis[0] * bb[1][0] + axis[1] * bb[1][1]
        )
        signed = max(signed, abs(dx * axis[0] + dy * axis[1]) - ra - rb)
    if signed <= 0.0:
        gap = 0.0
    else:
        squared = min(
            min(_point_box_squared(p, (a["x"], a["y"]), aa) for p in bb[4]),
            min(_point_box_squared(p, (b["x"], b["y"]), bb) for p in aa[4]),
        )
        gap = math.sqrt(max(0.0, squared))
    distance = math.hypot(dx, dy)
    center_closing = (
        -(dx * (b["vx"] - a["vx"]) + dy * (b["vy"] - a["vy"])) / distance
        if distance > EPS
        else None
    )
    return dict(
        gap_m=gap,
        signed_sat_gap_m=signed,
        overlap=bool(signed < 0.0),
        contact_or_overlap=bool(signed <= EPS),
        center_distance_m=distance,
        center_closing_mps=center_closing,
    )


class FrameSeries:
    """Physical whitelist plus exact native lookup; missing states stay missing."""

    def __init__(self, frames, *, native_dt_s=NATIVE_DT_S, allow_gaps=True):
        self.dt = _number(native_dt_s, "native_dt_s")
        if self.dt <= 0:
            raise ValueError("Native dt must be positive")
        self.by_index = {}
        self.actor_maps = {}
        previous, ego_id = None, None
        gaps = []
        for source in frames:
            index = source["state_index"]
            if type(index) is not int or index < 0 or index in self.by_index:
                raise ValueError("Invalid/duplicate native state index")
            time = _number(source["time_s"], "time_s")
            if abs(time - index * self.dt) > 1e-7:
                raise ValueError("Native state/time mismatch")
            if previous is not None:
                if index <= previous:
                    raise ValueError("Native frames must be strictly ordered")
                if index != previous + 1:
                    if not allow_gaps:
                        raise ValueError("Missing native states")
                    gaps.extend(range(previous + 1, index))
            actors = [_actor(a) for a in source["actors"]]
            amap = {a["id"]: a for a in actors}
            if len(amap) != len(actors):
                raise ValueError("Duplicate actor identity in native frame")
            egos = [a for a in actors if a["ego"]]
            if len(egos) != 1:
                raise ValueError("Each saved native frame must contain one ego")
            if ego_id is not None and egos[0]["id"] != ego_id:
                raise ValueError("Ego identity changed across native frames")
            ego_id = egos[0]["id"]
            self.by_index[index] = dict(state_index=index, time_s=time, actors=actors)
            self.actor_maps[index] = amap
            previous = index
        if not self.by_index:
            raise ValueError("Empty native frame sequence")
        self.ego_id = ego_id
        self.indices = tuple(self.by_index)
        self.missing_native_indices = tuple(gaps)

    def actor(self, state_index, actor_id):
        return self.actor_maps.get(state_index, {}).get(actor_id)


def past_kinematics(series, state_index, actor_id=None, *, window_s=0.3):
    """Derivatives use every exact native state in the past-only window."""
    if not isinstance(series, FrameSeries):
        series = FrameSeries(series)
    actor_id = actor_id or series.ego_id
    steps = round(window_s / series.dt)
    if steps < 1 or abs(steps * series.dt - window_s) > 1e-8:
        raise ValueError("Past window must be a positive native-dt multiple")
    samples = [
        series.actor(i, actor_id) for i in range(state_index - steps, state_index + 1)
    ]
    if any(a is None for a in samples):
        return dict(
            valid=False,
            reason="missing_native_state_or_same_actor_in_past_window",
            actor_id=actor_id,
            window_s=window_s,
        )
    distance = math.fsum(
        math.hypot(b["x"] - a["x"], b["y"] - a["y"])
        for a, b in zip(samples, samples[1:])
    )
    heading_change = math.fsum(
        angle_difference(b["heading"], a["heading"])
        for a, b in zip(samples, samples[1:])
    )
    now, first = samples[-1], samples[0]
    current_slip = (
        angle_difference(math.atan2(now["vy"], now["vx"]), now["heading"])
        if math.hypot(now["vx"], now["vy"]) > 0.1
        else None
    )
    return dict(
        valid=True,
        actor_id=actor_id,
        window_s=window_s,
        acceleration_mps2=(now["speed_mps"] - first["speed_mps"]) / window_s,
        heading_change_rad=heading_change,
        yaw_rate_radps=heading_change / window_s,
        driven_distance_m=distance,
        curvature_per_m=heading_change / distance if distance > 0.05 else 0.0,
        curvature_identified=bool(distance > 0.05),
        velocity_body_heading_difference_rad=current_slip,
        past_only=True,
    )


def rollout_ego(
    actor,
    acceleration_mps2,
    *,
    horizon_s=2.0,
    dt_s=0.1,
    curvature_per_m=0.0,
    max_abs_curvature_per_m=0.25,
    max_initial_abs_yaw_rate_radps=None,
    yaw_delta_radps=0.0,
):
    """Constant-curvature arc with exact constant-acceleration path length.

    Stops do not rotate or travel backward.  Optional yaw_delta is converted
    into a curvature increment at the current speed, so it too vanishes as
    the car stops; no fixed-yaw rotation-at-standstill artifact is introduced.
    The action set and caps are caller-overridable measurement references.
    """
    actor = _actor(actor)
    accel = _number(acceleration_mps2, "acceleration_mps2")
    steps = round(horizon_s / dt_s)
    if horizon_s <= 0 or dt_s <= 0 or abs(steps * dt_s - horizon_s) > 1e-8:
        raise ValueError("Horizon must be a positive dt multiple")
    v0, h0 = actor["speed_mps"], actor["heading"]
    raw_curvature = _number(curvature_per_m, "curvature_per_m")
    raw_curvature += _number(yaw_delta_radps, "yaw_delta_radps") / max(v0, 1.0)
    limit = max_abs_curvature_per_m
    if max_initial_abs_yaw_rate_radps is not None:
        limit = min(limit, max_initial_abs_yaw_rate_radps / max(v0, 0.5))
    if limit < 0:
        raise ValueError("Curvature/yaw caps must be nonnegative")
    curvature = max(-limit, min(limit, raw_curvature))
    stop_time = v0 / (-accel) if accel < 0 else float("inf")
    points = []
    for k in range(steps + 1):
        t = k * dt_s
        active_t = min(t, stop_time)
        travel = max(0.0, v0 * active_t + 0.5 * accel * active_t * active_t)
        speed = max(0.0, v0 + accel * t)
        heading = h0 + curvature * travel
        if abs(curvature) <= 1e-10:
            x, y = actor["x"] + travel * math.cos(h0), actor["y"] + travel * math.sin(
                h0
            )
        else:
            x = actor["x"] + (math.sin(heading) - math.sin(h0)) / curvature
            y = actor["y"] - (math.cos(heading) - math.cos(h0)) / curvature
        points.append(
            dict(
                actor,
                x=x,
                y=y,
                heading=heading,
                speed_mps=speed,
                vx=speed * math.cos(heading),
                vy=speed * math.sin(heading),
                time_offset_s=t,
                traveled_m=travel,
            )
        )
    return dict(
        points=points,
        acceleration_mps2=accel,
        raw_curvature_per_m=raw_curvature,
        applied_curvature_per_m=curvature,
        curvature_clipped=abs(raw_curvature - curvature) > EPS,
        yaw_delta_radps=yaw_delta_radps,
        road_feasibility_checked=False,
        scope="Finite kinematic ego reference, not actuator/road/legal certification",
    )


def evaluate_local(
    series,
    state_index,
    *,
    actions=None,
    horizon_s=2.0,
    curvature_window_s=0.3,
    fallback_curvature_window_s=0.8,
    max_abs_curvature_per_m=0.25,
    max_initial_abs_yaw_rate_radps=None,
    road_geometry=None,
    first_contact_time_s=None,
    observation_end_s=None,
):
    """Compare actual ego and local actions against the SAME recorded NPCs.

    Per-offset rows expose the anchor-present actors' gaps.  An absent actor
    has no interpolated substitute and is listed separately; after its first
    missing sample, that pair's remaining tail stays masked (no ID reconnect).
    Future-born actors are reported but never used in the comparison.  Global
    min-gap is the available anchor subset's minimum, never a certificate
    covering missing actors.  A whole-frame gap ends this local window.
    Root scoring code may use a specific present actor without a global
    all-actors-support veto.  This module performs no capability scoring.
    """
    if not isinstance(series, FrameSeries):
        series = FrameSeries(series)
    if state_index not in series.by_index:
        raise ValueError("Anchor is not an observed native state")
    ego = series.actor(state_index, series.ego_id)
    short = past_kinematics(series, state_index, window_s=curvature_window_s)
    long = past_kinematics(series, state_index, window_s=fallback_curvature_window_s)
    chosen = short if short.get("valid") and short.get("curvature_identified") else long
    curvature = chosen.get("curvature_per_m", 0.0) if chosen.get("valid") else 0.0
    curvature_source = (
        "past_%.1fs" % chosen["window_s"]
        if chosen.get("valid") and chosen.get("curvature_identified")
        else "unidentified_stationary_or_missing_past_assumed_zero"
    )
    requested = DEFAULT_ACTIONS if actions is None else actions
    if "actual" in requested:
        raise ValueError("actual is reserved for the observed ego path")
    refs = {}
    for name, specification in requested.items():
        specification = (
            {"acceleration_mps2": specification}
            if isinstance(specification, (int, float))
            else dict(specification)
        )
        refs[name] = rollout_ego(
            ego,
            specification["acceleration_mps2"],
            horizon_s=horizon_s,
            dt_s=series.dt,
            curvature_per_m=specification.get("curvature_per_m", curvature),
            max_abs_curvature_per_m=max_abs_curvature_per_m,
            max_initial_abs_yaw_rate_radps=max_initial_abs_yaw_rate_radps,
            yaw_delta_radps=specification.get("yaw_delta_radps", 0.0),
        )
    requested_steps = round(horizon_s / series.dt)
    last_index = series.indices[-1]
    if observation_end_s is not None:
        last_index = min(last_index, math.floor((observation_end_s + 1e-8) / series.dt))
    if first_contact_time_s is not None:
        last_index = min(
            last_index, math.ceil((first_contact_time_s - 1e-8) / series.dt) - 1
        )
    if state_index > last_index:
        raise ValueError("Anchor is outside the precontact observation boundary")
    steps = min(requested_steps, last_index - state_index)
    # Stop at an actual native clock gap, rather than imputing or stepping
    # across it.  Actor absence is local to that pair and does not end others.
    first_clock_gap = next(
        (k for k in range(1, steps + 1) if state_index + k not in series.by_index), None
    )
    if first_clock_gap is not None:
        steps = first_clock_gap - 1
    anchor_ids = set(series.actor_maps[state_index]) - set([series.ego_id])
    active_actor_ids = set(anchor_ids)
    paths = {name: [] for name in ["actual"] + list(refs)}
    previous = {name: {} for name in paths}
    prev_frame = series.by_index.get(state_index - 1)
    if prev_frame is not None:
        previous_ego = series.actor(state_index - 1, series.ego_id)
        for actor in prev_frame["actors"]:
            if not actor["ego"]:
                gap = pair_geometry(previous_ego, actor)["gap_m"]
                for name in previous:
                    previous[name][actor["id"]] = (state_index - 1, gap)
    for offset in range(steps + 1):
        idx, tau = state_index + offset, offset * series.dt
        factual = series.by_index.get(idx)
        factual_ego = series.actor(idx, series.ego_id)
        if factual is None or factual_ego is None:
            raise AssertionError(
                "Effective local window crossed a missing native frame"
            )
        observed_npcs = [a for a in factual["actors"] if not a["ego"]]
        present_ids = {a["id"] for a in observed_npcs}
        active_actor_ids &= present_ids
        npcs = [a for a in observed_npcs if a["id"] in active_actor_ids]
        for name in paths:
            current_ego = (
                factual_ego if name == "actual" else refs[name]["points"][offset]
            )
            rows, next_previous = [], {}
            for npc in npcs:
                row = dict(actor_id=npc["id"], **pair_geometry(current_ego, npc))
                before = previous[name].get(npc["id"])
                row["gap_closing_mps"] = (
                    (before[1] - row["gap_m"]) / series.dt
                    if before is not None and before[0] == idx - 1
                    else None
                )
                row["new_since_anchor"] = False
                rows.append(row)
                next_previous[npc["id"]] = (idx, row["gap_m"])
            closest = (
                min(rows, key=lambda r: (r["gap_m"], r["actor_id"])) if rows else None
            )
            paths[name].append(
                dict(
                    state_index=idx,
                    time_s=idx * series.dt,
                    time_offset_s=tau,
                    valid=True,
                    per_actor=rows,
                    ego_state=dict(current_ego),
                    minimum_observed_gap_m=closest["gap_m"] if closest else None,
                    closest_observed_actor_id=closest["actor_id"] if closest else None,
                    missing_anchor_actor_ids=sorted(anchor_ids - active_actor_ids),
                    newly_observed_actor_ids=sorted(present_ids - anchor_ids),
                    newly_observed_actors_excluded=True,
                    actor_context_complete=anchor_ids.issubset(active_actor_ids),
                    no_available_anchor_npcs=not bool(rows),
                    no_padding=True,
                )
            )
            previous[name] = next_previous
    return dict(
        schema="behavior6.v7.local_geometry.v1",
        state_index=state_index,
        time_s=state_index * series.dt,
        native_dt_s=series.dt,
        horizon_s=steps * series.dt,
        requested_horizon_s=horizon_s,
        effective_horizon_s=steps * series.dt,
        horizon_truncated=bool(steps != requested_steps),
        effective_future_adjacent_interval_count=steps,
        first_clock_gap_offset_s=(
            first_clock_gap * series.dt if first_clock_gap is not None else None
        ),
        first_contact_time_s=first_contact_time_s,
        observation_end_s=observation_end_s,
        ego_id=series.ego_id,
        anchor_actor_ids=sorted(anchor_ids),
        paths=paths,
        past_kinematics=dict(short=short, long=long),
        curvature_source=curvature_source,
        references={
            k: {key: value for key, value in v.items() if key != "points"}
            for k, v in refs.items()
        },
        npc_reference="same_episode_observed_future_held_fixed",
        offline_future_used=True,
        reactive_counterfactual=False,
        road_geometry_supplied=bool(road_geometry),
        road_feasibility_checked=False,
        between_native_samples_certified=False,
        capability_score_produced=False,
    )
