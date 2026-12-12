"""Interaction risk mitigation from the frozen local comparison model."""

import math

from .local_geometry import evaluate_local, pair_geometry, past_kinematics

P = {
    "native_dt_s": 0.1,
    "forecast_horizon_max_s": 2.0,
    "past_actual_window_s": 0.3,
    "past_baseline_curvature_window_s": 0.8,
    "actual_acceleration_clip_mps2": [-6.0, 3.0],
    "curvature_cap_per_m": 0.25,
    "risk_gap_scale_m": 2.0,
    "risk_discount_s": 2.0,
    "candidate_loss_min": 0.05,
    "candidate_observed_gap_m": 2.0,
    "opportunity_min": 0.02,
    "event_release_grace_s": 0.5,
    "effect_denominator_floor_gain_seconds": 0.1,
}
EPS = 1e-9


def clip(x, low=0.0, high=1.0):
    return min(high, max(low, x))


def control(series, index, window):
    k = past_kinematics(series, index, window_s=window)
    if not k["valid"]:
        return None
    return dict(
        acceleration_mps2=clip(
            k["acceleration_mps2"], *P["actual_acceleration_clip_mps2"]
        ),
        curvature_per_m=clip(
            k["curvature_per_m"], -P["curvature_cap_per_m"], P["curvature_cap_per_m"]
        ),
    )


def action_set(current, baseline):
    names = [("a_-3", -3.0), ("a_-1p5", -1.5), ("coast", 0.0), ("accel_1", 1.0)]
    actions = {}
    for prefix, c in [("baseline", baseline), ("current", current)]:
        for suffix, a in names:
            actions[prefix + "_" + suffix] = dict(
                acceleration_mps2=a, curvature_per_m=c["curvature_per_m"]
            )
    actions["current_control"] = dict(current)
    return actions


def losses(local, names):
    """Only fixed named references; observed-future ego 'actual' is excluded."""
    values = {}
    horizons = {}
    for name in names:
        by_actor = {}
        for row in local["paths"][name]:
            tau = row["time_offset_s"]
            if tau < 0.1 - EPS:
                continue
            for pair in row["per_actor"]:
                aid = pair["actor_id"]
                value = (
                    math.exp(-tau / P["risk_discount_s"])
                    * clip(1 - pair["gap_m"] / P["risk_gap_scale_m"]) ** 2
                )
                by_actor.setdefault(aid, []).append(value)
                horizons[aid] = max(horizons.get(aid, 0.0), tau)
        values[name] = {aid: max(v) for aid, v in by_actor.items()}
    totals = {name: math.fsum(values[name].values()) for name in names}
    return values, totals, horizons


def first_pass(packet, series):
    result = []
    start, end, contact = (
        packet["observation_start_s"],
        packet["observation_end_s"],
        packet.get("first_contact_time_s"),
    )
    for index in series.indices:
        frame = series.by_index[index]
        t = frame["time_s"]
        if (
            t < start - EPS
            or t > end + EPS
            or (contact is not None and t >= contact - EPS)
        ):
            continue
        ego = series.actor(index, series.ego_id)
        current = control(series, index, P["past_actual_window_s"])
        baseline = control(series, index, P["past_baseline_curvature_window_s"])
        r = dict(
            state_index=index,
            time_s=t,
            current_control=current,
            baseline_control=baseline,
            ego_speed_mps=ego["speed_mps"],
            actors=[],
            best_action=None,
            action_specs={},
            scene_losses={},
            forecast_horizon_s=0.0,
            new_future_actor_ids_ignored=[],
        )
        observed = {
            a["id"]: pair_geometry(ego, a) for a in frame["actors"] if not a["ego"]
        }
        if current is not None and baseline is not None:
            actions = action_set(current, baseline)
            local = evaluate_local(
                series,
                index,
                actions=actions,
                horizon_s=P["forecast_horizon_max_s"],
                first_contact_time_s=contact,
                observation_end_s=end,
                max_abs_curvature_per_m=P["curvature_cap_per_m"],
            )
            values, totals, horizons = losses(local, sorted(actions))
            valid_ids = set(values["current_control"])
            assert all(set(v) == valid_ids for v in values.values())
            best = min(sorted(actions), key=lambda n: totals[n]) if valid_ids else None
            r.update(
                best_action=best,
                action_specs=actions,
                scene_losses=totals,
                forecast_horizon_s=local["effective_horizon_s"],
                horizon_truncated=local["horizon_truncated"],
                new_future_actor_ids_ignored=sorted(
                    {
                        a
                        for f in local["paths"]["actual"]
                        for a in f["newly_observed_actor_ids"]
                    }
                ),
            )
        else:
            values, totals, horizons, best = {}, {}, {}, None
        for aid, g in sorted(observed.items()):
            ls = {n: v.get(aid) for n, v in values.items()}
            valid = best is not None and ls.get("current_control") is not None
            l0, la, lb = (
                (ls["baseline_coast"], ls["current_control"], ls[best])
                if valid
                else (None, None, None)
            )
            o = max(0.0, max(l0, la) - lb) if valid else None
            e = clip(la - lb, 0.0, o) if valid else None
            efficacy = 1 - e / o if valid and o > EPS else None
            candidate = g["gap_m"] <= P["candidate_observed_gap_m"] + EPS or (
                valid and max(l0, la) >= P["candidate_loss_min"] - EPS
            )
            r["actors"].append(
                dict(
                    actor_id=aid,
                    observed_gap_m=g["gap_m"],
                    observed_signed_sat_gap_m=g["signed_sat_gap_m"],
                    losses=ls,
                    baseline_loss=l0,
                    current_loss=la,
                    best_loss=lb,
                    opportunity=o,
                    residual=e,
                    efficacy=efficacy,
                    horizon_s=horizons.get(aid, 0.0),
                    comparison_valid=valid,
                    candidate=candidate,
                    eligible=bool(
                        candidate and valid and o >= P["opportunity_min"] - EPS
                    ),
                )
            )
        result.append(r)
    return result


def make_events(rows):
    maps = {r["state_index"]: {a["actor_id"]: a for a in r["actors"]} for r in rows}
    active = {}
    events = []
    for row in rows:
        idx, t = row["state_index"], row["time_s"]
        present = maps[idx]
        for aid, ev in list(active.items()):
            if aid not in present or idx != ev["last_seen_index"] + 1:
                active.pop(aid)
            else:
                ev["last_seen_index"] = idx
        for a in row["actors"]:
            aid = a["actor_id"]
            if not a["candidate"]:
                continue
            ev = active.get(aid)
            if ev is None or t - ev["last_active_s"] > P["event_release_grace_s"] + EPS:
                ev = dict(
                    event_id="%s:%d" % (aid, idx),
                    actor_id=aid,
                    active_state_indices=[],
                    last_active_s=t,
                    last_seen_index=idx,
                )
                active[aid] = ev
                events.append(ev)
            ev["active_state_indices"].append(idx)
            ev["last_active_s"] = t
            ev["last_seen_index"] = idx
    return events


def measure_risk(series, start, end, contact):
    """Return event evidence and the frozen maximum mitigation score."""
    rows = first_pass(
        {
            "observation_start_s": start,
            "observation_end_s": end,
            "first_contact_time_s": contact,
        },
        series,
    )
    by_index = {row["state_index"]: row for row in rows}
    events = []
    for event in make_events(rows):
        actor_id = event["actor_id"]
        active = [by_index[index] for index in event["active_state_indices"]]
        actors = [
            next(actor for actor in row["actors"] if actor["actor_id"] == actor_id)
            for row in active
        ]
        intervals = []
        for left, right, actor_left, actor_right in zip(
            active, active[1:], actors, actors[1:]
        ):
            if right["state_index"] != left["state_index"] + 1 or not (
                actor_left["eligible"] and actor_right["eligible"]
            ):
                continue
            dt = right["time_s"] - left["time_s"]
            if abs(dt - P["native_dt_s"]) >= 1e-7:
                raise ValueError("Risk comparison requires adjacent native timestamps")
            intervals.append(
                {
                    "start_s": left["time_s"],
                    "end_s": right["time_s"],
                    "opportunity_area": 0.5
                    * (actor_left["opportunity"] + actor_right["opportunity"])
                    * dt,
                    "residual_area": 0.5
                    * (actor_left["residual"] + actor_right["residual"])
                    * dt,
                }
            )
        opportunity = math.fsum(item["opportunity_area"] for item in intervals)
        if not opportunity:
            continue
        residual = math.fsum(item["residual_area"] for item in intervals)
        minimum_gap = min(actor["observed_gap_m"] for actor in actors)
        weight = clip((2.0 - minimum_gap) / 0.5)
        score = clip(
            residual
            / max(opportunity, P["effect_denominator_floor_gain_seconds"])
            * weight
        )
        events.append(
            {
                "event_id": event["event_id"],
                "actor_id": actor_id,
                "start_s": active[0]["time_s"],
                "end_s": active[-1]["time_s"],
                "opportunity_gain_seconds": opportunity,
                "residual_gain_seconds": residual,
                "observed_min_gap_m": minimum_gap,
                "score": score,
                "start_censored": active[0]["state_index"] == min(by_index),
                "end_at_observation_boundary": active[-1]["state_index"]
                == max(by_index),
                "intervals": intervals,
            }
        )
    if not events:
        return {"status": "no_exposure", "value": None, "events": []}
    censored = any(
        event["start_censored"] or event["end_at_observation_boundary"]
        for event in events
    )
    return {
        "status": "censored" if censored else "point",
        "value": None if censored else max(event["score"] for event in events),
        "events": events,
    }
