"""Observed lead-vehicle passage action from v5 replay windows."""

import math


def actor_dict(frame):
    return {a["id"]: a for a in frame["actors"]}


def wrap(x):
    return (x + math.pi) % (2 * math.pi) - math.pi


def geometry(ego, lead):
    h = ego["heading"]
    dh = wrap(lead["heading"] - h)
    dx, dy = lead["x"] - ego["x"], lead["y"] - ego["y"]
    lon = dx * math.cos(h) + dy * math.sin(h)
    lat = -dx * math.sin(h) + dy * math.cos(h)
    hl = (abs(math.cos(dh)) * lead["length"] + abs(math.sin(dh)) * lead["width"]) / 2
    gap = lon - ego["length"] / 2 - hl
    ev = ego["vx"] * math.cos(h) + ego["vy"] * math.sin(h)
    lv = lead["vx"] * math.cos(h) + lead["vy"] * math.sin(h)
    return {
        "gap": gap,
        "lateral": lat,
        "heading_delta_deg": abs(math.degrees(dh)),
        "lead_speed": lv,
        "closing": ev - lv,
    }


def passage_window(episode, by_idx, aid, start, initial):
    frame = by_idx[start]
    ego = frame["ego"]
    tick = start / 10
    ep = episode
    lead0 = actor_dict(frame)[aid]
    eh = ego["heading"]
    hcos, hsin = math.cos(eh), math.sin(eh)
    contact = ep.get("first_collision_time_s", ep.get("first_contact_time_s"))
    series = []
    end_reason = None
    streak = 0
    old_gap = None
    for j in range(start, start + 81):
        if contact is not None and j / 10 >= float(contact) - 1e-8:
            end_reason = "contact_censored"
            break
        f = by_idx.get(j)
        if f is None:
            end_reason = "record_censored"
            break
        lead = actor_dict(f).get(aid)
        if lead is None:
            end_reason = "leader_missing_censored"
            break
        e = f["ego"]
        m = geometry(e, lead)
        if abs(math.degrees(wrap(e["heading"] - eh))) > 15:
            end_reason = "turn_censored"
            break
        d = -(e["x"] - ego["x"]) * hsin + (e["y"] - ego["y"]) * hcos
        lead_d = -(lead["x"] - lead0["x"]) * hsin + (lead["y"] - lead0["y"]) * hcos
        longitudinal = (lead["x"] - e["x"]) * hcos + (lead["y"] - e["y"]) * hsin
        a_h = wrap(lead["heading"] - eh)
        e_h = wrap(e["heading"] - eh)
        e_half = (
            abs(math.cos(e_h)) * e["length"] + abs(math.sin(e_h)) * e["width"]
        ) / 2
        a_half = (
            abs(math.cos(a_h)) * lead["length"] + abs(math.sin(a_h)) * lead["width"]
        ) / 2
        wholly_passed = longitudinal + e_half + a_half < 0
        series.append(
            {
                "time_s": j / 10,
                "lateral_offset_m": d,
                "lead_lateral_offset_m": lead_d,
                "gap_m": m["gap"],
                "closing_mps": m["closing"],
                "fully_passed": wholly_passed,
                "heading_change_deg": abs(math.degrees(wrap(e["heading"] - eh))),
            }
        )
        if old_gap is not None and m["closing"] <= -0.5 and m["gap"] > old_gap:
            streak += 1
        else:
            streak = 0
        old_gap = m["gap"]
        if streak >= 20:
            end_reason = "natural_release"
            break
        if j == start + 80:
            end_reason = "window_full"
            break
    release_confirm_s = (
        series[-1]["time_s"] if series and end_reason == "natural_release" else None
    )
    if end_reason == "natural_release":
        series = series[:-20]
    lead_shift = max((abs(x["lead_lateral_offset_m"]) for x in series), default=0.0)
    valid = end_reason == "window_full" or (
        end_reason == "natural_release" and len(series) >= 21
    )
    if lead_shift > 0.5:
        valid = False
    status = (
        "evaluated"
        if valid
        else (
            "unknown_lead_lateral_reference"
            if lead_shift > 0.5
            else "unknown_" + str(end_reason)
        )
    )
    rec = {
        "start_s": tick,
        "lead": aid,
        "initial": initial,
        "end_s": series[-1]["time_s"] if series else None,
        "end_reason": end_reason,
        "release_confirm_s": release_confirm_s,
        "lead_max_lateral_offset_m": lead_shift,
        "observed_s": (len(series) - 1) / 10 if series else 0,
        "status": status,
    }
    if series:
        best = 0.0
        onset = None
        for j in range(5, len(series)):
            s = series[j - 5 : j + 1]
            ds = [x["lateral_offset_m"] for x in s]
            stable = all(x >= 0 for x in ds) or all(x <= 0 for x in ds)
            v = min(map(abs, ds)) if stable else 0.0
            best = max(best, v)
            if onset is None and v >= 0.8:
                onset = series[j]["time_s"]
        p = next(
            (
                x["time_s"]
                for x in series
                if onset is not None and x["time_s"] >= onset and x["fully_passed"]
            ),
            None,
        )
        component = 0.6 * min(1, max(0, (best - 0.3) / 1.2))
        rec.update(
            {
                "L_m": best,
                "side_08_confirmation_s": onset,
                "full_pass_s": p,
                "lateral_score": component,
                "pass_score": 0.4 if p is not None else 0,
                "score": (
                    round(component + (0.4 if p is not None else 0), 6)
                    if valid
                    else None
                ),
                "half_second_samples": [
                    x
                    for j, x in enumerate(series)
                    if j % 5 == 0 or j == len(series) - 1
                ],
            }
        )
    return rec


def metric(f, aid):
    a = actor_dict(f).get(aid)
    return geometry(f["ego"], a) if a is not None else None


def run_actor(episode, frames, aid, start, end):
    i = start
    rearmed = False
    events = []
    while i <= end:
        if any(k not in frames for k in range(i - 10, i + 1)):
            i += 1
            continue
        hist = [metric(frames[k], aid) for k in range(i - 10, i + 1)]
        if any(x is None for x in hist):
            i += 1
            continue
        if not all(
            0 <= x["gap"] <= 12
            and abs(x["lateral"]) <= 1
            and x["heading_delta_deg"] <= 20
            for x in hist[-6:]
        ):
            i += 1
            continue
        closing = all(x["closing"] >= 0.5 for x in hist[-6:])
        braking = (
            hist[0]["lead_speed"] - hist[-1]["lead_speed"] >= 0.5
            and hist[-1]["gap"] - hist[0]["gap"] <= 0.25
        )
        stable = (
            rearmed
            and max(x["gap"] for x in hist) - min(x["gap"] for x in hist) <= 0.25
            and all(x["lead_speed"] <= 3 for x in hist)
        )
        if not (closing or braking or stable):
            i += 1
            continue
        trigger = (
            "closing" if closing else "lead_braking" if braking else "stable_follow"
        )
        b = passage_window(episode, frames, aid, i, hist[-1])
        if b.get("lead") != aid:
            events.append(
                {"start_s": i / 10, "lead": aid, "status": "unknown_failed_binding"}
            )
            break
        e = frames[i]["ego"]
        epast = frames[i - 5]["ego"]
        h = e["heading"]
        prior_d = -(e["x"] - epast["x"]) * math.sin(h) + (
            e["y"] - epast["y"]
        ) * math.cos(h)
        b["trigger"] = trigger
        b["past_half_second_ego_lateral_m"] = prior_d
        b["left_censored_event"] = bool(i == start and trigger == "closing")
        b["action_may_have_started_before_window"] = abs(prior_d) >= 0.15
        b["score_scope"] = (
            "local_observed_action_not_complete_style"
            if b["left_censored_event"] or b["action_may_have_started_before_window"]
            else "observed_action_not_intent_or_legality"
        )
        events.append(b)
        if b["end_reason"] == "natural_release":
            rearmed = True
            i = round(b["release_confirm_s"] * 10) + 1
            continue
        if b["end_reason"] != "window_full":
            break
        streak = 0
        old_gap = None
        release = None
        for j in range(round(b["end_s"] * 10), end + 1):
            if j not in frames:
                break
            m = metric(frames[j], aid)
            if m is None:
                break
            if old_gap is not None and m["closing"] <= -0.5 and m["gap"] > old_gap:
                streak += 1
            else:
                streak = 0
            old_gap = m["gap"]
            if streak >= 20:
                release = j
                break
        if release is None:
            break
        rearmed = True
        i = release + 1
    return events


def measure_front_action(episode):
    """Measure v5 action windows against each observed actor independently."""
    frames = {frame["state_index"]: frame for frame in episode["frames"]}
    start = round(episode["observation_start_s"] * 10)
    end = round(episode["observation_end_s"] * 10)
    contact = episode.get("first_collision_time_s")
    if contact is not None:
        end = min(end, math.ceil(contact * 10) - 1)
    actor_ids = sorted(
        {
            actor["id"]
            for frame in frames.values()
            for actor in frame["actors"]
            if not actor["ego"]
        }
    )
    events = []
    for actor_id in actor_ids:
        events.extend(run_actor(episode, frames, actor_id, start, end))
    events.sort(key=lambda event: (event["start_s"], event["lead"]))
    for event in events:
        end_s = event["end_s"] if event.get("end_s") is not None else event["start_s"]
        event["overlap_with_other_actor"] = any(
            other["lead"] != event["lead"]
            and other["start_s"] <= end_s
            and event["start_s"]
            <= (other["end_s"] if other.get("end_s") is not None else other["start_s"])
            for other in events
        )
    scores = [event["score"] for event in events if event.get("score") is not None]
    if not scores:
        return {
            "status": "unknown" if events else "no_exposure",
            "value": None,
            "events": events,
        }
    peak = max(scores)
    if len(scores) < len(events):
        return {
            "status": "censored",
            "value": None,
            "lower_bound": peak,
            "upper_bound": 1.0,
            "events": events,
        }
    return {"status": "point", "value": peak, "events": events}
