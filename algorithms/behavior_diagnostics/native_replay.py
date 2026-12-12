"""Copied numeric-only native replay adapter. No VLM code or target oracle.
Native sample clocks and source identity are retained at the input boundary.
"""

from __future__ import annotations

import gzip, hashlib, json, math

from pathlib import Path
from ..simulation.native_boundary import normalize_native_event_type

EPS = 1e-8

def _number(x, field):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"{field}: finite number required")
    return float(x)

def _sha(x, field):
    if not isinstance(x, str) or len(x) != 64 or any(c not in "0123456789abcdef" for c in x):
        raise ValueError(f"{field}: SHA256 required")
    return x

def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()

def adapt_native_replay(saved, *, replay_sha256, expected_case, expected_scene, outer_record=None, include_warmup=False):
    """Read the verified old20 native replay schema, retaining native velocities.

    The pre-control state is retained only to support backward differences.
    Evaluation starts at takeover_frame. Include warmup for measurements that
    require a longer pre-takeover history. Curve clocks use native state indices:
    a 601-state episode has 580 displayed states but 579 evaluated samples.
    """
    _sha(replay_sha256, "replay_sha256")
    record, replay = saved["record"], saved["replay"]
    if outer_record is not None and record != outer_record:
        raise ValueError("embedded record differs from canonical outer record")
    if record.get("status") != "completed":
        raise ValueError("record not completed")
    for label, doc in [("record", record), ("replay", replay)]:
        if doc.get("case_id") != expected_case or doc.get("scene_id") != expected_scene:
            raise ValueError(label + " identity mismatch")
    dt = _number(replay["dt"], "dt")
    if abs(dt - 0.1) > EPS or abs(_number(record["protocol"]["dt"], "record dt") - dt) > EPS:
        raise ValueError("expected matching native dt=0.1")
    n, takeover = replay["length"], replay["takeover_frame"]
    if type(n) is not int or type(takeover) is not int or not 1 <= takeover < n:
        raise ValueError("invalid length/takeover")
    if len(replay["stages"]) != n or len(replay["actions"]) != n:
        raise ValueError("stage/action length mismatch")
    if record["frames"] != n - takeover:
        raise ValueError("evaluated frame count mismatch")
    times = record.get("curves", {}).get("time", [])
    if len(times) != n - takeover or any(abs(_number(t, "curve time") - j * dt) > EPS
                                       for j, t in enumerate(times, takeover)):
        raise ValueError("native curve clock does not match absolute state indices")
    actors = replay["actors"]
    ids = [a["id"] for a in actors]
    if len(ids) != len(set(ids)) or sum(a.get("is_ego") is True for a in actors) != 1:
        raise ValueError("actor identities or ego invalid")
    first_state = 0 if include_warmup else takeover - 1
    frames = [{"state_index": j, "time_s": j * dt,
               "elapsed_s": (j - (takeover - 1)) * dt, "actors": []}
              for j in range(first_state, n)]
    for a in actors:
        if any(len(a[k]) != n for k in ("positions", "velocities", "headings", "valid")):
            raise ValueError("actor array length mismatch")
        length, width = _number(a["length"], "length"), _number(a["width"], "width")
        if length <= 0 or width <= 0:
            raise ValueError("invalid actor extent")
        for j in range(first_state, n):
            if not a["valid"][j]:
                if a.get("is_ego") and j >= takeover - 1:
                    raise ValueError("ego invalid within observation")
                continue
            pos, vel = a["positions"][j], a["velocities"][j]
            if len(pos) < 2 or len(vel) < 2:
                raise ValueError("2D state required")
            x, y, vx, vy, heading = [_number(v, "actor state") for v in
                                      (pos[0], pos[1], vel[0], vel[1], a["headings"][j])]
            actor = {"id": a["id"], "ego": bool(a["is_ego"]), "x": x, "y": y,
                     "vx": vx, "vy": vy, "speed_mps": math.hypot(vx, vy), "heading": heading,
                     "length": length, "width": width,
                     "kind": saved.get("source_actor_types", {}).get(a["id"], a["type"])}
            frame = frames[j - first_state]
            frame["actors"].append(actor)
            if actor["ego"]:
                frame["ego"] = actor
    collisions = []
    for e in record.get("events", []):
        if normalize_native_event_type(e.get("type")) != "collision_event":
            continue
        j = e["frame"]
        if type(j) is not int or not 0 <= j < n:
            raise ValueError("collision_event state index invalid")
        t = j * dt
        if "time_s" in e and abs(_number(e["time_s"], "event time") - t) > EPS:
            raise ValueError("collision_event clock mismatch")
        collisions.append(t)
    first_collision = min(collisions) if collisions else None
    return {"schema": "autodiagnose.behavior_diagnostics.episode.v1", "case_id": expected_case, "scene_id": expected_scene,
            "replay_sha256": replay_sha256, "dt": dt, "frames": frames,
            "observation_start_s": takeover * dt, "observation_end_s": (n - 1) * dt,
            "first_collision_time_s": first_collision,
            "termination_reason": record.get("details", {}).get("termination", "unknown"),
            "declared_source_sha256": record.get("details", {}).get("source_scene_sha256"),
            "simulator_to_source_translation": replay.get("simulator_to_source_translation"),
            "coordinate_frame": replay.get("coordinate_frame"),
            "speed_source": "native_velocity_norm", "clock": "absolute_simulator_seconds",
            "has_replay_map": False, "has_replay_traffic_signals": False}

def load_native_replay(path, *, expected_sha256, expected_case, expected_scene, outer_record=None):
    blob = Path(path).read_bytes()
    actual = hashlib.sha256(blob).hexdigest()
    if actual != _sha(expected_sha256, "expected_sha256"):
        raise ValueError("replay SHA mismatch")
    # gzip.decompress reads all members to EOF and checks CRC/size.
    saved = json.loads(gzip.decompress(blob))
    return adapt_native_replay(saved, replay_sha256=actual, expected_case=expected_case,
                               expected_scene=expected_scene, outer_record=outer_record)

def _episode_support(ep):
    if ep.get("clock") != "absolute_simulator_seconds":
        raise ValueError("absolute simulator clock required")
    frames = ep["frames"]
    if len(frames) < 2:
        raise ValueError("need at least two states")
    dt = _number(ep["dt"], "dt")
    if dt <= 0:
        raise ValueError("positive dt required")
    for i, f in enumerate(frames):
        t = _number(f["time_s"], "frame time")
        if i and abs(t - frames[i - 1]["time_s"] - dt) > EPS:
            raise ValueError("nonuniform or reordered timestamps")
        if _number(f["ego"]["speed_mps"], "ego speed") < 0:
            raise ValueError("negative ego speed")
        if len({a["id"] for a in f["actors"]}) != len(f["actors"]):
            raise ValueError("duplicate actor per frame")
    start, end = _number(ep["observation_start_s"], "start"), _number(ep["observation_end_s"], "end")
    collision_event = ep.get("first_collision_time_s")
    if collision_event is not None:
        collision_event = _number(collision_event, "collision_event")
        eligible = [f["time_s"] for f in frames if f["time_s"] < collision_event - EPS]
        end = min(end, max(eligible)) if eligible else start - dt
    intervals = []
    for prev, cur in zip(frames, frames[1:]):
        # Backward interval [prev.time,cur.time]; no velocity at or after contact.
        if cur["time_s"] > end + EPS or cur["time_s"] < start - EPS:
            continue
        acceleration = (cur["ego"]["speed_mps"] - prev["ego"]["speed_mps"]) / dt
        intervals.append({"start_s": max(start, prev["time_s"]), "end_s": cur["time_s"],
                          "frame": cur, "decel_mps2": max(0.0, -acceleration),
                          "initial_speed_mps": prev["ego"]["speed_mps"],
                          "speed_mps": max(prev["ego"]["speed_mps"], cur["ego"]["speed_mps"])})
    return start, end, [x for x in intervals if x["end_s"] > x["start_s"] + EPS]
