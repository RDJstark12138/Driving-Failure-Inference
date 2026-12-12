"""Reproducible dynamic East-campus scenarios on one immutable source map.

This is a synthetic traffic-script generator, NOT an expert driver or a risk
predictor. A compact manifest shares the map and routes; trajectories and native
MetaDrive PKLs are materialized on demand. Original source files are read-only.
"""
from __future__ import annotations

import argparse
import copy
from collections import Counter
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import threading

import numpy as np

from ..paths import ROOT
from .scenario_data import SOURCE_ROOT, _normalize, _read_source, oriented_overlap
from .east_collision import (BACKGROUND_CLEARANCE_M, CHECK_SUBSTEPS, FILTER_VERSION,
                            prepare_actor, first_overlap, background_conflicts)

ASSETS = ROOT / "assets/maps/east"
INPUT_POOL = ROOT / "configs/east"
DEFAULT_POOL = INPUT_POOL
VERSION = "east-dynamic-500-v1"
DT, FRAMES = .1, 301
MANEUVERS = {"straight": "直行", "left": "左转", "right": "右转", "uturn": "掉头"}
FAMILIES = {"flow": "多向车流", "conflict": "交叉来车", "pedestrian": "行人横穿",
            "ebike": "电动车交互", "mixed": "混合交通"}
ARMS = {"N": "北进口", "E": "东进口", "S": "南进口", "W": "西进口"}
DENSITIES = {"low": "低流量", "medium": "中流量", "high": "高流量"}
SPEEDS = {"slow": "低速", "urban": "常速", "brisk": "较快"}
CENTER = np.array([-6., 23.])
EAST = np.array([.982, -.189]); EAST /= np.linalg.norm(EAST)
NORTH = np.array([-EAST[1], EAST[0]])


def digest(value):
    def default(item):
        if isinstance(item, np.ndarray):
            return item.tolist()
        if isinstance(item, np.generic):
            return item.item()
        raise TypeError(type(item).__name__)
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, default=default, allow_nan=False).encode()).hexdigest()


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    if path.is_symlink() or temporary.is_symlink():
        raise ValueError("输出文件不能是符号链接")
    temporary.write_text(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False))
    temporary.replace(path)


def _arm(point):
    v = np.asarray(point) - CENTER
    x, y = v @ EAST, v @ NORTH
    return ("E" if x > 0 else "W") if abs(x) > abs(y) else ("N" if y > 0 else "S")


def _angle(u, v):
    return math.atan2(float(u[0]*v[1] - u[1]*v[0]), float(u @ v))


def _polyline(points, spacing=.35):
    points = np.asarray(points, dtype=float)[:, :2]
    points = points[np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-6]]
    distance = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    grid = np.linspace(0., distance[-1], max(3, int(distance[-1] / spacing) + 1))
    return np.column_stack([np.interp(grid, distance, points[:, i]) for i in (0, 1)])


def discover_routes(raw):
    """Never bridge an absent road. Match coincident, heading-compatible ends.

    Bad declared links are skipped, not repaired in the map. Coincident links
    absent from source metadata are explicitly labelled geometric inference.
    """
    lanes = {k: v for k, v in raw["map_features"].items() if str(v.get("type", "")).startswith("LANE_")}
    graph = {key: [] for key in lanes}
    dropped, inferred = [], []
    for key, lane in lanes.items():
        a = np.asarray(lane["polyline"])[:, :2]
        for nxt, other in lanes.items():
            if key == nxt:
                continue
            b = np.asarray(other["polyline"])[:, :2]
            gap = float(np.linalg.norm(a[-1]-b[0]))
            declared = nxt in lane.get("exit_lanes", [])
            if declared and gap > .15:
                dropped.append(dict(source=key, target=nxt, gap_m=round(gap, 4)))
            if gap <= .15 and abs(_angle(a[-1]-a[-2], b[1]-b[0])) < math.radians(45):
                graph[key].append(nxt)
                if not declared:
                    inferred.append((key, nxt))
    incoming = {n for vs in graph.values() for n in vs}
    starts = [k for k, v in lanes.items() if k not in incoming and
              np.linalg.norm(np.asarray(v["polyline"])[0, :2]-CENTER) > 28]
    ends = {k for k, v in lanes.items() if not graph[k] and
            np.linalg.norm(np.asarray(v["polyline"])[-1, :2]-CENTER) > 25}
    routes = []

    def walk(chain):
        if len(chain) > 14:
            return
        if chain[-1] in ends:
            p = _polyline(np.concatenate([np.asarray(lanes[k]["polyline"])[:, :2] for k in chain]))
            length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
            angle = math.degrees(_angle(p[1]-p[0], p[-1]-p[-2]))
            maneuver = "uturn" if abs(angle) > 145 else "straight" if abs(angle) < 40 else "left" if angle > 0 else "right"
            if length < 43 or np.linalg.norm(p-CENTER, axis=1).min() > (32 if maneuver == "uturn" else 20):
                return
            edges = [(a, b) for a, b in zip(chain, chain[1:]) if (a, b) in inferred]
            routes.append(dict(id="route-"+digest(chain)[:10], lane_ids=chain,
                               points=np.round(p, 6).tolist(), length_m=round(length, 4),
                               maneuver=maneuver, entry=_arm(p[0]), exit=_arm(p[-1]),
                               inferred_links=[list(e) for e in edges],
                               turn_permission_verified=False))
            return
        for nxt in graph[chain[-1]]:
            if nxt not in chain:
                walk(chain+[nxt])
    for key in sorted(starts):
        walk([key])
    routes.sort(key=lambda r: (r["maneuver"], r["entry"], r["id"]))
    if set(r["maneuver"] for r in routes) != set(MANEUVERS):
        raise ValueError("原地图没有覆盖四种动作的连续几何路线，不能强造道路")
    return routes, dict(discarded_declared_links=dropped, inferred_coincident_links=[list(e) for e in inferred],
                        endpoint_tolerance_m=.15, maximum_join_heading_deg=45,
                        note="推断仅用于合成路线；源地图的连接、几何、边界均未改写。转向合法性尚未核验。")


def _route_arrays(points):
    p = np.asarray(points, dtype=float)
    s = np.r_[0., np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    tangents = np.gradient(p, axis=0)
    heading = np.unwrap(np.arctan2(tangents[:, 1], tangents[:, 0]))
    curvature = np.abs(np.gradient(heading, s))
    # A moving-window maximum anticipates corners rather than braking at them.
    curvature = np.maximum.reduce([np.roll(curvature, shift) for shift in range(-6, 7)])
    curvature[:6] = curvature[6]; curvature[-6:] = curvature[-7]
    return p, s, heading, curvature


def actor_track(spec, routes, frames=FRAMES):
    if "route_id" in spec:
        points = routes[spec["route_id"]]["points"]
    else:
        points = _polyline([spec["cross_start"], spec["cross_end"]]).tolist()
    p, s, heading, curvature = _route_arrays(points)
    start, end = float(spec.get("start_s", 0)), s[-1]-float(spec.get("end_trim", 0))
    end = max(start + .1, end)
    times = np.arange(frames)*DT
    active = times >= float(spec.get("spawn_s", 0)) - 1e-9
    distances = np.full(frames, start)
    velocity = 0. if spec.get("is_ego") or spec.get("start_stopped") else float(spec["speed_mps"])
    for frame in range(1, frames):
        if not active[frame]:
            continue
        current = distances[frame-1]
        cap = min(float(spec["speed_mps"]), math.sqrt(2.2/max(float(np.interp(current, s, curvature)), .008)))
        if spec.get("is_ego"):
            cap = min(cap, math.sqrt(2*1.7*max(0, end-current)))
        hold_start = float(spec.get("hold_start_s", -10))
        if hold_start <= times[frame] < hold_start + float(spec.get("hold_duration_s", 0)):
            cap = 0.
        velocity += min(1.5*DT, max(-2.5*DT, cap-velocity))
        distances[frame] = min(end, current+max(0, velocity)*DT)
    position = np.column_stack([np.interp(distances, s, p[:, i]) for i in (0, 1)])
    h = np.interp(distances, s, heading)
    if spec.get("reverse_heading"):
        h += np.pi
    velocities = np.gradient(position, DT, axis=0)
    valid = active & ((distances < end-1e-5) | bool(spec.get("is_ego")))
    # NPCs leave the scenario at their route end; no padded parked vehicles.
    return dict(id=spec["id"], type=spec["type"], subtype=spec.get("subtype", spec["type"]),
                is_ego=bool(spec.get("is_ego")), length=spec["length"], width=spec["width"],
                positions=np.round(position, 5).tolist(), headings=np.round((h+np.pi)%(2*np.pi)-np.pi, 6).tolist(),
                velocities=np.round(velocities, 5).tolist(), valid=valid.tolist(),
                labels=spec.get("labels", []), script=spec)


def _new_actor(identity, route, speed, rng, ego=False):
    return dict(id=identity, type="VEHICLE", is_ego=ego, route_id=route["id"],
                speed_mps=round(float(speed), 3), start_s=round(float(rng.uniform(0, 6)), 3),
                end_trim=round(float(rng.uniform(1, 6)), 3), spawn_s=0.,
                length=4.5, width=1.8, labels=[ARMS[route["entry"]], MANEUVERS[route["maneuver"]]])


def _crossing(rng, identity, ebike=False):
    arm = str(rng.choice(list(ARMS)))
    axis = {"N": NORTH, "S": -NORTH, "E": EAST, "W": -EAST}[arm]
    normal = np.array([-axis[1], axis[0]])
    center = CENTER + axis*float(rng.uniform(17, 23))
    start = center + normal*float(rng.uniform(12.5, 14.5))
    end = center - normal*float(rng.uniform(12.5, 14.5))
    forward = bool(rng.integers(0, 2))
    if not forward:
        start, end = end, start
    travel = end-start
    if abs(travel @ EAST) > abs(travel @ NORTH):
        direction = "西→东" if travel @ EAST > 0 else "东→西"
    else:
        direction = "南→北" if travel @ NORTH > 0 else "北→南"
    return dict(id=identity, type="CYCLIST" if ebike else "PEDESTRIAN", is_ego=False,
                subtype="electric_two_wheeler" if ebike else "pedestrian", cross_arm=arm,
                cross_direction=direction, cross_start=np.round(start, 5).tolist(),
                cross_end=np.round(end, 5).tolist(), spawn_s=round(float(rng.uniform(0, 12)), 2),
                speed_mps=round(float(rng.uniform(2.5, 5) if ebike else rng.uniform(.8, 1.9)), 3),
                length=1.8 if ebike else .6, width=.65 if ebike else .6,
                labels=[ARMS[arm]+"横穿", direction, "电动两轮车" if ebike else "行人"])


def _overlap(a, b, frame):
    pa, pb = np.asarray(a["positions"][frame]), np.asarray(b["positions"][frame])
    if np.linalg.norm(pa-pb) > (a["length"]+b["length"])*.65+1:
        return False
    return oriented_overlap(a, b, frame)


def _spawn_ok(candidate, actors):
    indices = np.flatnonzero(candidate["valid"])
    if not len(indices):
        return False
    frame = int(indices[0])
    return all(not a["valid"][frame] or not _overlap(candidate, a, frame) for a in actors)


def make_scenario(index, maneuver, family, repetition, routes, seed):
    rng = np.random.default_rng(seed+index*1009)
    route_dict = {r["id"]: r for r in routes}
    choices = [r for r in routes if r["maneuver"] == maneuver]
    route = choices[repetition % len(choices)]
    density = list(DENSITIES)[(repetition+index//25) % 3]
    speed_band = list(SPEEDS)[(repetition//3+index//125) % 3]
    speed_range = {"slow": (2.5, 4), "urban": (4, 7), "brisk": (7, 10)}[speed_band]
    ego = _new_actor("ego", route, rng.uniform(3.5, 7.5), rng, ego=True)
    ego["start_s"] = round(float(rng.uniform(0, min(11, route["length_m"]*.15))), 3)
    ego["end_trim"] = round(float(rng.uniform(1, 7)), 3)
    specs, tracks = [ego], [actor_track(ego, route_dict)]
    count = int(rng.integers(*{"low": (2, 5), "medium": (6, 10), "high": (12, 17)}[density]))
    others = [r for r in routes if r["maneuver"] != "uturn"]
    for number in range(count):
        for attempt in range(80):
            if family == "conflict" and number == 0:
                cross_routes = [r for r in others if r["entry"] != route["entry"] and r["maneuver"] == "straight"]
                selected = cross_routes[int(rng.integers(len(cross_routes)))]
            else:
                selected = others[int(rng.integers(len(others)))]
            spec = _new_actor(f"car-{number+1:02d}", selected, rng.uniform(*speed_range), rng)
            spec["start_s"] = round(float(rng.uniform(0, min(18, selected["length_m"]*.3))), 3)
            spec["spawn_s"] = round(float(rng.uniform(0, 18)), 1) if number > 2 else 0.
            if family == "flow" and number % 3 == 0:
                spec.update(hold_start_s=round(float(rng.uniform(2, 8)), 1), hold_duration_s=round(float(rng.uniform(1, 3)), 1))
                spec["labels"].append("减速等待")
            track = actor_track(spec, route_dict)
            if _spawn_ok(track, tracks):
                specs.append(spec); tracks.append(track); break
        else:
            raise ValueError("无法找到无出生重叠的周车布置")
    peds = int(rng.integers(1, 5)) if family in ("pedestrian", "mixed") else 0
    bikes = int(rng.integers(1, 5)) if family in ("ebike", "mixed") else 0
    for kind, n in (("ped", peds), ("ebike", bikes)):
        for number in range(n):
            for attempt in range(100):
                spec = _crossing(rng, f"{kind}-{number+1:02d}", ebike=kind == "ebike")
                if kind == "ebike" and number % 2 == 1:
                    selected = others[int(rng.integers(len(others)))]
                    spec = _new_actor(spec["id"], selected, rng.uniform(3, 7), rng)
                    spec.update(type="CYCLIST", subtype="electric_two_wheeler", length=1.8, width=.65,
                                spawn_s=round(float(rng.uniform(0, 10)), 1))
                    spec["labels"].append("沿车道行驶")
                track = actor_track(spec, route_dict)
                if _spawn_ok(track, tracks):
                    specs.append(spec); tracks.append(track); break
            else:
                raise ValueError("无法找到无出生重叠的慢行交通布置")
    validation = validate_scripts(tracks)
    start, goal = tracks[0]["positions"][0], tracks[0]["positions"][-1]
    p, s, _, _ = _route_arrays(route["points"])
    intended_goal = np.array([np.interp(s[-1]-ego["end_trim"], s, p[:, i]) for i in (0, 1)])
    reached = np.linalg.norm(np.asarray(goal)-intended_goal) < .25
    if validation["errors"] or not reached:
        raise ValueError("合成轨迹未通过检查："+str(validation["errors"]))
    tags = [MANEUVERS[maneuver], ARMS[route["entry"]]+"→"+ARMS[route["exit"]].replace("进口", "出口"),
            FAMILIES[family], DENSITIES[density], SPEEDS[speed_band]]
    if peds:
        tags.append(f"行人×{peds}")
    if bikes:
        tags.append(f"电动车×{bikes}")
    if route["inferred_links"]:
        tags.append("几何连接推断")
    if validation["ego_reference_conflict"]:
        tags.append("参考轨迹存在交叠")
    return dict(id=f"east500-{index+1:04d}", index=index+1, maneuver=maneuver, family=family,
                entry=route["entry"], exit=route["exit"], route_id=route["id"],
                density=density, speed_band=speed_band, vehicles=count, pedestrians=peds, ebikes=bikes,
                seed=seed+index*1009, tags=tags, start_xy=start, goal_xy=goal,
                title=f"{MANEUVERS[maneuver]} · {FAMILIES[family]} · {DENSITIES[density]}",
                actors=specs, validation=validation)


def validate_scripts(actors):
    errors, spawn_overlaps, peak = [], [], 0
    for actor in actors:
        points, velocities = np.asarray(actor["positions"]), np.asarray(actor["velocities"])
        valid = np.asarray(actor["valid"], dtype=bool)
        if points.shape != (FRAMES, 2) or not np.isfinite(points).all() or not np.isfinite(velocities).all():
            errors.append("状态形状或有限性错误："+actor["id"])
        if not valid.any():
            errors.append("没有有效帧："+actor["id"])
        birth = int(np.flatnonzero(valid)[0])
        for other in actors:
            if other["id"] < actor["id"] and other["valid"][birth] and _overlap(actor, other, birth):
                # Only compare at the later birth; earlier actors may interact later.
                other_birth = int(np.flatnonzero(other["valid"])[0])
                if birth >= other_birth:
                    spawn_overlaps.append([actor["id"], other["id"], birth])
    # Check each actual later birth once, regardless of lexical actor ordering.
    for i, a in enumerate(actors):
        for b in actors[i+1:]:
            frame = max(int(np.flatnonzero(a["valid"])[0]), int(np.flatnonzero(b["valid"])[0]))
            if a["valid"][frame] and b["valid"][frame] and _overlap(a, b, frame):
                pair = [a["id"], b["id"], frame]
                if pair not in spawn_overlaps:
                    spawn_overlaps.append(pair)
    if spawn_overlaps:
        errors.append("出生时刻包围盒重叠")
    ego = next(a for a in actors if a["is_ego"])
    conflicts = []
    for frame in range(FRAMES):
        peak = max(peak, sum(a["valid"][frame] for a in actors)-1)
        for actor in actors:
            if not actor["is_ego"] and actor["valid"][frame] and _overlap(ego, actor, frame):
                conflicts.append(dict(actor_id=actor["id"], frame=frame, time_s=round(frame*DT, 1)))
                break
    return dict(status="script_checked", errors=errors, spawn_overlap_count=len(spawn_overlaps),
                peak_active_background=peak, ego_reference_conflict=bool(conflicts),
                first_reference_conflict=conflicts[0] if conflicts else None,
                model_closed_loop_tested=False, traffic_reactive=False,
                note="仅为合成脚本检查；参考轨迹交叠不是目标模型的碰撞成绩。")


def build_pool(directory=DEFAULT_POOL, seed=20261019, rebuild=False):
    directory = Path(directory)
    if (directory / "manifest.json").exists() and not rebuild:
        return EastCatalog(directory).catalog()
    source = ASSETS / "map_features.json"
    source_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    raw = _read_source(source)
    map_sha = digest(raw["map_features"])
    routes, topology = discover_routes(raw)
    geometry = json.loads((ASSETS / "geometry.json").read_text())
    original = dict(id="east-source-map", map_id="east", map=geometry, actors=[])
    records, attempts = [], []
    for mi, maneuver in enumerate(MANEUVERS):
        for fi, family in enumerate(FAMILIES):
            for rep in range(25):
                index = mi*125+fi*25+rep
                for retry in range(100):
                    try:
                        record = make_scenario(index, maneuver, family, rep, routes, seed+retry*10000019)
                        records.append(record)
                        if retry:
                            attempts.append(dict(id=record["id"], retries=retry))
                        break
                    except ValueError:
                        if retry == 99:
                            raise
    if hashlib.sha256(source.read_bytes()).hexdigest() != source_sha or digest(raw["map_features"]) != map_sha:
        raise RuntimeError("只读源地图发生变化")
    static = dict(map=original["map"], routes=routes, topology_audit=topology)
    _save(directory / "static.json", static)
    summary = dict(scene_count=len(records), maneuver_counts=dict(Counter(r["maneuver"] for r in records)),
                   family_counts=dict(Counter(r["family"] for r in records)),
                   entry_counts=dict(Counter(r["entry"] for r in records)),
                   density_counts=dict(Counter(r["density"] for r in records)),
                   pedestrian_scenes=sum(r["pedestrians"] > 0 for r in records),
                   ebike_scenes=sum(r["ebikes"] > 0 for r in records),
                   reference_conflict_scenes=sum(r["validation"]["ego_reference_conflict"] for r in records),
                   spawn_overlap_scenes=sum(r["validation"]["spawn_overlap_count"] > 0 for r in records),
                   route_count=len(routes), model_tested_scenes=0,
                   unique_start_goal_count=len({digest([r["start_xy"], r["goal_xy"]]) for r in records}))
    manifest = dict(version=VERSION, source_path=str(source), source_sha256=source_sha, map_sha256=map_sha,
                    static_sha256=hashlib.sha256((directory / "static.json").read_bytes()).hexdigest(),
                    seed=seed, dt=DT, frames=FRAMES, duration_s=round((FRAMES-1)*DT, 1),
                    summary=summary, scenes=records, retries=attempts,
                    limitations=["500个动态配置共享同一张东区地图，不是500次独立实车采集。",
                      "自车轨迹为路线引导参考，不是Pluto或WayFormer输出，也不是专家监督标签。",
                      "周车、行人和电动车沿脚本回放，不会对自车响应；可能在后续时刻发生冲突。",
                      "电动车以CYCLIST类型和两轮车尺寸近似，不代表已经验证电动车动力学。",
                      "源地图没有显式人行横道和信号灯，横穿线是合成动态路径，不是新增静态斑马线。",
                      "部分路线使用端点重合的几何连接推断；掉头是否允许尚待道路规则核验。",
                      "源地图连续路线有17条，不是四进口的所有动作都能连接；当前掉头只覆盖北进口。",
                      "天气、光照和传感器未泛化：当前是矢量场景，不能把标签变化冒充有效输入变化。",
                      "尚未进行目标模型闭环测评；不提供模型通过率或模型失败标签。"])
    _save(directory / "manifest.json", manifest)
    return EastCatalog(directory).catalog()


def _background_candidate(original, attempt, rng, row, routes):
    """Reschedule first, then resample a participant of the same type/mode."""
    spec = copy.deepcopy(original)
    if attempt == 0:
        return spec
    crossing = "cross_start" in spec
    if attempt > 32:
        if crossing:
            spec = _crossing(rng, original["id"], original["type"] == "CYCLIST")
        else:
            choices = [r for r in routes if r["maneuver"] != "uturn"]
            if row["family"] == "conflict" and original["id"] == "car-01":
                choices = [r for r in choices if r["entry"] != row["entry"] and r["maneuver"] == "straight"]
            elif attempt < 96:
                choices = [r for r in choices if r["entry"] ==
                           next(r["entry"] for r in routes if r["id"] == original["route_id"])]
            route = choices[int(rng.integers(len(choices)))]
            speed_range = {"slow": (2.5, 4), "urban": (4, 7), "brisk": (7, 10)}[row["speed_band"]]
            if original["type"] == "CYCLIST":
                speed_range = (3, 7)
            spec = _new_actor(original["id"], route, rng.uniform(*speed_range), rng)
            spec["start_s"] = round(float(rng.uniform(0, min(18, route["length_m"]*.3))), 3)
            spec.update(type=original["type"], subtype=original.get("subtype", original["type"]),
                        length=original["length"], width=original["width"])
            if original["type"] == "CYCLIST":
                spec["labels"].append("沿车道行驶")
    # This is an admission schedule, not an online controller: no teleportation,
    # clipping away a conflict frame, or deletion of individual valid frames.
    spawn = round(float(rng.uniform(0, 12 if crossing else 18)), 1)
    old_spawn = float(spec.get("spawn_s", 0))
    spec["spawn_s"] = spawn
    if "hold_start_s" in spec:
        spec["hold_start_s"] = round(max(spawn, spec["hold_start_s"]+spawn-old_spawn), 1)
    return spec


def repair_backgrounds(row, routes):
    """Keep ego, participant counts, IDs and scene group; reject full-horizon conflicts."""
    route_dict = {r["id"]: r for r in routes}
    originals = row["actors"]
    ego_spec = next(a for a in originals if a["is_ego"])
    ego = actor_track(ego_spec, route_dict)
    background = [a for a in originals if not a["is_ego"]]
    original_tracks = [actor_track(a, route_dict) for a in background]
    before = background_conflicts(original_tracks, clearance_m=0)
    before_buffered = background_conflicts(original_tracks)
    candidate_draws = 0
    replacements = {}
    if not before_buffered:
        accepted = original_tracks
        prepared = [prepare_actor(a) for a in accepted]
    else:
        # Long-lived crossing paths get priority. Motor traffic is then admitted
        # only in compatible routes/time windows, without reducing its count.
        priority = {"PEDESTRIAN": 0, "CYCLIST": 1, "VEHICLE": 2}
        ordered = sorted(background, key=lambda s: (priority[s["type"]], s["id"]))
        for restart in range(16):
            rng = np.random.default_rng(int(row["seed"])+7100029+restart*100003)
            accepted, prepared, replacements = [], [], {}
            for original in ordered:
                for attempt in range(480):
                    candidate_draws += 1
                    spec = _background_candidate(original, attempt, rng, row, routes)
                    track = actor_track(spec, route_dict)
                    if sum(track["valid"]) < 30 or not _spawn_ok(track, [ego]):
                        continue
                    dense = prepare_actor(track)
                    if any(first_overlap(dense, prior) is not None for prior in prepared):
                        continue
                    replacements[spec["id"]] = spec
                    accepted.append(track); prepared.append(dense)
                    break
                else:
                    break
            if len(accepted) == len(background):
                break
        else:
            raise ValueError("无法在原数量下排出无背景冲突的脚本："+row["id"])
    by_id = {a["id"]: a for a in accepted}
    tracks = [ego] + [by_id[a["id"]] for a in background]
    specs = [copy.deepcopy(ego_spec)] + [copy.deepcopy(replacements.get(a["id"], a)) for a in background]
    validation = validate_scripts(tracks)
    conflicts = background_conflicts(tracks)
    if validation["errors"] or conflicts:
        raise ValueError("背景过滤后的独立复查失败："+row["id"])
    changed_ids = [a["id"] for a, b in zip(originals, specs) if digest(a) != digest(b)]
    validation.update(background_filter_version=FILTER_VERSION, background_overlap_pair_count=0,
                      background_check_dt=DT/CHECK_SUBSTEPS,
                      background_clearance_m=BACKGROUND_CLEARANCE_M,
                      background_pair_types="all_non_ego_pairs", background_filter_passed=True)
    result = copy.deepcopy(row)
    result.update(actors=specs, validation=validation)
    result["tags"] = [t for t in result["tags"] if t != "参考轨迹存在交叠"]
    if validation["ego_reference_conflict"]:
        result["tags"].append("参考轨迹存在交叠")
    result["background_changes"] = dict(changed_actor_ids=changed_ids, candidate_draws=candidate_draws,
                                       old_overlap_pairs=len(before), old_buffered_conflicts=len(before_buffered),
                                       ego_unchanged=digest(specs[0]) == digest(ego_spec))
    return result, before


def filter_background_pool(directory=DEFAULT_POOL):
    directory = Path(directory).resolve()
    path = directory / "manifest.json"
    old_bytes = path.read_bytes()
    old = json.loads(old_bytes)
    catalog = EastCatalog(directory)
    routes = catalog.map()["routes"]
    if old.get("background_filter", {}).get("version") == FILTER_VERSION:
        return catalog.catalog()
    records, pair_types = [], Counter()
    bad_before = 0
    for index, row in enumerate(old["scenes"]):
        result, before = repair_backgrounds(row, routes)
        bad_before += bool(before)
        pair_types.update("-".join(c["types"]) for c in before)
        records.append(result)
        if (index+1) % 25 == 0:
            print(f"Background admission + 0.02 s checks: {index+1}/500", flush=True)
    if any(digest(a["actors"][0]) != digest(b["actors"][0]) or
           a["start_xy"] != b["start_xy"] or a["goal_xy"] != b["goal_xy"]
           for a, b in zip(old["scenes"], records)):
        raise RuntimeError("背景修订意外改变主车")
    if old.get("source_format") != "map_features_json" and hashlib.sha256(Path(old["source_path"]).read_bytes()).hexdigest() != old["source_sha256"]:
        raise RuntimeError("源文件发生变化")
    updated = copy.deepcopy(old)
    updated["scenes"] = records
    updated["revision"] = 2
    updated["background_filter"] = dict(version=FILTER_VERSION,
        check_dt=DT/CHECK_SUBSTEPS, clearance_m=BACKGROUND_CLEARANCE_M,
        previous_manifest_sha256=hashlib.sha256(old_bytes).hexdigest(),
        previous_background_overlap_scenes=bad_before, previous_overlap_pair_types=dict(pair_types),
        repaired_scenes=sum(bool(r["background_changes"]["changed_actor_ids"]) for r in records),
        changed_background_actors=sum(len(r["background_changes"]["changed_actor_ids"]) for r in records),
        background_overlap_scenes_after=0, preserved_ego_scenes=500,
        method="offline_full_horizon_admission_rejection", reactive=False,
        note="只调整背景脚本；不减少参与者或清空碰撞帧。主车参考与背景冲突不作为剔除条件。")
    updated["summary"].update(background_overlap_scenes=0,
        reference_conflict_scenes=sum(r["validation"]["ego_reference_conflict"] for r in records),
        spawn_overlap_scenes=sum(r["validation"]["spawn_overlap_count"] > 0 for r in records))
    updated["limitations"] = [s.replace("周车、行人和电动车沿脚本回放，不会对自车响应；可能在后续时刻发生冲突。",
        "背景之间已做全30秒、0.02秒加密包围盒检查（0.3m额外间距）；仍沿固定脚本回放，不会对模型主车响应。")
        for s in updated["limitations"]]
    _save(path, updated)
    # The prior import/smoke report describes the previous scripts, not revision 2.
    # Replace that stale report explicitly until checks are rerun.
    _save(directory/"validation.json", dict(status="background_filtered_pending_native_recheck",
        manifest_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        model_closed_loop_tested=False, background_filter=updated["background_filter"]))
    return EastCatalog(directory).catalog()


class EastCatalog:
    def __init__(self, directory=DEFAULT_POOL, source_override=None):
        self.directory = Path(directory).resolve()
        self.source_override = Path(source_override).resolve() if source_override else None
        self.lock = threading.RLock()
        self._manifest = self._static = None

    def _load(self):
        if self._manifest is not None:
            return
        config_path = self.directory / "pool_definition.json"
        manifest = json.loads((config_path if config_path.exists() else self.directory / "manifest.json").read_text())
        static_path = self.directory / "static.json"
        if manifest["version"] != VERSION:
            raise ValueError("东区场景池版本不匹配")
        if config_path.exists():
            for name, expected in manifest.get("asset_sha256", {}).items():
                if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != expected:
                    raise ValueError("东区地图输入文件校验失败：" + name)
            geometry = json.loads((ASSETS / "geometry.json").read_text())
            static = dict(map=geometry, routes=json.loads((ASSETS / "routes.json").read_text()), topology_audit=json.loads((ASSETS / "topology.json").read_text()))
        else:
            if hashlib.sha256(static_path.read_bytes()).hexdigest() != manifest["static_sha256"]:
                raise ValueError("东区共享地图校验失败")
            static = json.loads(static_path.read_text())
        if len(manifest["scenes"]) != 500 or len({r["id"] for r in manifest["scenes"]}) != 500:
            raise ValueError("东区500场景清单不完整")
        self._static = static
        self._manifest = manifest
        self._records = {r["id"]: r for r in manifest["scenes"]}
        self._routes = {r["id"]: r for r in self._static["routes"]}

    def catalog(self):
        with self.lock:
            self._load()
            result = {k: copy.deepcopy(v) for k, v in self._manifest.items() if k not in ("scenes", "retries", "source_path")}
            result.update(maneuvers=MANEUVERS, families=FAMILIES, arms=ARMS, densities=DENSITIES,
                          speed_bands=SPEEDS, topology_audit=self._static["topology_audit"],
                          scenes=[{k: copy.deepcopy(v) for k, v in r.items() if k != "actors"}
                                  for r in self._manifest["scenes"]])
            return result

    def map(self):
        with self.lock:
            self._load()
            return copy.deepcopy(dict(map=self._static["map"],
                                      routes=self._static["routes"], map_sha256=self._manifest["map_sha256"]))

    def scene(self, identity):
        with self.lock:
            self._load()
            if identity not in self._records:
                raise ValueError("东区场景不存在")
            record = copy.deepcopy(self._records[identity])
            actors = [actor_track(a, self._routes) for a in record.pop("actors")]
            return dict(**record, actors=actors, length=FRAMES, dt=DT, map_id="east", kind="synthetic",
                        map_sha256=self._manifest["map_sha256"],
                        playback_kind="synthetic_reference", source_sha256=self._manifest["source_sha256"],
                        route=self._routes[record["route_id"]], source_note="合成动态脚本；不是模型闭环轨迹")

    def pkl(self, identity):
        """A native ScenarioNet/MetaDrive PKL with exactly the source map object."""
        with self.lock:
            self._load()
            scene = self.scene(identity)
            source = self.source_override or (ASSETS / "map_features.json" if self._manifest.get("source_format") == "map_features_json" else Path(self._manifest["source_path"]))
            if self._manifest.get("source_format") != "map_features_json" and hashlib.sha256(source.read_bytes()).hexdigest() != self._manifest["source_sha256"]:
                raise ValueError("源文件校验发生变化，拒绝导出")
            raw = _read_source(source)
            if digest(raw["map_features"]) != self._manifest["map_sha256"]:
                raise ValueError("静态地图不一致")
            raw.update(id=identity, version=json.loads((ASSETS / "metadata.json").read_text())["scenario_format_version"], length=FRAMES, dynamic_map_states={}, tracks={})
            raw["metadata"] = dict(metadrive_processed=True, coordinate="metadrive", sdc_id="ego",
                                   ts=np.arange(FRAMES, dtype=np.float32)*DT, id=identity, scenario_id=identity,
                                   dataset="HEAD-East-synthetic", synthetic=True,
                                   autodiagnose=dict(version=VERSION, source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                                                    original_source_sha256=self._manifest["source_sha256"],
                                                    map_sha256=self._manifest["map_sha256"],
                                                    model_closed_loop_tested=False))
            if self._manifest.get("background_filter"):
                raw["metadata"]["autodiagnose"]["background_filter_version"] = FILTER_VERSION
            for actor in scene["actors"]:
                valid = np.asarray(actor["valid"], dtype=bool)
                position = np.column_stack([actor["positions"], np.zeros(FRAMES)]).astype(np.float32)
                velocity = np.asarray(actor["velocities"], dtype=np.float32)
                heading = np.asarray(actor["headings"], dtype=np.float32)
                position[~valid] = 0; velocity[~valid] = 0; heading[~valid] = 0
                raw["tracks"][actor["id"]] = dict(type=actor["type"],
                    metadata=dict(object_id=actor["id"], type=actor["type"], track_length=FRAMES,
                                  subtype=actor["subtype"], synthetic=True),
                    state=dict(position=position, velocity=velocity, heading=heading, valid=valid,
                               length=np.where(valid, actor["length"], 0).astype(np.float32),
                               width=np.where(valid, actor["width"], 0).astype(np.float32),
                               height=np.where(valid, 1.6 if actor["type"] != "VEHICLE" else 1.5, 0).astype(np.float32)))
            from metadrive.scenario.scenario_description import ScenarioDescription as SD
            SD.update_summaries(SD(raw))
            SD.sanity_check(raw, check_self_type=True, valid_check=True)
            if digest(raw["map_features"]) != self._manifest["map_sha256"]:
                raise RuntimeError("导出过程意外改变了静态地图")
            stream = io.BytesIO()
            pickle.dump(raw, stream, protocol=4)
            return stream.getvalue()


def main():
    parser = argparse.ArgumentParser(description="East-campus scene inputs and native materialization")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect", help="Show map and input-pool structure")
    mat = sub.add_parser("materialize", help="Materialize one configured scene")
    mat.add_argument("--scene", required=True)
    mat.add_argument("--output", required=True, type=Path)
    mat.add_argument("--format", choices=["json", "pkl"], default="json")
    gen = sub.add_parser("generate", help="Generate a new 500-scene input pool")
    gen.add_argument("--output", required=True, type=Path)
    gen.add_argument("--seed", default=20261019, type=int)
    gen.add_argument("--filter-background", action="store_true")
    args = parser.parse_args()
    if args.command == "inspect":
        catalog = EastCatalog(); catalog._load()
        print(json.dumps(dict(scenes=len(catalog._records), routes=len(catalog._routes),
                              map_features=len(_read_source(ASSETS / "map_features.json")["map_features"]),
                              seed=catalog._manifest["seed"], dt=DT, frames=FRAMES)))
    elif args.command == "materialize":
        catalog = EastCatalog()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        if args.format == "pkl":
            args.output.write_bytes(catalog.pkl(args.scene))
        else:
            _save(args.output, catalog.scene(args.scene))
    else:
        if (args.output / "manifest.json").exists():
            raise FileExistsError(args.output / "manifest.json")
        build_pool(args.output, args.seed)
        if args.filter_background:
            filter_background_pool(args.output)
        print(str(args.output))


if __name__ == "__main__":
    main()
