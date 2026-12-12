"""Local east/west map catalogue and reproducible, trajectory-based variants.

The five source pickle files are read-only. They are loaded through a strict
global allow-list, never through pickle.load. Variants are normalized JSON
records referencing their parent, not copies of maps. Static checks are not a
closed-loop validation and never imply that a target model is safe.
"""
from __future__ import annotations

import builtins
import collections
import copy
import hashlib
import itertools
import json
import math
import os
import pickle
import re
import threading
from pathlib import Path

import numpy as np


SOURCE_ROOT = Path(os.environ.get("HEAD_SCENARIO_SOURCE_ROOT", Path.cwd() / "data"))
MAPS = {
    "east": ("东区", "TjEast_custom_0803"),
    "west": ("西区", "tjwest260725intersection"),
}
MAX_SOURCE_BYTES = 20 * 1024 * 1024
MAX_VARIANTS = 1000


class RestrictedUnpickler(pickle.Unpickler):
    """Only permit classes used by these numpy-based local scenario files."""

    def find_class(self, module, name):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy._core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy.core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy._core.multiarray", "scalar"): np.core.multiarray.scalar,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
            ("collections", "defaultdict"): collections.defaultdict,
            ("builtins", "int"): builtins.int,
            ("builtins", "list"): builtins.list,
            ("builtins", "dict"): builtins.dict,
        }
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected pickle class: {module}.{name}")
        return allowed[(module, name)]


def _read_source(path):
    if path.stat().st_size > MAX_SOURCE_BYTES:
        raise ValueError("Scenario source is too large")
    if path.suffix.lower() == ".json":
        result = json.loads(path.read_text())
        features = result.get("map_features", result)
        for feature in features.values():
            for key in ("polyline", "polygon"):
                if key in feature:
                    feature[key] = np.asarray(feature[key], dtype=np.float64)
        result = {"map_features": features}
    else:
        with path.open("rb") as stream:
            result = RestrictedUnpickler(stream).load()
    if not isinstance(result, dict):
        raise ValueError("Scenario root must be a dictionary")
    return result


def _xy(value):
    array = np.asarray(value, dtype=float)
    if array.size == 0:
        return []
    if array.ndim != 2 or array.shape[1] < 2:
        raise ValueError("Expected a list of planar coordinates")
    if not np.isfinite(array[:, :2]).all():
        raise ValueError("Geometry contains non-finite coordinates")
    return np.round(array[:, :2], 6).tolist()


def _dimension(value, default):
    values = np.asarray(value, dtype=float).reshape(-1)
    values = values[np.isfinite(values) & (values > 0)]
    return round(float(np.median(values)), 5) if values.size else default


def _corners(actor, frame):
    center = np.asarray(actor["positions"][frame], dtype=float)
    heading = float(actor["headings"][frame])
    direction = np.array([math.cos(heading), math.sin(heading)])
    normal = np.array([-direction[1], direction[0]])
    length, width = actor["length"] / 2, actor["width"] / 2
    return np.array([center + x * length * direction + y * width * normal
                     for x, y in ((1, 1), (1, -1), (-1, -1), (-1, 1))])


def oriented_overlap(first, second, frame=0):
    """Strict positive-area oriented rectangle overlap, using SAT."""
    a, b = _corners(first, frame), _corners(second, frame)
    for polygon in (a, b):
        for index in (0, 1):
            edge = polygon[(index + 1) % 4] - polygon[index]
            axis = np.array([-edge[1], edge[0]])
            axis /= np.linalg.norm(axis)
            pa, pb = a @ axis, b @ axis
            if min(pa.max(), pb.max()) - max(pa.min(), pb.min()) <= 1e-7:
                return False
    return True


def validate_scene(scene):
    """Structural and initial-placement checks; no simulated safety claim."""
    errors, warnings = [], list(scene.get("source_warnings", []))
    size = scene["length"]
    actors = scene["actors"]
    if size < 2 or size > 10000:
        errors.append("场景帧数应在 2–10000 之间")
    if not math.isfinite(scene["dt"]) or scene["dt"] <= 0:
        errors.append("时间步长必须为有限正数")
    if sum(bool(a["is_ego"]) for a in actors) != 1:
        errors.append("必须有且仅有一条自车参考轨迹")
    for actor in actors:
        actor_id = actor["id"]
        if any(len(actor[key]) != size for key in ("positions", "headings", "velocities", "valid")):
            errors.append(f"参与者 {actor_id} 的状态长度不一致")
            continue
        if not all(np.isfinite(np.asarray(actor[key], dtype=float)).all()
                   for key in ("positions", "headings", "velocities")):
            errors.append(f"参与者 {actor_id} 包含非有限状态")
        valid_count = sum(actor["valid"])
        if valid_count == 0:
            errors.append(f"参与者 {actor_id} 没有有效帧")
        elif valid_count < 2:
            warnings.append(f"参与者 {actor_id} 只有 1 个有效帧")
        if actor["length"] <= 0 or actor["width"] <= 0:
            errors.append(f"参与者 {actor_id} 尺寸无效")
    first_frame = [a for a in actors if len(a["valid"]) == size and a["valid"][0]]
    overlaps = []
    for first, second in itertools.combinations(first_frame, 2):
        if oriented_overlap(first, second):
            overlaps.append([first["id"], second["id"]])
    if overlaps:
        errors.append("初始帧存在包围盒重叠：" + "；".join(" / ".join(pair) for pair in overlaps[:12]))
    for feature in scene["map"]["features"]:
        for key in ("polyline", "polygon"):
            if feature.get(key) and not np.isfinite(np.asarray(feature[key], dtype=float)).all():
                errors.append(f"地图要素 {feature['id']} 的几何包含非有限值")
    if scene["map_id"] == "west":
        warnings.append("西区源地图缺少显式车道连接，尚未检查车道连通与路线可行性")
    warnings.append("仅完成静态数据检查；尚需仿真、可行驶区域与目标模型闭环复核")
    return {"status": "invalid" if errors else "static_checked", "errors": errors,
            "warnings": list(dict.fromkeys(warnings)), "initial_overlaps": overlaps,
            "simulation_validated": False}


def _normalize(raw, path, map_id, scene_id):
    warnings = []
    size = int(raw["length"])
    if size < 2 or size > 10000:
        raise ValueError("Unsupported scenario length")
    metadata = raw.get("metadata", {})
    timestamps = np.asarray(metadata.get("ts", []), dtype=float).reshape(-1)
    differences = np.diff(timestamps)
    positive = differences[np.isfinite(differences) & (differences > 0)]
    dt = round(float(np.median(positive)), 6) if positive.size else 0.1
    if not positive.size:
        warnings.append("源文件没有有效时间戳，显式采用 0.1 秒步长")
    if len(timestamps) != size:
        warnings.append(f"源 metadata.ts 有 {len(timestamps)} 个时间戳，场景有 {size} 帧；按推定步长 {dt} 秒组织时间轴")
    features, all_coordinates = [], []
    for feature_id, original in raw.get("map_features", {}).items():
        feature_type = str(original.get("type") or "UNKNOWN")
        feature = {"id": str(feature_id), "type": feature_type,
                   "is_drivable_lane": feature_type in {"LANE_SURFACE_STREET", "LANE_FREEWAY", "LANE_BIKE_LANE"}}
        for key in ("polyline", "polygon"):
            if original.get(key) is not None:
                feature[key] = _xy(original[key])
                all_coordinates.extend(feature[key])
        for key in ("entry_lanes", "exit_lanes", "left_neighbor", "right_neighbor"):
            if key in original:
                feature[key] = [str(item) for item in original[key]]
        features.append(feature)
    if not all_coordinates:
        raise ValueError("No finite map geometry found")
    coordinates = np.asarray(all_coordinates)
    bounds = [float(coordinates[:, 0].min()), float(coordinates[:, 1].min()),
              float(coordinates[:, 0].max()), float(coordinates[:, 1].max())]
    ego_id = str(metadata.get("sdc_id", "ego"))
    actors = []
    for actor_id, original in raw.get("tracks", {}).items():
        state = original.get("state", {})
        positions = np.asarray(state.get("position", []), dtype=float)
        if positions.ndim != 2 or positions.shape[0] != size or positions.shape[1] < 2:
            raise ValueError(f"Invalid position array for actor {actor_id}")
        headings = np.asarray(state.get("heading", np.zeros(size)), dtype=float).reshape(-1)
        velocities = np.asarray(state.get("velocity", np.zeros((size, 2))), dtype=float)
        valid = np.asarray(state.get("valid", np.ones(size)), dtype=bool).reshape(-1)
        actor_type = str(original.get("type", "UNKNOWN"))
        # Invalid frames may carry NaN placeholders. Preserve validity while
        # replacing such placeholders with JSON-safe zeros, never valid states.
        finite = np.isfinite(positions[:, :2]).all(axis=1)
        if len(headings) != size or velocities.shape[0] != size or len(valid) != size:
            raise ValueError(f"Invalid state lengths for actor {actor_id}")
        finite &= np.isfinite(headings) & np.isfinite(velocities[:, :2]).all(axis=1)
        if np.any(valid & ~finite):
            warnings.append(f"参与者 {actor_id} 的非有限状态已标为无效")
        valid &= finite
        actors.append({"id": str(actor_id), "type": actor_type, "is_ego": str(actor_id) == ego_id,
                       "length": _dimension(state.get("length", []), 0.6 if actor_type == "PEDESTRIAN" else 4.5),
                       "width": _dimension(state.get("width", []), 0.6 if actor_type == "PEDESTRIAN" else 1.8),
                       "positions": np.nan_to_num(positions[:, :2], nan=0., posinf=0., neginf=0.).round(6).tolist(),
                       "headings": np.nan_to_num(headings, nan=0., posinf=0., neginf=0.).round(7).tolist(),
                       "velocities": np.nan_to_num(velocities[:, :2], nan=0., posinf=0., neginf=0.).round(6).tolist(),
                       "valid": valid.tolist()})
    match = re.search(r"case_(\d+)", path.name)
    label = f"案例 {int(match.group(1)):02d}" if match else "路口日志"
    result = {"id": scene_id, "map_id": map_id, "title": f"{MAPS[map_id][0]} · {label}",
              "parent_id": None, "kind": "original", "source_filename": path.name,
              "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
              "length": size, "dt": dt, "map": {"bounds": bounds, "features": features},
              "actors": actors, "parameters": {}, "source_warnings": warnings,
              "export_format": "head-autodiagnose-normalized-v1"}
    result["validation"] = validate_scene(result)
    return result


def _retime(actor, size, dt, speed_scale, time_shift, longitudinal_shift):
    """Sample original trajectory at q=(t-shift)*scale without extrapolation."""
    result = copy.deepcopy(actor)
    source_times = np.arange(size, dtype=float) * dt
    query_times = (source_times - time_shift) * speed_scale
    positions = np.asarray(actor["positions"], dtype=float)
    headings = np.unwrap(np.asarray(actor["headings"], dtype=float))
    valid_source = np.asarray(actor["valid"], dtype=bool)
    in_range = (query_times >= -1e-8) & (query_times <= source_times[-1] + 1e-8)
    clipped_times = np.clip(query_times, 0., source_times[-1])
    fractional_indices = clipped_times / dt
    lower = np.floor(fractional_indices + 1e-8).astype(int)
    upper = np.ceil(fractional_indices - 1e-8).astype(int)
    lower, upper = np.clip(lower, 0, size - 1), np.clip(upper, 0, size - 1)
    valid = in_range & valid_source[lower] & valid_source[upper]
    transformed = np.column_stack([np.interp(clipped_times, source_times, positions[:, dimension])
                                   for dimension in (0, 1)])
    heading = np.interp(clipped_times, source_times, headings)
    transformed += longitudinal_shift * np.column_stack([np.cos(heading), np.sin(heading)])
    # Interpolation may use an endpoint only as a numerical placeholder. Such
    # out-of-range frames stay invalid and are never replayed as padded actors.
    velocity = np.zeros((size, 2))
    indices = np.flatnonzero(valid)
    groups = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    for group in groups:
        if len(group) > 1:
            velocity[group] = np.gradient(transformed[group], dt, axis=0)
    result["positions"] = transformed.round(6).tolist()
    result["headings"] = ((heading + np.pi) % (2 * np.pi) - np.pi).round(7).tolist()
    result["velocities"] = velocity.round(6).tolist()
    result["valid"] = valid.tolist()
    return result


class ScenarioStore:
    def __init__(self, base_dir, source_root=SOURCE_ROOT):
        self.base_dir = Path(base_dir).resolve()
        self.variant_dir = self.base_dir / "data" / "variants"
        self.source_root = Path(source_root).resolve()
        self._originals = {}
        self._variants = {}
        self._lock = threading.RLock()
        for map_id, (_, folder) in MAPS.items():
            for path in sorted((self.source_root / folder).glob("sd_*.pkl")):
                digest = hashlib.sha256(path.name.encode()).hexdigest()[:10]
                scene_id = f"{map_id}-{digest}"
                self._originals[scene_id] = _normalize(_read_source(path), path, map_id, scene_id)
        if not self._originals:
            raise ValueError("No east/west source scenarios found")
        if self.variant_dir.exists():
            for path in sorted(self.variant_dir.glob("variant-*.json")):
                if path.stat().st_size > 2 * 1024 * 1024:
                    raise ValueError(f"Variant record too large: {path.name}")
                record = json.loads(path.read_text(encoding="utf-8"))
                if record.get("id") != path.stem:
                    raise ValueError(f"Variant identity mismatch: {path.name}")
                self._variants[record["id"]] = record

    def _get(self, scene_id, depth=0):
        if depth > 8:
            raise ValueError("Variant ancestry exceeds 8 levels")
        if scene_id in self._originals:
            return copy.deepcopy(self._originals[scene_id])
        if scene_id not in self._variants:
            raise KeyError("Unknown scene")
        record = self._variants[scene_id]
        parent = self._get(record["parent_id"], depth + 1)
        if record["source_sha256"] != parent["source_sha256"]:
            raise ValueError("Source changed after variant generation; regenerate the variant")
        parent.update({key: copy.deepcopy(record[key]) for key in
                       ("id", "title", "parent_id", "kind", "parameters", "validation")})
        changed = record["changed_actor"]
        parent["actors"] = [copy.deepcopy(changed) if a["id"] == changed["id"] else a
                            for a in parent["actors"]]
        return parent

    def get_scene(self, scene_id):
        with self._lock:
            return self._get(str(scene_id))

    def export_scene(self, scene_id):
        return self.get_scene(scene_id)

    @staticmethod
    def _metadata(scene):
        return {key: copy.deepcopy(scene[key]) for key in
                ("id", "map_id", "title", "parent_id", "kind", "source_filename", "length", "dt", "parameters", "validation")} | {
                    "actor_count": len(scene["actors"]),
                    "duration": round((scene["length"] - 1) * scene["dt"], 3),
                    "ego_id": next((a["id"] for a in scene["actors"] if a["is_ego"]), None)}

    def list_scenes(self):
        with self._lock:
            return [self._metadata(self._get(scene_id)) for scene_id in (*self._originals, *self._variants)]

    def list_maps(self):
        scenes = self.list_scenes()
        summaries = []
        for map_id, (title, _) in MAPS.items():
            subset = [s for s in scenes if s["map_id"] == map_id]
            original = next((s for s in self._originals.values() if s["map_id"] == map_id), None)
            summaries.append({"id": map_id, "title": title, "scene_count": len(subset),
                              "original_count": sum(s["kind"] == "original" for s in subset),
                              "variant_count": sum(s["kind"] == "variant" for s in subset),
                              "bounds": original["map"]["bounds"] if original else None})
        return summaries

    def generate(self, parent_id, spec):
        if not isinstance(spec, dict):
            raise ValueError("Generation parameters must be an object")
        allowed = {"count", "seed", "method", "speed_scale", "time_shift", "longitudinal_shift", "actor_id"}
        if set(spec) - allowed:
            raise ValueError("Unknown generation parameters")
        count, seed = spec.get("count", 4), spec.get("seed", 42)
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 20:
            raise ValueError("每次生成数量须为 1–20 的整数")
        if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 2**32 - 1:
            raise ValueError("seed 须为 0–4294967295 的整数")
        method = spec.get("method", "uniform")
        if method not in {"uniform", "grid"}:
            raise ValueError("method 仅支持 uniform 或 grid")
        ranges = []
        for key, bounds, default in (("speed_scale", (.8, 1.2), [.9, 1.1]),
                                     ("time_shift", (-1., 1.), [-.5, .5]),
                                     ("longitudinal_shift", (-5., 5.), [-2., 2.])):
            value = spec.get(key, default)
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                raise ValueError(f"{key} 须为两个数值组成的范围")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in value):
                raise ValueError(f"{key} 须为有限数值")
            low, high = map(float, value)
            if not bounds[0] <= low <= high <= bounds[1]:
                raise ValueError(f"{key} 超出允许范围 {bounds}")
            ranges.append((low, high))
        if method == "uniform":
            rng = np.random.default_rng(seed)
            samples = np.column_stack([rng.uniform(low, high, count) for low, high in ranges])
        else:
            levels = max(2, math.ceil(count ** (1 / 3)))
            grid = np.asarray(list(itertools.product(*(np.linspace(low, high, levels) for low, high in ranges))))
            samples = np.asarray([[sum(pair) / 2 for pair in ranges]]) if count == 1 else grid[np.linspace(0, len(grid) - 1, count).round().astype(int)]
        with self._lock:
            parent = self._get(str(parent_id))
            candidates = [a for a in parent["actors"] if not a["is_ego"] and a["type"] == "VEHICLE"]
            actor_id = str(spec.get("actor_id", candidates[0]["id"] if candidates else ""))
            actor = next((a for a in candidates if a["id"] == actor_id), None)
            if actor is None:
                raise ValueError("请选择一个非自车的 VEHICLE 参与者")
            # Reserve one level for a generated child before writing anything.
            depth, cursor = 0, parent
            while cursor["parent_id"]:
                depth += 1
                cursor = self._get(cursor["parent_id"])
            if depth >= 8:
                raise ValueError("变体母子链最多 8 层")
            records = []
            for index, sample in enumerate(samples):
                parameters = {"actor_id": actor_id, "speed_scale": round(float(sample[0]), 8),
                              "time_shift": round(float(sample[1]), 8), "longitudinal_shift": round(float(sample[2]), 8),
                              "seed": seed, "method": method, "sample_index": index,
                              "time_mapping": "source_time=(output_time-time_shift)*speed_scale"}
                identity = json.dumps({"parent_id": parent_id, "parameters": parameters,
                                       "source": parent["source_sha256"]}, sort_keys=True).encode()
                scene_id = "variant-" + hashlib.sha256(identity).hexdigest()[:20]
                changed = _retime(actor, parent["length"], parent["dt"], *sample)
                full = copy.deepcopy(parent)
                full.update({"id": scene_id, "title": f"{MAPS[parent['map_id']][0]} · 泛化 {scene_id[-6:]}",
                             "parent_id": parent_id, "kind": "variant", "parameters": parameters})
                full["actors"] = [changed if a["id"] == actor_id else a for a in full["actors"]]
                full["validation"] = validate_scene(full)
                record = {key: full[key] for key in ("id", "title", "parent_id", "kind", "source_sha256", "parameters", "validation")}
                record["changed_actor"] = changed
                records.append((record, self._metadata(full)))
            new_count = sum(record["id"] not in self._variants for record, _ in records)
            if len(self._variants) + new_count > MAX_VARIANTS:
                raise ValueError("本地原型最多保存 1000 个变体，请导出整理后再继续")
            self.variant_dir.mkdir(parents=True, exist_ok=True)
            for record, _ in records:
                destination = self.variant_dir / f"{record['id']}.json"
                if record["id"] not in self._variants:
                    temporary = destination.with_suffix(".tmp")
                    temporary.write_text(json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
                    temporary.replace(destination)
                    self._variants[record["id"]] = record
            return [metadata for _, metadata in records]
