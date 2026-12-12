"""Convert externally supplied native replay states for the browser player."""
from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path


def _finite(value) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("replay coordinates and clock must be finite")
    return value


def export_replay(source: dict, *, warmup_steps: int = 21, geometry: list | None = None,
                  scene_id: str = "") -> dict:
    """Export actual samples, preserving native indices and early termination.

    Native input has ``actors`` with positions/headings/valid arrays and a dt.
    Each actor requires its source id, is_ego, length, width and type. No missing
    actor sample or absent terminal state is interpolated or padded.
    """
    replay = source.get("replay", source)
    dt = _finite(replay["dt"])
    length = int(replay["length"])
    if dt <= 0 or isinstance(warmup_steps, bool) or not 0 <= warmup_steps < length:
        raise ValueError("positive dt and an observed post-warmup range are required")
    actors = replay["actors"]
    if len({str(a["id"]) for a in actors}) != len(actors):
        raise ValueError("native actor IDs must be unique")
    for actor in actors:
        for key in ("positions", "headings", "valid"):
            if len(actor[key]) < length:
                raise ValueError("actor native arrays do not cover replay length")
        if _finite(actor["length"]) <= 0 or _finite(actor["width"]) <= 0:
            raise ValueError("actor body dimensions must be positive")
    frames, coordinates = [], []
    for index in range(warmup_steps, length):
        state = []
        for actor in actors:
            if not actor["valid"][index]:
                continue
            point = actor["positions"][index]
            item = {"id": str(actor["id"]), "ego": bool(actor["is_ego"]),
                    "x": _finite(point[0]), "y": _finite(point[1]), "heading": _finite(actor["headings"][index]),
                    "length": _finite(actor["length"]), "width": _finite(actor["width"]), "kind": str(actor["type"])}
            state.append(item); coordinates.append([item["x"], item["y"]])
        if sum(a["ego"] for a in state) != 1:
            raise ValueError("each exported native sample must contain exactly one ego")
        frames.append({"state_index": index, "time_s": (index-warmup_steps)*dt, "actors": state})
    geometry = geometry or []
    for item in geometry:
        if not isinstance(item.get("kind"), str) or not isinstance(item.get("polygon"), bool):
            raise ValueError("geometry requires kind, polygon and points")
        for point in item["points"]:
            coordinates.append([_finite(point[0]), _finite(point[1])])
    low = [min(p[j] for p in coordinates)-5 for j in (0, 1)]
    high = [max(p[j] for p in coordinates)+5 for j in (0, 1)]
    return {"schema": "autodiagnose.replay.web.v1", "scene_id": str(scene_id), "frames": frames,
            "geometry": geometry, "reference": [], "viewport": {"low": low, "high": high},
            "timing": {"dt": dt, "warmup_steps": warmup_steps, "native_length": length}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Native replay JSON or JSON.GZ")
    parser.add_argument("--geometry", type=Path, help="Optional browser geometry list")
    parser.add_argument("--warmup-steps", type=int, default=21)
    parser.add_argument("--scene-id", default="")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    if args.input.suffix == ".gz":
        raw = gzip.decompress(raw)
    source = json.loads(raw)
    geometry = json.loads(args.geometry.read_text(encoding="utf-8")) if args.geometry else None
    result = export_replay(source, warmup_steps=args.warmup_steps, geometry=geometry, scene_id=args.scene_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
