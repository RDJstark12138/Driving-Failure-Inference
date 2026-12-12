"""Create selected-feedback case matching data for the standalone viewer."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..matrices import load_matrix

from .matching import METRIC_KEYS, build_payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path, help="NPZ: case_cube, scene_ids, metrics")
    parser.add_argument("--trajectory", action="append", required=True, metavar="METHOD=JSON", help="Selected batch feedback; repeat for each method")
    parser.add_argument("--profiles", type=Path, help="Optional external case-language profiles")
    parser.add_argument("--maneuvers", type=Path, help="Optional JSON mapping scene identifier to maneuver")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cube, case_ids, scenes, metrics = load_matrix(args.matrix)
    if tuple(metrics) != METRIC_KEYS:
        parser.error("matrix metrics must use the original six-metric order")
    trajectories = {}
    for item in args.trajectory:
        name, sep, filename = item.partition("=")
        if not sep or not name or name in trajectories:
            parser.error("trajectory syntax is a unique METHOD=JSON")
        raw = json.loads(Path(filename).read_text(encoding="utf-8"))
        trajectories[name] = raw["batches"] if isinstance(raw, dict) else raw
    profiles = None
    if args.profiles:
        raw = json.loads(args.profiles.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            profiles = {r["case"]: r for r in raw}
        elif "cases" in raw:
            profiles = {r["case"]: r for r in raw["cases"]}
        else:
            profiles = raw
    maneuvers = json.loads(args.maneuvers.read_text(encoding="utf-8")) if args.maneuvers else None
    payload = build_payload(cube, scenes, trajectories, case_ids=case_ids, profiles=profiles, scene_maneuvers=maneuvers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))+"\n", encoding="utf-8")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
