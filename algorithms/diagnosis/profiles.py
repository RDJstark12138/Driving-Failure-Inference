"""Data-driven case-language profiles for same-dimension diagnosis."""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np

from .matching import METRIC_KEYS, _validate_cube
from ..matrices import load_matrix


def build_case_profiles(case_cube: np.ndarray, scene_ids: Sequence[str], case_ids: Sequence[str],
                        descriptions: Mapping[str, str] | None = None) -> dict:
    """Attach measured metric statements to externally supplied case descriptions.

    A dimension's response match uses its own statement. The general description
    remains background text and is never copied into a target's defect labels.
    """
    cube = _validate_cube(case_cube, scene_ids, case_ids)
    n = len(scene_ids)
    if not n:
        raise ValueError("profiles need at least one historical scene")
    descriptions = descriptions or {}
    statements = (
        lambda x: f"历史场景综合得分均值为{x.mean():.3f}。",
        lambda x: f"历史场景中碰撞{int(x.sum())}/{n}场。",
        lambda x: f"历史场景中越界{int(x.sum())}/{n}场。",
        lambda x: f"历史场景完成{int(x.sum())}/{n}场。",
        lambda x: f"历史场景TTC严格指标通过{int(x.sum())}/{n}场。",
        lambda x: f"历史场景舒适严格指标通过{int(x.sum())}/{n}场。",
    )
    return {"schema": "autodiagnose.case_profiles.v2", "cases": [
        {"case": case_id, "case_id": case_id, "one_sentence": str(descriptions.get(case_id, "")),
         "metric_specific_statements": {k: statements[m](cube[i, :, m]) for m, k in enumerate(METRIC_KEYS)}}
        for i, case_id in enumerate(case_ids)
    ]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--descriptions", type=Path, help="Optional mapping of case ID to reviewed language description")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cube, cases, scenes, metrics = load_matrix(args.matrix)
    if tuple(metrics) != METRIC_KEYS:
        parser.error("matrix metrics must use the original six-metric order")
    descriptions = json.loads(args.descriptions.read_text(encoding="utf-8")) if args.descriptions else None
    payload = build_case_profiles(cube, scenes, cases, descriptions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
