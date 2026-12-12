"""Evidence gates and reference metadata for capability reports."""
from functools import lru_cache
import json
import math
from autodiagnose.paths import ROOT
from autodiagnose.quality import QUALITY_METRICS, QUALITY_BINARY


BEHAVIOR_TAXONOMY = "driving-behavior-v1"


@lru_cache(maxsize=1)
def report_resources():
    rules = validate_rules(json.loads((ROOT / "configs/diagnosis/capability_rules.json").read_text()))
    metadata = json.loads((ROOT / "configs/diagnosis/studio-scene-metadata.json").read_text())
    return rules, metadata


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_rules(rules):
    rules = {**rules, "continuous_thresholds": dict(rules["continuous_thresholds"])}
    for key in ("minimum_evaluable", "minimum_abnormal"):
        if type(rules[key]) is not int or rules[key] < 1:
            raise ValueError("标签样本数须为正整数。")
    if not finite(rules["minimum_ratio"]) or not 0 < rules["minimum_ratio"] <= 1:
        raise ValueError("标签比例须在 (0,1] 内。")
    for key in set(QUALITY_METRICS) - QUALITY_BINARY:
        if key not in rules["continuous_thresholds"] or not finite(rules["continuous_thresholds"][key]) or not 0 <= rules["continuous_thresholds"][key] <= 1:
            raise ValueError("连续指标阈值须在 [0,1] 内。")
    return rules


def abnormal(value, metric, rules):
    if not finite(value):
        return None
    return value == 0 if metric in QUALITY_BINARY else value < rules["continuous_thresholds"][metric]


def gate(count, total, rules):
    reasons = []
    if total < rules["minimum_evaluable"]:
        reasons.append("可评价场次不足")
    if count < rules["minimum_abnormal"]:
        reasons.append("异常场次不足")
    if not total or count / total + 1e-12 < rules["minimum_ratio"]:
        reasons.append("异常占比不足")
    return reasons
