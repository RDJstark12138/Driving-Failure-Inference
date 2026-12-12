"""HEAD post-takeover metric contract. Values stored in [0,1], scores displayed in [0,100]."""
QUALITY_COMPONENTS = (
    "no_ego_at_fault_collisions", "drivable_area_compliance", "ego_is_making_progress",
    "driving_direction_compliance", "ego_progress_along_expert_route",
    "time_to_collision_within_bound", "arrival_efficiency", "ego_is_comfortable",
)
QUALITY_METRICS = ("driving_quality_score",) + QUALITY_COMPONENTS
QUALITY_BINARY = frozenset(QUALITY_COMPONENTS) - {"ego_progress_along_expert_route", "arrival_efficiency"}
QUALITY_LABELS = dict(zip(QUALITY_METRICS, (
    "驾驶质量综合分", "责任碰撞规避", "可行驶区域合规", "最低通行进度", "行驶方向合规",
    "参考路线推进率", "碰撞时间裕度", "目标到达效率", "运动舒适性",
)))
QUALITY_FAILURE_LABELS = dict(zip(QUALITY_COMPONENTS, (
    "碰撞规避未通过", "驶出可行驶区域", "通行推进不足", "行驶方向不合规",
    "参考路线推进不足", "碰撞时间裕度不足", "到达效率偏低", "运动舒适性未通过",
)))
QUALITY_PROTOCOL = "head_driving_quality_v2"


def report_values(report):
    if report.get("protocol_id") != QUALITY_PROTOCOL or report.get("evaluation_scope", {}).get("id") != "model_controlled":
        raise ValueError("需要 HEAD 接管后八项评分，不能混用旧版或全程评分。")
    if report.get("status") not in ("complete", "partial"):
        raise ValueError("HEAD 评分尚未生成。")
    components = {c["id"]: c.get("value") for c in report.get("components", [])}
    total = report.get("total_score")
    return [None if total is None else float(total)/100, *[components.get(k) for k in QUALITY_COMPONENTS]]
