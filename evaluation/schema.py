"""Stable evaluation report names, shared by runner and runtime adapters."""
PROTOCOL = 'head_driving_quality_v2'
METRICS = (
    ('no_ego_at_fault_collisions', '责任碰撞规避'),
    ('drivable_area_compliance', '可行驶区域合规'),
    ('ego_is_making_progress', '最低通行进度'),
    ('driving_direction_compliance', '行驶方向合规'),
    ('ego_progress_along_expert_route', '参考路线推进率'),
    ('time_to_collision_within_bound', '碰撞时间裕度'),
    ('arrival_efficiency', '目标到达效率'),
    ('ego_is_comfortable', '运动舒适性'),
)


def unavailable(reason):
    return dict(schema_version=1, protocol_id=PROTOCOL, status='unavailable', reason=str(reason), total_score=None,
                components=[dict(id=key, label=label, value=None, score=None) for key, label in METRICS])
