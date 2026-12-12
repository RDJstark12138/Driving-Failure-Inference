"""Match a finding to reference cases on its exact observed task and metric."""
from copy import deepcopy
import math
import re

import numpy as np

from ..quality import QUALITY_BINARY, QUALITY_FAILURE_LABELS
from .finding_rules import gate, validate_rules

TASKS = {'straight': '直行', 'left': '左转', 'right': '右转', 'uturn': '掉头'}


def filter_finding_tags(review, rules):
    """Apply the same evidence gates to archived and generated finding labels."""
    result = deepcopy(review)
    rules = validate_rules(rules)
    def qualified(tag):
        n, d = tag.get('numerator'), tag.get('denominator')
        return (type(n) is int and type(d) is int and 0 <= n <= d
                and not gate(n, d, rules))
    packet = result.get('packet') or {}
    packet['tags'] = [tag for tag in packet.get('tags', []) if qualified(tag)]
    if 'metric_findings' in packet:
        packet['metric_findings'] = [tag for tag in packet['metric_findings'] if qualified(tag)]
    generated = result.get('models', {}).get('language', {}).get('result') or {}
    if generated.get('schema') == 'autodiagnose.narrative.v1':
        generated['generated_tags'] = [tag for tag in generated.get('generated_tags', []) if qualified(tag)]
    return result


def condition_finding_matches(review, cube, case_ids, scene_ids, metrics, metadata, allowed_cases=None, *, rules):
    result = filter_finding_tags(review, rules)
    cube = np.asarray(cube, dtype=float)
    if cube.shape != (len(case_ids), len(scene_ids), len(metrics)):
        raise ValueError('Conditioned matching matrix axes do not match')
    indices = {str(scene): i for i, scene in enumerate(scene_ids)}
    columns = {metric: i for i, metric in enumerate(metrics)}
    items = metadata.get('items', []) if isinstance(metadata, dict) else metadata
    meta = {item['scene_id']: item for item in items}
    packet = result.get('packet') or {}
    # observed_scene_ids contains only the latest batch (and is empty at final).
    # The prefix endpoint supplies earlier feedback separately in prior_rows.
    checkpoint = packet.get('round')
    rows = {}
    for row in result.get('prior_rows', []) + result.get('rows', []):
        scene = row.get('scene_id') or row.get('id')
        if isinstance(checkpoint, int) and (not isinstance(row.get('round'), int) or row['round'] > checkpoint):
            continue
        if scene:
            rows[scene] = row
    expected = packet.get('stats', {}).get('cumulative', {}).get('selected_count')
    if isinstance(expected, int) and expected != len(rows):
        raise ValueError('Conditioned matching requires the complete selected prefix')
    allowed = set(allowed_cases) if allowed_cases is not None else set(case_ids)

    def match_tag(tag):
        tag['match'] = None
        metric = tag.get('metric') or tag.get('metric_id')
        joint = tag.get('pattern_id') == 'road_progress_compound'
        if tag.get('kind') == 'behavior_pattern' and not joint:
            tag['match_unavailable'] = '该模式需要轨迹时序，参考病例矩阵提供逐场评分。'
            return
        if joint:
            pair = ('drivable_area_compliance', 'ego_is_making_progress')
            task = tag.get('maneuver')
            ids = tag.get('cohort_scene_ids', [])
            if (task not in TASKS or not all(k in columns for k in pair)
                    or len(ids) != len(set(ids)) or any(s not in rows for s in ids)):
                tag['match_unavailable'] = '同场联合评分不完整。'
                return
            target_pairs = [tuple(rows[s]['metrics'].get(k) for k in pair) for s in ids]
            if any(v not in (0, 1) or isinstance(v, bool) for pair_values in target_pairs for v in pair_values):
                tag['match_unavailable'] = '同场联合评分缺少有效判定。'
                return
            # For this pattern, 0 means both component scores failed.
            cohort = list(zip(ids, [max(values) for values in target_pairs]))
        else:
            task_match = re.search(r'\.quality\.(straight|left|right|uturn)\.', tag.get('id', ''))
            if not task_match or metric not in columns:
                tag['match_unavailable'] = '该表现暂无对应条件的病例匹配。'
                return
            task = task_match.group(1)
            cohort = []
            for scene, row in rows.items():
                maneuver = meta.get(scene, {}).get('maneuver') or (row.get('episode') or {}).get('maneuver')
                value = row.get('metrics', {}).get(metric)
                if maneuver == task and isinstance(value, (float, int)) and math.isfinite(value):
                    cohort.append((scene, value))
        if not cohort or any(scene not in indices for scene, _ in cohort):
            tag['match_unavailable'] = '该类场景缺少完整的同场历史评分。'
            return
        binary = joint or metric in QUALITY_BINARY
        target = np.array([value for _, value in cohort])
        target_bad = target == 0 if binary else target < rules['continuous_thresholds'][metric]
        target_failed = int(target_bad.sum())
        if tag.get('denominator') != len(cohort) or tag.get('numerator') != target_failed:
            tag['match_unavailable'] = '该表现的统计范围与可比较场景不一致。'
            return
        if binary and not np.isin(target, (0, 1)).all():
            tag['match_unavailable'] = '该指标存在非二值读数。'
            return
        criterion = 'BER' if binary and np.unique(target).size == 2 else 'MAE'
        candidates = []
        selected = [indices[scene] for scene, _ in cohort]
        for i, case in enumerate(case_ids):
            if case not in allowed:
                continue
            if joint:
                components = cube[i, selected][:, [columns[k] for k in pair]]
                if not np.isin(components, (0, 1)).all():
                    continue
                reference = components.max(axis=1)
            else:
                reference = cube[i, selected, columns[metric]]
            if not np.isfinite(reference).all() or (binary and not np.isin(reference, (0, 1)).all()):
                continue
            reference_bad = reference == 0 if binary else reference < rules['continuous_thresholds'][metric]
            failed = int(reference_bad.sum())
            shared = int((reference_bad & target_bad).sum())
            # A similar profile must itself exhibit this finding at the same gate.
            if gate(failed, len(cohort), rules) or not shared:
                continue
            errors = np.abs(reference - target)
            distance = float((errors[target == 0].mean() + errors[target == 1].mean()) / 2) if criterion == 'BER' else float(errors.mean())
            candidates.append(dict(case_id=str(case), value=distance,
                                   failures=failed,
                                   shared_failures=shared, mean=float(reference.mean())))
        if not candidates:
            tag['match_unavailable'] = '暂无达到同一缺陷门槛的相似病例。'
            return
        best = min(item['value'] for item in candidates)
        nearest = [item for item in candidates if math.isclose(item['value'], best, rel_tol=0, abs_tol=1e-12)]
        chosen = nearest[0]
        label = '道路与最低进度两项同时失效' if joint else QUALITY_FAILURE_LABELS.get(metric, metric)
        description = (f"{TASKS[task]}场景{label} {chosen['failures']}/{len(cohort)} 场；"
                       f"与目标共同未通过 {chosen['shared_failures']}/{target_failed} 场。") if binary else (
                           f"这 {len(cohort)} 场{TASKS[task]}场景中，病例该项均分 {chosen['mean'] * 100:.1f} 分。")
        tag['match'] = dict(cases=[item['case_id'] for item in nearest], criterion=criterion, value=best,
                            evaluated_scenes=len(cohort), scope='finding_joint_metrics' if joint else 'finding_task_metric', maneuver=task,
                            metric_id=metric, scene_ids=[scene for scene, _ in cohort],
                            target_failures=target_failed, case_stats=nearest,
                            description=description, scope_label=f'{len(cohort)} 场{TASKS[task]}同场比较')
        if joint:
            tag['match'].update(metric_ids=list(pair), metric_id=None)
        tag.pop('match_unavailable', None)

    groups = [packet.get('tags', [])]
    if 'metric_findings' in packet:
        groups.append(packet['metric_findings'])
    generated = result.get('models', {}).get('language', {}).get('result') or {}
    if generated.get('schema') == 'autodiagnose.narrative.v1':
        groups.append(generated.get('generated_tags', []))
    for tags in groups:
        for tag in tags:
            match_tag(tag)
    return result
