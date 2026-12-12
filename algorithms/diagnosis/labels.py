"""Conditioned behavioral labels from observed replay evidence."""

MIN_GROUP = 3
MIN_EXAMPLES = 2
COMPONENTS = {"longitudinal_acceleration": "纵向加速度", "longitudinal_jerk": "纵向加加速度"}


def clean(row):
    values = row['values']
    return values['collision'] == values['offroad'] == 0


def time(row, event):
    return row['events'][event]['time_s']


def longest_low(row):
    return max(row['low_windows_10s_s'], key=lambda bounds: bounds[1] - bounds[0], default=None)


def comparison_key(row, example):
    return (row['maneuver'] == example['maneuver'], row['family'] == example['family'],
            row['density'] == example['density'])


def supporting_rows(rows, batch_ids, *, score=None, lead=None):
    ordered = sorted(rows, key=lambda row: (row['id'] not in batch_ids, -score(row) if score else 0, row['id']))
    if lead is not None:
        ordered.remove(lead)
        ordered.insert(0, lead)
    first = ordered[0]
    other = next((row for row in ordered[1:] if row['family'] != first['family']), ordered[1])
    return first, other


def closest_contrast(rows, example):
    return max(sorted(rows, key=lambda row: row['id']), key=lambda row: comparison_key(row, example), default=None)


def replay_example(row, timestamp, note, **extra):
    return {'id': row['id'], 'url': row['replay_ref'], 'time_s': timestamp, 'note': note, **extra}


def case_reference(packet, metric, subset, matrix, cases):
    match = next((row for row in packet["matches"] if row["metric"] == metric), None)
    if not match or not match["cases"] or match["criterion"] != "BER":
        return None
    reference = {"cases": match["cases"], "criterion": "BER", "value": match["value"],
                 "evaluated_scenes": match["evaluated_scenes"],
                 "scope": "病例匹配基于该项成绩。标签时段来自目标回放。"}
    if metric == "completion":
        reference["cohort_completion"] = {
            case: {
                "uncompleted": sum(matrix[cases.index(case), row["scene_index"]] == 0
                                   for row in subset),
                "evaluable": sum(matrix[cases.index(case), row["scene_index"]] is not None
                                 for row in subset),
            }
            for case in match["cases"]
        }
    return reference


def label(packet, key, text, support, metric, cohort, positives, examples, contrasts, match):
    return {'id': f'{packet["id"]}.behavior.{key}', 'text': text, 'support': support, 'metric': metric,
            'numerator': len(positives), 'denominator': len(cohort), 'examples': examples,
            'contrasts': contrasts, 'match': match}


def low_speed_label(packet, seen, batch_ids, matrix, cases):
    cohort = [row for row in seen if row['maneuver'] == 'uturn' and clean(row) and row['values']['completion'] == 0
              and row['low_windows_10s_s'] is not None and row['replay_ref']]
    positives = [row for row in cohort if longest_low(row)]
    if len(cohort) < MIN_GROUP or len(positives) < MIN_EXAMPLES:
        return None
    support = (f'累计已测无碰撞、无越界且未完成的掉头中，{len(positives)}/{len(cohort)} 场'
               '出现连续至少 10 秒低于 0.5 米/秒。')
    def low_speed_duration(row):
        begin, end = longest_low(row)
        return end - begin

    completed = [row for row in seen if row['maneuver'] == 'uturn' and clean(row) and row['values']['completion']
                 and time(row, 'completion') is not None and row['replay_ref'] and row['low_windows_10s_s'] is not None and not longest_low(row)]
    latest_completed = [row for row in completed if row['id'] in batch_ids]
    same_batch_pairs = [(row, contrast) for row in positives if row['id'] in batch_ids
                        for contrast in latest_completed if comparison_key(contrast, row) == (True, True, True)]
    lead, contrast = min(same_batch_pairs, key=lambda pair: (-low_speed_duration(pair[0]),
                         time(pair[1], 'completion'), pair[0]['id'], pair[1]['id']),
                         default=(None, None))
    chosen = supporting_rows(positives, batch_ids, score=low_speed_duration, lead=lead)
    examples = []
    for row in chosen:
        begin, end = longest_low(row)
        examples.append(replay_example(row, begin, f'{begin:.1f}–{end:.1f} 秒持续低于 0.5 米/秒，最终未完成。',
                                       window_s=[begin, end]))
    contrast = contrast or closest_contrast(completed, chosen[0])
    contrasts = []
    if contrast is not None:
        arrival = time(contrast, 'completion')
        same_family = comparison_key(contrast, chosen[0]) == (True, True, True)
        note = '同类交通和流量的已测掉头' if same_family else '本路径另一场已测掉头'
        contrasts.append(replay_example(contrast, arrival, f'{note}在 {arrival:.1f} 秒到达，无碰撞、无越界，未出现上述连续低速。'))
    match = case_reference(packet, 'completion', cohort, matrix, cases)
    return label(packet, 'uturn-sustained-low-speed', '掉头未完成前持续低速', support,
                 'completion', cohort, positives, examples, contrasts, match)


def ttc_label(packet, seen, batch_ids, matrix, cases):
    cohort = [row for row in seen if row['values']['collision'] == 1 and time(row, 'collision') is not None
              and row['replay_ref'] and row['values']['ttc_strict'] is not None
              and (row['values']['ttc_strict'] == 1 or time(row, 'ttc') is not None)]
    positives = [row for row in cohort if time(row, 'ttc') is not None and time(row, 'ttc') < time(row, 'collision')]
    if len(cohort) < MIN_GROUP or len(positives) < MIN_EXAMPLES:
        return None
    support = f'累计已测有首碰时刻的碰撞中，{len(positives)}/{len(cohort)} 场在首碰前已有低 TTC 记录。'
    chosen = supporting_rows(positives, batch_ids)
    examples = []
    for row in chosen:
        ttc, collision = time(row, 'ttc'), time(row, 'collision')
        examples.append(replay_example(row, ttc, f'{ttc:.1f} 秒首次低 TTC，{collision:.1f} 秒首碰，相隔 {collision - ttc:.1f} 秒。',
                                       window_s=[ttc, collision]))
    without_ttc = [row for row in cohort if row['values']['ttc_strict'] == 1]
    contrast = closest_contrast(without_ttc, chosen[0])
    contrasts = []
    if contrast is not None:
        collision = time(contrast, 'collision')
        contrasts.append(replay_example(contrast, collision, f'{collision:.1f} 秒首碰，该回放的 TTC 指标通过。'))
    arrivals = [row for row in seen if clean(row) and row['values']['completion'] and time(row, 'completion') is not None
                and row['replay_ref'] and time(row, 'ttc') is not None
                and time(row, 'ttc') < time(row, 'completion')]
    contrast = closest_contrast(arrivals, chosen[0])
    if contrast is not None:
        ttc, arrival = time(contrast, 'ttc'), time(contrast, 'completion')
        contrasts.append(replay_example(contrast, ttc, f'{ttc:.1f} 秒首次低 TTC，{arrival:.1f} 秒到达，无碰撞、无越界。',
                                        window_s=[ttc, arrival]))
    match = case_reference(packet, 'collision', cohort, matrix, cases)
    return label(packet, 'ttc-before-collision', '首碰前已出现低 TTC', support, 'collision', cohort,
                 positives, examples, contrasts, match)


def longitudinal_event(row):
    arrival = time(row, 'completion')
    component_times = row['pre_error_comfort_components_s']
    return min(((component_times[key], label) for key, label in COMPONENTS.items()
                if key in component_times and component_times[key] < arrival), default=None)


def comfort_label(packet, seen, batch_ids, matrix, cases):
    cohort = [row for row in seen if clean(row) and row['values']['completion'] == 1 and time(row, 'completion') is not None
              and row['replay_ref'] and row['pre_error_comfort_components_s'] is not None]
    positives = [row for row in cohort if longitudinal_event(row) is not None]
    if len(cohort) < MIN_GROUP or len(positives) < MIN_EXAMPLES:
        return None
    support = f'累计已测有到达时刻的无碰撞、无越界场景中，{len(positives)}/{len(cohort)} 场在到达前出现纵向舒适性超限。'
    chosen = supporting_rows(positives, batch_ids)
    examples = []
    for row in chosen:
        event_time, component = longitudinal_event(row)
        arrival = time(row, 'completion')
        examples.append(replay_example(row, event_time, f'{event_time:.1f} 秒{component}超限，{arrival:.1f} 秒到达，无碰撞、无越界。',
                                       window_s=[event_time, arrival]))
    passed = [row for row in cohort if row['values']['comfort_strict'] == 1]
    contrast = closest_contrast(passed, chosen[0])
    contrasts = []
    if contrast is not None:
        arrival = time(contrast, 'completion')
        contrasts.append(replay_example(contrast, arrival, f'{arrival:.1f} 秒到达，无碰撞、无越界，舒适性指标通过。'))
    match = case_reference(packet, 'comfort_strict', cohort, matrix, cases)
    return label(packet, 'longitudinal-comfort-before-arrival', '到达前出现纵向舒适性超限', support,
                 'comfort_strict', cohort, positives, examples, contrasts, match)


def build_labels(packet, rows, batch_ids, completion_matrix, case_ids):
    return [
        label for measure in (low_speed_label, ttc_label, comfort_label)
        if (label := measure(packet, rows, set(batch_ids), completion_matrix, case_ids)) is not None
    ]


def native_outcome_labels(packet, rows, batch_ids, matrix, cases):
    """Observed task-conditioned outcomes, never diagnoses borrowed from a case."""
    names={'straight':'直行','left':'左转','right':'右转','uturn':'掉头'}
    outcomes=[('collision',1,'碰撞','碰撞风险暴露'),('offroad',1,'越界','道路边界保持受限'),
              ('completion',0,'未完成','任务完成受限'),('ttc_strict',0,'TTC 未通过','TTC 安全裕度不足'),
              ('comfort_strict',0,'舒适性未通过','动作平顺性不足')]
    result=[]
    for maneuver, name in names.items():
        for metric,bad,event,title in outcomes:
            cohort=[r for r in rows if r.get('source',{}).get('validation')=='matches_head_native_recording'
                    and r['maneuver']==maneuver and r['values'].get(metric) is not None]
            positives=[r for r in cohort if r['values'][metric]==bad]
            if len(cohort)<3 or not positives:continue
            examples=[]
            event_key={'ttc_strict':'ttc','comfort_strict':'comfort'}.get(metric,metric)
            for r in sorted(positives,key=lambda x:(x['id'] not in batch_ids,x['id']))[:3]:
                moment=None if metric=='completion' else time(r,event_key)
                note=f'本场{event}。' if moment is None else f'{moment:.1f} 秒首次记录{event}。'
                examples.append(replay_example(r,moment,note))
            passing=[r for r in cohort if r['values'][metric]!=bad]
            contrast=closest_contrast(passing,positives[0]);contrasts=[]
            if contrast:
                contrasts=[replay_example(contrast,None,'本路径另一场已测'+name+'，该指标未出现相同失败。')]
            text=name+title+('（个例）' if len(positives)==1 else '')
            result.append(label(packet,f'native-{maneuver}-{metric}',text,
                f'本路径已测{name}中，{len(positives)}/{len(cohort)} 场{event}。',metric,cohort,positives,examples,contrasts,
                case_reference(packet,metric,cohort,matrix,cases)))
    return sorted(result,key=lambda r:(-r['numerator'],-r['numerator']/r['denominator'],r['id']))[:6]
