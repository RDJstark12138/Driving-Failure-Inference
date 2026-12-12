import copy
import unittest

import numpy as np

from autodiagnose.diagnosis.conditioned_matching import condition_finding_matches, filter_finding_tags

METRIC = 'no_ego_at_fault_collisions'
RULES = dict(minimum_evaluable=2, minimum_abnormal=1, minimum_ratio=.3,
             continuous_thresholds=dict(driving_quality_score=.5, ego_progress_along_expert_route=.5, arrival_efficiency=.5))


class ConditionedMatchingTest(unittest.TestCase):
    def setUp(self):
        self.scenes = ['r2', 'l1', 'future', 'r1', 'l2']
        self.cube = np.array([[[0], [0], [1], [1], [1]], [[1], [1], [0], [0], [0]]], dtype=float)
        self.meta = [{'scene_id': s, 'maneuver': 'left' if s.startswith('l') or s == 'future' else 'right'} for s in self.scenes]
        tags = [dict(id='e.svd.r1.quality.'+task+'.'+METRIC, metric=METRIC, numerator=1, denominator=2,
                     examples=[{'id': task}], match={'cases': ['old']}) for task in ['left', 'right']]
        self.review = {'packet': {'round': 1, 'observed_scene_ids': ['l2'], 'tags': tags},
                       'rows': [{'scene_id': s, 'round': 2 if s == 'future' else 1, 'metrics': {METRIC: v}} for s, v in [('l1', 0), ('l2', 1), ('r1', 0), ('r2', 1), ('future', 0)]]}

    def run_match(self, **kwargs):
        kwargs.setdefault('rules', RULES)
        return condition_finding_matches(self.review, self.cube, ['A', 'B'], self.scenes, [METRIC], self.meta, **kwargs)['packet']['tags']

    def test_task_identity_and_no_future_leakage(self):
        original = copy.deepcopy(self.review)
        tags = self.run_match()
        self.assertEqual([t['match']['cases'] for t in tags], [['A'], ['B']])
        self.assertEqual(tags[0]['match']['evaluated_scenes'], 2)
        self.assertEqual(set(tags[0]['match']['scene_ids']), {'l1', 'l2'})
        self.assertEqual(tags[0]['match']['value'], 0)
        self.assertIn('左转场景碰撞规避未通过 1/2', tags[0]['match']['description'])
        self.assertEqual(self.review, original)

    def test_missing_reference_is_not_imputed(self):
        self.cube[0, 1, 0] = np.nan
        self.assertIsNone(self.run_match()[0]['match'])

    def test_no_common_failure_does_not_force_a_case(self):
        self.cube[:] = 1
        self.assertTrue(all(t['match'] is None for t in self.run_match()))

    def test_joint_pattern_recomputes_both_scores_on_the_same_scenes(self):
        metrics = ['drivable_area_compliance', 'ego_is_making_progress']
        ids = ['s1', 's2', 's3']
        values = [[0, 0], [0, 1], [1, 0]]
        tag = dict(kind='behavior_pattern', pattern_id='road_progress_compound', metric=metrics[0],
                   maneuver='left', cohort_scene_ids=ids, numerator=1, denominator=3)
        timed = dict(tag, pattern_id='post_contact_stall')
        view = {'packet': {'tags': [tag, timed]}, 'rows': [
            {'scene_id': s, 'metrics': dict(zip(metrics, v))} for s, v in zip(ids, values)]}
        cube = np.array([[[0, 1], [0, 0], [1, 0]], values, [[0, 0], [0, np.nan], [1, 0]]])
        joint, trajectory = condition_finding_matches(view, cube, ['A', 'B', 'C'], ids, metrics, [],
                                                       rules=RULES)['packet']['tags']
        self.assertEqual(joint['match']['scope'], 'finding_joint_metrics')
        self.assertEqual(joint['match']['cases'], ['B'])
        self.assertEqual(joint['match']['value'], 0.)
        self.assertIsNone(trajectory['match'])

    def test_allowed_library_subset(self):
        self.assertIsNone(self.run_match(allowed_cases=['B'])[0]['match'])

    def test_ties_kept_in_library_order(self):
        self.cube[1] = self.cube[0]
        self.assertEqual(self.run_match()[0]['match']['cases'], ['A', 'B'])

    def test_condition_count_mismatch_is_not_global_fallback(self):
        self.review['packet']['tags'][0]['denominator'] = 3
        self.assertIsNone(self.run_match()[0]['match'])

    def test_single_class_uses_mae(self):
        self.review['rows'][1]['metrics'][METRIC] = 0
        self.review['packet']['tags'][0]['numerator'] = 2
        self.assertEqual(self.run_match()[0]['match']['criterion'], 'MAE')

    def test_final_empty_batch_and_prefix_rows(self):
        self.review['packet']['round'] = None
        self.review['packet']['observed_scene_ids'] = []
        self.review['rows'] = self.review['rows'][:-1]
        self.review['prior_rows'] = self.review['rows'][:2]
        self.review['rows'] = self.review['rows'][2:]
        self.assertEqual(self.run_match()[0]['match']['cases'], ['A'])

    def test_target_gate_includes_exact_boundary_and_filters_generated_tags(self):
        rules = {**RULES, 'minimum_evaluable': 10, 'minimum_abnormal': 3}
        pairs = [(3, 23), (4, 53), (2, 13), (3, 10), (3, 9), (None, 10)]
        tags = [dict(id=str(i), numerator=n, denominator=d) for i, (n, d) in enumerate(pairs)]
        review = {'packet': {'tags': tags}, 'models': {'language': {'result': {
            'schema': 'autodiagnose.narrative.v1', 'generated_tags': tags}}}}
        original = copy.deepcopy(review)
        filtered = filter_finding_tags(review, rules)
        self.assertEqual([t['id'] for t in filtered['packet']['tags']], ['3'])
        self.assertEqual([t['id'] for t in filtered['models']['language']['result']['generated_tags']], ['3'])
        self.assertEqual(review, original)

    def test_reference_must_meet_same_gate(self):
        # Target fails both left scenes; each candidate fails only one.
        self.review['packet']['tags'] = self.review['packet']['tags'][:1]
        self.review['packet']['tags'][0]['numerator'] = 2
        self.review['rows'][1]['metrics'][METRIC] = 0
        rules = {**RULES, 'minimum_ratio': .75}
        self.assertIsNone(self.run_match(rules=rules)[0]['match'])
        # Exact gate boundary is eligible.
        self.assertIsNotNone(self.run_match(rules={**rules, 'minimum_ratio': .5})[0]['match'])


if __name__ == '__main__':
    unittest.main()
