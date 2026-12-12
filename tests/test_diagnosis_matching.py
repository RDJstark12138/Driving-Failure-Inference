"""Synthetic edge cases for the selected-feedback matching contract."""
import unittest

import numpy as np

from autodiagnose.diagnosis.matching import build_payload, compare_metric, nearest_ties
from autodiagnose.diagnosis.profiles import build_case_profiles


class MatchingTests(unittest.TestCase):
    def test_ties_are_selected_before_display_rounding(self):
        self.assertEqual(nearest_ties([.2, .2+1e-13, .2004], ["A", "B", "C"]), ["A", "B"])

    def test_balanced_error_distinguishes_minority_pattern(self):
        target = np.array([1, 0, 0, 0])
        cases = np.array([[0, 0, 0, 0], [1, 1, 0, 0]])
        result = compare_metric(cases, target, ["A", "B"], binary=True)
        self.assertEqual(result["nearest_mae"], ["A", "B"])
        self.assertEqual(result["nearest_balanced"], ["B"])
        self.assertAlmostEqual(result["balanced_error"][1], 1/6)

    def test_single_target_class_has_no_balanced_estimate(self):
        result = compare_metric(np.array([[0, 0], [1, 0]]), np.zeros(2), ["A", "B"], binary=True)
        self.assertEqual(result["balanced_error"], [None, None])
        self.assertIsNone(result["nearest_balanced"])

    def test_continuous_score_never_gets_binary_balancing(self):
        result = compare_metric(np.array([[0, 1], [.25, .75]]), np.array([0, 1]), ["A", "B"], binary=False)
        self.assertIsNone(result["nearest_balanced"])
        self.assertIsNone(result["case_results"][0]["target1_case0"])

    def test_payload_retains_only_selected_case_scenes_and_batch_boundaries(self):
        cube = np.zeros((2, 5, 6))
        cube[:, :, 0] = .5
        target = [[.5, 0, 0, 1, 1, 1], [.25, 1, 0, 0, 0, 1]]
        batches = [{"round": 0, "indices": [4], "feedback": target[:1]},
                   {"round": 1, "indices": [1], "feedback": target[1:]}]
        out = build_payload(cube, [f"scene-{i}" for i in range(5)], {"method": batches})
        arm = out["arms"]["method"]
        self.assertEqual(arm["checkpoints"], [1, 2])
        self.assertEqual([s["scene_index"] for s in arm["series"]], [4, 1])
        self.assertEqual(np.shape(arm["case_values"]), (2, 2, 6))
        self.assertEqual([p["n"] for p in arm["prefix"]], [1, 2])

    def test_duplicate_scene_feedback_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "without replacement"):
            build_payload(np.zeros((1, 1, 6)), ["scene"], {"m": [
                {"indices": [0], "feedback": [[0]*6]}, {"indices": [0], "feedback": [[0]*6]}]})

    def test_unknown_measurement_cannot_be_filled_with_zero(self):
        cube = np.zeros((1, 1, 6)); cube[0, 0, 3] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            build_payload(cube, ["s"], {"m": [{"indices": [0], "feedback": [[0]*6]}]})

    def test_profiles_keep_metric_language_separate(self):
        cube = np.zeros((1, 2, 6)); cube[0, :, 0] = [.5, 1]; cube[0, :, 3] = [1, 0]
        result = build_case_profiles(cube, ["a", "b"], ["case"], {"case": "Reviewed behavior description"})
        profile = result["cases"][0]
        self.assertEqual(profile["one_sentence"], "Reviewed behavior description")
        self.assertIn("1/2", profile["metric_specific_statements"]["destination_reached"])
        self.assertNotIn("Reviewed behavior", profile["metric_specific_statements"]["collision_event"])


if __name__ == "__main__":
    unittest.main()
