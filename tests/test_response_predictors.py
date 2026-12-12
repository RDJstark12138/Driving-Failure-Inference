"""Regressions for budget selection, feedback scope and configurable TabPFN width."""
import csv
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from autodiagnose.matrices.io import BEHAVIOR4_METRICS, MIXED10_METRICS, PERFORMANCE_METRICS
from autodiagnose.recommendation.core.response_predictors import predict_generalized_tabpfn
from autodiagnose.recommendation.recorded_feedback import CSVOracle
from autodiagnose.recommendation.sequential_testing import INITIAL, SCENE_IDS, metric_types, run_arm


class ResponsePredictorTests(unittest.TestCase):
    def test_protocols_select_from_only_revealed_batches(self):
        cube = np.zeros((3, len(SCENE_IDS), len(PERFORMANCE_METRICS)))
        case_ids = ["alpha", "beta", "gamma"]
        for protocol, batch, count in (("budget80", 5, 12), ("budget100", 8, 10)):
            with self.subTest(protocol=protocol), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "run"
                revealed = []

                def feedback(selected):
                    intents = (path / "selection_intents.jsonl").read_text().splitlines()
                    self.assertEqual(len(intents), len(revealed) + 1)
                    self.assertEqual(json.loads(intents[-1])["indices"], selected)
                    revealed.append(selected)
                    values = np.zeros((len(selected), 6))
                    values[:, 0] = 0.5
                    return values

                with patch("autodiagnose.recommendation.sequential_testing.Predictor") as predictor:
                    def predict(indices, observations):
                        self.assertEqual(indices.tolist(), sum(revealed, []))
                        self.assertEqual(int(np.isfinite(observations).sum()),
                                         len(indices) * (6 if protocol == "budget80" else 1))
                        return np.full((len(SCENE_IDS), 6), 0.5), []
                    predictor.return_value.fit.side_effect = predict
                    run_arm(cube, method="svd", oracle=feedback, output=path, protocol=protocol,
                            case_ids=case_ids, selected_case_ids=["gamma", "alpha"])
                    self.assertEqual(predictor.call_args.kwargs["case_ids"], ["gamma", "alpha"])
                self.assertEqual(revealed[0], INITIAL)
                self.assertEqual([len(x) for x in revealed], [20] + [batch] * count)
                self.assertEqual(len(set(sum(revealed, []))), 20 + batch * count)
                manifest = json.loads((path / "protocol.json").read_bytes())
                self.assertEqual(manifest["protocol"], protocol)
                self.assertEqual(manifest["predictor_version"], "revision1")
                self.assertEqual(manifest["case_ids"], ["gamma", "alpha"])
                first_adaptive = json.loads((path / "round-01.json").read_bytes())
                self.assertTrue(first_adaptive["cutoff"]["tie_at_cutoff"])
                self.assertEqual(first_adaptive["selected_rankings"][0], {
                    "rank": 1, "scene_id": SCENE_IDS[revealed[1][0]],
                    "index": revealed[1][0], "predicted_value": .5, "priority": .5,
                })

    def test_feedback_groups_filter_target_labels_for_either_budget(self):
        cube = np.zeros((2, len(SCENE_IDS), len(MIXED10_METRICS)))
        for protocol in ("budget80", "budget100"):
            for group, metrics, objective in (
                ("performance", PERFORMANCE_METRICS, "collision_event"),
                ("behavior4", BEHAVIOR4_METRICS, BEHAVIOR4_METRICS[0]),
                ("mixed10", MIXED10_METRICS, "collision_event"),
            ):
                with self.subTest(protocol=protocol, group=group), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "run"
                    feedback = np.zeros((len(SCENE_IDS), len(MIXED10_METRICS)))
                    feedback[:, -1] = np.nan
                    expected = feedback.copy()
                    expected[:, [i for i, metric in enumerate(MIXED10_METRICS) if metric not in metrics]] = np.nan

                    def predict(indices, observations):
                        np.testing.assert_array_equal(observations, expected[indices])
                        return np.full((len(SCENE_IDS), len(MIXED10_METRICS)), .5), []

                    with patch("autodiagnose.recommendation.sequential_testing.Predictor") as predictor:
                        predictor.return_value.fit.side_effect = predict
                        rows = run_arm(cube, method="svd", oracle=lambda indices: feedback[indices],
                                       output=path, protocol=protocol, metrics=MIXED10_METRICS,
                                       objective=objective, feedback_group=group)
                    manifest = json.loads((path / "protocol.json").read_bytes())
                    self.assertEqual(manifest["feedback_group"], group)
                    self.assertEqual(manifest["feedback_metrics"], list(metrics))
                    self.assertEqual(rows[0]["feedback"][0], [0.] * 9 + [None])

    def test_budget100_csv_and_unavailable_metric_round_trip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            csv_path = path / "feedback.csv"
            with csv_path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("scene_id", *BEHAVIOR4_METRICS))
                for scene in SCENE_IDS:
                    writer.writerow((scene, ".5", ".2", "", ".7"))
            oracle = CSVOracle(csv_path, metrics=BEHAVIOR4_METRICS, protocol="budget100")
            try:
                rows = run_arm(np.zeros((2, len(SCENE_IDS), 4)), method="svd",
                               oracle=oracle, output=path / "run", protocol="budget100",
                               metrics=BEHAVIOR4_METRICS, objective=BEHAVIOR4_METRICS[2])
                oracle.close()
            except BaseException:
                oracle.abort()
                raise
            self.assertTrue(all(row["objective_evaluable_count"] == 0 for row in rows))
            self.assertTrue(all(row[2] is None for record in rows for row in record["feedback"]))

    def test_tabpfn_width_override_preserves_all_cases_and_uses_same_models(self):
        fitted = []

        class Estimator:
            classes_ = np.asarray([0, 1])

            def __init__(self, **kwargs):
                self.options = kwargs

            def fit(self, features, labels):
                fitted.append((features.shape, self.options))

            def predict(self, features):
                return np.full(len(features), 0.25)

            def predict_proba(self, features):
                return np.tile([0.25, 0.75], (len(features), 1))

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint"
            checkpoint.touch()
            for case_count in (25, 40):
                with self.subTest(case_count=case_count):
                    cube = np.zeros((case_count, 5, len(MIXED10_METRICS)))
                    observed = np.full((2, len(MIXED10_METRICS)), np.nan)
                    observed[:, :2] = [[0.25, 0], [0.75, 1]]
                    fitted.clear()
                    with patch("autodiagnose.recommendation.core.response_predictors._load_tabpfn",
                               return_value=(Estimator, Estimator, "2.2.1")):
                        prediction, details = predict_generalized_tabpfn(
                            cube, [0, 1], observed, metric_types(MIXED10_METRICS),
                            case_ids=[f"case-{i}" for i in range(case_count)],
                            classifier_checkpoint=checkpoint, regressor_checkpoint=checkpoint,
                        )
                    columns = case_count * len(MIXED10_METRICS) * 2
                    self.assertEqual(len(fitted), 6)
                    self.assertTrue(all(shape == (2, columns) for shape, _ in fitted))
                    self.assertTrue(all(opts.get("ignore_pretraining_limits", False) == (columns > 500)
                                        for _, opts in fitted))
                    self.assertTrue(np.all(prediction[:, 0] == 0.25))
                    self.assertTrue(np.all(prediction[:, 1] == 0.75))
                    self.assertEqual(details[0]["input_feature_count"], columns)
                    self.assertEqual(details[0]["case_order_views"], 3)
                    self.assertEqual(details[2]["fallback_reason"], "insufficient_valid_probes")
