"""Verify the bundled East map and input definitions without running a policy."""
import json
import unittest
import numpy as np
from autodiagnose.east_scenarios.east_pool import ASSETS, EastCatalog, digest, discover_routes
from autodiagnose.east_scenarios.scenario_data import _read_source
from autodiagnose.east_scenarios.dataset import traffic_metadata


class EastInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = EastCatalog()
        cls.catalog._load()

    def test_map_and_routes_match_original_definition(self):
        raw = _read_source(ASSETS / 'map_features.json')
        self.assertEqual(digest(raw['map_features']), '2e92e967774d5eeff84425dc8f04982f9b5a97ed00820d72508b29aa41376cc9')
        routes, _ = discover_routes(raw)
        self.assertEqual(digest(routes), digest(self.catalog._static['routes']))
        self.assertEqual({r['maneuver'] for r in routes}, {'straight', 'left', 'right', 'uturn'})

    def test_input_pool_has_no_saved_model_outcomes(self):
        self.assertEqual(set(self.catalog._records), {f'east500-{i:04d}' for i in range(1, 501)})
        for row in self.catalog._records.values():
            self.assertNotIn('performance_metrics', row)
            self.assertNotIn('validation', row)
            self.assertNotIn('background_changes', row)
            self.assertEqual(sum(bool(a['is_ego']) for a in row['actors']), 1)
            self.assertIn(row['route_id'], self.catalog._routes)

    def test_reactive_inputs_cover_every_configured_background_actor(self):
        for identity, row in self.catalog._records.items():
            metadata = traffic_metadata(self.catalog, identity)
            self.assertEqual(set(metadata['actors']), {a['id'] for a in row['actors'] if not a['is_ego']})
            for actor in metadata['actors'].values():
                points = np.asarray(actor['route_points'])
                self.assertEqual(points.shape[1], 2)
                self.assertGreater(len(points), 1)
                self.assertTrue(np.isfinite(points).all())
                self.assertGreater(actor['speed_mps'], 0)
                self.assertGreaterEqual(actor['release_s'], 0)


if __name__ == '__main__':
    unittest.main()
