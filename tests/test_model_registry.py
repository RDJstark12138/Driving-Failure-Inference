import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from autodiagnose.models import carl_casebook, target_profiles
from autodiagnose.models.registry import prepare_target


class RegisteredModelsTest(unittest.TestCase):
    def test_profiles_and_casebook_have_fixed_recipe_identities(self):
        profiles = target_profiles()
        self.assertEqual(
            {profile["model_id"] for profile in profiles.values()},
            {"pluto", "carl", "driverl_2400"},
        )
        self.assertEqual(len(profiles), 4)
        recipes = carl_casebook()
        self.assertIn(recipes["model_profile_id"], profiles)
        self.assertEqual([row["case_id"] for row in recipes["cases"]],
                         [f"CARL-D{i:03d}" for i in range(1, 21)])
        self.assertEqual(recipes["dim"], 256)
        self.assertEqual(recipes["layer"], "carl.policy_head")
        for recipe in recipes["cases"]:
            self.assertLess(recipe["feature_id"], recipe["width"])
            self.assertEqual(len(recipe["dictionary_sha256"]), 64)

    def test_exact_case_weight_binding_and_default_sae_off(self):
        profiles = target_profiles()
        profile_id = carl_casebook()["model_profile_id"]
        with TemporaryDirectory() as folder:
            checkpoint = Path(folder) / "model.pth"
            checkpoint.write_bytes(b"fixture only")
            profiles[profile_id]["checkpoint_sha256"] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            request = {"profile_id": profile_id, "checkpoint": str(checkpoint),
                       "scene_id": "east500-0001", "scenario_path": folder}
            with patch("autodiagnose.models.registry.target_profiles", return_value=profiles):
                prepared, _ = prepare_target(request)
                self.assertEqual(prepared["sae"], {"mode": "off"})
                self.assertEqual(prepared["max_steps"], 600)
                self.assertEqual(prepared["warmup_steps"], 21)
                self.assertEqual(prepared["dataset_binding"]["scene_id"], request["scene_id"])
                with self.assertRaisesRegex(ValueError, "CaRL SAE dictionary differs"):
                    prepare_target(dict(request, case_id="CARL-D001", sae_checkpoint=str(checkpoint)))
                with self.assertRaisesRegex(ValueError, "max_steps disagrees"):
                    prepare_target(dict(request, max_steps=601))
                with self.assertRaisesRegex(ValueError, "SAE settings are fixed"):
                    prepare_target(dict(request, sae={"mode": "ablate"}))
                with self.assertRaisesRegex(ValueError, "case_id must name a registered CaRL recipe"):
                    prepare_target(dict(request, case_id="CARL-D999"))
                checkpoint.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "checkpoint differs"):
                    prepare_target(request)
