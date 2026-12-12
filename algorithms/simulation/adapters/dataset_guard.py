"""Bind MetaDrive's real loader to registered East500 scenario bytes."""

import contextlib
import hashlib
import pickle
from pathlib import Path
from unittest.mock import patch


def read_verified(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Registered dataset bytes changed: {path}")
    return data


def _bundle(row):
    scene_id = row["scene_id"]
    scene = Path(row["source_file"]).resolve(strict=True)
    if scene.name != f"sd_{scene_id}.pkl" or scene.parent != Path(row["scenario_path"]).resolve(strict=True):
        raise ValueError("Registered scenario identity does not match its path")
    for name in ("summary", "mapping"):
        if Path(row[f"{name}_file"]).resolve(strict=True) != scene.parent / f"dataset_{name}.pkl":
            raise ValueError(f"Unexpected {name} path in registered scene")
    return tuple(read_verified(row[f"{name}_file"], row[f"{name}_sha256"])
                 for name in ("source", "summary", "mapping"))


@contextlib.contextmanager
def guard(row):
    import metadrive.manager.scenario_data_manager as manager
    from metadrive.scenario.scenario_description import ScenarioDescription

    source, summary, mapping = _bundle(row)
    scene = Path(row["source_file"]).resolve(strict=True)
    scene_id = row["scene_id"]
    counts = dict(summary_calls=0, scenario_calls=0)

    def load_summary(folder, check_file_existence=True):
        if Path(folder).resolve(strict=True) != scene.parent:
            raise ValueError("MetaDrive requested a different scene directory")
        metadata = pickle.loads(read_verified(row["summary_file"], row["summary_sha256"]))
        index = pickle.loads(read_verified(row["mapping_file"], row["mapping_sha256"]))
        if (list(metadata) != [scene.name] or metadata[scene.name]["scenario_id"] != scene_id
                or index != {scene.name: ""}):
            raise ValueError("Registered scene index disagrees with the requested scene")
        counts["summary_calls"] += 1
        return metadata, list(metadata), index

    def load_scenario(path, centralize=False):
        if Path(path).resolve(strict=True) != scene or not ScenarioDescription.is_scenario_file(str(path)):
            raise ValueError("MetaDrive requested a different scenario file")
        data = pickle.loads(read_verified(scene, row["source_sha256"]))
        if data["id"] != scene_id or data["metadata"]["scenario_id"] != scene_id:
            raise ValueError("Registered scene file has a different internal scene ID")
        result = ScenarioDescription(data)
        if centralize:
            result = ScenarioDescription.centralize_to_ego_car_initial_position(result)
        counts["scenario_calls"] += 1
        return result

    with (patch.object(manager, "read_dataset_summary", load_summary),
          patch.object(manager, "read_scenario_data", load_scenario)):
        yield counts
    if min(counts.values()) == 0 or _bundle(row) != (source, summary, mapping):
        raise RuntimeError("Registered scenario was not loaded or changed during evaluation")
