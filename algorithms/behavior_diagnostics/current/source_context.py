"""Static route context from a trusted MetaDrive scenario whose bytes are pinned."""

import hashlib
from pathlib import Path
import pickle

import numpy as np


def source_context(
    path, *, expected_sha256, scene_id, empty_signal_manager_verified=False
):
    """Read a trusted scenario and bind its map and route to the native replay.

    ``empty_signal_manager_verified`` is a fact about the simulator adapter.
    Recovery is unavailable unless that adapter contract has been verified.
    The reference is the simulator's source trajectory, which can include
    logged future points.
    """
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected_sha256:
        raise ValueError("Source scenario bytes do not match the replay hash")
    scenario = pickle.loads(raw)
    if scenario["id"] != scene_id:
        raise ValueError("Source scenario ID differs from the replay")
    ego = scenario["tracks"][scenario["metadata"]["sdc_id"]]
    positions = np.asarray(ego["state"]["position"], dtype=float)[:, :2]
    jumps = np.flatnonzero(np.linalg.norm(np.diff(positions, axis=0), axis=1) > 100.0)
    route = positions[: jumps[0]] if len(jumps) else positions
    if len(route) < 2 or not np.isfinite(route).all():
        raise ValueError("The source route must contain finite XY points")
    segments = []
    for identity, feature in scenario["map_features"].items():
        if feature["type"] != "LANE_SURFACE_STREET":
            continue
        points = np.asarray(feature["polyline"], dtype=float)[:, :2]
        if not np.isfinite(points).all():
            raise ValueError(f"Non-finite lane geometry for {identity}")
        branch = (
            len(feature.get("entry_lanes", [])) > 1
            or len(feature.get("exit_lanes", [])) > 1
        )
        for a, b in zip(points, points[1:]):
            if np.linalg.norm(a - b) > 1e-6:
                segments.append(
                    {
                        "start": a.tolist(),
                        "end": b.tolist(),
                        "declared_branch": branch,
                        "lane_id": str(identity),
                    }
                )
    return {
        "schema": "autodiagnose.behavior4.source_context.v1",
        "scene_id": scene_id,
        "source_sha256": expected_sha256,
        "source_verification": "file_hash_verified",
        "behavior_diagnostics_source_binding_verified": True,
        "coordinate_frame": "source_world_meters",
        "reference_route": route.tolist(),
        "route_scope": "original simulator reference route may include recorded future",
        "lane_segments": segments,
        "dynamic_map_state_count": len(scenario["dynamic_map_states"]),
        "signal_manager_empty_source_behavior_verified": empty_signal_manager_verified
        is True,
    }
