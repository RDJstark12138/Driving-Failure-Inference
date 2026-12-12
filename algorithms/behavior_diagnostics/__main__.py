"""Measure driving behavior from normalized or native episode JSON."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from . import measure, measure_four, stream_episode
from .current import source_context
from .data_access import VerifiedReader, load_pair, load_source_index
from .native_replay import adapt_native_replay


def main(argv=None):
    ap = argparse.ArgumentParser(description="Driving behavior diagnostic measurement")
    ap.add_argument("input", type=Path, help="JSON containing a normalized episode or a native record and replay")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--metrics", choices=("diagnostic6", "behavior4"), default="diagnostic6")
    ap.add_argument("--events-only", action="store_true")
    ap.add_argument("--pair", action="store_true", help="Input is an archived pair inventory row with file hashes")
    ap.add_argument("--source-index", type=Path)
    ap.add_argument("--source-index-sha256")
    ap.add_argument("--path-map", type=Path, help="Optional JSON mapping archived paths to local files")
    ap.add_argument("--source-scenario", type=Path, help="Trusted MetaDrive scenario PKL pinned by the native record")
    ap.add_argument("--empty-signal-manager-verified", action="store_true",
                    help="Declare that the simulator adapter's handling of an empty signal source was verified")
    args = ap.parse_args(argv)
    behavior4 = args.metrics == "behavior4"
    if behavior4 and args.events_only:
        ap.error("--events-only uses the diagnostic6 event stream")
    if args.source_scenario and not behavior4:
        ap.error("--source-scenario requires --metrics behavior4")
    if args.empty_signal_manager_verified and not args.source_scenario:
        ap.error("--empty-signal-manager-verified requires --source-scenario")
    blob = args.input.read_bytes()
    data = json.loads(gzip.decompress(blob) if blob.startswith(b"\x1f\x8b") else blob)
    reader = None
    if args.pair:
        reader = VerifiedReader(json.loads(args.path_map.read_text()) if args.path_map else None)
        source_index = None
        if args.source_index:
            if not args.source_index_sha256:
                ap.error("A source index requires --source-index-sha256")
            source_index = load_source_index(args.source_index, expected_sha256=args.source_index_sha256, reader=reader)
        episode, context, _ = load_pair(data, source_index, reader=reader, include_warmup=behavior4)
        data = {"episode": episode, "context": context}
    elif behavior4 and "record" in data and "replay" in data:
        record = data["record"]
        data = {"episode": adapt_native_replay(
            data, replay_sha256=hashlib.sha256(blob).hexdigest(), expected_case=record["case_id"],
            expected_scene=record["scene_id"], include_warmup=True,
        )}
    episode, context = data["episode"], data.get("context")
    if args.source_scenario:
        context = source_context(args.source_scenario, expected_sha256=episode["declared_source_sha256"],
                                 scene_id=episode["scene_id"],
                                 empty_signal_manager_verified=args.empty_signal_manager_verified)
    if behavior4:
        output = measure_four(episode, context)
    else:
        frames = data.get("physical_frames")
        if frames is None:
            frames = [{key: frame[key] for key in ("state_index", "time_s", "actors")}
                      for frame in episode["frames"]]
        if args.events_only:
            output = stream_episode(frames, (context or {}).get("geometry", []),
                                    evaluation_start_s=episode["observation_start_s"])
        else:
            output = measure(episode, context, frames)
    if reader is not None:
        reader.reverify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(output, stream, ensure_ascii=False, allow_nan=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
