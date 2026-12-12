"""Read selected batches from recorded target feedback in a CSV subprocess."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from .core.io import jsonable
from .sequential_testing import INITIAL, METRICS, PROTOCOLS, SCENE_IDS, _validate_values, metric_types
from ..matrices.io import DIAGNOSTIC_METRICS


def serve(path, kind, protocol="budget80", metrics=None):
    fields = tuple(metrics) if metrics is not None else (
        DIAGNOSTIC_METRICS if kind == "diagnostics" else tuple(METRICS)
    )
    config = PROTOCOLS[protocol]
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(headers) != len(set(headers)) or not {"scene_id", *fields} <= set(headers):
            raise ValueError("CSV requires scene_id and one column per selected metric")
        rows = list(reader)
    if tuple(row["scene_id"] for row in rows) != SCENE_IDS:
        raise ValueError("Expected the canonical East500 scene order")
    if any(None in row or any(row[key] is None for key in fields) for row in rows):
        raise ValueError("CSV rows must have all declared columns; leave unavailable values blank")
    data = np.asarray([
        [float(row[key]) if row[key] != "" else np.nan for key in fields]
        for row in rows
    ])
    _validate_values(data, metric_types(fields))
    seen, batches = set(), 0
    for line in sys.stdin:
        query = json.loads(line)
        if not isinstance(query, dict) or set(query) != {"indices"}:
            raise ValueError("Selected indices only")
        ids = query["indices"]
        expected = len(INITIAL) if batches == 0 else config.batch_size
        if (not isinstance(ids, list) or len(ids) != expected
                or any(type(i) is not int or not 0 <= i < len(SCENE_IDS) for i in ids)
                or len(set(ids)) != expected or set(ids) & seen
                or len(seen) + expected > config.budget):
            raise ValueError("Invalid or repeated feedback query")
        if batches == 0 and "driving_quality_score" not in fields and ids != INITIAL:
            raise ValueError("The frozen initial batch is fixed")
        seen.update(ids)
        batches += 1
        print(json.dumps({"indices": ids, "feedback": jsonable(data[ids])}, allow_nan=False),
              flush=True)
    if len(seen) != config.budget or batches != config.adaptive_batches + 1:
        raise ValueError("Incomplete feedback budget")


class CSVOracle:
    def __init__(self, path, kind="diagnostics", *, protocol="budget80", metrics=None):
        args = [sys.executable, "-m", "autodiagnose.recommendation.recorded_feedback", str(Path(path).resolve()),
                "--kind", kind, "--protocol", protocol]
        if metrics is not None:
            args.extend(["--metrics", json.dumps(list(metrics))])
        self.process = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
        )

    def __call__(self, indices):
        self.process.stdin.write(json.dumps({"indices": indices}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Feedback subprocess exited")
        response = json.loads(line)
        if response["indices"] != indices:
            raise ValueError("Feedback identity mismatch")
        return response["feedback"]

    def close(self):
        self.process.stdin.close()
        try:
            code = self.process.wait(timeout=30)
        finally:
            self.process.stdout.close()
        if code:
            raise RuntimeError("Feedback subprocess failed")

    def abort(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=30)
        for pipe in (self.process.stdin, self.process.stdout):
            if pipe is not None and not pipe.closed:
                try:
                    pipe.close()
                except BrokenPipeError:
                    pass


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--kind", choices=["diagnostics", "performance"], default="diagnostics")
    parser.add_argument("--protocol", choices=PROTOCOLS, default="budget80")
    parser.add_argument("--metrics", type=json.loads)
    args = parser.parse_args(argv)
    serve(args.input, args.kind, args.protocol, args.metrics)


if __name__ == "__main__":
    main()
