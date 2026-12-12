"""Prediction-only CLI: no simulator, UI, query labels, or automatic downloads."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from . import __version__
from .io import jsonable, read_prediction_input
from .methods import predict
from .ranking import recommend
from .schema import METRICS


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("predict", help="Predict from a case-response cube and ten current probes")
    command.add_argument("--method", choices=("svd", "tabpfn"), default="svd")
    command.add_argument("--input", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True, help="New, nonexisting output directory")
    command.add_argument("--rank", type=int)
    command.add_argument("--ridge", type=float)
    command.add_argument("--top-k", type=int, default=20)
    command.add_argument("--rank-by", choices=("risk",) + METRICS, default="risk")
    command.add_argument("--classifier-checkpoint", type=Path)
    command.add_argument("--regressor-checkpoint", type=Path)
    command.add_argument("--device", default="cpu")
    command.add_argument("--tabpfn-version", default="2.2.1")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("Output already exists; choose a new directory (existing results are never overwritten)")
    inputs = read_prediction_input(args.input)
    if len(inputs["probe_indices"]) != 10:
        parser.error("This workflow requires exactly ten distinct CURRENT probes per prediction batch")
    options = {}
    if args.method == "tabpfn":
        if args.rank is not None or args.ridge is not None:
            parser.error("TabPFN does not use SVD rank/ridge options")
        if args.classifier_checkpoint is None or args.regressor_checkpoint is None:
            parser.error("TabPFN requires explicit trusted local classifier and regressor checkpoints")
        options.update(classifier_checkpoint=args.classifier_checkpoint, regressor_checkpoint=args.regressor_checkpoint,
                       device=args.device, expected_version=args.tabpfn_version)
    else:
        if args.classifier_checkpoint is not None or args.regressor_checkpoint is not None:
            parser.error("SVD does not use TabPFN checkpoints")
        if args.rank is not None:
            options["rank"] = args.rank
        if args.ridge is not None:
            options["ridge"] = args.ridge
    prediction, diagnostics = predict(args.method, inputs["case_cube"], inputs["probe_indices"],
                                      inputs["observed_probe_values"], case_ids=inputs["case_ids"], **options)
    rows = recommend(prediction, inputs["scene_ids"], inputs["candidate_indices"],
                     top_k=args.top_k, rank_by=args.rank_by)
    protocol = dict(version=__version__, method=args.method, input_sha256=inputs["input_sha256"],
                    case_ids=inputs["case_ids"], metrics=METRICS,
                    probe_scene_ids=[inputs["scene_ids"][index] for index in inputs["probe_indices"]],
                    candidate_scene_ids=[inputs["scene_ids"][index] for index in inputs["candidate_indices"]],
                    rank_by=args.rank_by, requested_top_k=args.top_k, returned_top_k=len(rows),
                    query_truth_used=False, diagnostics=diagnostics,
                    risk_note="1-(1-C_hat)*(1-O_hat) is a ranking heuristic, not a calibrated joint probability")
    protocol["predictor_version"] = "revision1"
    serialized = json.dumps(jsonable(protocol), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    prediction_text = json.dumps(jsonable(dict(metrics=METRICS, scene_ids=inputs["scene_ids"],
                                               predictions=prediction)), ensure_ascii=False, allow_nan=False) + "\n"
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "protocol.json").write_text(serialized, encoding="utf-8")
    (args.output / "predictions.json").write_text(prediction_text, encoding="utf-8")
    with (args.output / "recommendations.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("rank", "scene_id", "weakness_score"))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(dict(method=args.method, scenes=len(inputs["scene_ids"]), recommendations=len(rows),
                          output=str(args.output)), ensure_ascii=False))
    return 0
