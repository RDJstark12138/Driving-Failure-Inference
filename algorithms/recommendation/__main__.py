"""Select an experiment configuration and run one recommendation objective."""
import argparse
from pathlib import Path

from ..matrices import load_matrix
from ..matrices.io import DIAGNOSTIC_METRICS
from .recorded_feedback import CSVOracle
from .sequential_testing import FEEDBACK_GROUPS, PROTOCOLS, metric_types, run_arm, sha


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", choices=PROTOCOLS, default="budget80",
                        help="Experiment configuration (default: budget80)")
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--target", required=True, type=Path,
                        help="External feedback CSV, read only in the oracle subprocess")
    parser.add_argument("--kind", choices=["performance", "diagnostics", "behavior4", "mixed10"],
                        help="Metric group; defaults to the matrix's declared metric order")
    parser.add_argument("--feedback-group", choices=("objective", *FEEDBACK_GROUPS),
                        help="Cumulative target labels used to fit the predictor")
    parser.add_argument("--axis", type=int, help="Objective column index, starting at 0")
    parser.add_argument("--objective", help="Exact metric ID to rank")
    parser.add_argument("--direction", choices=["high", "low"],
                        help="Direction for front_vehicle_passage_action")
    parser.add_argument("--case-id", action="append", help="Use this case ID; repeat for a subset")
    parser.add_argument("--method", choices=["svd", "tabpfn", "random"], required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--classifier-checkpoint", type=Path)
    parser.add_argument("--regressor-checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    digest = sha(args.matrix)
    cube, case_ids, scene_ids, metrics = load_matrix(args.matrix)
    if sha(args.matrix) != digest:
        parser.error("Matrix changed while reading")
    groups = {**FEEDBACK_GROUPS, "diagnostics": DIAGNOSTIC_METRICS}
    if args.kind is not None and tuple(metrics) != groups[args.kind]:
        parser.error("--kind does not match the matrix metric order")
    if args.axis is not None and (args.objective is not None or not 0 <= args.axis < len(metrics)):
        parser.error("Supply an in-range --axis or an --objective")
    objective = args.objective if args.axis is None else metrics[args.axis]
    if objective is None and "collision_event" not in metrics:
        if args.method != "random":
            parser.error("Select --objective for a behavior metric group")
        objective = metrics[0]
    checkpoints = None
    if args.method == "tabpfn":
        kinds = metric_types(metrics)
        if ("binary" in kinds and args.classifier_checkpoint is None
                or "continuous" in kinds and args.regressor_checkpoint is None):
            parser.error("TabPFN requires local checkpoints for the chosen metric types")
        checkpoints = {"classifier": args.classifier_checkpoint, "regressor": args.regressor_checkpoint}
    oracle = CSVOracle(args.target, protocol=args.protocol, metrics=metrics)
    try:
        run_arm(cube, method=args.method, oracle=oracle, output=args.output,
                metadata={"matrix_sha256": digest}, protocol=args.protocol, case_ids=case_ids,
                selected_case_ids=args.case_id, scene_ids=scene_ids, metrics=metrics,
                objective=objective, direction=args.direction, checkpoints=checkpoints,
                device=args.device, feedback_group=args.feedback_group)
        oracle.close()
    except BaseException:
        oracle.abort()
        raise


if __name__ == "__main__":
    main()
