"""Unified entry point; optional model and simulation dependencies load on demand."""
import argparse
import runpy
import sys

COMMANDS = {
    "scenes": ("autodiagnose.east_scenarios", "Inspect and materialize East-campus scene inputs"),
    "simulate": ("autodiagnose.simulation.closed_loop_worker", "Run a configured native HEAD episode"),
    "measure": ("autodiagnose.behavior_diagnostics", "Measure interaction evidence and driving behavior diagnostics"),
    "matrix": ("autodiagnose.matrices", "Assemble a case/scene/metric response cube"),
    "predict": ("autodiagnose.recommendation.core", "Predict with the ten-current-probe API"),
    "recommend": ("autodiagnose.recommendation", "Run a fixed-start experiment with an 80- or 100-scene budget"),
    "diagnose": ("autodiagnose.diagnosis", "Match selected feedback to reference cases"),
    "train-sae": ("autodiagnose.models.sae.train", "Train a sparse autoencoder on supplied activations"),
}


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description="AutoDiagnose: planner diagnosis and sequential testing")
    parser.add_argument("command", nargs="?", choices=COMMANDS, help="Workflow to run")
    parser.epilog = "\n".join(f"{key:12} {value[1]}" for key, value in COMMANDS.items())
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    if not args or args[0] in {"-h", "--help"}:
        parser.print_help()
        return 0
    if args[0] not in COMMANDS:
        parser.error("unknown command: " + args[0])
    key = args[0]
    sys.argv = ["autodiagnose " + key] + (args if key == "predict" else args[1:])
    runpy.run_module(COMMANDS[key][0], run_name="__main__")
    return 0


if __name__ == "__main__":
    main()
