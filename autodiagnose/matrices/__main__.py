import argparse
import json
from pathlib import Path
from .io import assemble_observations, save_matrix

def main(argv=None):
    ap = argparse.ArgumentParser(description="Build a response cube from explicit source cells")
    ap.add_argument("input", type=Path, help="JSON containing case_ids, scene_ids, metrics and cells")
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args(argv)
    data = json.loads(args.input.read_text())
    cube, evidence = assemble_observations(data["cells"], data["case_ids"], data["scene_ids"], data["metrics"])
    save_matrix(args.output, cube, data["case_ids"], data["scene_ids"], data["metrics"], evidence=evidence)

if __name__ == "__main__":
    main()
