"""Isolated scoring process; no running simulator, ROS node or algorithm needed."""
from pathlib import Path
import json
import os
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent/'third_party/nuplan'))
os.environ.setdefault('MPLCONFIGDIR', str(ROOT/'.runtime/evaluation-matplotlib'))
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
if not __package__:
    __package__ = 'evaluation'


def main():
    from .schema import unavailable
    try:
        from .inputs import load_inputs
        from .backend import evaluate
        result = evaluate(load_inputs(sys.argv[1]))
    except Exception as error:
        traceback.print_exc(file=sys.stderr)
        result = unavailable(error)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
