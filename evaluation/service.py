"""Run scoring once after a recording closes, and persist a replayable report."""
import json
import os
from pathlib import Path
import subprocess

from head_engine.configuration.paths import ENGINE_ROOT
from .schema import unavailable


def evaluate_recording(path):
    path = Path(path)
    from head_contracts.environment import find_environment
    python = Path(os.environ.get('HEAD_ENGINE_EVALUATION_PYTHON') or
                  find_environment(ENGINE_ROOT.parent, 'head-engine-evaluation') or
                  str(ENGINE_ROOT/'local/environments/head-engine-evaluation/bin/python'))
    if not python.is_file():
        report = unavailable('评测环境未配置，请运行 HEAD-Engine/scripts/setup_evaluation.py。')
    else:
        try:
            process = subprocess.run([str(python), '-B', str(Path(__file__).with_name('run.py')), str(path)],
                                     cwd=ENGINE_ROOT, capture_output=True, text=True, timeout=180)
            (path/'evaluation.log').write_text(process.stderr, encoding='utf-8')
            if process.returncode:
                raise ValueError('评测进程失败，请查看 evaluation.log。')
            report = json.loads(process.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError) as error:
            report = unavailable(error)
    report['recording'] = path.name
    target = path/'evaluation.json'
    temporary = target.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temporary.replace(target)
    return report
