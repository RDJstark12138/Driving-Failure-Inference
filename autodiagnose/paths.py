"""Resolve assets and worker imports in source checkouts and installed wheels."""
import os
from pathlib import Path
import sys

PACKAGE_ROOT = Path(__file__).resolve().parent
IMPORT_ROOT = PACKAGE_ROOT.parent

def project_root():
    override = os.environ.get("AUTODIAGNOSE_ROOT")
    candidates = [Path(override).expanduser()] if override else []
    candidates += [IMPORT_ROOT, IMPORT_ROOT / "share/autodiagnose", Path(sys.prefix) / "share/autodiagnose"]
    for candidate in candidates:
        if (candidate / "configs/models/casebook20.json").is_file() and (candidate / "configs").is_dir():
            return candidate.resolve()
    raise FileNotFoundError("AutoDiagnose assets are missing; install the complete package or set AUTODIAGNOSE_ROOT.")

ROOT = project_root()
