"""Reference-response diagnosis and sequential testing for autonomous planners."""
from pathlib import Path

__version__ = "0.3.0"

# Match the HEAD source layout while retaining the public Python namespaces.
# Installed wheels map these packages directly under autodiagnose.
_source_root = Path(__file__).resolve().parent.parent
if (_source_root / "pyproject.toml").is_file():
    for _directory in ("algorithms", "nodes"):
        _path = _source_root / _directory
        if _path.is_dir():
            __path__.append(str(_path))
