"""Load the single pinned numeric implementation."""
from hashlib import sha256
import importlib
import json
from pathlib import Path
from types import SimpleNamespace

def load_vendor():
    root = Path(__file__).resolve().parent
    pins = json.loads((root / "source_pins.json").read_text())
    for name, digest in pins.items():
        if sha256((root / "vendor" / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Numeric source differs: " + name)
    package = __package__ + ".vendor."
    return SimpleNamespace(events=importlib.import_module(package + "event_metrics"),
        geometry=importlib.import_module(package + "geometry_metrics"),
        longitudinal=importlib.import_module(package + "longitudinal_metrics"),
        recovery=importlib.import_module(package + "recovery_scaling"), pins=pins)
