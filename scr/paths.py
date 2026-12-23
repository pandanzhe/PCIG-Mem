"""Resolve paths independently of the invoking working directory."""

from pathlib import Path

SOURCE = Path(__file__).resolve().parent
ROOT = SOURCE.parent
DATA = ROOT / "data" / "inputs"
LOCK = ROOT / "manifests" / "data.lock.json"
RESULTS = ROOT / "results"


def checks_dir():
    path = RESULTS / "_checks"
    path.mkdir(parents=True, exist_ok=True)
    return path
