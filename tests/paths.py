"""Locations the tests share: the repository root, the source modules, the fixture copies and the official train file."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src/monologos"
FIX = ROOT / "tests/fixtures"
DATA = ROOT / "data"
TRAIN = DATA / "part/train.jsonl"
DATA_DIR = DATA
