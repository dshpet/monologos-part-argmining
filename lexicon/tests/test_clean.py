# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""No released file holds a personal path, and every Python file carries the licence header."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GENERATED = {"__pycache__", ".ruff_cache", ".pytest_cache", ".venv", "lexicon-run", "build", "dist"}
FORBIDDEN_PATHS = ["/ho" + "me/", "dev_" + "projects"]  # in pieces, so that this file passes its own check


def released_files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if rel.as_posix() == "sources.json":  # the user's local configuration (gitignored), not a released file
            continue
        if p.is_file() and not GENERATED & set(rel.parts) and not p.name.endswith(".egg-info"):
            yield p


def test_no_personal_paths():
    hits = []
    for p in released_files():
        name = str(p.relative_to(ROOT)).lower()
        text = p.read_bytes().decode("utf-8", "replace").lower()
        hits += [(name, w) for w in FORBIDDEN_PATHS if w in name or w in text]
    assert not hits


def test_every_python_file_carries_the_licence_header():
    for p in released_files():
        if p.suffix == ".py":
            head = p.read_text().splitlines()[:2]
            assert head == ["# Copyright 2026 Dmytro Shpetnyi", "# SPDX-License-Identifier: Apache-2.0"], p.name
