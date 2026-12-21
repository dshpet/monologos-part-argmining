# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Shared fixtures: the package on sys.path, a clean configuration per test, and (where it exists) the original
lexicon.py of the PART project, located beside this release folder or by LEXICON_ORIGINAL."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

PIPELINE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE))

from part_lexicon import lexicon, llm, sources  # noqa: E402


def original_path() -> Path | None:
    env = os.environ.get("LEXICON_ORIGINAL")
    p = Path(env) if env else PIPELINE.parents[2] / "lexicon.py"
    return p if p.is_file() else None


_ORIGINAL: list = []


def load_original():
    """The original module (imported once), or None where it is missing or does not import."""
    if not _ORIGINAL:
        p = original_path()
        mod = None
        if p is not None:
            spec = importlib.util.spec_from_file_location("lexicon_original", p)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            sys.dont_write_bytecode = True  # leave no bytecode beside the original files
            try:
                spec.loader.exec_module(mod)
            except ImportError:
                mod = None
        _ORIGINAL.append(mod)
    return _ORIGINAL[0]


@pytest.fixture
def original():
    mod = load_original()
    if mod is None:
        pytest.skip("original lexicon.py not found or not importable (set LEXICON_ORIGINAL)")
    return mod


@pytest.fixture(autouse=True)
def clean_state(tmp_path, monkeypatch):
    """No source configured, a run folder and model-call cache under tmp_path, runtime globals reset."""
    sources.configure({})
    monkeypatch.setattr(lexicon, "RUN_DIR", tmp_path / "run")
    monkeypatch.setattr(lexicon, "DEADLINE", None)
    monkeypatch.setattr(lexicon, "WORKERS", 1)
    lexicon.CUE_POOLS.clear()
    llm.configure(cache=tmp_path / "llm-cache")
    yield
    sources.configure({})
    lexicon.CUE_POOLS.clear()


def wl(path: Path, rows) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return path


def use(**paths) -> None:
    """Configure sources by keyword (underscores stand for hyphens)."""
    sources.configure({k.replace("_", "-"): Path(v) for k, v in paths.items()})
