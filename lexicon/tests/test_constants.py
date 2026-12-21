# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""The release keeps the original's prompts, schemas, seeds, regexes, label scheme and export logic: every shared
constant and the code of every prompt-building, reply-parsing and aggregating function are equal to the original's.
Checked against a digest snapshot of the original (always) and against the original modules (where present)."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest
import snapshot
from conftest import load_original, original_path

PKG = Path(__file__).resolve().parents[1] / "part_lexicon"
EXPECTED = json.loads(snapshot.FIXTURE.read_text())


def release(name: str):
    return importlib.import_module(f"part_lexicon.{name}")


@pytest.mark.parametrize("name", sorted(snapshot.MODULES))
def test_constants_match_snapshot_of_original(name):
    got = snapshot.module_digests(release(name), (PKG / f"{name}.py").read_text(), name)
    want = EXPECTED[name]
    assert set(got["constants"]) == set(want["constants"]) == snapshot.shared_names(name)
    bad = sorted(k for k in want["constants"] if got["constants"][k] != want["constants"][k])
    assert not bad, f"{name}: constants differ from the original: {bad}"


@pytest.mark.parametrize("name", sorted(snapshot.MODULES))
def test_prompt_text_in_functions_matches_snapshot(name):
    got = snapshot.module_digests(release(name), (PKG / f"{name}.py").read_text(), name)["literals"]
    want = EXPECTED[name]["literals"]
    assert set(got) == set(want)
    bad = sorted(k for k in want if got[k] != want[k])
    assert not bad, f"{name}: string literals differ from the original in {bad}"


# ---------------------------------------------------------------- against the original files


def original_module(name: str):
    lex = load_original()
    if lex is None:
        pytest.skip("original lexicon.py not found or not importable (set LEXICON_ORIGINAL)")
    if name == "lexicon":
        return lex, original_path().read_text()
    path = original_path().parent / snapshot.MODULES[name][0]
    if not path.exists():
        pytest.skip(f"original {path.name} not found")
    sys.path.insert(0, str(original_path().parent))
    spec = importlib.util.spec_from_file_location(f"{name}_original", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.dont_write_bytecode = True  # leave no bytecode beside the original files
    spec.loader.exec_module(mod)
    return mod, path.read_text()


@pytest.mark.parametrize("name", sorted(snapshot.MODULES))
def test_constants_equal_original(name):
    orig, _ = original_module(name)
    new = release(name)
    for c in sorted(snapshot.shared_names(name)):
        a, b = getattr(orig, c), getattr(new, c)
        if c in ("HARVESTERS", "PROSE"):
            assert list(a) == list(b), c
        elif hasattr(a, "pattern"):
            assert (a.pattern, a.flags) == (b.pattern, b.flags), c
        else:
            assert a == b, c


@pytest.mark.parametrize("name", sorted(snapshot.MODULES))
def test_unchanged_functions_have_identical_code(name):
    _, source = original_module(name)
    orig = snapshot.functions(source)
    new = snapshot.functions((PKG / f"{name}.py").read_text())
    wanted = snapshot.UNCHANGED[name] if snapshot.UNCHANGED[name] is not None else sorted(orig)
    assert set(new) >= set(wanted)
    differ = [f for f in wanted if ast.dump(orig[f]) != ast.dump(new[f])]
    assert not differ, f"{name}: code differs from the original in {differ}"


def test_constructions_is_the_dict_that_wins_in_the_original(original):
    """The original assigns CONSTRUCTIONS twice (a list, then a dict); the dict is the one the stages read."""
    assert isinstance(release("lexicon").CONSTRUCTIONS, dict)
    assert release("lexicon").CONSTRUCTIONS == original.CONSTRUCTIONS


def test_expand_and_brainstorm_prompts_render_identically(original):
    """The prompt strings the stages send, rendered from a fixed row, are byte-identical."""
    lex = release("lexicon")
    r = {"id": "c000123", "expr": "liar", "gloss": "one who tells lies", "aspect": "honesty", "examples": ["He lied."]}
    assert lex.plan(r) == original.plan(r)
    for name in ("hedge", "booster", "report", "negation"):
        original.CUE_POOLS[name] = lex.CUE_POOLS[name] = [f"{name}-a", f"{name}-b", f"{name}-c"]
    try:
        assert lex.cue_text(r) == original.cue_text(r)
    finally:
        original.CUE_POOLS.clear()
    assert lex.EXPAND == original.EXPAND and lex.BRAINSTORM == original.BRAINSTORM
