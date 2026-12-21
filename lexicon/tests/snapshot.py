# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Digests of the constants and in-function prompt text of the original pipeline modules, so the release can be
checked against them without the original files.

    python tests/snapshot.py ORIGINAL_FOLDER   # rewrite tests/fixtures/original_constants.json from the originals

ORIGINAL_FOLDER holds the original lexicon.py, gen2.py, labelnorm.py, transcripts.py, scope_cues.py and
runs/lexicon/precision.py.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import sys
from pathlib import Path

FIXTURE = Path(__file__).parent / "fixtures" / "original_constants.json"

# module -> (path of the original under ORIGINAL_FOLDER, names that differ by design: paths and runtime state)
MODULES = {
    "lexicon": ("lexicon.py", {"RUN_DIR", "CUE_POOLS", "DEADLINE", "WORKERS"}),
    "gen2": ("gen2.py", set()),
    "labelnorm": ("labelnorm.py", set()),
    "transcripts": ("transcripts.py", {"CORPUS", "OUT"}),
    "scope_cues": ("scope_cues.py", set()),
    "precision": ("runs/lexicon/precision.py", {"HERE", "D"}),
}

# Functions that build prompts, parse replies or aggregate votes: their code is unchanged in the release.
UNCHANGED = {
    "lexicon": [
        "norm",
        "jl_write",
        "jl_read",
        "_book_text",
        "hint",
        "_joined",
        "ppdb_rows",
        "cn_term",
        "conceptnet_rows",
        "_strip_html",
        "extend",
        "harvest",
        "late",
        "_pmap",
        "_batches",
        "screen_rows",
        "ok",
        "pool2",
        "screen",
        "tag_of",
        "usable",
        "rank",
        "interleave",
        "_seed",
        "plan",
        "cue_text",
        "sentences",
        "expand",
        "judge_rows",
        "judge",
        "brainstorm",
        "aggregate",
        "judged",
        "export",
        "handcheck",
        "report",
        "fleiss",
        "stats",
    ],
    "gen2": ["valid"],
    "labelnorm": None,  # every function
    "transcripts": ["cues_in", "pieces", "clip", "match_rows"],
    "scope_cues": ["normalize", "sfu_document", "bioscope_row", "aggregate", "pool"],
    "precision": ["sample", "score"],
}


def canon(v):
    """A JSON-able, order-independent form of a constant."""
    if isinstance(v, re.Pattern):
        return {"re": v.pattern, "flags": int(v.flags)}
    if isinstance(v, (set, frozenset)):
        return sorted((canon(x) for x in v), key=lambda x: json.dumps(x, sort_keys=True, ensure_ascii=False))
    if isinstance(v, dict):
        return {k if isinstance(k, str) else repr(k): canon(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [canon(x) for x in v]
    if callable(v):
        return "<callable>"
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return repr(v)


def digest(v) -> str:
    return hashlib.sha256(json.dumps(canon(v), sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def constant_names(source: str) -> list[str]:
    return [m.group(1) for m in re.finditer(r"^([A-Z][A-Z0-9_]*)\s*(?::[^=\n]*)?=", source, re.M)]


def functions(source: str) -> dict[str, ast.FunctionDef]:
    return {n.name: n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef)}


def literals(fn: ast.FunctionDef) -> list[str]:
    """Every string constant in a function (prompt text, schema keys, labels), in a fixed order."""
    return [n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)]


def shared_names(name: str) -> set[str]:
    """Constants the release module defines, less those that differ by design."""
    release = Path(__file__).resolve().parents[1] / "part_lexicon" / f"{name}.py"
    return set(constant_names(release.read_text())) - MODULES[name][1]


def module_digests(module, source: str, name: str) -> dict:
    keep = shared_names(name)
    consts = {}
    for c in dict.fromkeys(constant_names(source)):
        if c not in keep or not hasattr(module, c):
            continue
        v = getattr(module, c)
        if c in ("HARVESTERS", "PROSE"):  # callables or file patterns: the keys are what the release keeps
            v = sorted(v)
        consts[c] = digest(v)
    fns = functions(source)
    wanted = UNCHANGED[name] if UNCHANGED[name] is not None else sorted(fns)
    lits = {f: digest(literals(fns[f])) for f in wanted if f in fns}
    return {"constants": consts, "literals": lits}


def main() -> None:
    import importlib.util

    sys.dont_write_bytecode = True  # leave no bytecode beside the original files
    root = Path(sys.argv[1]).resolve()
    sys.path.insert(0, str(root))
    spec = importlib.util.spec_from_file_location("lexicon_original", root / "lexicon.py")
    assert spec is not None and spec.loader is not None
    lex = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(lex)
    out = {}
    for name, (rel, _) in MODULES.items():
        path = root / rel
        if name == "lexicon":
            mod = lex
        else:
            s = importlib.util.spec_from_file_location(f"{name}_original", path)
            assert s is not None and s.loader is not None
            mod = importlib.util.module_from_spec(s)
            s.loader.exec_module(mod)
        out[name] = module_digests(mod, path.read_text(), name)
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {FIXTURE}: " + ", ".join(f"{k} {len(v['constants'])}+{len(v['literals'])}" for k, v in out.items()))


if __name__ == "__main__":
    main()
