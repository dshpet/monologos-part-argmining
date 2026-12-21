# SPDX-License-Identifier: Apache-2.0
"""Data layout of the post-mortem scripts (README.md, "Data layout").

The data root is ./data next to this file, or the folder named by the environment variable PART_PM_DATA. Outputs that a
script writes for another script (the literal key, the strict reader's answers, residual tables) go to ./out, or to
PART_PM_OUT.
"""

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = Path(os.environ.get("PART_PM_DATA") or HERE / "data")
OUT = Path(os.environ.get("PART_PM_OUT") or HERE / "out")

GOLD = DATA / "gold"  # the official answers: part_test_set_{1,2,3}_1k.jsonl of michiel/argpart at commit 7bb3138
TEST = DATA / "test"  # the organiser test inputs (id, binary_prompt, multi_label_prompt), one or more .jsonl files
TRAIN = DATA / "train" / "train.jsonl"  # the organiser training data (michiel/argpart, data/train.jsonl)
LEADERBOARD = DATA / "leaderboard.json"  # the published leaderboard, https://argpart.github.io/leaderboard.json

RUNS = DATA / "runs"  # the submitted runs and run 2's trace
RUN1 = RUNS / "monologos_1.jsonl"
RUN2 = RUNS / "monologos_2.jsonl"
RUN2_TRACE = RUNS / "monologos_2.trace.jsonl"
PRERELEASE_R1 = RUNS / "prerelease_R1.jsonl"  # pre-release pipeline under policy R1: compliant, never sent

RERUNS = DATA / "reruns"  # post-deadline reruns of set 3
R1_SET3 = RERUNS / "run3code_R1_set3.jsonl"  # run-3 code, policy R1
R1_SET3_TRACE = RERUNS / "run3code_R1_set3.trace.jsonl"
R1_SET3_STATUS = RERUNS / "run3code_R1_set3.status.jsonl"  # per-item seconds and peak memory
LADDERFIX_SET3 = RERUNS / "ladderfixes_LIT_set3.jsonl"  # run-3 code with the dropped ladder fixes, policy LIT
LADDERFIX_SET3_STATUS = RERUNS / "ladderfixes_LIT_set3.status.jsonl"

ABLATION = DATA / "ablation"  # the heuristic ablation of the release code (release code with ablation-switches.patch)
LADDER = ABLATION / "ladder.jsonl"  # ladder sample: 1,260 generated puzzles, L0-L6, 180 each, with labelled edges
TEST23 = ABLATION / "test23.jsonl"  # input of the ablation runs: test sets 2-3 (2,000 items)
ABL_TEST23 = ABLATION / "test23"  # ARM-POLICY.jsonl and ARM-POLICY.trace.jsonl on test sets 2-3
ABL_LADDER = ABLATION / "ladder"  # ARM-POLICY.jsonl and ARM-POLICY.trace.jsonl on the ladder sample
GATE_LADDER = ABLATION / "gate-ladder-LIT.jsonl"  # the release gate's LIT predictions on the ladder sample


def lines(p):
    """The lines of a text file, read lazily; the file is closed when they are exhausted."""
    with open(p) as f:
        yield from f


def jsonl(p):
    """The rows of a JSON-lines file, read lazily."""
    return map(json.loads, lines(p))


def load_jsonl(p):
    """{id: row} of a JSON-lines file."""
    return {d["id"]: d for d in jsonl(p)}


def test_files():
    return sorted(TEST.glob("*.jsonl"))


def gold_files():
    return sorted(GOLD.glob("part_test_set_*_1k.jsonl"))


def load_test():
    """{id: item} over all test input files."""
    out = {}
    for p in test_files():
        out.update(load_jsonl(p))
    return out


def load_key():
    """{id: row} of the official answers (binary, multi_label) over the three gold files."""
    out = {}
    for p in gold_files():
        out.update(load_jsonl(p))
    return out


def add_system(path):
    """Put the system's source tree (a checkout of the system repository) on the import path."""
    src = Path(path) / "src"
    if not (src / "monologos").is_dir():
        sys.exit(f"--system {path}: no src/monologos there (give a checkout of the system repository)")
    sys.path.insert(0, str(src))
