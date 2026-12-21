# SPDX-License-Identifier: Apache-2.0
"""Ablation table (post-deadline, built with knowledge of the test): each arm's LIT and R1 answers scored on test sets
2 and 3 against the official answers (binary macro-F1, multi-label exact) and on the ladder sample against gold derived
from each row's labelled edges under the same policy (multi exact per level L0-L6). An output that is missing prints as
a dash.

    python score_abl.py --system PATH [ARM ...]      (PATH: system checkout at the ablation commit)"""

import argparse
import sys
from collections import defaultdict

import paths
from score import load, scores

ap = argparse.ArgumentParser()
ap.add_argument("arms", nargs="*")
ap.add_argument("--system", required=True, help="checkout of the system repository (its src/ is imported)")
args = ap.parse_args()
ARMS = args.arms or ["base", "rulelist", "nojoin", "nogarble", "slotnames", "rulewords", "all", "rulewords-nocache"]
paths.add_system(args.system)
from monologos import generator  # noqa: E402

key = paths.load_key()
ladder = load(paths.LADDER)
gold = {pol: {i: generator.derived_gold(r, pol) for i, r in ladder.items()} for pol in ("LIT", "R1")}
print(
    "| arm | policy | set 2 F1 | set 2 exact | set 3 F1 | set 3 exact | " + " | ".join(f"L{k}" for k in range(7)) + " |"
)
print("|---|---|" + "---:|" * 11)
for arm in ARMS:
    for pol in ("LIT", "R1"):
        row = [arm, pol]
        f = paths.ABL_TEST23 / f"{arm}-{pol}.jsonl"
        if f.is_file():
            pred = load(f)
            for s in ("test2", "test3"):
                ids = sorted(i for i in key if f"-{s}-" in i)
                f1, _, ex, _ = scores(pred, key, ids)
                row += [f"{f1:.3f}", f"{ex:.3f}"]
        else:
            row += ["–"] * 4
        f = paths.ABL_LADDER / f"{arm}-{pol}.jsonl"
        if f.is_file():
            pred = load(f)
            lv = defaultdict(list)
            for i, r in ladder.items():
                g = gold[pol][i]
                if g is None:
                    continue
                if i not in pred:  # a missing answer is wrong
                    lv[r["level"]].append(False)
                    continue
                ok = sorted(x.casefold() for x in pred[i]["multi_label"]) == sorted(
                    x.casefold() for x in g["multi_label"]
                )
                lv[r["level"]].append(ok)
            missing = sum(1 for i in ladder if gold[pol][i] is not None and i not in pred)
            if missing:
                print(f"warning: {f.name} lacks {missing} ladder items, scored wrong", file=sys.stderr)
            row += [f"{sum(v) / len(v):.3f}" if (v := lv.get(k)) else "–" for k in range(7)]
        else:
            row += ["–"] * 7
        print("| " + " | ".join(row) + " |")
