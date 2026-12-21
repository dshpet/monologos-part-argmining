# SPDX-License-Identifier: Apache-2.0
"""Post-deadline: what each ablation output changes against the base arm under the same policy (for the policy curve:
against base R1), item by item on test sets 2-3 against the official answers. An item is right when both its binary
answer and its multi-label set match the key. Per set: items fixed and broken; for set 3, net change per block of 200.

    python arm_diff.py [DIR]       (DIR: the ablation outputs on test sets 2-3, default data/ablation/test23/)"""

import sys
from pathlib import Path

import paths
from score import load, scores

key = paths.load_key()
O = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.ABL_TEST23
right = lambda p, i: (
    i in p and p[i]["binary"] == key[i]["binary"] and set(p[i]["multi_label"]) == set(key[i]["multi_label"])
)
block = lambda i: (int(i.rsplit("-", 1)[1]) - 1) // 200
CURVE = ("P0", "R2", "R3", "R1+CONTRA+WEAK")
print(
    "| output | vs | set 2 F1 / exact | set 3 F1 / exact | set 2 fixed / broken | set 3 fixed / broken | set 3 net by block 1–5 |"
)
print("|---|---|---|---|---|---|---|")
for f in sorted(O.glob("*.jsonl")):
    if f.name.endswith((".trace.jsonl", ".failed.jsonl")) or f.stem.startswith("base-") and f.stem[5:] in ("LIT", "R1"):
        continue
    arm, pol = (
        f.stem.split("-", 1)
        if not f.stem.startswith("rulewords-nocache")
        else ("rulewords-nocache", f.stem.split("-")[-1])
    )
    ref = "R1" if pol in CURVE else pol
    base, pred = load(O / f"base-{ref}.jsonl"), load(f)
    row = [f.stem, f"base-{ref}"]
    for s in ("test2", "test3"):
        ids = sorted(i for i in key if f"-{s}-" in i)
        f1, _, ex, _ = scores(pred, key, ids)
        row.append(f"{f1:.3f} / {ex:.3f}")
    for s in ("test2", "test3"):
        ids = [i for i in key if f"-{s}-" in i]
        fx = [i for i in ids if right(pred, i) and not right(base, i)]
        br = [i for i in ids if right(base, i) and not right(pred, i)]
        row.append(f"{len(fx)} / {len(br)}")
    ids = [i for i in key if "-test3-" in i]
    net = [sum(right(pred, i) - right(base, i) for i in ids if block(i) == b) for b in range(5)]
    row.append(" ".join(f"{n:+d}" for n in net))
    print("| " + " | ".join(row) + " |")
