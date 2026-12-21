# SPDX-License-Identifier: Apache-2.0
"""How far a wrong witness list is from the official one (ANALYSES section 4, "Amplification"): names missing, names
wrongly added, and both together, over every wrong list of a run.

    python amplification.py [PRED.jsonl]        (default: the submitted run 2)"""

import statistics
import sys
from pathlib import Path

import paths


def differences(pred, key):
    """(names missing, names wrongly added) for each item of pred whose list is not exactly right."""
    out = []
    for i, row in key.items():
        if i not in pred:
            continue
        got = pred[i].get("multi_label")
        gold, got = set(row["multi_label"]), set(got) if isinstance(got, list) else None
        if got is None:  # no list: every name is missing
            out.append((len(gold), 0))
        elif gold != got:
            out.append((len(gold - got), len(got - gold)))
    return out


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else paths.RUN2
    diffs = differences(paths.load_jsonl(path), paths.load_key())
    print(f"{path.name}: {len(diffs)} wrong lists")
    for name, ns in (
        ("missing", [m for m, _ in diffs]),
        ("wrongly added", [a for _, a in diffs]),
        ("both", [m + a for m, a in diffs]),
    ):
        bins = [(">10", 11, 10**9), ("4-10", 4, 10), ("2-3", 2, 3), ("1", 1, 1), ("0", 0, 0)]
        counts = ", ".join(f"{label}: {sum(lo <= n <= hi for n in ns)}" for label, lo, hi in bins)
        print(f"  {name:13s} {counts}; median {statistics.median(ns):g}" if ns else f"  {name}: none")
