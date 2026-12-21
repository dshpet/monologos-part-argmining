# SPDX-License-Identifier: Apache-2.0
"""Fidelity of the ablation runs: the base arm must reproduce the submitted run 2 on test sets 2-3 (LIT) and the release
gate's ladder predictions (LIT, commit 06ebef5); an arm run with and without the tagger cache must agree; and the base
arm's R1 decode of set 3 against the 17 Dec R1 rerun of the run-3 code measures run-to-run variation of the R1 answers.
A file that is missing prints as "missing".

    python fidelity.py"""

from pathlib import Path

import paths

L = lambda p: {d["id"]: d for d in paths.jsonl(p)} if Path(p).is_file() else None
same = lambda a, b, i: a[i]["binary"] == b[i]["binary"] and sorted(a[i]["multi_label"]) == sorted(b[i]["multi_label"])


def cmp(name, a, b, filt=lambda i: True):
    if a is None or b is None:
        print(f"{name}: missing")
        return
    ids = [i for i in a if filt(i) and i in b]
    d = [i for i in ids if not same(a, b, i)]
    lost = len([i for i in a if filt(i) and i not in b])  # items of the first file the second lacks
    print(
        f"{name}: {len(ids) - len(d)}/{len(ids)} identical"
        + (f"; differ e.g. {d[:5]}" if d else "")
        + (f"; {lost} missing from the second file" if lost else "")
    )


T23, LAD = paths.ABL_TEST23, paths.ABL_LADDER
cmp("base-LIT test23 vs submitted run 2", L(T23 / "base-LIT.jsonl"), L(paths.RUN2))
cmp("base-LIT ladder vs gate pred-06ebef5", L(LAD / "base-LIT.jsonl"), L(paths.GATE_LADDER))
for pol in ("LIT", "R1"):
    cmp(
        f"rulewords-{pol} cache vs nocache",
        L(T23 / f"rulewords-{pol}.jsonl"),
        L(T23 / f"rulewords-nocache-{pol}.jsonl"),
    )
cmp(
    "base-R1 set 3 vs R1 rerun (run-3 code, 17 Dec)",
    L(T23 / "base-R1.jsonl"),
    L(paths.R1_SET3),
    lambda i: "-test3-" in i,
)
