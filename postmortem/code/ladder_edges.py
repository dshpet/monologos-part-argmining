# SPDX-License-Identifier: Apache-2.0
"""Post-deadline: which edges the release code misses or adds on the ladder sample, by the gold edge's relation kind,
level and policy. A missed edge is a gold attack under the policy that the decoded graph lacks; an added edge is a
decoded attack that is no gold attack under the policy, labelled by the relation the row gives that pair (NONE if
the pair has no relation). Items whose read failed (fallback answer) count as having no edges. Also: what share of each level's wrong answers has an edge error at all.

    python ladder_edges.py --system PATH [ARM]       (PATH: system checkout at the ablation commit; default arm base)"""

import argparse
from collections import Counter, defaultdict

import paths

ap = argparse.ArgumentParser()
ap.add_argument("arm", nargs="?", default="base")
ap.add_argument("--system", required=True, help="checkout of the system repository (its src/ is imported)")
args = ap.parse_args()
arm = args.arm
paths.add_system(args.system)
from monologos import generator  # noqa: E402

rows = {d["id"]: d for d in paths.jsonl(paths.LADDER)}
fold = lambda s: s.casefold()
for pol in ("LIT", "R1"):
    kinds = generator.RUN_POLICIES[pol]
    trace = {
        d["id"]: (d.get("multi") or {}).get("graph") or d.get("multi")
        for d in paths.jsonl(paths.ABL_LADDER / f"{arm}-{pol}.trace.jsonl")
    }
    pred = {d["id"]: d for d in paths.jsonl(paths.ABL_LADDER / f"{arm}-{pol}.jsonl")}
    miss, add, gold_n = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
    wrong, wrong_edge = Counter(), Counter()
    for i, r in rows.items():
        L = r["level"]
        g = generator.derived_gold(r, pol)
        rel = {(fold(a), fold(b)): k for a, b, k in r["edges"]}
        gold = {e for e, k in rel.items() if k in kinds}
        for e, k in rel.items():  # noqa: B007
            if k in kinds:
                gold_n[L][k] += 1
        got = {(fold(a), fold(b)) for a, b in (trace.get(i) or {}).get("attacks", [])}
        for e in gold - got:
            miss[L][rel[e]] += 1
        for e in got - gold:
            add[L][rel.get(e, "NONE")] += 1
        if sorted(map(fold, pred[i]["multi_label"])) != sorted(map(fold, g["multi_label"])):
            wrong[L] += 1
            wrong_edge[L] += bool(gold ^ got)
    print(f"## {arm} {pol}: policy {sorted(kinds)}")
    for L in range(7):
        m = ", ".join(f"{k} {n}/{gold_n[L][k]}" for k, n in miss[L].most_common())
        a = ", ".join(f"{k} {n}" for k, n in add[L].most_common())
        print(f"L{L}: wrong {wrong[L]}/180 (edge error in {wrong_edge[L]}); missed: {m or '-'}; added: {a or '-'}")
