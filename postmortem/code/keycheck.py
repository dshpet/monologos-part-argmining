# SPDX-License-Identifier: Apache-2.0
"""How well each candidate key reproduces the published scores of runs 1 and 2; alternative readings of the attack set.

Each key is built by the independent reader (solve.py) under one reading of which lie-phrases attack. Prints, per key,
how many of the 24 published numbers (4 metrics x 3 sets x 2 runs) it reproduces and how many items differ from the
any-phrase key.

    python keycheck.py [LEADERBOARD.json]      (default data/leaderboard.json)"""

import json
import sys
from pathlib import Path

import paths
import solve
from score import load, scores

T = list(paths.load_test().values())
train = paths.TRAIN
uni = solve.universe_phrases([*paths.test_files(), train])
trainuni = solve.universe_phrases([train])
# fmt: off
gib = {p for p in uni if p.isalpha() and p.islower() and len(p.split()) == 1 and p not in trainuni
       and p not in ("untruthful", "unbelievable", "deceptive", "mendacious", "deceitful", "untrustworthy", "dishonest",
                     "lying", "fabricating", "deceiving", "unreliable", "insincere")}
# fmt: on
print("universe", len(uni), "train phrases", len(trainuni), "gibberish-like", len(gib), sorted(gib)[:12])


def keyfrom(active_fn):
    out = {}
    for it in T:
        r = {}
        for k, pk in (("binary", "binary_prompt"), ("multi_label", "multi_label_prompt")):
            own, st, q = solve.parse_prompt(it[pk])
            att, spk, props = solve.build_graph(st, active_fn(own))
            nodes = spk | set(att)
            ext = solve.grounded_extension(att, nodes)
            if k == "binary":
                c = solve.BIN_Q_RE.match(q).group(1)
                r[k] = "yes" if props.get(c, set()) & ext else "no"
            else:
                r[k] = sorted(ext & spk)
        out[it["id"]] = r
    return out


keys = {
    "own": keyfrom(lambda own: own),
    "any": keyfrom(lambda own: uni),
    "own+train-words": keyfrom(lambda own: own | trainuni),
    "any-minus-gibberish-other": keyfrom(lambda own: own | (uni - gib)),
}
lb = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else paths.LEADERBOARD).read_text())
pub = {r["run"]: r["scores"] for r in lb["runs"] if r["team"] == "Monologos"}
runs = {1: load(paths.RUN1), 2: load(paths.RUN2)}
M = ["bin_macro_f1", "bin_acc", "ml_exact", "ml_mean_f1"]
for name, K in keys.items():
    hit = 0
    tot = 0
    worst = 0
    for rn, R in runs.items():
        for s in (1, 2, 3):
            ids = sorted(i for i in K if f"-test{s}-" in i)
            mine = scores(R, K, ids)
            for m, v in zip(M, mine):
                tot += 1
                d = abs(round(v, 3) - round(pub[rn][f"set{s}"][m], 3))
                hit += d < 0.0005
                worst = max(worst, d)
    diff = sum(K[i] != keys["any"][i] for i in K)
    print(
        f"{name:28} reproduces {hit}/{tot} published numbers, worst gap {worst:.3f}; items differing from 'any': {diff}"
    )
