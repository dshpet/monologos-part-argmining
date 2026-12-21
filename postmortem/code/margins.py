# SPDX-License-Identifier: Apache-2.0
"""Uncertainty of the set-3 scores (post-deadline): block-stratified bootstrap CIs for run 2 and the R1 rerun, the paired
gain.
--graph-groups resamples graphs instead of items: items n, n+200, n+400 and n+800 of set 3 render one graph, so they
are drawn together; items 601-800 are distinct graphs, drawn singly. 10,000 draws, seed 20261217.

    python margins.py [--graph-groups] [EXTRA_PRED.jsonl ...]"""

import sys
from pathlib import Path

import numpy as np
import paths


def arrays(P, K, ids):
    p = np.array([P.get(i, {}).get("binary") == "yes" for i in ids])
    ex = np.array(
        [isinstance(m := P.get(i, {}).get("multi_label"), list) and set(m) == set(K[i]["multi_label"]) for i in ids]
    )  # a missing answer is wrong, even where the gold list is empty
    return p, ex


def f1(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    tp = (w * (y & p)).sum()
    fp = (w * (~y & p)).sum()
    fn = (w * (y & ~p)).sum()
    tn = (w * (~y & ~p)).sum()
    f_yes = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 1.0
    f_no = 2 * tn / (2 * tn + fp + fn) if tn + fp + fn else 1.0
    return (f_yes + f_no) / 2


if __name__ == "__main__":
    L = paths.load_jsonl
    K = paths.load_key()
    RUNS = {"run 2 (LIT)": L(paths.RUN2), "run-3 code, R1": L(paths.R1_SET3)}
    GG = "--graph-groups" in sys.argv
    if len([a for a in sys.argv[1:] if a != "--graph-groups"]):
        RUNS.update({Path(p).stem: L(p) for p in sys.argv[1:] if p != "--graph-groups"})
    ids = sorted(i for i in K if "-test3-" in i)
    blk = np.array([(int(i[-4:]) - 1) // 200 for i in ids])
    y = np.array([K[i]["binary"] == "yes" for i in ids])
    rng = np.random.default_rng(20261217)
    B = 10000
    W = np.zeros((B, len(ids)))
    if GG:  # 200 sibling groups (blocks 1, 2, 3, 5) and 200 single graphs (block 4), each stratum resampled on its own
        pos = np.array([(int(i[-4:]) - 1) % 200 for i in ids])
        members = [np.where((pos == n) & (blk != 3))[0] for n in range(200)]
        singles = np.where(blk == 3)[0]
        for r in range(B):
            for g in rng.choice(200, 200):
                W[r, members[g]] += 1
            np.add.at(W[r], rng.choice(singles, len(singles)), 1)
    else:
        for b in range(5):  # resample 200 items within each block: the test is built in fixed blocks of 200
            idx = np.where(blk == b)[0]
            for r in range(B):
                np.add.at(W[r], rng.choice(idx, len(idx)), 1)
    res = {}
    for name, P in RUNS.items():
        p, ex = arrays(P, K, ids)
        bf = np.array([f1(y, p, W[r]) for r in range(B)])
        me = (W * ex).sum(1) / len(ids)
        res[name] = (p, ex, bf, me)
        print(
            f"{name:22} binary F1 {f1(y, p):.3f} [95% {np.percentile(bf, 2.5):.3f}, {np.percentile(bf, 97.5):.3f}]   "
            f"multi exact {ex.mean():.3f} [95% {np.percentile(me, 2.5):.3f}, {np.percentile(me, 97.5):.3f}]"
        )
    a, b = list(RUNS)[:2]
    d_bf = res[b][2] - res[a][2]
    d_me = res[b][3] - res[a][3]
    print(
        f"paired gain {b} - {a}: binary F1 {f1(y, res[b][0]) - f1(y, res[a][0]):+.3f} "
        f"[95% {np.percentile(d_bf, 2.5):+.3f}, {np.percentile(d_bf, 97.5):+.3f}]  "
        f"multi exact {res[b][1].mean() - res[a][1].mean():+.3f} "
        f"[95% {np.percentile(d_me, 2.5):+.3f}, {np.percentile(d_me, 97.5):+.3f}]"
    )
