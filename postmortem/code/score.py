# SPDX-License-Identifier: Apache-2.0
"""Score PART prediction files against a key, per test set, as the leaderboard does.

Prints per set: binary macro-F1 / binary accuracy / multi-label exact match / multi-label mean F1.

    python score.py PRED.jsonl ...                 (key: the official answers in data/gold/)
    python score.py --key KEY.jsonl PRED.jsonl ... (another key, e.g. the literal key written by solve.py)"""

import argparse
import sys

import paths
from sklearn.metrics import f1_score


def load(p):
    return {d["id"]: d for d in paths.jsonl(p)}


def scores(pred, key, ids):
    yb = [key[i]["binary"] for i in ids]
    pb = [pred.get(i, {}).get("binary", "MISSING") for i in ids]
    f1 = f1_score(yb, pb, labels=["yes", "no"], average="macro")
    acc = sum(a == b for a, b in zip(yb, pb)) / len(ids)
    ex = 0
    mf = 0.0
    for i in ids:
        g = set(key[i]["multi_label"])
        if not isinstance(pred.get(i, {}).get("multi_label"), list):
            continue  # a missing answer is wrong, even where the gold list is empty
        p = set(pred[i]["multi_label"])
        ex += g == p
        if not g and not p:
            mf += 1
        else:
            tp = len(g & p)
            mf += 2 * tp / (len(g) + len(p))
    return f1, acc, ex / len(ids), mf / len(ids)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--key", help="key file (default: the official answers, data/gold/)")
    a = ap.parse_args()
    key = load(a.key) if a.key else paths.load_key()
    for p in a.preds:
        pred = load(p)
        out = []
        for s in ("test1", "test2", "test3"):
            ids = sorted(i for i in key if f"-{s}-" in i)
            missing = sum(i not in pred for i in ids)
            if missing == len(ids):  # a set the file does not cover
                continue
            if missing:
                print(f"{p}: no answer for {missing} of {len(ids)} items of set {s[-1]}, scored wrong", file=sys.stderr)
            out.append(s[-1] + ":" + "/".join(f"{x:.3f}" for x in scores(pred, key, ids)))
        print(f"{p.split('/')[-1][:40]:40} " + ("  ".join(out) or "no item of the key answered"))
