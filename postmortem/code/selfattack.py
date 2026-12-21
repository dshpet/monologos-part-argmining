# SPDX-License-Identifier: Apache-2.0
"""Where did the predicted self-attack edges come from? (ANALYSES section 10)

For each predicted edge s->s in the base arm's LIT traces, the sentence that emitted it (speaker s, pair s with
p_attack above 0.5) is classified by its original line (the trace's `line`, before placeholder names are substituted):
  stated   the line's own organiser frame names s as both speaker and target ("Witness X says that X is ...")
  frame    the line has an organiser frame naming someone else: the self-attack was invented by the reader
  noframe  no organiser frame (generated free wording); on the ladder, checked against the row's labelled edges
The organisers state that the graphs are acyclic, so every self-attack on test sets 2-3 is an error.

    python selfattack.py        (reads data/ablation/{test23,ladder}/base-LIT.trace.jsonl and data/ablation/ladder.jsonl)"""

import ast
import collections
import re

import paths

FRAMES = [
    re.compile(r"^\s*Witness (?P<s>.+?) says that (?P<t>.+?) (?:is|are|was) "),
    re.compile(r'^\s*"(?P<t>.+?) (?:is|are|was) .*",\s*says witness (?P<s>.+?)\s*$'),
]


def frame(text: str) -> tuple[str, str] | None:
    for f in FRAMES:
        m = f.search(text)
        if m:
            return m["s"].strip(), m["t"].strip()
    return None


def classify(trace_path, gold_edges=None):
    counts, items = collections.Counter(), set()
    for r in paths.jsonl(trace_path):
        for task in ("binary", "multi"):
            tr = r.get(task) or {}
            for s, t in tr.get("attacks") or []:
                if s != t:
                    continue
                sents = [
                    x
                    for x in tr.get("sentences", [])
                    if x.get("speaker") == s and float(((x.get("pairs") or {}).get(s) or {}).get("p_attack", 0)) > 0.5
                ]
                frames = [frame(x["line"]) for x in sents]
                if any(f and f == (s, s) for f in frames):
                    kind = "stated"
                elif any(frames):
                    kind = "frame"
                else:
                    kind = "noframe"
                if gold_edges is not None:
                    kind += " (labelled)" if (s, s) in gold_edges.get(r["id"], set()) else " (not labelled)"
                counts[(task, kind)] += 1
                items.add(r["id"])
    return counts, items


def ladder_edges():
    out = {}
    for r in paths.jsonl(paths.LADDER):
        e = r["edges"] if isinstance(r["edges"], list) else ast.literal_eval(r["edges"])
        out[r["id"]] = {(a, b) for a, b, *_ in e}
    return out


if __name__ == "__main__":
    gold = ladder_edges()
    for name, path, g in (
        ("test sets 2-3", paths.ABL_TEST23 / "base-LIT.trace.jsonl", None),
        ("ladder sample", paths.ABL_LADDER / "base-LIT.trace.jsonl", gold),
    ):
        counts, items = classify(path, g)
        print(f"{name}: items with a predicted self-attack {len(items)}")
        for k, v in sorted(counts.items()):
            print(f"  {k[0]:6s} {k[1]:22s} {v}")
    print("labelled self-attack edges in the ladder sample:", sum(a == b for v in gold.values() for a, b in v))
