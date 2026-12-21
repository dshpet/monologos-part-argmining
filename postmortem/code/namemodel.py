# SPDX-License-Identifier: Apache-2.0
"""Would a span model have found the test's hard witness names? (ANALYSES section 11)

The model is GLiNER2.5 (fastino/gliner2.5-multi-v1, 0.29B), the span model compared with the rules during development
and not used at run time. Witness slots of the organisers' frames in test sets 2-3 are sorted into three classes with
the system's own predicates (imported from the system release): a function word; a name the garble filter treats as
a slip of a frame word (`name_rules._ed1` against `GARBLED_OF`, four letters or more, after `LOOKALIKE`); a hyphenated
name ending in "-An"/"-A". Up to 150 slot occurrences per class are drawn at random (seed 0), plus 150 ordinary names
as a control. A slot counts as found when a returned person span covers the slot exactly (exact) or overlaps it
(overlap). Six non-name uses of the same words are a second control. Per-example predictions go to
out/namemodel.jsonl. Needs the gliner2 package and the model weights.

    python namemodel.py --system PATH        (PATH: checkout of the system repository; reads data/ablation/test23.jsonl)"""

import argparse
import collections
import json
import random
import re

import paths

FUNC = {
    "He",
    "She",
    "The",
    "A",
    "a",
    "An",
    "You",
    "Is",
    "My",
    "Okay",
    "It",
    "They",
    "We",
    "I",
    "Do",
    "This",
    "That",
    "In",
    "On",
    "To",
    "Of",
    "And",
    "Or",
    "But",
    "As",
    "At",
    "By",
    "If",
    "So",
    "No",
    "Yes",
}
FRAMES = [re.compile(r"^Witness (?P<n>.+?) says (?:that|they trust)"), re.compile(r"says witness (?P<n>.+?)\s*$")]
NONNAMES = [
    ("Do you think that Ania is a liar?", "Do"),
    ("He says that Ania is a liar", "He"),
    ("Is Ania a liar?", "Is"),
    ("The witness says that Ania is a liar", "The"),
    ("Okay, Ania is a liar", "Okay"),
    ("It is said that Ania lies", "said"),
]


def classify(name, nr):
    if name in FUNC:
        return "function word"
    w = name.lower().translate(nr.LOOKALIKE)
    if len(w) >= 4 and " " not in name and any(nr._ed1(w, f) for f in nr.GARBLED_OF) and w not in nr.GARBLED_OF:
        return "garble filter (slip of a frame word)"
    if re.search(r"-(?:An|A)$", name):
        return "ends in -An/-A"
    return None


def hits(res, start, end, thr):
    spans = [(x["start"], x["end"]) for x in res["entities"].get("person", []) if x.get("confidence", 1) >= thr]
    return any(a == start and b == end for a, b in spans), any(a < end and b > start for a, b in spans)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True, help="checkout of the system repository (its src/ is imported)")
    args = ap.parse_args()
    paths.add_system(args.system)
    from gliner2.auto import AutoExtractor

    from monologos import name_rules as nr

    occ, control = collections.defaultdict(list), []
    for row in paths.jsonl(paths.TEST23):
        for ln in row["multi_label_prompt"].splitlines():
            ln = ln.strip()
            for f in FRAMES:
                m = f.search(ln)
                if m:
                    n, a, b = m["n"].strip(), m.start("n"), m.start("n") + len(m["n"].strip())
                    k = classify(n, nr)
                    if k:
                        occ[k].append((ln, n, a, b))
                    elif re.fullmatch(r"[A-Z][a-zé]+", n):
                        control.append((ln, n, a, b))
                    break
    random.seed(0)
    sample = {k: random.sample(v, min(150, len(v))) for k, v in sorted(occ.items())}
    sample["control (ordinary name)"] = random.sample(control, 150)
    model = AutoExtractor.from_pretrained("fastino/gliner2.5-multi-v1")
    paths.OUT.mkdir(parents=True, exist_ok=True)
    with open(paths.OUT / "namemodel.jsonl", "w", encoding="utf-8") as out:
        for k, v in sample.items():
            res = model.batch_extract_entities(
                [x[0] for x in v], ["person"], threshold=0.3, include_spans=True, include_confidence=True
            )
            print(
                f"{k}: {len(occ.get(k, control))} slot occurrences, sample {len(v)} "
                f"({len({x[0] for x in v})} distinct lines, {len({x[1] for x in v})} distinct names)"
            )
            for thr in (0.5, 0.3):
                ex = ov = 0
                for r, (ln, n, a, b) in zip(res, v):  # noqa: B007
                    e, o = hits(r, a, b, thr)
                    ex += e
                    ov += o
                print(f"   threshold {thr}: exact {ex}/{len(v)}, overlap {ov}/{len(v)}")
            for r, (ln, n, a, b) in zip(res, v):
                out.write(
                    json.dumps(
                        {"class": k, "line": ln, "name": n, "span": [a, b], "persons": r["entities"].get("person", [])},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    res = model.batch_extract_entities(
        [x[0] for x in NONNAMES], ["person"], threshold=0.3, include_spans=True, include_confidence=True
    )
    for r, (ln, n) in zip(res, NONNAMES):
        i = ln.find(n)
        print(f"non-name {ln!r}: {n!r} overlapped by a person span at 0.3: {hits(r, i, i + len(n), 0.3)[1]}")
