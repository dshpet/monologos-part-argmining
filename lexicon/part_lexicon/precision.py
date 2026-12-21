# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Lexicon precision by large readers (a stand-in for an author-read sample until the author reads one): 400 exported sentences, 40 per top label (seed 2027), each read blind with the panel's ten-way
question; precision = share whose reader-majority label equals the exported top label (SINC and CRED count as one, as
in the panel), and attack/non-attack agreement under R1.

    python -m part_lexicon.precision sample --dir lexicon-run --parts 4   # precision/sample.jsonl, packet-<k>.md
    python -m part_lexicon.precision score --dir lexicon-run              # precision/reply-*.txt -> REPORT.md

The packets go to the readers by hand (the released sample was read by glm-5.3, kimi-k2.6 and qwen3.5-397b); each
reader's JSON reply is saved as precision/reply-<reader>[-part<k>].txt before `score`.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import gen2

HERE = Path("lexicon-run")  # the run folder holding lexicon.jsonl (--dir)
D = HERE / "precision"
LETTERS = "ABCDEFGHIJ"
LABS = list(gen2.DEFS)
R1 = gen2.POLICIES["R1"]


def sample(parts: int) -> None:
    rows = [json.loads(x) for x in (HERE / "lexicon.jsonl").open()]
    by = defaultdict(list)
    for r in rows:
        by[r["top"]].append(r)
    rng = random.Random(2027)
    pick = [x for lab in sorted(by) for x in rng.sample(by[lab], min(40, len(by[lab])))]
    rng.shuffle(pick)
    D.mkdir(exist_ok=True)
    items = [{"id": f"p{i:03d}", "sid": r.get("sid"), "family": r["family"], "top": r["top"],
              "text": r["sentence"].replace("{A}", "Kim").replace("{B}", "Lee")} for i, r in enumerate(pick)]
    (D / "sample.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    opts = "\n".join(f"{LETTERS[i]}. {gen2.DEFS[k].replace('{A}', 'Kim').replace('{B}', 'Lee')}" for i, k in enumerate(LABS))
    head = ("# Reading task\n\nEach item is a sentence from a list of what witnesses said in a court case. For each, "
            "choose the one description that fits what Kim says about Lee.\n\n" + opts +
            '\n\nAnswer with one JSON object only: {"<item id>": "<letter>", ...} covering every item.\n\n## Items\n')
    size = (len(items) + parts - 1) // parts
    for k in range(parts):
        body = "\n".join(f"- {x['id']}: {x['text']}" for x in items[k * size:(k + 1) * size])
        (D / f"packet-{k}.md").write_text(head + body + "\n")
    (D / "packet-all.md").write_text(head + "\n".join(f"- {x['id']}: {x['text']}" for x in items) + "\n")
    print(len(items), "items", Counter(x["top"] for x in items))


def score() -> None:
    items = {json.loads(x)["id"]: json.loads(x) for x in (D / "sample.jsonl").open()}
    readers = defaultdict(dict)
    for f in sorted(D.glob("reply-*.txt")):
        name = f.stem[len("reply-"):].rsplit("-part", 1)[0]
        for k, v in re.findall(r'"(p\d{3})"\s*:\s*"([A-J])"', f.read_text()):
            readers[name][k] = LABS[LETTERS.index(v)]
    same = lambda a, b: a == b or {a, b} <= {"SINC", "CRED"}  # noqa: E731
    out = ["# Lexicon precision by large readers", "",
           f"Sample: {len(items)} exported sentences, 40 per top label (seed 2027), read blind with the panel's ten-way "
           "question. Readers: " + ", ".join(f"{r} ({len(v)} items)" for r, v in readers.items()) + ".", "",
           "| reader | label agrees with export | R1 attack / non-attack agrees |", "|---|---|---|"]
    for r, v in readers.items():
        n = [i for i in items if i in v]
        a = sum(same(v[i], items[i]["top"]) for i in n)
        b = sum((v[i] in R1) == (items[i]["top"] in R1) for i in n)
        out.append(f"| {r} | {a}/{len(n)} = {a / max(1, len(n)):.2f} | {b}/{len(n)} = {b / max(1, len(n)):.2f} |")
    maj = {}
    for i in items:
        votes = [v[i] for v in readers.values() if i in v]
        if len(votes) >= 2:
            lab, c = Counter("SINC" if x in ("SINC", "CRED") else x for x in votes).most_common(1)[0]
            if c * 2 > len(votes):
                maj[i] = lab
    out += ["", f"Reader majority (at least two readers, strict majority) on {len(maj)} items.", "",
            "| exported top label | n | majority agrees | R1 agrees |", "|---|---|---|---|"]
    by = defaultdict(list)
    for i, m in maj.items():
        by[items[i]["top"]].append((same(m, items[i]["top"]), (m in R1) == (items[i]["top"] in R1)))
    for lab in LABS:
        if by[lab]:
            xs = by[lab]
            out.append(f"| {lab} | {len(xs)} | {sum(a for a, _ in xs) / len(xs):.2f} | {sum(b for _, b in xs) / len(xs):.2f} |")
    allx = [x for v in by.values() for x in v]
    out.append(f"| all | {len(allx)} | {sum(a for a, _ in allx) / max(1, len(allx)):.2f} | "
               f"{sum(b for _, b in allx) / max(1, len(allx)):.2f} |")
    fam = defaultdict(list)
    for i, m in maj.items():
        fam[items[i]["family"]].append((m in R1) == (items[i]["top"] in R1))
    out += ["", "R1 agreement by writer family: " + ", ".join(f"{f} {sum(x) / len(x):.2f} (n={len(x)})"
                                                             for f, x in sorted(fam.items()))]
    (D / "REPORT.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


def main() -> None:
    global HERE, D
    ap = argparse.ArgumentParser(prog="python -m part_lexicon.precision", description="blind re-reading sample")
    ap.add_argument("command", choices=("sample", "score"))
    ap.add_argument("--dir", type=Path, default=HERE, help="lexicon working folder")
    ap.add_argument("--parts", type=int, default=4, help="reader parts (sample)")
    a = ap.parse_args()
    HERE, D = a.dir, a.dir / "precision"
    if a.command == "sample":
        sample(a.parts)
    else:
        score()


if __name__ == "__main__":
    main()
