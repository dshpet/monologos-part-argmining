# SPDX-License-Identifier: Apache-2.0
"""Strict reader for the released PART test format, solved exactly; a second, independent answer beside the pipeline.

The released test (3 x 1,000 items, 7 Dec 2026) uses two line frames only:
    Witness A says that CONTENT            "CONTENT", says witness A
and a header rule "... unless there is believable testimony that they are P1, P2 or P3". A line whose CONTENT is
"B is P" is an attack A -> B when P is an attack phrase; any other CONTENT is a statement. "Witness A says they trust B"
is read and counted (it attacks no one). The grounded extension answers both questions: binary yes iff a believed
witness states the question's claim; multi-label = believed witnesses.

Attack phrases: `literal` = the item's own header phrases; `lexicon` = every header phrase of the input file and of
the organiser training data (the property names the organisers use for unbelievability anywhere).
An item with a line outside the frames is marked `strict_ok: false`; its answer must come from elsewhere.

    python strict.py [TEST.jsonl ...] --attacks literal|lexicon --out OUT.jsonl [--train TRAIN.jsonl]

TEST defaults to the files in data/test/ and TRAIN to data/train/train.jsonl (paths.py); several test files are read
as one input.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import paths

TRAIN = paths.TRAIN
HEADER = re.compile(r"testimony that they are (.*?)\. Now consider")
QUOTED = re.compile(r'"(.*)",? says (?:[Ww]itness )?(.+)')
PLAIN = re.compile(r"(?:[Ww]itness )?(.+?) says that (.*)")
TRUST = re.compile(r"(?:[Ww]itness )?(.+?) says they trust (.+)")
CLAIM = re.compile(r"^(?:can we believe that|can it be believed that)\s+", re.IGNORECASE)


def header_phrases(prompt: str) -> list[str]:
    m = HEADER.search(prompt.replace("\n", " "))
    if not m:
        return []
    return [w.strip() for w in re.split(r",\s*|\s+or\s+", m.group(1)) if w.strip()]


def norm(s: str) -> str:
    return re.sub(r"[\s.]+$", "", s).strip().lower()


def parse(prompt: str, phrases: set[str]) -> dict:
    if "following facts:" not in prompt:
        raise ValueError("prompt has no 'following facts:' line")
    body = prompt.split("following facts:", 1)[1].split("Final question", 1)[0]
    q = re.search(r"Final question: (.*?)\?", prompt.replace("\n", " "))
    attacks: list[tuple[str, str]] = []
    statements: list[tuple[str, str]] = []
    trust: list[tuple[str, str]] = []
    witnesses: set[str] = set()
    bad: list[str] = []
    by_len = sorted(phrases, key=len, reverse=True)
    for line in (x.strip() for x in body.split("\n")):
        if not line:
            continue
        if m := TRUST.fullmatch(line):
            witnesses.add(m.group(1))
            trust.append((m.group(1), m.group(2)))
            continue
        m = QUOTED.fullmatch(line)
        if m:
            content, speaker = m.group(1), m.group(2)
        elif m := PLAIN.fullmatch(line):
            speaker, content = m.group(1), m.group(2)
        else:
            bad.append(line)
            continue
        witnesses.add(speaker)
        target = None
        for p in by_len:
            if t := re.fullmatch(rf"(.+?) is {re.escape(p)}\.?", content):
                target = t.group(1)
                break
        if target is not None:
            attacks.append((speaker, target))
        else:
            statements.append((speaker, content))
    claim = CLAIM.sub("", q.group(1)) if q else ""
    return {
        "attacks": attacks,
        "statements": statements,
        "trust": trust,
        "witnesses": witnesses,
        "bad": bad,
        "claim": claim,
    }


def grounded(nodes: set[str], attacks: list[tuple[str, str]]) -> set[str]:
    attackers: dict[str, set[str]] = {n: set() for n in nodes}
    for a, b in attacks:
        attackers.setdefault(b, set()).add(a)
        attackers.setdefault(a, set())
    inn: set[str] = set()
    out: set[str] = set()
    changed = True
    while changed:
        changed = False
        for n, ats in attackers.items():
            if n in inn or n in out:
                continue
            if ats <= out:
                inn.add(n)
                changed = True
            elif ats & inn:
                out.add(n)
                changed = True
    return inn


def solve(prompt: str, phrases: set[str]) -> dict:
    p = parse(prompt, phrases)
    believed = grounded(p["witnesses"], p["attacks"])
    hits = [s for s, c in p["statements"] if norm(c) == norm(p["claim"])]
    return {
        "binary": "yes" if any(s in believed for s in hits) else "no",
        "multi_label": sorted(believed & p["witnesses"]),
        "strict_ok": not p["bad"] and bool(hits),
        "n_attacks": len(p["attacks"]),
        "n_bad": len(p["bad"]),
        "claim_hits": len(hits),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path, nargs="*")
    ap.add_argument("--attacks", choices=["literal", "lexicon"], required=True)
    ap.add_argument("--train", type=Path, default=TRAIN)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    data = a.data or paths.test_files()
    rows = [json.loads(x) for d in data for x in d.read_text().split("\n") if x.strip()]
    lex: set[str] = set()
    if a.attacks == "lexicon":
        for f in (*data, a.train):
            for x in f.read_text().split("\n"):
                if x.strip():
                    lex |= set(header_phrases(json.loads(x)["binary_prompt"]))
    with a.out.open("w") as f:
        for r in rows:
            own = set(header_phrases(r["binary_prompt"]))
            res = solve(r["binary_prompt"], own | lex)
            f.write(json.dumps({"id": r["id"], **res}, ensure_ascii=False) + "\n")
    ok = sum(1 for _ in a.out.read_text().split("\n") if '"strict_ok": true' in _)
    print(f"{len(rows)} items, strict_ok {ok}, lexicon {len(lex)} phrases -> {a.out}")


if __name__ == "__main__":
    main()
