"""Data hygiene scan of generated PART sets: one detector per known class of data defect, counted over every
statement. A blocking check must count 0 in a training set; a review check lists its hits for reading (its patterns
over-match on purpose).

    python -m monologos.ladder.hygiene SET.jsonl [SET2.jsonl ...] [--md OUT.md] [--examples 5]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

ATTACK = {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA", "WEAK"}


@dataclass(frozen=True)
class Check:
    id: str
    what: str
    blocking: bool
    rx: re.Pattern | None = None
    labels: frozenset[str] = frozenset()  # only statements with these labels (empty: all)
    field: str = "text"  # "text" or "template"


CHECKS = [
    Check("slot", "an unfilled slot ({A}, {B}, ...) in the text", True, re.compile(r"\{[A-Z]\}")),
    Check("escape", "JSON escape debris (\\\" or \\')", True, re.compile(r"\\[\"']")),
    Check(
        "chat",
        "chat-template or reasoning debris",
        True,
        re.compile(r"<\|[a-z_]+\|>|\bWe need to (?:produce|write|generate)\b|\bassistant<", re.I),
    ),
    Check(
        "prompt",
        "writer-prompt wording",
        True,
        re.compile(
            r"\bthe expression (?:applies|does not apply|doesn't apply|fits|does not fit)\b|\bSure, here\b|\bhere are (?:some|the|\d+)\b|\btestimony sentences\b|"
            r"\bsentence \d+\b|\(\s*(?:Plan|Step|Note|TODO|Draft)\s*:?\s*\d*\s*\)",
            re.I,
        ),
    ),  # "(Plan: 7)"
    Check("garbage", "runs of dots or ellipses, or under half letters", True, re.compile(r"(?:[.…]\s*){6,}")),
    Check("x_is", "a literal 'x is' idiom", True, re.compile(r"(?<![\w'’-])[xX] is\b")),
    Check(
        "wrapped",
        "a template wrapped whole in quotation marks",
        True,
        re.compile(r"^[\"“]\{A\}.*[\"”]$"),
        field="template",
    ),
    Check(
        "frame_on_speaker",
        "a speakerless frame around a template that starts with the speaker",
        True,
        re.compile(
            r"^(?:The|A|One|Another) witness\b[^{]*\bthat \{A\}(?! (?:\w+ )?"
            r"(?:testified|said|stated|claimed|declared|asserted|insisted|told|noted|explained|maintained|"
            r"swore|admitted|denied|argued|alleged|reported|affirmed|contended|recounted|attested|submits|"
            r"submitted|called to testify)\b)"
        ),
        field="template",
    ),
    Check(
        "hedged_attack",
        "an attack label on a hedged or questioning line",
        False,
        re.compile(
            r"\b(?:might|perhaps|possibly|wonder(?:s|ed)?|whether|seems?|seemed|maybe|probably|"
            r"suspects?|suspected)\b|\?\s*['\"”’]?\s*$",
            re.I,
        ),
        labels=frozenset(ATTACK),
    ),
    Check(
        "irony",
        "irony or sarcasm cues on an attack line",
        False,
        re.compile(
            r"\bhow (?:generous|kind|convenient|nice)\b|\boh,? (?:sure|certainly|yes)\b|"
            r"\b(?:irony|ironically|sarcas\w+)\b",
            re.I,
        ),
        labels=frozenset(ATTACK),
    ),
    Check("markup", "markdown emphasis in the text", False, re.compile(r"(?<!\w)\*\w[^*]*\*")),
]
BY_ID = {c.id: c for c in CHECKS}


def letters_share(s: str) -> float:
    return sum(c.isalpha() for c in s) / max(1, len(s))


def statement_hits(st: dict) -> list[str]:
    """The ids of the checks a statement fails."""
    out = []
    for c in CHECKS:
        if c.labels and st.get("label") not in c.labels:
            continue
        s = st.get(c.field) or ""
        if c.rx is not None and c.rx.search(s):
            out.append(c.id)
        elif c.id == "garbage" and len(st.get("text", "")) >= 20 and letters_share(st["text"]) < 0.5:
            out.append(c.id)
    return out


def row_hits(r: dict) -> list[tuple[str, str]]:
    """(check id, evidence) for the row-level checks: two different people whose names fold to one."""
    from monologos import identity, people

    names = {n for st in r.get("statements", []) for n in [st.get("speaker"), *st.get("targets", [])] if n}
    by: dict[str, set[str]] = defaultdict(set)
    cores: dict[str, set[str]] = defaultdict(set)  # "Sister Velásco" / "Nurse Vélasco": twins under titles
    for n in names:
        by[identity.fold(n)].add(n)
        cores[identity.fold(people.core(n))].add(n)
    out = {" / ".join(sorted(v)) for v in by.values() if len(v) > 1}
    out |= {" / ".join(sorted(v)) for v in cores.values() if len({people.core(x) for x in v}) > 1}
    return [("name_twins", e) for e in sorted(out)]


BY_ID["name_twins"] = Check("name_twins", "two people whose names differ only by accents or case", True)


def scan(paths: list[str], k: int) -> dict:
    out: dict = {}
    for p in paths:
        n_st, n_rows = 0, 0
        cnt: Counter = Counter()
        ex: dict[str, list[str]] = defaultdict(list)
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            n_rows += 1
            for st in r.get("statements", []):
                n_st += 1
                for cid in statement_hits(st):
                    cnt[cid] += 1
                    if len(ex[cid]) < k:
                        ex[cid].append(f"{r['id']} [{st.get('label')}] {st.get('text', '')[:150]}")
            for cid, ev in row_hits(r):
                cnt[cid] += 1
                if len(ex[cid]) < k:
                    ex[cid].append(f"{r['id']}: {ev}")
        out[p] = {"rows": n_rows, "statements": n_st, "counts": dict(cnt), "examples": dict(ex)}
    return out


def report(res: dict) -> tuple[str, bool]:
    ids = [c.id for c in CHECKS] + ["name_twins"]
    lines = [
        "# Data hygiene",
        "",
        "Statements failing each check (row-level for name_twins); **bold** = blocking check above 0.",
        "",
        "| set | rows | statements | " + " | ".join(ids) + " |",
        "|---|---|---|" + "---|" * len(ids),
    ]
    bad = False
    for p, r in res.items():
        cells = []
        for i in ids:
            v = r["counts"].get(i, 0)
            blocking = BY_ID[i].blocking and v > 0
            bad |= blocking
            cells.append(f"**{v}**" if blocking else str(v))
        lines.append(
            f"| {Path(p).parent.name}/{Path(p).name} | {r['rows']} | {r['statements']} | " + " | ".join(cells) + " |"
        )
    lines += ["", "## Checks", ""] + [
        f"- `{BY_ID[i].id}` ({'blocking' if BY_ID[i].blocking else 'review'}): {BY_ID[i].what}" for i in ids
    ]
    lines += ["", "## Examples", ""]
    for p, r in res.items():
        for i, xs in r["examples"].items():
            lines += [f"- {Path(p).name} `{i}`: " + " | ".join(xs)]
    return "\n".join(lines) + "\n", bad


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--md")
    ap.add_argument("--examples", type=int, default=5)
    a = ap.parse_args()
    md, bad = report(scan(a.sets, a.examples))
    if a.md:
        Path(a.md).write_text(md, encoding="utf-8")
    print(md.split("## Checks")[0])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
