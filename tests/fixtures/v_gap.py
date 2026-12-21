"""The tagger-vs-gold-tags error census.

Per ladder set with a multi gap >= 0.05 (model-free = the same parser with gold pair labels,
ladder/scores/v3-oracle-pairs; tagger = the shipped tagger's own LIT decode, ladder/gpu/cont-s7/final),
every wrong multi/binary item is read against gold and each error is put in one class:

- pair labels: `miss:<TAGGER LABEL>` a gold PRED edge (a, b) the tagger's decode has no edge for, with the
  tagger's own label for that pair on the gold statement's line; `miss:noline` the parser decoded no line for
  the statement; `miss:nopair` the line has no scored pair for the target. `extra:tense` / `extra:nested` /
  `extra:other` / `extra:unattributed` a decode edge gold LIT does not have, by what the line reads as
  (a past/future copula on the rule's word; a speech verb between the frame and the clause; else other;
  no line found at all).
- `speaker`: a decoded line whose speaker differs from the gold statement's speaker (same text).
- `claim-miss` / `claim-extra` / `question`: a wrong binary by its claimers (a gold claimer missing / a decode
  claimer not in gold / claimers equal but the answer still wrong), question-form items counted as `question`.
- `solver`: the decode's edges equal gold's PRED edges but the multi answer still differs.

Usage: python tests/fixtures/v_gap.py > gap.tsv (from the repository root).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent  # this script's folder (it was written beside a copy of an earlier parser tree)
sys.path.insert(0, str(HERE))
from monologos import assertion_gate  # noqa: E402 -- select this folder's parser tree first
from monologos import people  # noqa: E402

RUN2 = HERE.parent
LAD = RUN2 / "ladder"
GPU = LAD / "gpu/cont-s7/final"
THR = 0.5

SPEECH2 = re.compile(  # a speech verb inside the line (the frame's own verb included)
    r"(?i)\b(?:told|tells|tell|say|says|said|stated|states|reported|reports|claimed|claims|alleged|alleges|"
    r"mentioned|mentions|insisted|insists|declared|declares|asserted|asserts|maintained|maintains|noted|"
    r"notes|remarked|remarks|whispered|whispers|wrote|writes|confided|swore|testified|testifies|revealed|"
    r"reveals|recounted|recounts|admitted|admits|suggested|suggests|argued|argues|contended|contends)\b"
)
PASTCOP = r"(?:was|were|will\s+be|would\s+be|had\s+been|has\s+been|have\s+been|used\s+to\s+be|be)"
PRES = r"(?:is|are|'s|’s)"


def load(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open()]


def bare(x) -> str:
    return people.untitled(str(x)).casefold()


def clauses(line: str, t: str, p: str) -> list[re.Match]:
    """`<target> <copula> <phrase>` matches for this line (text-level, p may double as a name)."""
    if not t or not p:
        return []
    pat = re.compile(
        r"(?<![a-z])" + re.escape(str(t)) + r"\s+" + PRES + r"\s+" + re.escape(str(p)) + r"(?![a-z])",
        re.IGNORECASE,
    )
    return list(pat.finditer(line))


def clause_at(line: str, t: str, p: str) -> int:
    m = clauses(line, t, p)
    return m[0].start() if m else -1


def extra_kind(line: str, t: str, P: str) -> str:
    """What an extra (tagger-added) edge's line reads as."""
    ps = [x.strip() for x in re.split(r"\s+(?:or|and|,)\s+", P or "", flags=re.IGNORECASE) if x.strip()]
    if any(
        re.search(
            r"(?<![a-z])" + re.escape(t) + r"\s+" + PASTCOP + r"\s+" + re.escape(p),
            line,
            re.IGNORECASE,
        )
        for p in ps
    ):
        return "tense"
    for unit in assertion_gate.units_of(line):
        hits = [h for h in (clause_at(unit, t, p) for p in ps) if h >= 0]
        if not hits:
            continue
        pos = min(hits)
        verbs = [v for v in SPEECH2.finditer(unit) if v.end() <= pos]
        if len(verbs) >= 2:
            return "nested"
    return "other"


def gold_lit(r: dict) -> dict | None:
    g = (r.get("gold") or {}).get("LIT")
    if g:
        return g
    if "binary" in r and "multi_label" in r:
        return {"binary": r["binary"], "multi_label": r["multi_label"]}
    return None


def main() -> None:
    sets = sorted(LAD.glob("sets/*/*.jsonl"))
    rows_out = []
    by_class: dict[str, Counter] = defaultdict(Counter)
    for sf in sets:
        cell, name = sf.relative_to(LAD / "sets").with_suffix("").parts
        tr_dir = GPU / cell / name
        if not (tr_dir / "trace.jsonl").exists():
            continue
        op_path = LAD / "scores/v3-oracle-pairs" / f"{cell}__{name}.score.json"
        op = json.loads(op_path.read_text()) if op_path.exists() else {}
        opm = op.get("multi_exact")
        rows = {r["id"]: r for r in load(sf)}
        preds = {p["id"]: p for p in load(tr_dir / "pred.jsonl")}
        traces = {t["id"]: t for t in load(tr_dir / "trace.jsonl")}
        n = multi_ok = bin_ok = 0
        kinds: Counter = Counter()
        for pid, r in rows.items():
            g, p, t = gold_lit(r), preds.get(pid), traces.get(pid)
            if g is None or p is None or t is None:
                continue
            n += 1
            gm, gb = {bare(x) for x in g["multi_label"]}, g["binary"]
            ok = {bare(x) for x in p.get("multi_label") or []} == gm
            bok = p.get("binary") == gb
            multi_ok += ok
            bin_ok += bok
            if not ok:
                kinds["multi_err"] += 1
            if not bok:
                kinds["bin_err"] += 1
            P = r.get("attack_word") or ""
            sents = t["multi"].get("sentences") or []
            live = {(bare(a), bare(b)) for a, b in t["multi"].get("attacks") or []}
            gold = {(bare(a), bare(b)) for a, b, lab in r.get("edges") or [] if lab == "PRED"}
            sent_of = {}  # gold statement text -> its decoded sentence
            for st in r.get("statements") or []:
                txt = (st.get("text") or "").strip().rstrip(".")
                same = [s for s in sents if (s.get("line") or "").strip().rstrip(".").rstrip() == txt]
                if same:
                    sent_of.setdefault(txt, same[0])
            # pair readings per sentence, for label attribution
            for st in r.get("statements") or []:
                a, tt = (
                    bare(st.get("speaker")),
                    [bare(x) for x in st.get("targets") or []],
                )
                if st.get("label") != "PRED" or (a, tt[0] if tt else "") in live:
                    continue
                txt = (st.get("text") or "").strip().rstrip(".")
                s = sent_of.get(txt)
                if s is None:
                    kinds["miss:noline"] += 1
                    continue
                pr = s.get("pairs") or {}
                hit = next((pr[x] for x in pr if bare(x) in tt), None)
                if hit is None:
                    kinds["miss:nopair"] += 1
                else:
                    kinds[f"miss:{hit.get('label')}"] += 1
            spairs = {}
            for s in sents:
                a = bare(s.get("speaker"))
                for tt, v in (s.get("pairs") or {}).items():
                    spairs.setdefault(
                        (a, bare(tt)),
                        (v.get("label"), v.get("p_attack", 0.0), s.get("line") or ""),
                    )
            for e in live - gold:
                lab, pa, ln = spairs.get(e, (None, None, ""))
                if lab == "PRED" and (pa or 0) > THR:
                    kinds["extra:" + extra_kind(ln or "", e[1], P)] += 1
                else:
                    kinds["extra:unattributed"] += 1
            for st in r.get("statements") or []:
                if st.get("label") != "PRED":
                    continue
                s = sent_of.get((st.get("text") or "").strip().rstrip("."))
                if s and bare(s.get("speaker")) != bare(st.get("speaker")):
                    kinds["speaker"] += 1
            if not bok:
                if r.get("about"):
                    kinds["question"] += 1
                else:
                    cl = {bare(x) for x in t["binary"].get("claimers") or []}
                    gcl = {bare(x) for x in r.get("claimers") or []}
                    if gcl - cl:
                        kinds["claim-miss"] += 1
                    if cl - gcl:
                        kinds["claim-extra"] += 1
                    if not (gcl - cl) and not (cl - gcl):
                        kinds["question"] += 1
            if not ok and not (live - gold) and not (gold - live):
                kinds["solver"] += 1
        tm = multi_ok / n if n else 0.0
        gap = (opm - tm) if opm is not None else None
        if gap is None or gap < 0.05:
            continue
        cols = {
            "set": f"{cell}/{name}",
            "n": n,
            "tagger_multi": round(tm, 3),
            "oracle_multi": opm,
            "gap": round(gap, 3),
        }
        cols.update(dict(sorted(kinds.items())))
        rows_out.append(cols)
        cls = (
            name.split("-")[1] if cell == "wild" else (re.sub(r"^u-(D\d+).*", r"\1", name) if cell == "unit" else cell)
        )
        by_class[cls].update(kinds)
        by_class[cls]["sets"] += 1
    keys: list[str] = []
    for r in rows_out:
        for k in r:
            if k not in keys:
                keys.append(k)
    print("\t".join(keys))
    for r in rows_out:
        print("\t".join(str(r.get(k, "")) for k in keys))
    print()
    ckeys = ["sets"] + [k for c in by_class.values() for k in c if k != "sets"]
    seen: list[str] = []
    for k in ckeys:
        if k not in seen:
            seen.append(k)
    print("class\t" + "\t".join(seen))
    for cls in sorted(by_class):
        c = by_class[cls]
        print(cls + "\t" + "\t".join(str(c.get(k, "")) for k in seen))


if __name__ == "__main__":
    main()
