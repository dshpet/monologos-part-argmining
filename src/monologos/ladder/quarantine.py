"""Moves rows of a rendered set that fail rowcheck's row invariants or a blocking check of hygiene to
<sets>-quarantine/ (outside every glob of the sets), with their reasons; the set keeps the rest. Streams, so the 1-2 GB
combined sets fit; prints one JSON line per file (rows, kept, reasons).

    python -m monologos.ladder.quarantine --sets DIR [--wording DIR ...] FILE...
    ... --check FILE...    # count failing rows only (exit 1 if any): the after-quarantine check, same functions
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from monologos.ladder import (
    hygiene,
    rowcheck,
)

_CLASS: dict[str, dict[str, str]] | None = None
LADDER_ID = re.compile(r"^g3-([a-z0-9]+)-L\d")


def family_of(r: dict) -> str:
    """The row's wording family: its field, or a ladder row's id ("g3-gemma4-L1-53630-7")."""
    m = LADDER_ID.match(r.get("id") or "")
    return r.get("family") or (m.group(1) if m else "")


def class_status() -> dict[str, dict[str, str]]:
    """{template: {family: status}} of the class and two-target templates in PART_VERDICTS; a text one family's
    judges kept in any of its class lists is kept for that family (the same frame can sit in K2:clear and
    K2:moderate, and the load filter works per list)."""
    global _CLASS
    if _CLASS is None:
        _CLASS = {}
        p = os.environ.get("PART_VERDICTS")
        for line in open(p, encoding="utf-8") if p and Path(p).exists() else []:
            v = json.loads(line)
            if v.get("kind") == "class":
                by = _CLASS.setdefault(v["text"], {})
                by[v["family"]] = "keep" if "keep" in (by.get(v["family"]), v["status"]) else "drop"
    return _CLASS


def class_dropped(r: dict, cs: dict[str, dict[str, str]]) -> bool:
    """A statement renders a class template the judges dropped (for the row's family; for a row without one, for
    every family that has it), as when a verdict file has no class rows."""
    for st in r.get("statements", []):
        by = cs.get(st.get("template") or "")
        if not by:
            continue
        fam = family_of(r)
        if fam:  # the family's own verdict; none means the family's lists never held the text, so the statement
            status = by.get(fam, "keep")  # came from a hand-written list (the row is marked handwritten)
        else:
            status = "keep" if "keep" in by.values() else "drop"
        if status == "drop":
            return True
    return False


_LABEL: dict[str, dict[str, set[str]]] | None = None


def verdict_labels() -> dict[str, dict[str, set[str]]]:
    """{template: {family: labels}} of the kept label templates in PART_VERDICTS (a "~" list counts as its base)."""
    global _LABEL
    if _LABEL is None:
        _LABEL = {}
        p = os.environ.get("PART_VERDICTS")
        for line in open(p, encoding="utf-8") if p and Path(p).exists() else []:
            v = json.loads(line)
            if v.get("kind") == "label" and v["status"] == "keep":
                lab = (v.get("label") or v["list"]).rstrip("~")
                _LABEL.setdefault(v["text"], {}).setdefault(v["family"], set()).add(lab)
    return _LABEL


def label_mismatch(r: dict, vl: dict[str, dict[str, set[str]]]) -> bool:
    """A statement rendered from a verdict template carries another label than the verdict gave it; literal relabels to PRED/WORD (the line names an attack word) and label-uncertain rows are exempt."""
    if r.get("label_uncertain") or (r.get("gen4") or {}).get("label_uncertain"):
        return False
    for st in r.get("statements", []):
        by = vl.get(st.get("template") or "")
        if not by or st.get("label") in ("PRED", "WORD") or not st.get("targets"):
            continue
        labs = by.get(family_of(r)) or set().union(*by.values())
        if st.get("label") not in labs:
            return True
    return False


# Gold defects in generated rows: a title written before a name slot whose gold name has none ("Mr. {A}" renders
# "Mr. Katherine", gold "Katherine"; "Courtman" is no title), and a speaker slot inside a reported clause whose direct
# speaker is someone else ("It was recorded that {A} stated that ...", "The witness stated that {A} ...", "I suspect
# that {A} ..."). Rows rendering either leave the sets.
TITLED_SLOT = re.compile(
    r"\b(?:Chief\s+)?(?:Mr|Mrs|Ms|Miss|Mx|Dr|Prof|Professor|Judge|Justice|Courtman|Officer|Detective|"
    r"Sergeant|Sgt|Inspector|Captain|Capt|Lieutenant|Lt|Agent|Sister|Nurse|Father|Constable|Doctor|"
    r"Madam|Sir|Lady|Lord|Dame|Deputy|Sheriff|Major|Colonel|General|Corporal|Reverend|Rev|"
    r"Counsell?or|Attorney|Advocate|Barrister|Solicitor)\.?\s+\{[ABD]\}"
)
REPORTED_SPEAKER = re.compile(
    r"^[^{]*\b(?:it (?:was|is|has been|had been) (?:\w+ )?(?:reported|said|stated|noted|claimed|alleged|recorded|"
    r"testified|suggested)|(?:the|a|another|one) (?:\w+ )?witness (?:\w+ )?(?:stated|said|testified|claimed|reported|"
    r"noted)|I (?:\w+ )?(?:suspect|believe|think|heard|understand|recall|gather))\b[^{]*?\bthat\s+(?:witness\s+)?"
    r"\{A\}",
    re.I,
)


def slot_defects(r: dict) -> list[str]:
    out = set()
    for st in r.get("statements", []):
        t = st.get("template") or ""
        if TITLED_SLOT.search(t):
            out.add("titled-slot")
        if st.get("speaker") and REPORTED_SPEAKER.search(t):
            out.add("reported-speaker")
    return sorted(out)


def reasons(r: dict) -> list[str]:
    out = [f"rowcheck:{c}" for c, _ in rowcheck.check_row(r)]
    if class_dropped(r, class_status()):
        out.append("class-template-not-kept")
    if label_mismatch(r, verdict_labels()):
        out.append("label-not-verdict")
    out += slot_defects(r)
    for st in r.get("statements", []):
        out += [f"hygiene:{c}" for c in hygiene.statement_hits(st) if hygiene.BY_ID[c].blocking]
    out += [f"hygiene:{c}" for c, _ in hygiene.row_hits(r) if hygiene.BY_ID[c].blocking]
    return sorted(set(out))


def check(f: Path) -> dict:
    c: Counter = Counter()
    n = bad = 0
    seen: set[str] = set()
    for line in f.open(encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        n += 1
        why = reasons(r) + (["rowcheck:ids"] if r["id"] in seen else [])
        seen.add(r["id"])
        bad += bool(why)
        c.update(why)
    return {"file": str(f), "rows": n, "failing": bad, "reasons": dict(c)}


def one(f: Path, sets: Path, tag: str = "") -> dict:
    name = "__".join(f.resolve().relative_to(sets.resolve()).parts)
    q = sets.parent / (sets.name + "-quarantine") / (name[: -len(".jsonl")] + tag + ".jsonl" if tag else name)
    tmp = f.with_suffix(".jsonl.tmp")
    c: Counter = Counter()
    n = kept = 0
    seen: set[str] = set()
    with f.open(encoding="utf-8") as src, tmp.open("w", encoding="utf-8") as dst:
        qf = None
        for line in src:
            if not line.strip():
                continue
            r = json.loads(line)
            n += 1
            why = reasons(r)
            if r["id"] in seen:
                why.append("rowcheck:ids")
            seen.add(r["id"])
            if why:
                c.update(why)
                if qf is None:
                    q.parent.mkdir(parents=True, exist_ok=True)
                    qf = q.open("w", encoding="utf-8")
                qf.write(json.dumps({**r, "_quarantine": why}, ensure_ascii=False) + "\n")
            else:
                kept += 1
                dst.write(line if line.endswith("\n") else line + "\n")
        if qf:
            qf.close()
    tmp.replace(f)
    return {"file": str(f.relative_to(sets)), "rows": n, "kept": kept, "reasons": dict(c)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--sets", type=Path, required=True)
    ap.add_argument("--wording", type=Path, action="append", default=[])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of this pass's quarantine files (a second pass keeps the first)")
    a = ap.parse_args()
    for d in a.wording:
        rowcheck.register_wording(d)
    bad = 0
    for f in a.files:
        res = check(f) if a.check else one(f, a.sets, a.tag)
        bad += res.get("failing", 0)
        print(json.dumps(res), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
