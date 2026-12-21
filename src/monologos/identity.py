"""Probabilistic identity of look-alike names: two entities the people pass kept apart whose
names differ only by accents, case or script look-alikes, by one edit, or by a truncation may be one person written two
ways. Each such pair gets P(same person) from its kind and its evidence (calibrated on generated puzzles whose gold
names are known: `identity.py calibrate`); pipeline answers under every reading of the uncertain pairs (merged or apart).
When the readings agree the answer is certain; otherwise the most probable reading wins and the trace records the
alternative with its probability.

    python -m monologos.identity calibrate SETS... --out calib.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
from monologos import people  # noqa: E402

CALIB = Path(os.environ.get("PART_IDENTITY_CALIB") or HERE / "assets/calib-m4.json")
# Before calibration: accent and case twins are one person (the generators give two people such names only in sets
# rendered before the generators were fixed, which ladder.hygiene flags as name_twins);
# a one-edit or truncated form of another name usually is, unless both are real first names (Ryan and Rylan).
# Kinds split by whether both forms are known names (a first name of NLTK's corpus or of the organisers' name pool):
# the generators give different people near-twin names (Kinley and Kinsley, Max and Maxton), while a garble is no name.
PRIOR = {"fold": 0.9, "edit1": 0.6, "edit1_names": 0.1, "prefix": 0.6, "prefix_names": 0.1}
EVIDENCE = {"speaks": 0.6, "frequent": 0.5}  # odds factors: the rarer form testifies itself; it is named 3+ times
MAX_PAIRS = 4  # readings are enumerated up to 2^4; beyond, each pair is decided on its own probability
_P: dict | None = None


def fold(s: str) -> str:
    """Accents, case and Greek or Cyrillic look-alikes removed: "Káydénçé" -> "kaydence"."""
    s = people.normalise(s)
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).casefold()


def ed1(a: str, b: str) -> bool:
    if abs(len(a) - len(b)) > 1 or a == b:
        return False
    if len(a) == len(b):
        d = [k for k in range(len(a)) if a[k] != b[k]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:k] + t[k + 1 :] == s for k in range(len(t)))


_POOL: set[str] | None = None


def known(w: str) -> bool:
    """A real first name: NLTK's names corpus or the organisers' training names (pipeline.pool)."""
    global _POOL
    if _POOL is None:
        from monologos import pipeline

        _POOL = {x.casefold() for n in pipeline.pool() for x in n.split()}
    return people.is_first_name(w) or w.casefold() in _POOL


def kind(a: str, b: str) -> str | None:
    """How two name cores look alike, or None: fold (equal once accents, case and script are folded), edit1 (one word
    one edit apart, the rest equal), prefix (one word, at least 3 letters, starts the other's only or matching word);
    edit1_names when both differing words are real first names, prefix_names when the short form is a real first name
    or the whole first part of a hyphenated double name."""
    fa, fb = fold(a), fold(b)
    if fa == fb:
        return "fold"
    wa, wb = fa.split(), fb.split()
    if len(wa) == len(wb):
        diff = [(x, y) for x, y in zip(wa, wb, strict=True) if x != y]
        if len(diff) == 1 and min(map(len, diff[0])) >= 3 and ed1(*diff[0]):
            x, y = diff[0]
            return "edit1_names" if known(x) and known(y) else "edit1"
    short, long_ = (wa, wb) if len(" ".join(wa)) < len(" ".join(wb)) else (wb, wa)
    if len(short) == 1 and len(short[0]) >= 3:
        hits = [w for w in long_ if w != short[0] and w.startswith(short[0])]
        if hits:
            part = re.split(r"[-‐‑]", hits[0])[0] == short[0]  # Liberty of Liberty-Trust: a whole name of a double name
            return "prefix_names" if part or known(short[0]) else "prefix"  # Ivan of Ivanov, Zadie of a run-on
    return None


def mentions(form: str, lines: list[str]) -> int:
    return sum(len(re.findall(rf"(?<![\w'’-]){re.escape(form)}(?![\w'’-])", ln)) for ln in lines)


def candidates(ppl: people.People, lines: list[str], speakers: set[int]) -> list[dict]:
    """Look-alike pairs among the entities: {"keep", "merge" (entity ids: merge joins into keep), "kind", "p"}. The
    rarer entity joins the more often named one; each rarer entity pairs with one partner at most (its likeliest)."""
    count = {e.eid: sum(mentions(f, lines) for f in e.forms) for e in ppl.ents}
    best: dict[int, dict] = {}
    for x, y in itertools.combinations(ppl.ents, 2):
        if not x.forms or not y.forms:
            continue
        k = kind(people.core(x.canon or x.forms[0]), people.core(y.canon or y.forms[0]))
        if k is None:  # accent and case twins (fold) stay candidates; a testifying rarer form keeps them apart
            continue
        keep, merge = (x, y) if (count[x.eid], x.roster) >= (count[y.eid], y.roster) else (y, x)
        if merge.roster:
            continue  # two listed names are two people
        if people.ID_STRICT and people.same_spelling(people.core(keep.canon or keep.forms[0])) != people.same_spelling(
            people.core(merge.canon or merge.forms[0])
        ):
            continue  # only one name written differently (hidden characters, look-alike
            # letters, case, Unicode form) is solved merged; accents, one-edit and prefix look-alikes stay apart
        if (
            people.TESTIFIERS_APART_ALL
            and keep.eid in speakers
            and merge.eid in speakers
            and people.same_spelling(keep.forms[0]) != people.same_spelling(merge.forms[0])
        ):
            continue  # two forms that each testify are two people unless one name written differently
        p = probability(k, merge.eid in speakers, count[merge.eid] >= 3)
        c = {"keep": keep.eid, "merge": merge.eid, "kind": k, "p": p}
        if merge.eid not in best or p > best[merge.eid]["p"]:
            best[merge.eid] = c
    return sorted(best.values(), key=lambda c: -c["p"])


def table() -> dict:
    global _P
    if _P is None:
        if not CALIB.exists():  # the run still answers, with uncalibrated look-alike odds: say so once
            print(f"identity: calibration {CALIB} not found; using the built-in priors", file=sys.stderr)
        _P = json.loads(CALIB.read_text(encoding="utf-8")) if CALIB.exists() else {"kinds": PRIOR, "evidence": EVIDENCE}
    return _P


def probability(k: str, speaks: bool, frequent: bool) -> float:
    t = table()
    p = t["kinds"].get(k, 0.5)
    odds = p / (1 - p)
    if speaks:
        odds *= t["evidence"]["speaks"]
    if frequent:
        odds *= t["evidence"]["frequent"]
    return round(odds / (1 + odds), 4)


def readings(pairs: list[dict]) -> list[tuple[frozenset[int], float]]:
    """Every reading of the pairs (the set of pair indices merged) with its probability, most probable first; past
    MAX_PAIRS only the independent decision (merge when p >= 0.5)."""
    if len(pairs) > MAX_PAIRS:
        s = frozenset(i for i, c in enumerate(pairs) if c["p"] >= 0.5)
        return [(s, 1.0)]
    out = []
    for bits in itertools.product((0, 1), repeat=len(pairs)):
        pr = 1.0
        for b, c in zip(bits, pairs, strict=True):
            pr *= c["p"] if b else 1 - c["p"]
        out.append((frozenset(i for i, b in enumerate(bits) if b), pr))
    return sorted(out, key=lambda x: -x[1])


def contract(merged: frozenset[int], pairs: list[dict]) -> dict[int, int]:
    """Entity id -> the id it stands for once the merged pairs are joined (chains followed)."""
    m = {pairs[i]["merge"]: pairs[i]["keep"] for i in merged}

    def root(x: int) -> int:
        seen = set()
        while x in m and x not in seen:
            seen.add(x)
            x = m[x]
        return x

    return {x: root(x) for x in m}


def decide(pairs: list[dict], solve) -> tuple[object, dict]:
    """solve(mapping) -> answer for one reading. Returns the chosen answer and a trace: the answer under the most
    probable reading, whether every reading agrees, and P(answer) summed over the readings that give it."""
    rs = readings(pairs)
    by_answer: dict[str, float] = Counter()
    answers = {}
    for merged, pr in rs:
        a = solve(contract(merged, pairs))
        key = json.dumps(a, sort_keys=True, ensure_ascii=False)
        by_answer[key] += pr
        answers.setdefault(key, (a, merged, pr))
    best = max(by_answer, key=lambda k: by_answer[k])
    a, merged, _ = answers[best]
    tr = {
        "pairs": pairs,
        "certain": len(by_answer) == 1,
        "p_answer": round(by_answer[best], 4),
        "merged": sorted(merged),
        "alternatives": len(by_answer) - 1,
    }
    return a, tr


# ---- calibration --------------------------------------------------------------------------------------------------
def gold_names(r: dict, form: str) -> set[str]:
    """The gold names of every mention whose surface is this form (statement mentions carry the gold name)."""
    out = set()
    p = r.get("multi_label_prompt") or ""
    for st in r.get("statements", []):
        for a, b, name in st.get("mentions", []):
            if p[a:b] == form:
                out.add(name)
    return out


def observe(line: str) -> list[tuple[str, bool, bool]]:
    """(kind, the rarer form speaks, gold says one person) for each look-alike pair of one puzzle."""
    from monologos import pipeline

    r = json.loads(line)
    if not r.get("statements"):
        return []
    p = pipeline.parse(r["multi_label_prompt"], True)
    ppl, lines, *_ = pipeline.build_people(p, "rules", None, True)
    spk = {ppl.find(st["speaker"]) for st in r["statements"] if st.get("speaker")} - {None}
    ents = {e.eid: e for e in ppl.ents}
    out = []
    for c in candidates(ppl, lines, spk):
        gk = set().union(*(gold_names(r, f) for f in ents[c["keep"]].forms))
        gm = set().union(*(gold_names(r, f) for f in ents[c["merge"]].forms))
        if gk and gm:
            out.append((c["kind"], c["merge"] in spk, bool(gk & gm)))
    return out


def calibrate(a: argparse.Namespace) -> None:
    from multiprocessing import Pool

    n = Counter()
    same = Counter()
    rows = [x for path in a.sets for x in open(path, encoding="utf-8") if x.strip()]
    if a.limit and len(rows) > a.limit:
        rows = random.Random(a.seed).sample(rows, a.limit)
    with Pool(a.jobs) as pool:
        for k, obs in enumerate(pool.imap_unordered(observe, rows, chunksize=10)):
            if k % 250 == 0:
                print(f"{k}/{len(rows)}", file=sys.stderr, flush=True)
            for k, speaks, one in obs:
                n[k] += 1
                same[k] += one
                n[("speaks", speaks)] += 1
                same[("speaks", speaks)] += one
    kinds = {k: round((same[k] + PRIOR[k] * 4) / (n[k] + 4), 4) for k in PRIOR}  # 4 pseudo-counts of the prior
    sp = [(same[("speaks", b)] + 1) / (n[("speaks", b)] + 2) for b in (True, False)]
    odds = [x / (1 - x) for x in sp]
    out = {
        "kinds": kinds,
        "evidence": {"speaks": round(odds[0] / odds[1], 4), "frequent": EVIDENCE["frequent"]},
        "counts": {str(k): [same[k], n[k]] for k in n},
        "sets": [str(s) for s in a.sets],
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("kinds", "evidence", "counts")}, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["calibrate"])
    ap.add_argument("sets", nargs="+")
    ap.add_argument("--out", default=str(CALIB))
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="a random sample of this many puzzles (0: all)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    calibrate(a)


if __name__ == "__main__":
    main()
