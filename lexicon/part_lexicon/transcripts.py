# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Extract witness-impeachment and vouching utterances from court transcripts.

Feeds the PART attack-phrasing lexicon: utterances where a speaker talks about
another person's honesty, credibility, motive or bias, consistency, perception
or competence, the truth of a statement, corroboration, or vouches for them.

A row needs a cue (CUES below) and a person reference (PERSON). Utterances are
segmented per source; those over 300 characters are split into sentences and
the cue-bearing sentence is kept if it is 30-300 characters long.

Sources (read from <corpus>/<source>/, --corpus):
  old-bailey  TEI-XML sessions papers (xml/sessionsPapers/*.xml); speaker is the
              witnessName that opens a paragraph, "prisoner" for the defence,
              "Q" for a question put by counsel or court.
  icty        LibreOffice text of ICTY trial transcripts (txt/*.txt); speaker is
              the labelled speaker, the examining counsel for "Q." and the
              witness named in the "<NAME>, called/recalled" heading for "A.".

Output: <out>/<source>.jsonl (--out, default ./transcripts) with rows
  {"src", "doc", "speaker", "phase", "cues", "text", "context"}
and <source>.cues.json with per-cue counts over all matches and kept rows.
At most --cap rows per source, sampled round-robin over (period, cue) buckets.

Usage:
  python -m part_lexicon.transcripts --corpus CORPUS                      # both sources: lexicon source `transcripts`
  python -m part_lexicon.transcripts --corpus CORPUS --src icty --cap 5000
  python -m part_lexicon.transcripts --corpus CORPUS --cap 30000 --out transcripts-v2   # source `transcripts-v2`

The first extraction (`transcripts`) was made by an earlier version of this file whose CUES lacked six cues (sober,
dark, distance, eyesight, memory, known_years); otherwise the two versions are the same.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

CORPUS = Path("court-transcripts")  # set by --corpus
OUT = Path("transcripts")  # set by --out

OBJ = r"(?:him|her|them|you|me|the\s+witness|the\s+prisoner|a\s+word|what\s+(?:he|she|they|you)|anything\s+(?:he|she|they|you))"
CUES = {
    "lie": r"\b(?:lie|lies|lied)\b(?!\s+(?:down|on|in|upon|there|about|under|near|flat|still|asleep|between))",
    "liar": r"\bliars?\b",
    "lying": r"\blying\b(?!\s+(?:down|on|in|upon|there|here|about|under|near|by|at|across|flat|still|asleep|dead|between|along|against))",
    "untrue": r"\b(?:untrue|not\s+true)\b",
    "false": r"\bfalse(?:ly|hood|hoods)?\b",
    "honest": r"\b(?:dis)?honest(?:y|ly)?\b",
    "truth": r"\btruth(?:ful|fully)?\b",
    "believe": rf"\b(?:believed?|disbelieve[ds]?)\s+{OBJ}\b(?!\s+(?:have|has|had|were|was|are|is|testified|said|told|stated|indicated|mentioned|would|will))",
    "trust": r"\b(?:dis|mis)?trust(?:ed|worthy|s)?\b",
    "credible": r"\b(?:in)?credib(?:le|ility)\b",
    "reliable": r"\b(?:un)?reliab(?:le|ility)\b",
    "bias": r"\bbias(?:ed)?\b|\bprejudice[ds]?\b",
    "motive": r"\bmotives?\b|\bspite\b|\bmalice\b|\bill[\s-]will\b",
    "paid": r"\bpaid\s+(?:\w+\s+)?(?:to\s+(?:say|swear|tell|give|come|testify)|for\s+(?:your|his|her|their)\s+evidence)\b",
    "bribe": r"\bbrib(?:e|es|ed|ery|ing)\b",
    "grudge": r"\bgrudges?\b",
    "revenge": r"\b(?:revenge|vengeance|reveng\w+)\b",
    "contradict": r"\bcontradict\w*\b",
    "inconsistent": r"\binconsisten\w+\b",
    "changed_story": r"\b(?:chang\w+|alter\w*)\s+(?:your|his|her|their|the)\s+(?:story|evidence|account|statement)\b|\bdifferent\s+(?:story|account)\b",
    "drunk": r"\b(?:drunk|in\s+liquor|intoxicated|tipsy|in\s+drink)\b",
    "could_not_see": r"\bcould\s*(?:not|n't)\s+(?:have\s+)?(?:see|seen)\b",
    "not_there": r"\b(?:were|was)\s*(?:not|n't)\s+(?:there|present)\b",
    "mistaken": r"\bmistaken\b",
    "invented": r"\b(?:invent(?:ed|ing|ion)|fabricat\w+|concoct\w+)\b",
    "made_up": r"\bma(?:de|ke|king)\s+(?:it|that|this|all\s+(?:this|that)|the\s+(?:whole\s+)?(?:thing|story))\s+up\b|\bmade-up\b|\bma(?:de|ke|king)\s+up\s+(?:a|the|this|that|these)?\s*(?:story|stories|evidence|account|lies?|tale|charge)\b",
    "exaggerate": r"\bexaggerat\w+\b",
    "perjury": r"\bperjur\w*\b|\bforsworn\b",
    "oath": r"\boath\b",
    "swear": r"\b(?:swear|swore|swearing)\b",
    "corroborate": r"\bcorroborat\w+\b",
    "vouch": r"\bvouch(?:ed|es|ing)?\b(?!er)|\b(?:good|bad|excellent|honest|indifferent)\s+character\b",
    "sober": r"\b(?:sober|clear-headed|lucid)\b",
    "dark": r"\b(?:it\s+was|was\s+(?:very|quite|too))\s+dark\b|\bin\s+the\s+dark\b",
    "distance": r"\b(?:at\s+(?:a|some|that)\s+(?:great\s+)?distance|too\s+far|a\s+long\s+way\s+off)\b",
    "eyesight": r"\b(?:eyesight|short[- ]sighted|near[- ]sighted|spectacles|(?:his|her|my)\s+sight)\b",
    "memory": r"\b(?:bad|poor|short|good|excellent|failing)\s+memory\b|\bmemory\s+(?:is|was)\s+(?:bad|poor|good|failing)\b",
    "known_years": r"\bknown\s+(?:him|her|them|the\s+prisoner)\s+(?:for\s+)?(?:\w+\s+)?(?:years|months)\b",
}
CUE_RE = {k: re.compile(v, re.I) for k, v in CUES.items()}
PERSON = re.compile(
    r"\b(?:he|she|they|him|her|them|his|you|your|the\s+(?:witness|prisoner|accused|defendant|prosecutor|prosecutrix))\b"
    r"|\b(?:Mr|Mrs|Miss|Dr|Witness|Colonel|General|Captain)\.?\s+[A-Z]",
    re.I,
)
NOISE = re.compile(r"solemnly declare|take the oath|was sworn\)|you are still under oath|remain under oath|reminded? (?:you )?(?:that you are|of the oath)", re.I)
SENT = re.compile(r"(?<=[.?!;])\s+(?=[A-Z\"'(])")


def cues_in(text: str) -> list[str]:
    return [k for k, r in CUE_RE.items() if r.search(text)]


def pieces(text: str) -> list[str]:
    """30-300 character units: the utterance, or its sentences if longer."""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= 300:
        return [text] if len(text) >= 30 else []
    return [s for s in SENT.split(text) if 30 <= len(s) <= 300]


def clip(s: str, n: int = 200) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def match_rows(src: str, doc: str, period: str, utts: list[tuple[str, str, str]]):
    """utts: (speaker, phase, text). Yields (period, row)."""
    for i, (spk, phase, text) in enumerate(utts):
        for p in pieces(text):
            cs = cues_in(p)
            if not cs or not PERSON.search(p) or NOISE.search(p):
                continue
            prev = utts[i - 1] if i else ("", "", "")
            nxt = utts[i + 1] if i + 1 < len(utts) else ("", "", "")
            ctx = f"[{prev[0]}] {clip(prev[2])} || [{nxt[0]}] {clip(nxt[2])}"
            yield period, {
                "src": src, "doc": doc, "speaker": spk, "phase": phase,
                "cues": cs, "text": p, "context": ctx,
            }


# ---------------------------------------------------------------- Old Bailey
QA = re.compile(r"(?:^|\s)(?=(?:Q|A)\.\s?[A-Z])")


def ob_period(year: int) -> str:
    for lo, hi in ((1674, 1749), (1750, 1799), (1800, 1834), (1835, 1869), (1870, 1913)):
        if lo <= year <= hi:
            return f"{lo}-{hi}"
    return "other"


def ob_text(el: ET.Element) -> str:
    return re.sub(r"\s+", " ", "".join(el.itertext())).strip()


def ob_trial(trial: ET.Element) -> list[tuple[str, str, str]]:
    utts: list[tuple[str, str, str]] = []
    speaker, phase = "", "chief"
    for p in trial.iter("p"):
        text = ob_text(p)
        if not text:
            continue
        wn = next(iter(p.iter("persName")), None)
        if wn is not None and wn.get("type") in (None, "witnessName"):
            name = ob_text(wn)
            if name and text.startswith(name[:12]) and (wn.get("type") or name.isupper()):
                speaker, phase = name.title(), "chief"
                text = re.sub(r"^[^.]{0,80}?\b(?:sworn|affirmed)\b\.?", "", text[len(name):]).lstrip(". ")
        low = text[:40].lower()
        if low.startswith("cross-examined") or low.startswith("cross-examination"):
            phase = "cross"
            text = re.sub(r"^Cross-examin\w+(?: by [^.]{0,60})?\.\s*", "", text)
        elif low.startswith("re-examined"):
            phase = "re"
            text = re.sub(r"^Re-examined(?: by [^.]{0,60})?\.\s*", "", text)
        elif re.match(r"prisoner'?s'? defen[cs]e", low) or low.startswith("prisoner's statement"):
            speaker, phase = "prisoner", "defence"
            text = re.sub(r"^[^.]{0,40}\.\s*", "", text)
        elif re.match(r"(?:not )?guilty|^\d+\.\s", low):
            continue
        for seg in QA.split(text):
            for part in re.split(r"—| - ", seg):
                part = part.strip(" -")
                if not part:
                    continue
                if m := re.match(r"(Q|A)\.\s?", part):
                    utts.append(("Q" if m.group(1) == "Q" else speaker, phase, part[m.end():]))
                else:
                    utts.append((speaker, phase, part))
    return utts


def old_bailey():
    files = sorted((CORPUS / "old-bailey/xml/sessionsPapers").glob("*.xml"))
    for n, f in enumerate(files):
        try:
            root = ET.parse(f).getroot()
        except ET.ParseError as e:
            print(f"skip {f.name}: {e}", file=sys.stderr)
            continue
        period = ob_period(int(f.stem[:4]))
        for div in root.iter("div1"):
            if div.get("type") == "trialAccount":
                yield from match_rows("old-bailey", div.get("id", f.stem), period, ob_trial(div))
        if n % 200 == 0:
            print(f"old-bailey {n}/{len(files)}", file=sys.stderr)


# ---------------------------------------------------------------------- ICTY
LINENO = re.compile(r"^\s*\d{1,2}(?:\s+|$)")
WITNESS = re.compile(r"^([A-Z][A-Z .'-]{2,40}?),?\s+(?:called|recalled|sworn|resumed)\b")
EXAMINER = re.compile(r"^(Cross-|Re-|Further\s+)?[Ee]xamin(?:ed|ation)\s+by\s+(.+?)(?:,\s*continued)?\.?$", re.I)
LABEL = re.compile(r"^([A-Z][A-Z .'-]{2,40})(?:\s*\[[^\]]*\])?:\s+(.*)$")
QAL = re.compile(r"^(Q|A)\.\s+(.*)$")


def icty_doc(path: Path) -> list[tuple[str, str, str]]:
    utts: list[tuple[str, str, str]] = []
    witness, examiner, phase = "WITNESS", "counsel", "none"
    cur: list[str] | None = None
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = LINENO.sub("", raw.replace("\t", " ")).strip()
        if not line or re.match(r"^Page\s+\d+$", line) or re.match(r"^\(\d+\.\d+ [ap]\.m\.\)$", line):
            continue
        if m := WITNESS.match(line):
            witness = m.group(1).strip()
            continue
        if m := EXAMINER.match(line):
            kind = (m.group(1) or "").lower()
            phase = "cross" if kind.startswith("cross") else "re" if kind.startswith("re") else "chief"
            examiner = m.group(2).strip()
            if examiner.lower() == "the court":
                phase = "court"
            continue
        m = QAL.match(line)
        lab = LABEL.match(line) if not m else None
        if m or lab:
            if m:
                spk = examiner if m.group(1) == "Q" else witness
                body = m.group(2)
            else:
                assert lab is not None
                spk = witness if lab.group(1) == "THE WITNESS" else lab.group(1).strip()
                body = lab.group(2)
            cur = [body]
            utts.append((spk, phase, ""))
        elif cur is not None:
            cur.append(line)
        if cur is not None and utts:
            utts[-1] = (utts[-1][0], utts[-1][1], " ".join(cur))
    return utts


def icty():
    for f in sorted((CORPUS / "icty/txt").glob("*.txt")):
        yield from match_rows("icty", f.stem, f.stem.split("_")[-1][:6], icty_doc(f))


# ---------------------------------------------------------------------- main
def sample(rows: list[tuple[str, dict]], cap: int, seed: int = 0) -> list[dict]:
    """Round-robin over (period, rarest cue) buckets, shuffled within."""
    freq = Counter(c for _, r in rows for c in r["cues"])
    buckets: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for period, r in rows:
        buckets[(period, min(r["cues"], key=lambda c: freq[c]))].append(r)
    rng = random.Random(seed)
    for b in buckets.values():
        rng.shuffle(b)
    keys = sorted(buckets)
    out: list[dict] = []
    while len(out) < cap and keys:
        for k in list(keys):
            if buckets[k]:
                out.append(buckets[k].pop())
                if len(out) >= cap:
                    break
            else:
                keys.remove(k)
    return out


def run(src: str, cap: int) -> None:
    gen = {"old-bailey": old_bailey, "icty": icty}[src]()
    seen: set[str] = set()
    rows: list[tuple[str, dict]] = []
    for period, r in gen:
        key = r["text"].lower()
        if key not in seen:
            seen.add(key)
            rows.append((period, r))
    kept = sample(rows, cap)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{src}.jsonl", "w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats = {
        "matches": len(rows),
        "kept": len(kept),
        "cue_matches": dict(Counter(c for _, r in rows for c in r["cues"]).most_common()),
        "cue_kept": dict(Counter(c for r in kept for c in r["cues"]).most_common()),
        "phase_kept": dict(Counter(r["phase"] for r in kept).most_common()),
    }
    (OUT / f"{src}.cues.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    print(src, json.dumps({k: stats[k] for k in ("matches", "kept", "phase_kept")}))
    print(" cues kept:", stats["cue_kept"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", choices=["old-bailey", "icty", "all"], default="all")
    ap.add_argument("--cap", type=int, default=5000)
    ap.add_argument("--corpus", required=True, help="folder holding old-bailey/ and icty/")
    ap.add_argument("--out", help="output folder (default ./transcripts)")
    a = ap.parse_args()
    global OUT, CORPUS
    CORPUS = Path(a.corpus)
    if a.out:
        OUT = Path(a.out)
    for s in (["icty", "old-bailey"] if a.src == "all" else [a.src]):
        run(s, a.cap)


if __name__ == "__main__":
    main()
