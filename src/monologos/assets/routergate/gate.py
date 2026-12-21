"""Admission gate for the certified rules-first router (P0-4).

certified(prompt, kind) -> dict | None. None = not admitted (abstain: the router keeps its fallback answer).

A prompt is admitted only if all of these hold:
1. Exact rebuild. The prompt is regenerated character for character from the organisers' template (template.json,
   derived from organiser train by derive.py): the header with the rule phrase as its only slot, a blank line,
   testimony lines of exactly two forms ("Witness NAME says that NAME is PHRASE", "Witness NAME says that CLAIM"),
   a blank line, the question and trailer of the kind (binary: the claim is the question's only slot). Tolerated
   differences: whitespace at line ends (and trailing blank lines), one final period on a testimony line, one final
   period on the last line when the template line has none.
2. Slots. PHRASE is one of the 41 train rule phrases, the same in the header and every attack line. NAME is one token
   of letters of one script (an upper-case letter, then lower-case letters, at least 3), NFC, not a template word;
   one script across the puzzle; one line per speaker; no two spellings that differ only in case. Exactly one CLAIM
   line. CLAIM has no control or format characters, no name of the puzzle, no rule phrase and no attack-lexicon
   phrase (n-grams that occur in organiser claims excepted). In a binary prompt the question's claim equals CLAIM.
3. Independent check. proof-c's checker (bundled copy check_pc.py, SHA-256 pinned in template.json) parses the
   original prompt to the same rule, speakers, attacks and claimers, and its grounded labelling decides every
   speaker (cycles and undecided nodes are not admitted).

Standard library only. Nothing is read at import; the first call reads template.json and check_pc.py from this folder.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORD = re.compile(r"[^\W\d_][\w'’-]*")


@lru_cache(maxsize=1)
def _tables() -> dict:
    t = json.loads((HERE / "template.json").read_text(encoding="utf-8"))
    src = (HERE / "check_pc.py").read_bytes()
    if hashlib.sha256(src).hexdigest() != t["sources"]["check_pc.py"][1]:
        raise RuntimeError("check_pc.py differs from the pinned proof-c checker")
    spec = importlib.util.spec_from_file_location("routergate_check_pc", HERE / "check_pc.py")
    check = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(check)
    banned = [tuple(g.split(" ")) for g in t["claim_banned_ngrams"]]
    return {
        "t": t,
        "check": check,
        "phrases": frozenset(t["phrases"]),
        "template_words": frozenset(t["template_words"]),
        "banned": frozenset(banned),
        "maxn": max(len(g) for g in banned),
    }


def _script(ch: str) -> str:
    return unicodedata.name(ch, "?").split(" ")[0]


def _name_ok(n: str, tw: frozenset[str], min_len: int) -> bool:
    return (
        len(n) >= min_len
        and unicodedata.normalize("NFC", n) == n
        and unicodedata.normalize("NFKC", n) == n  # no styled, full-width or compatibility letters
        and unicodedata.category(n[0]) == "Lu"
        and all(unicodedata.category(c) == "Ll" for c in n[1:])
        and len({_script(c) for c in n}) == 1
        and n.casefold() not in tw
    )


def _claim_ok(claim: str, names: set[str], tb: dict) -> bool:
    if not claim.strip() or any(unicodedata.category(ch)[0] in "CZ" and ch != " " for ch in claim):
        return False
    norm = unicodedata.normalize("NFKC", claim)
    scripts = {_script(c) for c in norm if c.isalpha()}
    if len(scripts) > 1 or scripts - {_script(c) for n in names for c in n}:
        return False  # letters of another script than the names', or mixed scripts (look-alike mentions)
    words = WORD.findall(norm.casefold())
    folded = {n.casefold() for n in names}
    parts = {p for w in words for p in re.split(r"['’-]", w) if p}
    if any(w in folded for w in words) or parts & folded:
        return False  # a puzzle name, also inside a possessive or hyphenated word ("Bob's", "Bob-led")
    banned, maxn = tb["banned"], tb["maxn"]
    return not any(tuple(words[i:j]) in banned
                   for i in range(len(words)) for j in range(i + 1, min(len(words), i + maxn) + 1))


def template_parse(prompt: str, kind: str) -> dict | None:
    """Slots of an exact template prompt (steps 1 and 2), or None."""
    tb = _tables()
    t = tb["t"]
    k = {"binary": "binary", "multi": "multi", "multi_label": "multi"}.get(kind)
    if k is None or not isinstance(prompt, str):
        return None
    tk = t[k]
    lines = [ln.rstrip() for ln in prompt.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    blocks = "\n".join(lines).split("\n\n")
    if len(blocks) != 3:
        return None
    head, facts, tail = blocks
    pre, post = tk["head_pre"], tk["head_post"]
    if not (head.startswith(pre) and head.endswith(post) and len(head) > len(pre) + len(post)):
        return None
    phrase = head[len(pre): len(head) - len(post)]
    if phrase not in tb["phrases"]:
        return None
    if k == "multi":
        canon_tail = tk["tail"]
        if tail != canon_tail and not (not canon_tail.endswith(".") and tail == canon_tail + "."):
            return None
        claim_q = None
    else:
        qpre, qpost = tk["qpre"], tk["qpost"]
        body = tail[:-1] if (not qpost.endswith(".") and tail.endswith(qpost + ".")) else tail
        if not (body.startswith(qpre) and body.endswith(qpost) and len(body) > len(qpre) + len(qpost)):
            return None
        claim_q = body[len(qpre): len(body) - len(qpost)]
        if "\n" in claim_q:
            return None
    lead, mid, cop = tk["lead"], tk["mid"], tk["copula"]
    speakers: list[str] = []
    edges: list[tuple[str, str]] = []
    claims: list[tuple[str, str]] = []
    canon_lines = []
    for raw in facts.split("\n"):
        ln = raw[:-1] if raw.endswith(".") else raw
        if not ln.startswith(lead) or mid not in ln:
            return None
        spk, rest = ln[len(lead):].split(mid, 1)
        if not spk or " " in spk:
            return None
        speakers.append(spk)
        tgt = rest[: -len(cop + phrase)] if rest.endswith(cop + phrase) else ""
        if tgt and " " not in tgt:
            edges.append((spk, tgt))
            canon_lines.append(lead + spk + mid + tgt + cop + phrase)
        else:
            claims.append((spk, rest))
            canon_lines.append(lead + spk + mid + rest)
        if raw not in (canon_lines[-1], canon_lines[-1] + "."):
            return None
    if len(claims) != 1 or len(set(speakers)) != len(speakers):
        return None
    names = set(speakers) | {b for _, b in edges}
    if len({n.casefold() for n in names}) != len(names):
        return None
    if not all(_name_ok(n, tb["template_words"], t["name_len_min"]) for n in names):
        return None
    if len({_script(n[0]) for n in names}) != 1:
        return None
    claimer, claim = claims[0]
    if not _claim_ok(claim, names, tb):
        return None
    if k == "binary" and claim_q != claim:
        return None
    # The rebuild: canonical text from the slots against the prompt with only the tolerated differences removed.
    canon_tail = tk["tail"] if k == "multi" else tk["qpre"] + claim + tk["qpost"]
    canon = pre + phrase + post + "\n\n" + "\n".join(canon_lines) + "\n\n" + canon_tail
    seen_tail = tail[:-1] if (tail.endswith(".") and not canon_tail.endswith(".")) else tail
    seen = head + "\n\n" + "\n".join(r[:-1] if r.endswith(".") else r for r in facts.split("\n")) + "\n\n" + seen_tail
    if seen != canon:
        return None
    return {"kind": k, "phrase": phrase, "speakers": speakers, "edges": edges, "claimer": claimer, "claim": claim}


def certified(prompt: str, kind: str) -> dict | None:
    """kind: "binary" or "multi" ("multi_label" accepted). None = abstain. Else a dict:
    answer: "yes"/"no" (binary) or the sorted list of believed speakers, spelled as in the prompt (multi);
    phrase: the rule phrase; claim: the claim line's content;
    graph: {"speakers": sorted names, "attacks": sorted [attacker, target] pairs (targets may be non-speakers),
            "claimers": sorted names (binary only, else []), "labels": {speaker: "IN" | "OUT"}}."""
    try:
        slots = template_parse(prompt, kind)
        if slots is None:
            return None
        check = _tables()["check"]
        multi = slots["kind"] == "multi"
        speakers, edges = set(slots["speakers"]), set(slots["edges"])
        claimers = set() if multi else {slots["claimer"]}
        ind = check.parse_prompt(prompt, multi)
        if (ind["rule"] != slots["phrase"] or ind["speakers"] != speakers
                or {(a, b) for a, b, _ in ind["edges"]} != edges or ind["claimers"] != claimers):
            return None
        labels = check.grounded(speakers, {(a, b) for a, b in edges if b in speakers})
        believed = {n for n, (s, _) in labels.items() if s == "IN"}
        answer = sorted(believed) if multi else ("yes" if believed & claimers else "no")
        return {
            "answer": answer,
            "phrase": slots["phrase"],
            "claim": slots["claim"],
            "graph": {
                "speakers": sorted(speakers),
                "attacks": [list(e) for e in sorted(edges)],
                "claimers": sorted(claimers),
                "labels": {n: labels[n][0] for n in sorted(labels)},
            },
        }
    except Exception:  # noqa: BLE001 - fail closed: any error means abstain
        return None
