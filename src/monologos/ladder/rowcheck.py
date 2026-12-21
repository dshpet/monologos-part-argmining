"""Independent invariants of rendered PART puzzle rows (generator, ladder.levels, ladder.sets output), checked from the
row alone.

The generators' own `check` reuses their solver and their records. This module shares no code with them. It
recomputes gold with its own solver (brute-force least complete extension for small graphs, the iterative grounded
labelling otherwise, cross-checked on every row up to 12 nodes) and checks the records against each other and against
the prompt text. It does not judge whether a sentence's wording means its label (the judge panels and label tests
do).

    python -m monologos.ladder.rowcheck SET.jsonl [...] [--max 20]

Invariants (codes in the report):
    ids        ids are unique across the files
    gold       gold per policy equals the grounded answer of the row's labelled edges (multi: believed testimony-givers;
               binary: some claimer believed, or the named witness for `about` rows)
    top        the top-level binary/multi_label equal gold["R1"]
    reach      every name in a gold answer (all policies) occurs in the multi-label prompt, ignoring case (S13)
    spans      every statement span holds its text in the multi-label prompt, and in the binary prompt unless q_first
    same       both prompts carry the same multiset of statement texts
    mention    every mention span holds the name or one of its recorded aliases
    edge       every edge (a, b, label) is backed by a statement of a (speaker or co-speaker) naming b with that label,
               and every attack statement has its edges: (speaker, target, label) is an edge for each target
    names      every target of an attack statement is mentioned or referred to in it, and every person it names is its
               speaker, a co-speaker or a target ("everyone else" aside)
    speakers   gold_speakers equals the set of statement speakers and co-speakers
    subset     every gold multi-label name is a testimony-giver (A16)
    roster     the `witnesses` field, when present, contains every speaker, and one line of the prompt names them all
    cycle      has_cycle equals whether the edges attacking under some run policy (R3 and WEAK) contain a cycle
    holes      no unfilled template placeholder ({A}, {B}, {P}, {C}, ...) and no "None" left in a prompt
    others     an "everyone else is P" statement (form all_others) targets every other testifier
    label      a sentence that names a target followed by "is P" (the rule's attack word), two or more targets
               followed by "are (both, all) P", or accuses three or more people with it ("... are all P", "every one
               of ... is P"), carries the label PRED or WORD, so the literal policy P0 counts it
    claim      every claimer has a CLAIM statement and every CLAIM statement's speakers are claimers; a CLAIM statement
               states the claim (or a SAME nuance variant the row records); the binary question names the claim
    pred       a PRED statement contains the rule's attack word (the literal policy P0 rests on it)
    refs       a reference word is a pronoun or "the same witness/the latter/the former", lies inside its statement,
               stands for the speaker, a co-speaker or a target, and a he/she agrees with the referent's gender (a
               gendered title, else a first name of one gender in NLTK's names corpus) exactly when `mismatch` is off;
               "the former"/"the latter" is the first/last person named in its antecedent (latter_ante, coref_hard_intro)
    alias      no surface form (canonical name or alias) belongs to two people, ignoring case; no one-word name or
               one-word alias is also a word of another person's name ("Leo" beside "Caleb Leo")
    intro      a role alias ("the night guard") or a nickname is introduced as "<canonical name> is <alias>"
    silent     listed-but-silent witnesses never testify, are in `witnesses` and occur in the prompt
    overlap    no two mentions of a statement overlap
    cyclepol   cycle_policies equals the run policies (R1+CONTRA+WEAK too) whose labelled edges contain a cycle
    head       both prompts share the first head_len characters (unless q_first); no statement starts inside the head
    about      the witness a binary question asks about testifies and is named in the question
    layout     the recorded layout shows before the first statement (numbering, bullets, JSON, table, ...); a JSON
               layout parses as an array of {"statement"} objects, a table has its header, numbered items count 1..n
    hand       a prompt carrying a hand-written template phrase belongs to a row flagged handwritten (tests only)
    rule       the attack word is stated outside the testimony (the rule line)
    unrel      CLAIM, UNREL and speakerless statements have no targets
    vocab      labels, forms, beyond, layout, axes, shape and cycle_policies take values of their vocabularies
    shape      a random cycle graph's recorded shape (cycle2, cycle_odd, ...) names a cycle the graph has
    mentions   a person's name written in a statement (ungarbled rows) is recorded there as a mention or reference
    schema     a ladder.levels or ladder.sets row (with `level`) has every field of the row format and no unknown field
    nobody     a speakerless denial ("Nobody says that B is P") names someone no statement of the row is about
    escape     no backslash-escaped quote (\\" or \\') in a prompt
    dupname    no person's name repeats a word ("Rylan Rylan", "Ada-Ada"), case and accents ignored, initials and
               particles aside
    level0     an L0 row (organiser-like) has no roster or witness list: no `witnesses` field and nothing between the
               head and the first statement
    altroster  `gold_alt_roster`, when present, is per policy the grounded answer with the roster's listed
               non-testifiers counted
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from monologos import paths

POLICIES = {  # mirrors generator.POLICIES; a test asserts the two stay equal
    "R1": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP"},
    "R2": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS"},
    "R3": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA"},
    "P0": {"PRED", "WORD"},
}
RUN_POLICIES = {
    **POLICIES,
    "R1+CONTRA+WEAK": POLICIES["R1"] | {"CONTRA", "WEAK"},
    "LIT": {"PRED"},
    "LITU": {"PRED"},
    "LITF": {"PRED"},
}  # mirrors generator.RUN_POLICIES
WIDEST = set().union(*RUN_POLICIES.values())  # every label that attacks under some run policy
OWNER = re.compile(r"\b(?:from|by|of)\s+$", re.I)  # the noun before X owns the predicate
HOLE = re.compile(
    r"\{(?:A|B|C|D|P|L|K|N|E|X|A2|LIST)\}|\bNone\b(?!\s+[oOоО]\w{0,2}\b)"
)  # "None of the ...": English (garbled too)


def fold(t: str) -> str:
    """Case- and Unicode-form-insensitive text: NFKD, combining marks dropped, casefolded."""
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c)).casefold()


def grounded_iter(nodes: set[str], att: set[tuple[str, str]]) -> set[str]:
    """Grounded extension by labelling: IN when every attacker is OUT, OUT when some attacker is IN."""
    attackers: dict[str, set[str]] = {x: set() for x in nodes}
    for a, b in att:
        attackers.setdefault(b, set()).add(a)
        attackers.setdefault(a, set())
    inn: set[str] = set()
    out: set[str] = set()
    changed = True
    while changed:
        changed = False
        for x, ats in attackers.items():
            if x in inn or x in out:
                continue
            if ats <= out:
                inn.add(x)
                changed = True
            elif ats & inn:
                out.add(x)
                changed = True
    return inn


def grounded_brute(nodes: set[str], att: set[tuple[str, str]]) -> set[str]:
    """Least complete extension by testing every subset (n <= 12)."""
    xs = sorted(nodes | {y for e in att for y in e})
    attackers = {x: {a for a, b in att if b == x} for x in xs}

    def defended(s: frozenset, x: str) -> bool:
        return all(any((c, a) in att for c in s) for a in attackers[x])

    best = None
    for k in range(len(xs) + 1):
        for s in map(frozenset, itertools.combinations(xs, k)):
            if any((a, b) in att for a in s for b in s):
                continue
            if all(defended(s, x) == (x in s) for x in xs):  # complete: contains exactly what it defends
                if best is None or s < best:
                    best = s
        if best is not None:
            return set(best)  # the smallest complete extension found first is the least one
    raise AssertionError("no complete extension")


def has_cycle(att: set[tuple[str, str]]) -> bool:
    succ: dict[str, list[str]] = {}
    for a, b in att:
        succ.setdefault(a, []).append(b)
    state: dict[str, int] = {}
    for root in sorted(succ):
        if root in state:
            continue
        stack = [(root, iter(succ.get(root, [])))]
        state[root] = 1
        while stack:
            x, it = stack[-1]
            nxt = next(it, None)
            if nxt is None:
                state[x] = 2
                stack.pop()
            elif state.get(nxt) == 1:
                return True
            elif nxt not in state:
                state[nxt] = 1
                stack.append((nxt, iter(succ.get(nxt, []))))
    return False


def speakers_of(r: dict) -> set[str]:
    return {s for st in r["statements"] if st.get("speaker") for s in [st["speaker"], *st.get("co_speakers", [])]}


def derived(r: dict, policy: str) -> dict | None:
    """The row's answer under a run policy it stores no gold for (generator.derived_gold)."""
    from monologos import generator

    return generator.derived_gold(r, policy)


def check_graded(r: dict) -> list[tuple[str, str]]:
    """graded: a statement's label_dist sums to 1 and its label is a most probable one; gold_alt_label is the grounded
    answer once some statement takes another label of its distribution (it differs from gold under some policy)."""
    errs = []
    for s_ in r["statements"]:
        d = s_.get("label_dist")
        if d is None:
            continue
        if abs(sum(d.values()) - 1) > 0.01 or not d or d.get(s_["label"], 0) < max(d.values()) - 1e-9:
            errs.append(("graded", f"label {s_['label']} against {d} in {s_['text'][:40]!r}"))
    alt = r.get("gold_alt_label")
    if alt is not None:
        if not any(s_.get("label_dist") for s_ in r["statements"]):
            errs.append(("graded", "gold_alt_label without a graded statement"))
        if all(
            alt.get(p) == (r["gold"].get(p) if p in r["gold"] else derived(r, p)) for p in set(alt) | set(r["gold"])
        ):
            errs.append(("graded", "gold_alt_label equals gold"))
    return errs


def check_row(r: dict) -> list[tuple[str, str]]:
    """The schema, then every content invariant: a row that fails the schema (a legacy row) is still read for its
    content as far as its fields allow, so escape debris or a wrong label shows beside the schema failure."""
    errs: list[tuple[str, str]] = check_schema(r)
    try:
        return errs + check_content(r)
    except (KeyError, TypeError, IndexError) as e:
        if not errs:
            raise
        return errs + [("schema", f"content checks stopped: {type(e).__name__} {e}")]


def check_content(r: dict) -> list[tuple[str, str]]:
    """The row's answers against its graph: under every policy, the stored gold equals the grounded extension of
    the labelled edges (the iterative solver checked against brute force on small graphs), and both prompts carry
    it. Returns (kind, message) per violation."""
    errs: list[tuple[str, str]] = []
    errs += check_graded(r)
    mp, bp = r["multi_label_prompt"], r["binary_prompt"]
    spk = speakers_of(r)
    nodes = {x for e in r["edges"] for x in e[:2]} | spk
    small = len(nodes) <= 12
    for pol, labs in POLICIES.items():
        att = {(a, b) for a, b, lab in r["edges"] if lab in labs}
        bel = grounded_iter(nodes, att)
        if small and bel != grounded_brute(nodes, att):
            errs.append(("solver", f"{pol}: iterative and brute force disagree"))
        bel &= spk
        g = r["gold"].get(pol)
        if g is None:
            errs.append(("gold", f"{pol} missing"))
            continue
        yes = (r["about"] in bel) if r.get("about") else bool(bel & set(r["claimers"]))
        if sorted(g["multi_label"]) != sorted(bel):
            errs.append(("gold", f"{pol} multi {sorted(g['multi_label'])[:6]} != {sorted(bel)[:6]}"))
        if g["binary"] != ("yes" if yes else "no"):
            errs.append(("gold", f"{pol} binary {g['binary']}"))
        if not set(g["multi_label"]) <= spk:
            errs.append(("subset", f"{pol}: {sorted(set(g['multi_label']) - spk)[:4]}"))
        low = fold(mp)
        for x in g["multi_label"]:  # case and Unicode form ignored (S13): "Ἀθηνᾶ" upper-cases into combining marks
            if not re.search(rf"(?<!\w){re.escape(fold(x))}(?!\w)", low):
                errs.append(("reach", f"{pol}: {x[:60]!r} never in the prompt"))
    for pol in set(RUN_POLICIES) - set(POLICIES):  # the derived run policy (no stored gold): its answers reachable too
        bel = grounded_iter(nodes, {(a, b) for a, b, lab in r["edges"] if lab in RUN_POLICIES[pol]}) & spk
        low = fold(mp)
        for x in sorted(bel):
            if not re.search(rf"(?<!\w){re.escape(fold(x))}(?!\w)", low):
                errs.append(("reach", f"{pol}: {x[:60]!r} never in the prompt"))
    if "R1" in r["gold"] and (
        r["binary"] != r["gold"]["R1"]["binary"] or sorted(r["multi_label"]) != sorted(r["gold"]["R1"]["multi_label"])
    ):
        errs.append(("top", "top-level answers differ from gold R1"))
    forms = {x: set(f) | {x} for x, f in r.get("aliases", {}).items()}
    texts_m = []
    for st in r["statements"]:
        a, b = st["span"]
        texts_m.append(mp[a:b])
        if mp[a:b].rstrip(".") != st["text"].rstrip("."):
            errs.append(("spans", f"{st['text'][:50]!r} vs {mp[a:b][:50]!r}"))
        ms = sorted(st.get("mentions", []))
        if any(ms[k][0] < ms[k - 1][1] for k in range(1, len(ms))):  # "O'Will" and the "Will" inside it
            errs.append(("overlap", f"overlapping mentions in {st['text'][:50]!r}"))
        for s, e, x in st.get("mentions", []):
            if mp[s:e] not in forms.get(x, {x}):
                errs.append(("mention", f"{mp[s:e][:40]!r} for {x[:40]!r}"))
    if not r.get("q_first"):
        for st in r["statements"]:
            a, b = st["span"]
            if bp[a:b] != mp[a:b]:
                errs.append(("spans", f"binary span of {st['text'][:40]!r}"))
    need = Counter(st["text"].rstrip(".") for st in r["statements"])
    short = {t: k for t, k in need.items() if bp.count(t) < k}
    if short:
        errs.append(("same", f"{len(short)} statement texts fewer times in the binary prompt"))
    by_spk: dict[tuple[str, str, str], int] = Counter()
    for st in r["statements"]:
        for s in [st.get("speaker"), *st.get("co_speakers", [])]:
            for t in st.get("targets", []):
                by_spk[(s, t, st.get("label"))] += 1
    for a, b, lab in r["edges"]:
        if not by_spk.get((a, b, lab)):
            errs.append(("edge", f"{a[:30]}->{b[:30]} {lab} has no statement"))
    edge_set = {tuple(e) for e in r["edges"]}
    for st in r["statements"]:
        if st.get("label") not in WIDEST or not st.get("speaker"):  # WEAK too: an attack under R1+CONTRA+WEAK
            continue
        named = {x for *_, x in st.get("mentions", [])} | {x for *_, x in st.get("refs", [])}
        for t in st["targets"]:
            for s in [st["speaker"], *st.get("co_speakers", [])]:
                if (s, t, st["label"]) not in edge_set:
                    errs.append(("edge", f"statement {st['text'][:40]!r} has no edge {s[:20]}->{t[:20]}"))
            if st.get("form") != "all_others" and t not in named:
                errs.append(("names", f"target {t[:30]!r} not named in {st['text'][:50]!r}"))
        cast = {st["speaker"], *st.get("co_speakers", []), *st["targets"]}
        extra = {x for *_, x in st.get("mentions", [])} - cast
        if extra and st.get("form") != "all_others":
            errs.append(
                ("names", f"{sorted(extra)[0][:30]!r} named in {st['text'][:50]!r} but neither speaker nor target")
            )
    if "gold_speakers" in r and set(r["gold_speakers"]) != spk:
        errs.append(("speakers", f"gold_speakers {len(r['gold_speakers'])} vs statements {len(spk)}"))
    if "witnesses" in r and not spk <= set(r["witnesses"]):
        errs.append(("roster", f"speakers missing from witnesses: {sorted(spk - set(r['witnesses']))[:4]}"))
    if "has_cycle" in r:
        cyc = has_cycle({(a, b) for a, b, lab in r["edges"] if lab in WIDEST})
        if cyc != r["has_cycle"]:
            errs.append(("cycle", f"has_cycle {r['has_cycle']} but graph {cyc}"))
    for s_ in r["statements"]:
        if s_.get("form") == "all_others" and set(s_["targets"]) != spk - {s_["speaker"]}:
            errs.append(("others", f"{s_['speaker'][:30]} accuses {len(s_['targets'])} of {len(spk) - 1}"))
    P = r.get("attack_word") or ""
    many = re.compile(rf"(\bare all|\bevery one of\b.*\bis) {re.escape(P)}\.?$") if P else None
    tail = re.compile(rf"\s+is\s+{re.escape(P)}\b", re.I) if P else None
    plural = re.compile(rf"\s+are\s+(?:both\s+|all\s+)?{re.escape(P)}\b", re.I) if P else None
    for s_ in r["statements"]:
        if (
            tail
            and s_["label"] in ("SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA")
            and any(
                x in s_["targets"]
                and (tail.match(mp, e) or (len(s_["targets"]) >= 2 and plural.match(mp, e)))
                and not OWNER.search(mp, max(0, b - 12), b)  # "the testimony from X is P" says P of the testimony
                for b, e, x in s_.get("mentions", [])
            )
        ):
            errs.append(("label", f"{s_['label']} on a sentence stating 'is/are {P[:20]}': {s_['text'][:50]!r}"))
        if many and len(s_["targets"]) > 2 and s_["label"] not in ("PRED", "WORD") and many.search(s_["text"]):
            errs.append(("label", f"{s_['label']} on {s_['text'][:60]!r}"))
    for p in (mp, bp):
        m = HOLE.search(p)
        if m:
            errs.append(("holes", f"{m.group(0)!r} at {m.start()}"))
            break
    return errs + check_records(r) + check_vocab(r) + check_shape(r) + check_review(r)


PARTICLES = {
    "al",
    "el",
    "bin",
    "bint",
    "ibn",
    "ben",
    "abu",
    "van",
    "von",
    "de",
    "da",
    "der",
    "den",
    "la",
    "le",
    "di",
    "du",
    "del",
    "dos",
    "das",
}


def check_review(r: dict) -> list[tuple[str, str]]:
    """The nobody, escape, dupname, level0 and altroster invariants."""
    errs: list[tuple[str, str]] = []
    mp, bp, st = r["multi_label_prompt"], r["binary_prompt"], r["statements"]
    about = {t for s in st for t in s.get("targets", [])}
    for s in st:
        if s.get("form") == "nobody":
            hit = {x for *_, x in s.get("mentions", [])} & about
            if hit:
                errs.append(("nobody", f"speakerless denial about {sorted(hit)[0][:30]!r}, whom a statement is about"))
    if any(q in p for p in (mp, bp) for q in ('\\"', "\\'")):
        errs.append(("escape", "a backslash-escaped quote in the prompt"))
    persons = speakers_of(r) | {x for e in r["edges"] for x in e[:2]} | set(r.get("witnesses", []))
    for x in sorted(persons):  # initials and particles ("A. A. Milne", "Al-Ahmad Al-Jaber") may repeat
        toks = [fold(t) for t in x.split() if not re.fullmatch(r"\w\.", t) and fold(t) not in PARTICLES]
        if len(set(toks)) < len(toks) or any(t.count("-") == 1 and len(set(t.split("-"))) == 1 for t in toks):
            errs.append(("dupname", f"{x[:40]!r} repeats a word"))
            break
    if r.get("level") == 0:
        first = min((s["span"][0] for s in st), default=r.get("head_len", 0))
        if "witnesses" in r or (not r.get("q_first") and mp[r.get("head_len", 0) : first].strip()):
            errs.append(("level0", "an L0 row with a roster or a line before the first statement"))
    alt = r.get("gold_alt_roster")
    if alt is not None:
        spk = speakers_of(r)
        for pol, labs in POLICIES.items():
            if pol not in alt:
                errs.append(("altroster", f"{pol} missing"))
                continue
            att = {(a, b) for a, b, lab in r["edges"] if lab in labs}
            # the alternative answer counts listed non-testifiers; its nodes come from the row, never from the answer
            roster = set(r.get("witnesses") or [])
            bel = grounded_iter({x for e in r["edges"] for x in e[:2]} | spk | roster, att)
            ok = set(alt[pol]) <= bel and spk & bel <= set(alt[pol])
            if ok and roster and set(alt[pol]) != bel & (spk | roster):
                ok = False
            if not ok:
                errs.append(("altroster", f"{pol}: {sorted(alt[pol])[:4]} is not the grounded answer"))
    return errs


_MODEL_TEMPLATES: set[str] | None = None


def model_templates() -> set[str]:
    """Every template of the open-model wording: the families' judged lists and the lexicon export's sentences."""
    global _MODEL_TEMPLATES
    if _MODEL_TEMPLATES is None:
        out: set[str] = set()
        files = list(paths.WORDING.glob("*.judged.json")) + list(paths.WORDING_LEXICON.glob("wording-lex-*.json"))
        for f in files:
            try:
                w = json.loads(f.read_text(encoding="utf-8"))
            except OSError, ValueError:
                continue
            for k, v in w.items():
                if not k.startswith("_") and isinstance(v, list):
                    out.update(x for x in v if isinstance(x, str))
        _MODEL_TEMPLATES = out
    return _MODEL_TEMPLATES


def register_wording(directory: Path) -> None:
    """Read the staged judged lists used by a generator, including real-text rewrites."""
    templates = model_templates()
    for path in directory.glob("*.judged.json"):
        wording = json.loads(path.read_text(encoding="utf-8"))
        for key, values in wording.items():
            if not key.startswith("_") and isinstance(values, list):
                templates.update(t for t in values if isinstance(t, str))
    _PH_TEMPLATES.clear()


_PH_TEMPLATES: dict[str, list[re.Pattern]] = {}


def from_model(text: str) -> bool:
    """A statement without a recorded template whose text an open-model template containing a hand phrase renders
    (name slots as wildcards: a lexicon sentence with its speaker turned into a pronoun)."""
    low = text.lower()
    for ph in HAND_PHRASES:
        if ph.lower() not in low:
            continue
        if ph not in _PH_TEMPLATES:
            pats = []
            for t in model_templates():
                if ph.lower() in t.lower():
                    body = re.escape(t.lower())
                    body = re.sub(r"\\\{[a-z0-9]+\\\}", ".+?", body)
                    pats.append(re.compile(r"^\W*" + body.rstrip("\\.") + r"\W*$", re.S))
            _PH_TEMPLATES[ph] = pats
        if any(p_.match(low) for p_ in _PH_TEMPLATES[ph]):
            return True
    return False


HAND_PHRASES = [  # fixed wording of ladder.levels's HAND_* templates (a row using any of them must be `handwritten`)
    "Case file 17-B",
    "withdrew that accusation",
    "and then took it back",
    "wonders if",
    "the whole case falls apart",
    "No one has testified",
    "Nobody says that",
    "wrote a novel called",
    "played a fraud in a school play",
    "every one of",
    "The same witness",
    "is also known as",
    "both say that",
    "it is false that",
    "it is not the case that",
    "told me:",
    "themselves are",
    "everyone else here",
    "all the other witnesses",
    "Reply in JSON",
    "Answer with one word",
    "Based on the rule, should we accept",
    "Does the testimony establish",
    "List every witness whose testimony stands",
    "Who among the witnesses is credible",
    "Give the believable witnesses as a JSON array",
    "comma-separated list of names",
    "Take every witness at their word",
    "Each person's account is accepted unless",
    "is anything but honest",
    "is far from trustworthy",
    "left the stand",
    "in turn says that",
    "were heard next",
    "was questioned right after",
    "is a believable witness",
    "Testimony that only says an account is unconfirmed",
    "disputes that",
    "rejects the idea that",
    "admits that",
    "both also say that",
    # ladder.levels.IDIOMS (unseen_character_idiom) not found in any model wording ("shady" is)
    "two-faced",
    "a weasel",
    "a snake in the grass",
    "a wolf in sheep's clothing",
    "crooked",
    "a double-dealer",
    "a backstabber",
    "full of lies",
    "a smooth talker",
    "a bluffer",
    "a hypocrite",
]
TITLES = {
    "Dr.",
    "Mr.",
    "Mrs.",
    "Ms.",
    "Professor",
    "Officer",
    "Detective",
    "Judge",
    "Sergeant",
    "Inspector",
    "Agent",
    "Captain",
    "Father",
    "Sister",
    "Nurse",
    "Lieutenant",
}
HAND_FORMS = {
    "dneg",
    "retract",
    "question",
    "cond",
    "hedge",
    "nested",
    "nobody",
    "novel",
    "joint",
    "joint_claim",
    "claim_deny",
    "claim_deny_self",
    "quote1",
    "quote2",
    "quote3",
    "latter",
    "all_others",
}
# the open models' class lists (generator.CLASSES, recorded in row["model_wording"]) that replace a hand form or phrase:
# a form or phrase whose class list the row declares is model wording, not hand-written
FORM_KEY = {
    "dneg": "DNEG",
    "retract": "S_RETRACT",
    "question": "S_QUESTION",
    "cond": "S_COND",
    "hedge": "S_HEDGE",
    "nested": "S_NESTED",
    "nobody": "S_NOBODY",
    "novel": "S_NOVEL",
    "joint": "JOINT",
    "joint_claim": "JOINT_CLAIM",
    "claim_deny": "CLAIM_DENY",
    "claim_deny_self": "CLAIM_DENY",
    "quote1": "QUOTE1",
    "quote2": "QUOTE2",
    "quote3": "QUOTE3",
    "latter": "COREF_FRAMES",
    "all_others": "ALL_OTHERS",
}
PHRASE_KEYS = {
    "withdrew that accusation": "S_RETRACT",
    "and then took it back": "S_RETRACT",
    "wonders if": "S_QUESTION",
    "the whole case falls apart": "S_COND",
    "No one has testified": "S_NOBODY",
    "Nobody says that": "S_NOBODY",
    "wrote a novel called": "S_NOVEL",
    "played a fraud in a school play": "S_NOVEL",
    "every one of": "MANY",
    "The same witness": "COREF_SAME",
    "is also known as": "NICK",
    "both say that": "JOINT JOINT_CLAIM",
    "it is false that": "CLAIM_DENY K",
    "it is not the case that": "CLAIM_DENY K",
    "told me:": "QUOTE2 QUOTE3",
    "themselves are": "SELF",
    "everyone else here": "ALL_OTHERS",
    "all the other witnesses": "ALL_OTHERS",
    "Reply in JSON": "ANSWER_B_JSON",
    "Answer with one word": "ANSWER_B_WORD",
    "Based on the rule, should we accept": "BIN_Q_IMP",
    "Does the testimony establish": "BIN_Q_IMP",
    "List every witness whose testimony stands": "MULTI_Q_IMP",
    "Who among the witnesses is credible": "MULTI_Q_IMP",
    "Give the believable witnesses as a JSON array": "ANSWER_M_JSON",
    "comma-separated list of names": "ANSWER_M_COMMA",
    "Take every witness at their word": "RULES_NOWORD",
    "Each person's account is accepted unless": "RULES_NOWORD",
    "is anything but honest": "SINC_NEGV",
    "is far from trustworthy": "SINC_NEGV",
    "is a believable witness": "ABOUT_Q",
    "Testimony that only says an account is unconfirmed": "RULE_EXCEPTIONS",
    "disputes that": "DNEG K",
    "rejects the idea that": "DNEG K",
    "admits that": "SELF K",
    "two-faced": "IDIOMS",
    "a weasel": "IDIOMS",
    "a snake in the grass": "IDIOMS",
    "a wolf in sheep's clothing": "IDIOMS",
    "crooked": "IDIOMS",
    "a double-dealer": "IDIOMS",
    "a backstabber": "IDIOMS",
    "full of lies": "IDIOMS",
    "a smooth talker": "IDIOMS",
    "a bluffer": "IDIOMS",
    "a hypocrite": "IDIOMS",
}


def declared(r: dict, keys: str) -> bool:
    """Whether the row declares one of the class lists (a bare "K" stands for any commitment class "K<n>:<clarity>")."""
    mw = r.get("model_wording", [])
    return any(k in mw or (k == "K" and any(m.startswith("K") and ":" in m for m in mw)) for k in keys.split())


FUNCTION_NAMES = {"Nobody", "Witness", "Says", "That", "Not", "Believe", "Everyone", "Someone"}
PRONOUN = {"he": "he", "she": "she", "his": "he", "her": "she"}
TITLE_G = {"Mr.": "he", "Father": "he", "Mrs.": "she", "Ms.": "she", "Sister": "she"}
REF_WORDS = {"he", "she", "they", "his", "her", "the same witness", "the latter", "the former"}
_NAMES: dict[str, str] = {}


def gender(who: str) -> str | None:
    """ "he"/"she" from a gendered title, else from a first name listed under one gender only in NLTK's names corpus."""
    toks = who.split()
    if not toks:
        return None
    if toks[0] in TITLE_G:
        return TITLE_G[toks[0]]
    if toks[0] in TITLES:  # an ungendered title: unknown
        return None
    if not _NAMES:
        d = paths.NAMES
        if (d / "male.txt").exists() and (d / "female.txt").exists():
            m, f = (
                {x.strip() for x in (d / n).open(encoding="utf-8") if x.strip() and not x.startswith("#")}
                for n in ("male.txt", "female.txt")
            )
            _NAMES.update(dict.fromkeys(m - f, "he") | dict.fromkeys(f - m, "she"))
        _NAMES.setdefault("", "")
    return _NAMES.get(toks[0]) or None


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t).lower()


def check_records(r: dict) -> list[tuple[str, str]]:
    """The row's statement records against its text: claims said by claimers and stating the claim, spans, mentions,
    references and targets. Returns (kind, message) per violation."""
    errs: list[tuple[str, str]] = []
    st = r["statements"]
    mp, bp = r["multi_label_prompt"], r["binary_prompt"]
    claimers = set(r["claimers"])
    nuance_same = [n["variant"] for n in r.get("nuance", []) if n.get("claimer")]
    # claim
    said = set()
    for s in st:
        if s["label"] != "CLAIM":
            continue
        who = {s["speaker"], *s.get("co_speakers", [])} - {""}
        said |= who
        if who - claimers:
            errs.append(("claim", f"CLAIM by non-claimer {sorted(who - claimers)[0][:30]!r}"))
        low = norm(s["text"])
        if (
            s.get("form") != "commitment"
            and norm(r["claim"]) not in low
            and not any(norm(v) in low for v in nuance_same)
        ):
            errs.append(("claim", f"CLAIM statement does not state the claim: {s['text'][:60]!r}"))
    if claimers - said:
        errs.append(("claim", f"claimer {sorted(claimers - said)[0][:30]!r} never states the claim"))
    q = bp if r.get("q_first") else bp[-(len(r["claim"]) + 400) :]
    if not r.get("about") and norm(r["claim"]) not in norm(q):
        errs.append(("claim", "binary question does not name the claim"))
    # pred
    P = r.get("attack_word") or ""
    several = (r.get("spec") or {}).get("rule") == "several_attack_words"
    words = r.get("attack_words") or []
    if words:  # a rule with several attack words: each is in the prompt outside the testimony, and PRED uses one
        outside, pos = "", 0
        for s in sorted(st, key=lambda x: x["span"][0]):
            outside += mp[pos : s["span"][0]] + " "
            pos = s["span"][1]
        outside = norm(outside + mp[pos:])
        for x in words:
            if norm(x) not in outside:
                errs.append(("pred", f"rule lacks its attack word {x!r}"))
        for s in st:
            if s["label"] == "PRED" and not any(norm(x) in norm(s["text"]) for x in words):
                errs.append(("pred", f"PRED uses none of the rule's words {words}: {s['text'][:60]!r}"))
    for s in st:
        if s["label"] == "PRED" and not P:
            errs.append(("pred", f"PRED in a row whose rule has no attack word: {s['text'][:60]!r}"))
        elif s["label"] == "PRED" and not several and norm(P) not in norm(s["text"]):
            errs.append(("pred", f"PRED without the rule word {P!r}: {s['text'][:60]!r}"))
    # refs
    for s in st:
        a, b = s["span"]
        cast = {s["speaker"], *s.get("co_speakers", []), *s["targets"]}
        for x, y, who in s.get("refs", []):
            if not a <= x < y <= b:
                errs.append(("refs", f"reference outside its statement: {s['text'][:40]!r}"))
            if who not in cast:
                errs.append(("refs", f"{mp[x:y]!r} stands for {who[:30]!r}, not in {s['text'][:50]!r}"))
            word = mp[x:y].lower()
            if word not in REF_WORDS and not (declared(r, "COREF_SAME") and re.match(r"(?:the|this|that) \w", word)):
                errs.append(("refs", f"reference word {mp[x:y][:20]!r}"))
            g = PRONOUN.get(word)
            tg = gender(who)
            if g and tg and (g != tg) != bool(s.get("mismatch")):
                errs.append(("refs", f"{mp[x:y]!r} for {who[:30]!r}, mismatch={bool(s.get('mismatch'))}"))
        if s.get("mismatch") and "coref_mismatch" not in r["axes"]:
            errs.append(("refs", "a mismatched pronoun in a row without the coref_mismatch axis"))
    # former/latter: "the former" is the first and "the latter" the last person named in the antecedent (the sentence
    # that introduces the pair: form latter_ante or coref_hard_intro, the nearest one before)
    ordered = sorted(st, key=lambda s_: s_["span"][0])
    for i, s in enumerate(ordered):
        for x, y, who in s.get("refs", []):
            word = mp[x:y].lower()
            if word not in ("the former", "the latter"):
                continue
            ante = next(
                (t for t in reversed(ordered[:i]) if t.get("form") in ("latter_ante", "coref_hard_intro")), None
            )
            names = [m[2] for m in sorted(ante.get("mentions", []))] if ante else []
            want = (names[0] if word == "the former" else names[-1]) if names else None
            if len(set(names)) != 2:
                errs.append(("refs", f"{mp[x:y]!r} after an antecedent naming {len(set(names))} people, not two"))
            elif who != want:
                errs.append(
                    (
                        "refs",
                        f"{mp[x:y]!r} stands for {who[:30]!r}, but the antecedent's "
                        f"{word.split()[1]} is {str(want)[:30]!r}",
                    )
                )
    # alias
    owner: dict[str, set[str]] = defaultdict(set)
    persons = speakers_of(r) | {x for e in r["edges"] for x in e[:2]} | set(r.get("witnesses", []))
    for x in persons:
        owner[x.lower()].add(x)
    for x, fs in r.get("aliases", {}).items():
        for f in fs:
            owner[f.lower()].add(x)
    clash = {f: o for f, o in owner.items() if len(o) > 1}
    singles = {x.lower() for x in persons if len(x.split()) == 1}  # "Leo" beside "Caleb Leo" reads as one person
    for x in persons:
        toks = [t for t in x.lower().split() if t.capitalize() not in TITLES and t not in ("dr.", "mr.", "mrs.", "ms.")]
        if len(x.split()) > 1 and set(toks) & singles:  # a title word ("Judge") is no name token
            clash.setdefault(x.lower(), {x, *(set(toks) & singles)})
    name_toks: dict[str, set[str]] = defaultdict(set)  # a one-word alias must not be a word of another's name
    for x in persons:
        for t in x.split():
            if t not in TITLES and t != "Prof.":
                name_toks[t.lower()].add(x)
    for x, fs in r.get("aliases", {}).items():
        for f in fs[1:]:
            if len(f.split()) == 1 and not f.startswith("the ") and name_toks.get(f.lower(), set()) - {x}:
                clash.setdefault(f.lower(), {x} | name_toks[f.lower()])
    if clash:
        f, o = next(iter(clash.items()))
        errs.append(("alias", f"{f[:30]!r} names {len(o)} people"))
    # silent
    sil = set(r.get("silent", []))
    if sil & speakers_of(r):
        errs.append(("silent", f"silent witness testifies: {sorted(sil & speakers_of(r))[0][:30]!r}"))
    for x in sil:
        if x.lower() not in mp.lower():
            errs.append(("silent", f"silent witness {x[:30]!r} not in the prompt"))
    if sil - set(r.get("witnesses", [])):
        errs.append(("silent", "silent witness missing from witnesses"))
    # cyclepol
    if "cycle_policies" in r:
        want = [p for p, labs in RUN_POLICIES.items() if has_cycle({(a, b) for a, b, lab in r["edges"] if lab in labs})]
        if sorted(want) != sorted(r["cycle_policies"]):
            errs.append(("cyclepol", f"{r['cycle_policies']} vs {want}"))
    # head
    h = r.get("head_len", 0)
    if not r.get("q_first") and bp[:h] != mp[:h]:
        errs.append(("head", "prompts differ inside the head"))
    if any(s["span"][0] < h for s in st):
        errs.append(("head", "a statement starts inside the head"))
    # about
    if r.get("about"):
        if r["about"] not in speakers_of(r):
            errs.append(("about", f"{r['about'][:30]!r} does not testify"))
        tail = bp if r.get("q_first") else bp[-(len(r["about"]) + 300) :]
        forms = [r["about"], *r.get("aliases", {}).get(r["about"], [])]
        if not any(f in tail for f in forms):
            errs.append(("about", "the binary question does not name the witness"))
    # layout
    lay = r.get("layout")
    first = min((s["span"][0] for s in st), default=0)
    pre = mp[max(0, first - 20) : first]
    mark = {
        "numbered": r"\d+\. $",
        "paren": r"\(\d+\) $",
        "bullet": r"- $",
        "statement": r"Statement \d+: $",
        "markdown": r"\* $",
        "json": r'\{"statement": "$',
        "table": r"\| $",
        "md_numbered": r"\n\d+\. $",
        "md_bullets": r"\n[-*] $",
    }.get(lay)  # a markdown list may open with a non-testimony line (a nickname)
    if st and mark and not re.search(mark, pre):
        errs.append(("layout", f"layout {lay} but the first statement follows {pre[-12:]!r}"))
    if st and lay in ("lines", "prose", "joined", "dialogue") and re.search(r"(\d+\. |\(\d+\) |^- |\* )$", pre):
        errs.append(("layout", f"layout {lay} but a list marker precedes the first statement"))
    if st and lay in ("json", "table", "numbered", "paren", "statement", "md_numbered"):
        a0 = min(s_["span"][0] for s_ in st)
        b0 = max(s_["span"][1] for s_ in st)
        h = r.get("head_len", 0)
        if lay == "json":
            try:
                block = mp[mp.find("[\n", h) : mp.find("\n]", b0) + 2]
                items = json.loads(block, strict=False)  # garbling may leave a raw tab inside a string
                ok = isinstance(items, list) and all(isinstance(x, dict) and set(x) == {"statement"} for x in items)
            except ValueError:
                ok = False
            if not ok:
                errs.append(("layout", "json layout is not a JSON array of statements"))
        elif lay == "table" and "| Testimony |\n|---|\n" not in mp[h:a0]:
            errs.append(("layout", "table layout without its header"))
        elif lay in ("numbered", "paren", "statement", "md_numbered"):
            num = {
                "numbered": r"(?m)^(\d+)\. ",
                "paren": r"(?m)^\((\d+)\) ",
                "statement": r"(?m)^Statement (\d+): ",
                "md_numbered": r"(?m)^(\d+)\. ",
            }[lay]
            ks = [int(m.group(1)) for m in re.finditer(num, mp[h:b0])]
            if ks[:1] != [1] or ks != list(range(1, len(ks) + 1)):
                errs.append(("layout", f"{lay} items are not numbered 1..n: {ks[:6]}"))
    wit = r.get("witnesses")
    if wit and not any(all(x.lower() in ln for x in wit) for ln in mp.lower().split("\n")):
        errs.append(("roster", "no roster line lists every witness of the `witnesses` field"))
    # hand
    if not r.get("handwritten"):
        hand_forms = sorted(
            {f for f in {s_.get("form") for s_ in st} & HAND_FORMS if not declared(r, FORM_KEY[f])}
            | {s_.get("form") for s_ in st if (s_.get("form") or "").startswith("coref_hard")}
        )
        if hand_forms or (r.get("layout") == "dialogue" and not declared(r, "DIALOGUE")):
            errs.append(
                ("hand", f"hand-written form {(hand_forms or ['dialogue'])[0]!r} in a row not flagged handwritten")
            )
        model_txt = [
            s_["text"].lower()
            for s_ in st
            if s_.get("template") in model_templates() or (not s_.get("template") and from_model(s_["text"]))
        ]
        for ph in HAND_PHRASES:
            if ph in PHRASE_KEYS and declared(r, PHRASE_KEYS[ph]):
                continue
            rest_m, rest_b = mp.lower(), bp.lower()
            for t in model_txt:  # a phrase inside open-model wording (judged lists, lexicon) is not a hand template
                if ph.lower() in t:
                    rest_m, rest_b = rest_m.replace(t, ""), rest_b.replace(t, "")
            if ph.lower() in rest_m or ph.lower() in rest_b:
                errs.append(("hand", f"hand-written phrase {ph!r} in a row not flagged handwritten"))
                break
    # intro
    for x, fs in r.get("aliases", {}).items():
        for f in fs[1:]:
            if not (f.startswith("the ") or re.search(rf"is also known as {re.escape(f)}(?!\w)", mp)):
                continue
            if not re.search(rf"(?i)(?<!\w){re.escape(x)}\s+is\s+(also known as\s+)?{re.escape(f)}(?!\w)", mp) and not (
                declared(r, "ROLE_LINE NICK")
                and any(
                    x in ln and f.lower() in ln.lower()  # a role that opens
                    for ln in mp.split("\n")
                )
            ):  # its line is capitalised
                errs.append(("intro", f"alias {f[:30]!r} of {x[:30]!r} is never introduced with the name"))
    # rule: the rule's attack word is stated outside the testimony (the rule line), in both prompts
    if P:
        for prompt, name in ((mp, "multi"),) + (() if r.get("q_first") else ((bp, "binary"),)):
            rest, last = [], 0
            for a, b in sorted(s_["span"] for s_ in st):
                rest.append(prompt[last:a])
                last = max(last, b)
            rest.append(prompt[last:])
            if norm(P) not in norm(" ".join(rest)):
                errs.append(("rule", f"the attack word {P!r} is not stated outside the testimony ({name})"))
                break
    # mentions: a person's name written in a statement is recorded as a mention or a reference there (ungarbled
    # rows; wild names that are also template words, like "Witness" or "Nobody", aside)
    if "garble" not in r.get("axes", []):
        people = {x for x in persons if 3 <= len(x) <= 60 and x not in FUNCTION_NAMES}
        maxw = max((len(x.split()) for x in people), default=1)
        for s in st:
            named = {x for *_, x in s.get("mentions", [])} | {x for *_, x in s.get("refs", [])}
            a0 = s["span"][0]
            cov = [(x - a0, y - a0) for x, y, _ in s.get("mentions", []) + s.get("refs", [])]
            toks = [(m.start(), m.end()) for m in re.finditer(r"\S+", s["text"])]
            hit = None
            for i in range(len(toks)):
                for k in range(1, min(maxw, len(toks) - i) + 1):
                    cand = s["text"][toks[i][0] : toks[i + k - 1][1]].rstrip(".,;:!?\"”'’)").lstrip("\"“'(")
                    if (
                        cand in people
                        and cand not in named
                        and not any(x <= s["text"].find(cand, toks[i][0]) < y for x, y in cov)
                    ):
                        hit = cand
            if hit:
                errs.append(("mentions", f"{hit[:30]!r} written in {s['text'][:50]!r} but not recorded"))
    # unrel
    for s in st:
        if (s["label"] in ("CLAIM", "UNREL") or not s["speaker"]) and s["targets"]:
            errs.append(("unrel", f"{s['label']} statement with targets: {s['text'][:50]!r}"))
    return errs


LABELS = set(POLICIES["R3"]) | {"NEG", "SUPPORT", "WEAK", "OTHER", "UNREL", "CLAIM"}
FORMS = {
    None,
    "irrelevant",
    "coref_lead",
    "coref",
    "coref_ante",
    "latter",
    "latter_ante",
    "dneg",
    "retract",
    "question",
    "cond",
    "hedge",
    "nested",
    "nobody",
    "novel",
    "joint",
    "self",
    "vouch_after",
    "repeat",
    "quote1",
    "quote2",
    "quote3",
    "joint_claim",
    "all_others",
    "cross_component",
    "second_claim",
    "claim_deny",
    "claim_deny_self",
    "contra_claim",
    "near_claim",
    "commitment",
    "commit_attack",
    "commit_control",
} | {
    f"coref_hard_{k}"
    for k in (
        "target",
        "target_adds",
        "two_back",
        "cataphora",
        "intro",
        "former_latter",
        "possessive",
        "plural",
        "intervening",
        "neutral",
    )
}
BEYOND = {"no_claimer", "joint", "self", "vouch_after", "repeat", "joint_claim", "claim_deny", "contra_claim"}
LAYOUTS = {
    "lines",
    "numbered",
    "paren",
    "bullet",
    "statement",
    "prose",
    "joined",
    "markdown",
    "json",
    "table",
    "dialogue",
    "mixed",
    "md_numbered",
    "md_bullets",
}
AXES = {
    "scale",
    "cycle",
    "names",
    "many",
    "coref",
    "struct",
    "prompt",
    "garble",
    "claim",
    "beyond",
    "coref_hard",
    "coref_mismatch",
}
SHAPE = re.compile(
    r"(train|chain|fanout|fanin|diamond|tree|dag|mixed|cycle2|cycle_odd|cycle_even|cycle_tail|"
    r"cycle_multi|fan_out|fan_in|dag_sparse|dag_dense|self_attack|mutual_pair_in_dag|cycle_with_tail|"
    r"star_of_chains|given|dag\d+|cyc\d+|uniform-(?:dag|cyc)\d+|scale\d+|scale-[\d-]+|deep500|irrelevant)"
)


def check_vocab(r: dict) -> list[tuple[str, str]]:
    """Every categorical field takes a value of its vocabulary (a misspelt label or form changes what the scorers and
    reports count)."""
    errs = []
    for s in r["statements"]:
        if s["label"] not in LABELS:
            errs.append(("vocab", f"label {s['label']!r}"))
        if s.get("form") not in FORMS:
            errs.append(("vocab", f"form {s.get('form')!r}"))
    if {e[2] for e in r["edges"]} - LABELS:
        errs.append(("vocab", "edge label"))
    if set(r.get("beyond", [])) - BEYOND:
        errs.append(("vocab", f"beyond {sorted(set(r['beyond']) - BEYOND)}"))
    if r.get("layout") not in LAYOUTS:
        errs.append(("vocab", f"layout {r.get('layout')!r}"))
    bad_ax = {a for a in r["axes"] if a not in AXES and not re.fullmatch(r"A\d+|coref_hard_\w+", a)}
    if bad_ax:
        errs.append(("vocab", f"axes {sorted(bad_ax)}"))
    if not all(SHAPE.fullmatch(p) for p in str(r.get("shape")).split("+")):
        errs.append(("vocab", f"shape {r.get('shape')!r}"))
    if set(r.get("cycle_policies", [])) - set(RUN_POLICIES):
        errs.append(("vocab", "cycle_policies"))
    return errs


def check_shape(r: dict) -> list[tuple[str, str]]:
    """A random cycle graph's recorded `shape` names the graph it got (level rows; spec rows are ladder.realised's)."""
    import networkx as nx

    kind = r.get("shape", "")
    if kind not in ("cycle2", "cycle_odd", "cycle_even", "cycle_tail", "cycle_multi"):
        return []
    att = {(a, b) for a, b, lab in r["edges"] if lab in POLICIES["R3"] and a != b}
    cyc = list(nx.simple_cycles(nx.DiGraph(list(att)), length_bound=8))
    lens = {len(c) for c in cyc}
    ok = {
        "cycle2": 2 in lens,
        "cycle_odd": any(k % 2 for k in lens),
        "cycle_even": any(k % 2 == 0 for k in lens),
        "cycle_tail": bool(lens),  # "many" edges may put every node on a cycle: no tail to require
        "cycle_multi": len(lens) >= 2 or len(cyc) >= 2,
    }[kind]
    return [] if ok else [("shape", f"shape {kind} but cycles of length {sorted(lens)}")]


ROW_KEYS = {
    "id",
    "binary_prompt",
    "multi_label_prompt",
    "binary",
    "multi_label",
    "gold",
    "shape",
    "generator",
    "attack_word",
    "claim",
    "claimers",
    "edges",
    "statements",
    "head_len",
    "tier",
    "axes",
    "handwritten",
    "has_cycle",
    "cycle_policies",
    "layout",
    "aliases",
    "level",
    "offensive",
    "beyond",
    "nuance",
    "gold_speakers",
    "breaks",
}
ROW_OPTIONAL = {
    "spec",
    "coref_hard",
    "about",
    "q_first",
    "witnesses",
    "silent",
    "family",
    "gen4",
    "sensitive",
    "commitment",
    "attack_words",
    "label_uncertain",
    "gold_alt_roster",
    "model_wording",
    "answers",
    "gold_alt_label",
    "family_id",
    "scaffold_family",
}
STATEMENT_KEYS = {"speaker", "label", "targets", "text", "span", "mentions", "refs"}
STATEMENT_OPTIONAL = {"form", "co_speakers", "mismatch", "label_dist", "template", "wording_sources"}


def check_schema(r: dict) -> list[tuple[str, str]]:
    """ladder.levels and ladder.sets rows (they carry `level`) have every field of the row format and no unknown one (a
    misspelt key hides a field from every check that reads it)."""
    if "level" not in r:
        return []
    errs = []
    if ROW_KEYS - set(r):
        errs.append(("schema", f"missing {sorted(ROW_KEYS - set(r))[:4]}"))
    if set(r) - ROW_KEYS - ROW_OPTIONAL:
        errs.append(("schema", f"unknown {sorted(set(r) - ROW_KEYS - ROW_OPTIONAL)[:4]}"))
    for s in r.get("statements", []):
        if STATEMENT_KEYS - set(s) or set(s) - STATEMENT_KEYS - STATEMENT_OPTIONAL:
            errs.append(("schema", f"statement fields {sorted(set(s) ^ STATEMENT_KEYS)[:4]}"))
            break
    return errs


def check_rows(rows: list[dict]) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    ids = Counter(r["id"] for r in rows)
    dup = [i for i, k in ids.items() if k > 1]
    if dup:
        out["ids"] = [f"duplicate {i}" for i in dup[:20]]
    for r in rows:
        for code, msg in check_row(r):
            out.setdefault(code, []).append(f"{r['id']}: {msg}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--max", type=int, default=5, help="examples printed per invariant")
    ap.add_argument("--wording", type=Path, action="append", default=[], help="staged judged wording directory")
    a = ap.parse_args()
    for directory in a.wording:
        if not any(directory.glob("*.judged.json")):
            ap.error(f"--wording {directory}: no *.judged.json there")
        register_wording(directory)
    if missing := [f for f in a.files if not f.is_file()]:
        ap.error(f"{missing[0]}: no such file")
    rows = []
    for f in a.files:
        for n, x in enumerate(f.open(encoding="utf-8"), 1):
            if x.strip():
                try:
                    rows.append(json.loads(x))
                except json.JSONDecodeError as e:
                    ap.error(f"{f}:{n}: not a JSON line ({e})")
    if not rows:
        ap.error("no rows to check")
    if not all("statements" in r and "head_len" in r for r in rows):
        ap.error("not ladder rows (no statements or head_len): the checker reads monologos.ladder output")
    res = check_rows(rows)
    print(f"{len(rows)} rows, {len(a.files)} files" + ("" if res else ": every invariant holds"))
    for code, msgs in sorted(res.items()):
        print(f"FAIL {code}: {len(msgs)}")
        for m in msgs[: a.max]:
            print("   ", m)
    sys.exit(1 if res else 0)


if __name__ == "__main__":
    main()
