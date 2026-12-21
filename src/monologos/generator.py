"""The first labelled-puzzle generator: PART-style puzzles with labelled testimony, used for the early training sets
of the tagger and for the stress sets.

Graphs: the training graphs, or new shapes (chain, fan-out, fan-in, diamond, tree, random DAG, mixed). Each edge
carries a label from the scheme in docs/architecture.md (PRED: "B is <the preamble's word>"; WORD: another attack word; SINC,
CRED, BIAS, INCONS, COMP, CONTRA), and distractor sentences carry WEAK, SUPPORT, NEG or OTHER; witnesses outside the
graph say UNREL things. Gold answers are computed under each attack policy (POLICIES), so the label scheme, not a
guess about the organisers' generator, is what the data records.

Wording comes from one open-weight model per puzzle (`wording` command; `judge` keeps items a model of another
family reads as the intended label), so puzzles can be grouped by wording source for leave-one-generator-out tests.
Every testimony sentence is recorded with its character span, speaker, label, targets and name spans.

    python -m monologos.generator wording --model gemma4:26b --out W.json
    python -m monologos.generator judge W.json --model qwen3.6:35b-a3b --out W.judged.json
    python -m monologos.generator render W.judged.json --n 1000 --out set.jsonl [--shapes ...] [--level 3]
    python -m monologos.generator wording W.judged.json --model gemma4:26b --out W.v.json   # add lists W lacks

Negated forms (DEFSV: "B is not honest" said as "A denies that B is honest") are asked for in two styles and join
their label's list at render, so sets rendered from lists without them are unchanged.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path

from monologos import (
    labelnorm,
    paths,
    rules_reader,
    stress,
)

ATTACK_LABELS = ["PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA"]
SAFE_LABELS = ["WEAK", "SUPPORT", "NEG", "OTHER"]
POLICIES = {  # which labels are attack edges (docs/architecture.md, policies R1-R3); P0 is the literal reading
    "R1": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP"},
    "R2": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS"},
    "R3": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA"},
    "P0": {"PRED", "WORD"},
}
# Policies a run may decode under: POLICIES plus R1+CONTRA+WEAK, a policy studied for the runs. Rows carry gold only for POLICIES; the gold
# of another run policy is derived from the row's labelled edges (derived_gold).
RUN_POLICIES = {
    **POLICIES,
    "R1+CONTRA+WEAK": POLICIES["R1"] | {"CONTRA", "WEAK"},
    "LIT": {
        "PRED"
    },  # only the rule's own attack relation; the submitted runs (organiser README at the test release: "Answers must strictly follow the instruction in the prompt")
    "LITU": {
        "PRED"
    },  # variant: LIT, plus a tagger attack on a line stating "T is P" with the rule's own phrase P (pipeline.lit_rule_word)
    "LITF": {"PRED"},
}  # variant: LITU, and when P occurs verbatim in the testimony, PRED only on lines containing P (pipeline.lit_phrase_only)
if os.environ.get("PART_LIV") == "1":  # assertion_gate: LIT plus the parser's own line
    RUN_POLICIES["LIV"] = {"PRED"}  # readings over the scored pairs, the offline decode as a live policy


def lit_rule_match(line: str, P: str) -> bool:
    """Whether a testimony line triggers LITU's line-wide R1-to-PRED promotion."""
    pn = " ".join((P or "").casefold().split())
    return bool(pn) and bool(
        re.search(
            r"\b(?:is|are|was|were|'s)(?: all| both)? " + re.escape(pn) + r"(?![a-z])",
            " ".join(line.casefold().split()),
        )
    )


def lit_phrase_match(line: str, P: str) -> bool:
    """Whether a testimony line contains the rule phrase under LITF's word boundaries."""
    pn = " ".join((P or "").casefold().split())
    return bool(pn) and bool(re.search(r"(?<![a-z])" + re.escape(pn) + r"(?![a-z])", " ".join(line.casefold().split())))


def derived_gold(r: dict, policy: str) -> dict | None:
    """The answers of a labelled row under any run policy, by the generators' rule (grounded extension over the row's
    edges, answer = believed speakers, yes when a believed speaker claims, or for a question about one witness
    (row["about"]) when that witness is believed). None when the same rule does not reproduce every stored gold of the
    row (a convention beyond it), so it is not trusted."""
    if "edges" not in r or "claimers" not in r:
        return None
    spk = set(r.get("gold_speakers") or {s["speaker"] for s in r.get("statements", []) if s.get("speaker")})
    nodes = spk | {x for e in r["edges"] for x in e[:2]}

    def under(labs: set[str], edges: set | None = None) -> dict:
        bel = (
            rules_reader.grounded(
                nodes, {(a, b) for a, b, lab in r["edges"] if lab in labs} if edges is None else edges
            )
            & spk
        )
        yes = (r["about"] in bel) if r.get("about") else bool(bel & set(r["claimers"]))  # a question about one
        return {"binary": "yes" if yes else "no", "multi_label": sorted(bel)}  # witness (rowcheck's rule)

    for pol, g in (r.get("gold") or {}).items():
        if pol in POLICIES and under(POLICIES[pol]) != {"binary": g["binary"], "multi_label": sorted(g["multi_label"])}:
            return None
    if policy in ("LITU", "LITF"):
        from monologos import pipeline  # lazy: share runtime text preparation without a module-load cycle

        prompt = r.get("multi_label_prompt") or r.get("binary_prompt")
        if not isinstance(prompt, str) or "statements" not in r:
            return None  # phrase-sensitive gold needs the rule and labelled testimony text
        framed = rules_reader.FRAMED.copy()
        try:
            p = pipeline.parse(prompt, True)
        finally:
            rules_reader.FRAMED.clear()
            rules_reader.FRAMED.update(framed)
        P = p.attack or ""
        p_used = any(lit_phrase_match(line, P) for line in p.lines)
        normalized = {}
        for line in p.lines:
            normalized.setdefault(rules_reader.norm(line), []).append(line)
        sources = {}
        for st in r["statements"]:
            text = rules_reader.clean(pipeline.prepare(st["text"])) or rules_reader.clean(st["text"])
            key = rules_reader.norm(text)
            lines = normalized.get(key) or [ln for n, ls in normalized.items() if key in n for ln in ls] or [text]
            for a in {st.get("speaker"), *st.get("co_speakers", [])}:
                for b in st.get("targets", []):
                    sources.setdefault((a, b, st.get("label")), []).extend(lines)
        edges = set()
        for a, b, lab in r["edges"]:
            lines = sources.get((a, b, lab))
            if not lines:
                return None  # no source line for this labelled edge
            for line in lines:
                attack = lab == "PRED" or (lab in POLICIES["R1"] and lit_rule_match(line, P))
                if attack and (policy != "LITF" or not p_used or lit_phrase_match(line, P)):
                    edges.add((a, b))
        return under(RUN_POLICIES[policy], edges)
    return under(RUN_POLICIES[policy])


DEFS = {  # what each label means, for the wording model and the judge (from the testimony-defeater literature)
    "SINC": "witness {A} says that {B} is lying, is insincere or deliberately deceives (an accusation about {B}'s "
    "honesty)",
    "CRED": "witness {A} says that {B}, or {B}'s testimony, cannot be trusted or relied on, or should not be believed "
    "(an accusation about {B}'s credibility, without saying why)",
    "BIAS": "witness {A} says that {B} has a motive, interest or relationship that makes {B}'s testimony partial (for "
    "example {B} was paid, is the defendant's friend, wants revenge)",
    "INCONS": "witness {A} says that {B} contradicted themselves or changed their story",
    "COMP": "witness {A} says that {B} was not in a position to know what {B} reports (was not there, could not see, "
    "was drunk, has poor eyesight)",
    "CONTRA": "witness {A} says that what {B} stated is false or that the opposite of {B}'s statement is true",
    "WEAK": "witness {A} says that {B}'s account is not confirmed or corroborated by anyone else, without saying it is "
    "false or that {B} is dishonest",
    "SUPPORT": "witness {A} vouches for {B}: {B} is honest, reliable or telling the truth",
    "NEG": "witness {A} denies an accusation against {B}: {B} is not lying, {B} did not deceive anyone",
    "OTHER": "witness {A} says something neutral about {B} that has nothing to do with {B}'s honesty, reliability or "
    "testimony (for example where {B} lives or what {B} did that day)",
}
DEFS2 = {  # two targets in one sentence
    "SINC2": "witness {A} says that both {B} and {D} are lying",
    "CRED2": "witness {A} says that neither {B} nor {D} can be trusted or believed",
}
DEFSV = {  # negated forms of a label, merged into its list at render ("KEY~" -> KEY; two styles, so a minority)
    "SINC~": "witness {A} denies, disputes or doubts that {B} is honest or telling the truth (an accusation about "
    "{B}'s honesty made by negating a virtue)",
    "CRED~": "witness {A} denies, disputes or doubts that {B} is reliable, trustworthy or believable (an accusation "
    "about {B}'s credibility made by negating a virtue)",
    "SUPPORT~": "witness {A} says they have no doubt, or cannot deny, that {B} is honest or reliable (vouching for {B} "
    "with a negated doubt)",
}
STYLES = [
    "plain reported speech, as in a court summary",
    "direct speech with quotation marks around what the witness said",
    "passive voice or a sentence that does not start with the witness's name",
    "a police report or transcript, formal and varied in verbs",
    "everyday conversational language, with a short reason or detail added",
]
LISTS = {  # key: (placeholders each item must contain, what to ask for)
    "ATTACKS": (
        (),
        "words or short phrases P that complete 'X is P' and say that a person's testimony cannot be "
        "trusted (for example 'a liar'); no placeholders",
    ),
    "FRAMES": (
        ("{A}", "{C}"),
        "sentence frames in which witness {A} testifies statement {C}, with {C} at the end "
        "(for example 'In court, {A} declared that {C}'); vary verbs and structure",
    ),
    "UNRELATED": (
        (),
        "short concrete statements about an everyday event (for example 'the bus left early'), "
        "lower-case, no names, no placeholders or curly braces, no final full stop",
    ),
    "RULES": (
        ("{P}",),
        "wordings of the rule: a witness is believed unless there is believable testimony that they "
        "are {P}; one or two sentences",
    ),
    "BIN_Q": (("{C}",), "final questions asking whether statement {C} can be believed, ending with '?'"),
    "MULTI_Q": ((), "final questions asking which of the witnesses can be believed, ending with '?'"),
    "NAMES": ((), "first names of people from many countries and cultures, one name each, no surnames"),
    "SURNAMES": ((), "surnames from many countries and cultures, one each"),
    "TITLES": ((), "short titles or ranks written before a surname (for example 'Dr.' or 'Officer')"),
    "ROSTER": (
        ("{LIST}",),
        "sentences that introduce the witnesses of a case, where {LIST} is the list of their "
        "names (for example 'The witnesses are {LIST}.')",
    ),
}
SENT_NEED = ("{A}", "{B}")


def valid(item: str, need: tuple[str, ...]) -> bool:
    rest = item
    for ph in need:
        rest = rest.replace(ph, "", 1)
    return all(item.count(ph) == 1 for ph in need) and "{" not in rest and "}" not in rest


def _items(prompt: str, model: str, tag: str) -> list[str]:
    from monologos import llm

    schema = {
        "type": "object",
        "required": ["items"],
        "properties": {"items": {"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 20}},
    }
    try:
        got = llm.ask_json("ollama", prompt, tag, schema=schema, model=model, timeout=3600).get("items", [])
    except Exception as e:
        print(f"failed {tag}: {e}", file=sys.stderr)
        return []
    return [str(next(iter(x.values()), "")) if isinstance(x, dict) else str(x) for x in got]


def make_wording(model: str, base: dict | None = None) -> dict:
    """Ask the model for each list and, per label, for whole testimony sentences in several styles; keys already in
    `base` are kept as they are."""
    out: dict[str, list[str]] = dict(base or {})
    for key, (need, what) in LISTS.items():
        if key in out:
            continue
        items = _items(
            f"Write 12 different {what}. They are for a logic puzzle about witness testimony. Keep each "
            f'placeholder in curly braces exactly as written. Return JSON: {{"items": [strings]}}.',
            model,
            f"argpart2-{key}",
        )
        keep = [x.strip().rstrip(".") if key in ("ATTACKS", "UNRELATED", "FRAMES") else x.strip() for x in items]
        out[key] = sorted({x for x in keep if valid(x, need) and (key != "FRAMES" or x.endswith("{C}"))})
        print(f"{key}: {len(out[key])}/{len(items)}", file=sys.stderr)
    for key, d in {**DEFS, **DEFS2, **DEFSV}.items():
        if key in out:
            continue
        need = SENT_NEED + (("{D}",) if key.endswith("2") else ())
        got: set[str] = set()
        for style in STYLES[:2] if key in DEFSV else STYLES:
            items = _items(
                f"A logic puzzle about a court case lists what witnesses said. Write 10 different sentences of that "
                f"list in which {d}. Style: {style}. Use the placeholders {', '.join(need)} for the witnesses' names, "
                f"each exactly once, and no other names or placeholders. Each sentence must report a single "
                f'statement and say who made it. Return JSON: {{"items": [strings]}}.',
                model,
                f"argpart2-{key}",
            )
            got |= {x.strip() for x in items if valid(x.strip(), need)}
        out[key] = sorted(got)
        print(f"{key}: {len(out[key])}", file=sys.stderr)
    return out


JUDGE = """A sentence from a list of what witnesses said in a court case:

"{s}"

Which description fits what {A} says about {B}? Choose one.
{opts}
Return JSON {{"label": one of the letters}}."""


def judge(lists: dict, model: str) -> dict:
    """Keep the sentences a model of another family reads as their intended label (one-of-ten choice)."""
    from monologos import llm

    keys = list(DEFS)
    letters = "ABCDEFGHIJ"
    opts = "\n".join(f"{letters[i]}. {DEFS[k].replace('{A}', 'Kim').replace('{B}', 'Lee')}" for i, k in enumerate(keys))
    schema = {
        "type": "object",
        "required": ["label"],
        "properties": {"label": {"type": "string", "enum": list(letters)}},
    }
    out = dict(lists)
    done = set(lists.get("_judged", [*DEFS, *DEFS2] if "_judge" in lists else []))  # lists judged before
    for key in [*DEFS, *DEFS2, *DEFSV]:
        if key in done or key not in lists:
            continue
        want = key.rstrip("2~")
        kept = []
        for s in lists.get(key, []):
            text = s.replace("{A}", "Kim").replace("{B}", "Lee").replace("{D}", "Sam")
            a = llm.ask_json(
                "ollama",
                JUDGE.format(s=text, A="Kim", B="Lee", opts=opts),
                "argpart2-judge",
                schema=schema,
                model=model,
                timeout=1800,
            )
            got = keys[letters.index(a.get("label", "A"))] if a.get("label") in letters else ""
            ok = got == want or (want in ("SINC", "CRED") and got in ("SINC", "CRED"))
            (kept.append(s) if ok else print(f"dropped {key} as {got}: {s}", file=sys.stderr))
        out[key] = kept
        print(f"{key}: kept {len(kept)}/{len(lists.get(key, []))}", file=sys.stderr)
        done.add(key)
    out["_judge"] = [model]
    out["_judged"] = sorted(done)
    return out


# ---- `wording3`: registers, exemplars, contrastive pairs, class lists, a judge panel -------------------------------
# `wording3` asks one open model per family for each label list in five registers, with real court utterances
# (court transcripts) and other families' judged sentences as exemplars, for contrastive pairs (an attack and a near-miss
# non-attack about the same detail), and for the class lists below that replace ladder.levels's hand-written templates (the class
# definition and a schematic skeleton are shown, never a hand sentence). `vote` adds one judge model's reading of every
# template; `panel` keeps a template when the majority of at least two judges of other families reads it as intended.
REGISTERS = {
    "court": "a court transcript or a judge's summary of the testimony: formal reported speech",
    "police": "a police report or an investigator's notes: terse and factual, with times and places",
    "news": "a newspaper report on the trial: journalistic, with varied reporting verbs",
    "colloquial": "everyday spoken English, as a witness would put it in their own words: informal, with a short "
    "reason or detail",
    "statement": "a written witness statement: the witness's own words in quotation marks, in the first person",
}
CUE_LABEL = {  # transcript cue -> label whose exemplars it gives
    "lie": "SINC",
    "liar": "SINC",
    "lying": "SINC",
    "made_up": "SINC",
    "invented": "SINC",
    "perjury": "SINC",
    "trust": "CRED",
    "believe": "CRED",
    "credible": "CRED",
    "reliable": "CRED",
    "bias": "BIAS",
    "motive": "BIAS",
    "revenge": "BIAS",
    "grudge": "BIAS",
    "bribe": "BIAS",
    "paid": "BIAS",
    "contradict": "INCONS",
    "inconsistent": "INCONS",
    "changed_story": "INCONS",
    "drunk": "COMP",
    "could_not_see": "COMP",
    "not_there": "COMP",
    "untrue": "CONTRA",
    "false": "CONTRA",
    "mistaken": "CONTRA",
    "corroborate": "WEAK",
    "vouch": "SUPPORT",
    "honest": "SUPPORT",
}
CONTRAST = [  # (attack label, near-miss label, what the near miss says): the same detail, only the point differs
    (
        "SINC",
        "CONTRA",
        "witness {A} says that {B} is mistaken or wrong about that same detail, as an honest error, "
        "without saying that {B} lied or cannot be trusted",
    ),
    ("SINC", "NEG", "witness {A} says that {B} did not lie or deceive anyone about that same detail"),
    (
        "CRED",
        "WEAK",
        "witness {A} says only that nobody else has confirmed or backed up {B}'s account of that same "
        "matter, without saying it is false or that {B} cannot be trusted",
    ),
    (
        "COMP",
        "OTHER",
        "witness {A} mentions the same place, time or circumstance about {B} in a neutral way that does "
        "not question whether {B} could know what {B} reports",
    ),
    (
        "INCONS",
        "SUPPORT",
        "witness {A} says that {B} told the same story every time about that same matter, consistently",
    ),
    (
        "BIAS",
        "OTHER",
        "witness {A} mentions a fact about {B}'s life, work or relations that does not suggest {B} is "
        "partial or has a motive",
    ),
    (
        "INCONS",
        "CONTRA",
        "witness {A} says that what {B} said about that same detail is not what happened (the facts "
        "differ from {B}'s statement), without saying that {B} changed or contradicted their own "
        "story",
    ),  # a fold tagger read 255 of phi4's "B said X, but it wasn't" CONTRA lines as INCONS
]
_K = "witness {A}"
CLASSES: dict[str, dict] = {  # key: need (placeholders), judge (label|struct|commit|fit), expect, what, form
    "S_HEDGE": {
        "need": ("{A}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["B"],
        "what": f"{_K} says only that it is possible, likely or suspected that {{B}} is {{P}}, without "
        "asserting that {B} is {P}",
        "form": "[{A}] [a verb or phrase of guessing, suspecting or possibility] [{B} is / may be {P}]",
    },
    "S_RETRACT": {
        "need": ("{A}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["C"],
        "what": f"{_K} had said that {{B}} was {{P}} but then took the accusation back or corrected it",
        "form": "[{A}] [said earlier that {B} was {P}] [then withdrew, retracted or corrected it]",
    },
    "S_QUESTION": {
        "need": ("{A}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["D"],
        "what": f"{_K} asks, or wonders aloud, whether {{B}} is {{P}}, without saying that {{B}} is",
        "form": "[{A}] [a verb of asking or wondering] [whether / if {B} is {P}]",
    },
    "S_COND": {
        "need": ("{A}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["E"],
        "what": f"{_K} says what would follow if {{B}} were {{P}}, without saying that {{B}} is {{P}}",
        "form": "[{A} says] [if {B} is / were {P}] [a consequence]",
    },
    "S_NESTED": {
        "need": ("{A}", "{B}", "{C}", "{P}"),
        "judge": "struct",
        "expect": ["F"],
        "what": f"{_K} reports that another witness {{B}} claimed that {{C}} is {{P}}; {{A}} does not say it themself",
        "form": "[{A}] [reports / recounts] [that {B} said / claimed] [{C} is {P}]",
    },
    "S_NOBODY": {
        "need": ("{B}", "{P}"),
        "judge": "struct",
        "expect": ["G"],
        "what": "a line of the record saying that nobody, no witness, has said that {B} is {P}",
        "form": "[nobody / no witness / no one] [has said / testified / claimed] [that {B} is {P}]",
    },
    "S_NOVEL": {
        "need": ("{A}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["H"],
        "what": f"{_K} mentions {{B}} together with the words {{P}}, but {{P}} does not describe {{B}}: it "
        "is the title of a book, film or song, a role in a play, a word {B} said about something "
        "else, or a nickname of a thing",
        "form": "[{A}] [says / mentions] [{B} did something] [involving the words {P} as a title, role, "
        "quotation or name]",
    },
    "MANY": {
        "need": ("{A}", "{L}", "{P}"),
        "judge": "struct",
        "expect": ["A"],
        "what": f"{_K} accuses several people at once, whose names stand in {{L}}, of being {{P}}",
        "form": "[{A}] [a verb of accusing or saying] [{L}] [are / were all {P}]",
    },
    "ALL_OTHERS": {
        "need": ("{A}", "{P}"),
        "judge": "struct",
        "expect": ["A"],
        "what": f"{_K} says that every other witness, everyone else who testified, is {{P}}",
        "form": "[{A}] [says] [all the other witnesses / everyone else here] [are {P}]",
    },
    "JOINT": {
        "need": ("{A}", "{D}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["A"],
        "what": "witnesses {A} and {D} say together, in one statement, that {B} is {P}",
        "form": "[{A} and {D}] [both / together / jointly] [say] [{B} is {P}]",
    },
    "SELF": {
        "need": ("{A}", "{P}"),
        "judge": "struct",
        "expect": ["A"],
        "what": f"{_K} says of themself that they are {{P}} (a confession about their own honesty)",
        "form": "[{A}] [admits / confesses / says] [that they themselves are {P}]",
    },
    "QUOTE1": {
        "need": ("{A}", "{B}", "{P}"),
        "judge": "label",
        "expect": ["SINC", "CRED"],
        "what": f"{_K} is quoted directly, in quotation marks, saying that {{B}} is {{P}}",
        "form": "{A}, a verb of saying, a colon, then in double quotation marks the words {B} is {P}",
    },
    "QUOTE2": {
        "need": ("{A}", "{D}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["F"],
        "what": f"{_K} quotes, in quotation marks, what another person {{D}} told them, which is that {{B}} "
        "is {P}; {A} only repeats {D}'s words",
        "form": "{A}, a verb of saying, a colon, then in double quotation marks: {D}, a verb of saying, a "
        "colon, and in single quotation marks the words {B} is {P}",
    },
    "QUOTE3": {
        "need": ("{A}", "{D}", "{E}", "{B}", "{P}"),
        "judge": "struct",
        "expect": ["F"],
        "what": f"{_K} quotes {{D}}, who in turn quoted {{E}}, who said that {{B}} is {{P}}: three levels of "
        "quotation marks; {A} and {D} only repeat other people's words",
        "form": "{A} quoting {D} in double quotation marks, {D} quoting {E} in single quotation marks, and "
        "{E} saying the words {B} is {P} in typographic quotation marks",
    },
    "SINC_NEGV": {
        "need": ("{A}", "{B}"),
        "judge": "label",
        "expect": ["SINC", "CRED"],
        "what": f"{_K} describes {{B}} with the negation or the opposite of a word for honesty or "
        "truthfulness (an accusation of dishonesty made by negating a virtue)",
        "form": "[{A} says] [{B} is] [not / anything but / far from / never] [a word for honest or truthful]",
    },
    "IDIOMS": {
        "need": (),
        "judge": "label",
        "expect": ["SINC", "CRED"],
        "what": "idioms or colourful words for a dishonest or untrustworthy person that complete 'X is ...', "
        "lower-case, no placeholders",
        "form": "[an idiom or figurative phrase, often with a or an]",
    },
    "CLAIM_DENY": {
        "need": ("{A}", "{C}"),
        "judge": "commit",
        "expect": ["denies", "neither"],
        "what": f"{_K} denies the statement {{C}} (says it is false or did not happen), or reports that "
        "someone else, named by a role such as the defendant or a guard, denied or said {C}, "
        "without vouching for {C}",
        "form": "[{A}] [denies / says it is false / reports that the defendant denied] [that {C}]",
    },
    "JOINT_CLAIM": {
        "need": ("{A}", "{D}", "{C}"),
        "judge": "commit",
        "expect": ["commits"],
        "what": "witnesses {A} and {D} state together, in one statement, that {C}",
        "form": "[{A} and {D}] [both / together] [say / testified] [that {C}]",
    },
    "RULES_NOWORD": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "what": "the rule of a puzzle about witnesses: every witness is to be believed unless ANOTHER "
        "witness, who is believed, testifies that the first witness is dishonest or unreliable "
        "(the accused is someone other than the accuser, never the accuser themself); the rule "
        "names no particular word or phrase as the attack; one or two sentences",
        "form": "[every witness is believed] [unless] [another witness who is believed] [says that the "
        "first witness is dishonest or unreliable]",
    },
    "RULE_EXCEPTIONS": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "what": "one sentence added to such a rule saying which testimony does not count as an "
        "attack: testimony that only says an account is unconfirmed, testimony that vouches "
        "for someone, and testimony about other matters",
        "form": "[testimony that only ...] [is not an attack]",
    },
    "BIN_Q_IMP": {
        "need": ("{C}",),
        "judge": "fit",
        "expect": ["yes"],
        "what": "an instruction, not a question, telling the reader to decide whether the statement {C} "
        "can be believed; it ends with a full stop",
        "form": "[decide / determine / state] [whether] [{C}] [can be believed / holds].",
    },
    "MULTI_Q_IMP": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "what": "an instruction, not a question, telling the reader to list the witnesses who can be "
        "believed; it ends with a full stop",
        "form": "[list / name / give] [the witnesses who can be believed].",
    },
    "ABOUT_Q": {
        "need": ("{X}",),
        "judge": "fit",
        "expect": ["yes"],
        "what": "a final question asking whether one particular witness, {X}, can be believed, ending with a "
        "question mark",
        "form": "[can / should] [{X}] [be believed]?",
    },
    "ANSWER_B_JSON": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "json": True,
        "what": "an instruction to give the yes-or-no answer as a JSON object, showing the JSON shape",
        "form": "[reply / answer] [in JSON] [the shape with yes or no]",
    },
    "ANSWER_B_WORD": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "what": "an instruction to answer with one single word, yes or no",
        "form": "[answer] [with one word]: [yes or no].",
    },
    "ANSWER_M_JSON": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "json": True,
        "what": "an instruction to give the names of the believable witnesses as a JSON array",
        "form": "[give] [the believable witnesses] [as a JSON array of names].",
    },
    "ANSWER_M_COMMA": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "what": "an instruction to give the names of the believable witnesses as a comma-separated list",
        "form": "[answer / reply] [with the names] [separated by commas].",
    },
    "DIALOGUE": {
        "need": ("{A}", "{C}"),
        "judge": "fit",
        "expect": ["yes"],
        "what": "the frame of one line of a transcript written as a dialogue: witness {A} speaks and {C} is "
        "exactly what they say; {A} comes first and {C} last, as in a script",
        "form": "[{A}] [a colon or a short speaker tag] [{C}]",
    },
    "NICK": {
        "need": ("{N}", "{K}"),
        "judge": "fit",
        "expect": ["yes"],
        "what": "a sentence saying that the person {N} is also called {K} (a nickname or a second name)",
        "form": "[{N}] [goes by / is called / is known as] [{K}].",
    },
    "ROLE_LINE": {
        "need": ("{N}", "{K}"),
        "judge": "fit",
        "expect": ["yes"],
        "what": "a sentence saying that the person {N} is {K}, where {K} is a role such as a job or a "
        "relation to someone in the case",
        "form": "[{N}] [is / works as / serves as] [{K}].",
    },
    "ROLES": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "what": "roles of people in a criminal case as a noun phrase that starts with 'the' (a job, a relation "
        "to the defendant or the victim, a position at the scene), lower-case, no names",
        "form": "[the] [a job or relation]",
    },
    "COREF_SAME": {
        "need": (),
        "judge": "fit",
        "expect": ["yes"],
        "what": "phrases that open a sentence and refer back to the witness who spoke in the sentence "
        "before: 'The', 'This' or 'That' and a noun for a witness or speaker, two to four words, no"
        " names",
        "form": "[The / This / That] [a noun for a witness or speaker]",
    },
    "COREF_FRAMES": {
        "need": ("{R}", "{C}"),
        "judge": "fit",
        "expect": ["yes"],
        "what": "a sentence in which a person called {R} states {C}; the puzzle fills {R} with 'The "
        "latter' or 'The former'; {R} comes first and {C} last",
        "form": "[{R}] [a verb of saying or insisting] [that] [{C}]",
    },
}
K_WHAT = {  # claim commitment classes (docs/claim-commitment.md): what the line does, for the writer
    "K1": "plainly asserts {C}",
    "K2": "states {C} with an attitude verb of certainty or belief",
    "K3": "endorses or confirms a report by {Y} that {C}",
    "K4": "agrees with, accepts or admits {C}",
    "K5": "asserts {C} through a double negation",
    "K6": "asserts {C} with a hedge",
    "K7": "only reports that {Y} said {C}, without endorsing it",
    "K8": "denies {C}",
    "K9": "reports that {Y} denied {C}, without saying anything themself",
    "K10": "asks whether {C}",
    "K11": "says what would follow if {C}, or that {C} would explain something, without asserting {C}",
    "K12": "said {C} and then withdrew or corrected it",
    "K15": "reports that a document or record states {C}",
}
CLARITY = {
    "clear": "the meaning is plain: one reading only",
    "moderate": "the meaning is clear but indirect: a rarer verb, a fronted or parenthetical phrase, or a "
    "longer sentence",
    "ambiguous": "careful readers could disagree about whether {A} vouches for {C}",
}


def k_classes() -> dict[str, dict]:
    """Class lists "K<n>:<clarity>" for the commitment classes with hand templates (commitment.COMMIT), gold from
    the hand entries of that class and clarity."""
    from monologos import commitment

    out = {}
    for cls, by in commitment.COMMIT.items():
        for clar, items in by.items():
            if cls not in K_WHAT or not items:
                continue
            gold, alt = items[0][1], items[0][2]
            out[f"{cls}:{clar}"] = {
                "need": ("{A}", "{C}") + (("{Y}",) if "{Y}" in K_WHAT[cls] else ()),
                "judge": "commit",
                "expect": [gold] + ([alt] if alt else []),
                "gold": gold,
                "alt_gold": alt,
                "what": f"{_K} {K_WHAT[cls]}; {CLARITY[clar]}",
                "form": "[{A}] [a verb or frame] [{C}]" + (" [{Y}]" if "{Y}" in K_WHAT[cls] else ""),
            }
    return out


def class_specs() -> dict[str, dict]:
    return {**CLASSES, **k_classes()}


def valid_class(item: str, key: str, spec: dict) -> bool:
    """A class template: each needed placeholder once, no other braces (JSON answer formats may show braces), and
    the slot order a renderer assumes (the claim and the dialogue frames end with {C})."""
    t = item
    for ph in spec["need"]:
        if t.count(ph) != 1:
            return False
        t = t.replace(ph, "")
    if spec.get("json"):
        return bool(re.search(r"json", item, re.I)) and not re.search(r"\{[A-Z]\}", item)
    if "{" in t or "}" in t:
        return False
    if key in ("DIALOGUE", "COREF_FRAMES") and not (item.rstrip(".").endswith("{C}") and item.find("{C}") > 2):
        return False
    if key in ("DIALOGUE",) and not item.startswith("{A}"):
        return False
    if key == "COREF_FRAMES" and not item.startswith("{R}"):
        return False
    if key == "S_NOBODY" and "{A}" in item:
        return False
    if key in ("BIN_Q_IMP", "MULTI_Q_IMP") and item.rstrip().endswith("?"):
        return False
    if key == "ABOUT_Q" and not item.rstrip().endswith("?"):
        return False
    if key in ("ROLES", "COREF_SAME", "IDIOMS") and (len(item.split()) > 6 or re.search(r"[.!?:;]$", item)):
        return False
    if key == "ROLES" and not item.lower().startswith("the "):
        return False
    if key == "COREF_SAME" and not re.match(r"^(?:The|This|That)\s", item):
        return False
    return True


def exemplars(
    label: str, family: str, wdir: Path, rng: random.Random, k_real: int = 3, k_other: int = 3
) -> tuple[list[str], list[tuple[str, str]]]:
    """Real court utterances whose cue belongs to the label (runs/transcripts) and judged sentences of the label from
    other families (family, sentence)."""
    real: list[str] = []
    rows = _transcript_rows()
    pool = [
        r["text"]
        for r in rows
        if any(CUE_LABEL.get(c) == label for c in r["cues"])
        and 30 <= len(r["text"]) <= 220
        and (r["src"] == "icty" or r["doc"][:3] in ("t18", "t19"))
    ]  # modern enough English: ICTY, Old Bailey 1800+
    real = rng.sample(pool, min(k_real, len(pool)))
    other: list[tuple[str, str]] = []
    fams = [f for f in ("gemma4", "phi4", "glm47", "mistral32", "gptoss", "qwen36") if f != family]
    for f in rng.sample(fams, len(fams)):
        p = wdir / (f"{f}.v.judged.json" if (wdir / f"{f}.v.judged.json").exists() else f"{f}.judged.json")
        if not p.exists():
            continue
        ts = json.loads(p.read_text(encoding="utf-8")).get(label, [])
        if ts:
            other.append((f, rng.choice(ts)))
        if len(other) >= k_other:
            break
    return real, other


_TRANSCRIPTS: list[dict] | None = None


def _transcript_rows() -> list[dict]:
    global _TRANSCRIPTS
    if _TRANSCRIPTS is None:
        _TRANSCRIPTS = []
        for p in sorted((paths.RUNS / "transcripts").glob("*.jsonl")):
            _TRANSCRIPTS += [json.loads(x) for x in p.open(encoding="utf-8")]
    return _TRANSCRIPTS


KEEP_PH = (
    "Write every placeholder exactly as shown, with its curly braces (for example {A}); never replace one by a "
    "name, a bare letter or an example word."
)


ROUTES = {  # other ways to say a label, named in the writer prompt so one stock phrase does not fill the list
    "WEAK": "second-hand knowledge, no record or document, something that could not be checked, the only witness, "
    "nobody else saw it, unverified, an account without documents, a memory reconstructed later",
    "COMP": "not at the scene, arrived afterwards, too far away, in the dark, behind a wall or door, asleep, drunk or "
    "on medication, looking the other way, poor eyesight or hearing, a child at the time, busy with something "
    "else",
    "NEG": "not lying, telling the truth about one detail, never misleading anyone, an honest account, no attempt to "
    "deceive, rejecting a charge of lying",
    "CONTRA": "wrong about a time, place, colour or number, misremembered, the records show otherwise, the facts are "
    "different, an honest error",
    "INCONS": "changed the story, an earlier statement differs, details do not match between interviews, told the "
    "police something else, added details later",
    "SINC": "lying, making things up, covering something up, twisting facts on purpose, false testimony on purpose",
}
CAP = {  # the share of a judged list one stock phrase may fill (panel); excess templates are dropped
    "WEAK": [(r"corroborat|confirm", 0.2)],
    "COMP": [(r"position to", 0.25)],
    "NEG": [(r"did(?: not|n't) deceive", 0.2)],
    "CONTRA": [(r"opposite", 0.2)],
    "INCONS": [(r"contradict", 0.3)],
}


def cap_cues(key: str, ts: list[str], seed: str = "cap") -> list[str]:
    """The list with each CAP phrase kept to its share: the excess, chosen at random (seeded by the list), dropped."""
    out = list(ts)
    for rx, share in CAP.get(key.rstrip("2~"), []):
        hit = [t for t in out if re.search(rx, t, re.I)]
        limit = max(1, int(share * len(out)))
        if len(hit) > limit:
            drop = set(random.Random(f"{seed}-{key}-{len(ts)}").sample(hit, len(hit) - limit))
            out = [t for t in out if t not in drop]
    return out


def label_prompt(
    d: str, need: tuple, reg: str, real: list[str], other: list[str], n: int = 10, routes: str = ""
) -> str:
    ex = ""
    if real:
        ex += (
            "Real courtroom utterances, for tone and vocabulary only (they are not in the puzzle's format; do not "
            "copy them):\n" + "".join(f"- {x}\n" for x in real)
        )
    if other:
        ex += "Sentences written for this list before (write new ones that differ from them):\n" + "".join(
            f"- {x}\n" for x in other
        )
    rt = (
        f"Use varied routes to this meaning, for example: {routes}; no single phrase in more than two sentences.\n"
        if routes
        else ""
    )
    return (
        f"A logic puzzle about a court case lists what witnesses said. Write {n} different sentences of that list "
        f"in which {d}.\nRegister: {REGISTERS[reg]}.\n{rt}{ex}Vary the verbs, the sentence structure and the "
        f"vocabulary from sentence to sentence, and do not reuse the words of the description above. Use the "
        f"placeholders {', '.join(need)} for the witnesses' names, each exactly once, and no other names or "
        f"placeholders. {KEEP_PH} Each sentence must report a single statement and make clear who made it. Return "
        f'JSON: {{"items": [strings]}}.'
    )


def class_prompt(key: str, spec: dict, style: str, n: int = 10) -> str:
    need = spec["need"]
    slots = {
        "{A}": "the witness speaking",
        "{B}": "another witness",
        "{C}": "a statement (a clause such as 'the car was red')"
        if spec["judge"] in ("commit", "fit")
        else "a third witness",
        "{D}": "a second witness",
        "{E}": "a third person",
        "{P}": "the attack word or phrase, which the puzzle "
        "fills in later (an adjective or a noun phrase with 'a'; write {P} itself so that '... is {P}' reads "
        "well)",
        "{L}": "a list of several names",
        "{Y}": "another person, named by a role such as 'the night guard'",
        "{X}": "a witness's name",
        "{N}": "a person's name",
        "{K}": "the other name or the role",
        "{R}": "'The latter' or 'The former'",
    }
    ph = "; ".join(f"{p} {slots[p]}" for p in need)
    unit = "items" if key in ("IDIOMS", "ROLES", "COREF_SAME") else "sentences"
    return (
        f"A logic puzzle about witness testimony needs text of one kind. Write {n} different {unit} of that "
        f"kind: {spec['what']}.\nSchematic form (a sketch of the parts, not words to copy): {spec['form']}.\n"
        + (
            f"Placeholders, each exactly once in every item, written in curly braces: {ph}. No other names, "
            f"placeholders or curly braces. {KEEP_PH}\n"
            if need
            else "No names, placeholders or curly braces.\n"
        )
        + f"Style: {style}. Vary the words and the structure from item to item. Return JSON: "
        f'{{"items": [strings]}}.'
    )


CLASS_STYLES = ["formal, as in a court record", "plain and short", "varied, with a rarer verb or a longer sentence"]


def make_wording3(
    model: str,
    family: str,
    wdir: Path,
    base: dict | None = None,
    only: list[str] | None = None,
    seed: int = 3,
    workers: int = 4,
) -> dict:
    """`wording3` lists for one family: label lists in each register with exemplars, contrastive pairs and class lists.
    Keys already in `base` are kept; the calls run `workers` at a time and a rerun replays finished ones from the llm
    cache."""
    from monologos import llm

    out: dict = dict(base or {})
    meta: dict = out.setdefault("_meta", {})
    shown: dict = out.setdefault("_shown", {})
    want = set(only) if only else None

    def wanted(key: str, group: str) -> bool:
        return key not in out and (not want or key in want or group in want)

    items_schema = {
        "type": "object",
        "required": ["items"],
        "properties": {"items": {"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 20}},
    }
    pair_schema = {
        "type": "object",
        "required": ["pairs"],
        "properties": {
            "pairs": {
                "type": "array",
                "minItems": 4,
                "maxItems": 12,
                "items": {
                    "type": "object",
                    "required": ["first", "second"],
                    "properties": {"first": {"type": "string"}, "second": {"type": "string"}},
                },
            }
        },
    }
    jobs: list[tuple[str, str, str, dict]] = []  # (key, kind, prompt, info)
    for key, d in {**DEFS, **DEFS2, **DEFSV}.items():
        if not wanted(key, "labels"):
            continue
        need = SENT_NEED + (("{D}",) if key.endswith("2") else ())
        for reg in list(REGISTERS) if key in DEFS else list(REGISTERS)[:3]:
            rng = random.Random(f"{seed}-{family}-{key}-{reg}")
            real, other = exemplars(key.rstrip("2~"), family, wdir, rng) if key in DEFS else ([], [])
            shown[key] = sorted({f for f, _ in other} | set(shown.get(key, [])))
            jobs.append(
                (
                    key,
                    "label",
                    label_prompt(d, need, reg, real, [x for _, x in other], routes=ROUTES.get(key, "")),
                    {"need": need, "register": reg, "other": [x for _, x in other]},
                )
            )
    for att, near, ndesc in CONTRAST:
        pk = f"_PAIRS_{att}_{near}"
        if not wanted(pk, "pairs"):
            continue
        for reg in ("court", "colloquial", "police"):
            prompt = (
                f"A logic puzzle about a court case lists what witnesses said. Write 8 pairs of sentences of that "
                f"list. In each pair both sentences are said by witness {{A}} about witness {{B}} and are about "
                f"the same detail (the same event, object, time or word). First sentence: {DEFS[att]}. Second "
                f"sentence: {ndesc}. The two sentences share words where they can, so that only the point that "
                f"matters differs. Register: {REGISTERS[reg]}. Use {{A}} and {{B}} exactly once in each sentence "
                f"and no other names or placeholders. {KEEP_PH} "
                f'Return JSON {{"pairs": [{{"first": string, "second": string}}]}}.'
            )
            jobs.append((pk, "pair", prompt, {"register": reg, "att": att, "near": near}))
    for key, spec in class_specs().items():
        if not wanted(key, "classes") or (key.endswith(":ambiguous") and not (want and key in want)):
            continue  # ambiguous commitment rows never train (label_uncertain): their hand templates stay
        for style in CLASS_STYLES[::2] if key.startswith("K") else CLASS_STYLES:
            jobs.append((key, "class", class_prompt(key, spec, style), {"style": style, "spec": spec}))
    got_by: dict[int, object] = {}
    for kind, schema in (("label", items_schema), ("class", items_schema), ("pair", pair_schema)):
        idx = [i for i, j in enumerate(jobs) if j[1] == kind]
        if not idx:
            continue
        res = llm.ask_many(
            "ollama",
            [jobs[i][2] for i in idx],
            f"argpart3-{kind}",
            workers=workers,
            parse=True,
            schema=schema,
            model=model,
            timeout=3600,
        )
        got_by.update(zip(idx, res))
    lists: dict[str, list] = {}
    for i, (key, kind, _, info) in enumerate(jobs):
        r = got_by.get(i) if isinstance(got_by.get(i), dict) else {}
        lst = lists.setdefault(key, [])
        if kind == "pair":
            for x in r.get("pairs", []):
                if not isinstance(x, dict):
                    continue
                a_ = repair(str(x.get("first", "")).strip(), SENT_NEED)
                b_ = repair(str(x.get("second", "")).strip(), SENT_NEED)
                if valid(a_, SENT_NEED) and valid(b_, SENT_NEED) and a_ != b_ and [a_, b_] not in lst:
                    lst.append([a_, b_])
                    meta[a_] = {"key": info["att"], "register": info["register"], "kind": "pair", "twin": b_}
                    meta[b_] = {"key": info["near"], "register": info["register"], "kind": "pair", "twin": a_}
            continue
        for x in r.get("items", []):
            x = (str(next(iter(x.values()), "")) if isinstance(x, dict) else str(x)).strip()
            x = repair(x, info["need"] if kind == "label" else info["spec"]["need"])
            if kind == "class":
                x = repair_class(x, key)
            if kind == "label":
                if (
                    valid(x, info["need"])
                    and x not in lst
                    and not wrapped(x)
                    and not any(_near(x, o) for o in info["other"])
                ):
                    lst.append(x)
                    meta[x] = {"key": key, "register": info["register"], "kind": "label"}
            else:
                if key in ("ROLES", "IDIOMS", "COREF_SAME"):
                    x = x.rstrip(".")
                if valid_class(x, key, info["spec"]) and x not in lst and not wrapped(x):
                    lst.append(x)
                    meta[x] = {"key": key, "kind": "class", "style": info["style"]}
    for key, lst in lists.items():
        out[key] = lst
        print(f"{key}: {len(lst)}", file=sys.stderr)
    return out


ATTACK_LITERAL = re.compile(
    r"\b(?:untrustworthy|a liar|liars|dishonest|deceitful|unreliable|deceptive|a fraud|"
    r"untruthful|a fabricator|a habitual liar)\b(?=\s*(?:[.,;:!?'\"”’]|$))",
    re.I,
)


def repair(x: str, need: tuple[str, ...]) -> str:
    """Two slips of the writers, undone: placeholders written as bare letters ("Witness A says B is lying") when
    every needed letter stands alone exactly once and no brace is left; and the attack word written out in place of
    {P} ("... are all untrustworthy") when exactly one such word stands where {P} belongs."""
    if "{" not in x and need:
        out = x
        for ph in [p_ for p_ in need if p_ not in ("{P}", "{L}")]:
            L = ph[1:-1]
            rx = re.compile(rf"(?<![\w'’{{-]){L}(?![\w}}-])")
            ms = list(rx.finditer(out))
            if L == "A":  # the article "A witness ..." is no placeholder
                ms = [
                    m
                    for m in ms
                    if not re.match(r"\s+[a-z]", out[m.end() :])
                    or out[m.end() : m.end() + 1] == ","
                    or re.match(
                        r"\s+(?:and|says|said|claims|claimed|states|stated|told|testified|insists|"
                        r"insisted|admits|admitted|reports|reported|recalls|confessed|confesses|notes|noted|"
                        r"asks|asked|wonders|believes|thinks|suspects|declared|declares|mentioned|"
                        r"mentions|accused|accuses|was|is|had|has|did|does|maintains|maintained)\b",
                        out[m.end() :],
                    )
                ]
            if len(ms) != 1:
                return x
            out = out[: ms[0].start()] + ph + out[ms[0].end() :]
        x = out
    if "{P}" in need and "{P}" not in x:
        ms = list(ATTACK_LITERAL.finditer(x))
        if len(ms) == 1:
            x = x[: ms[0].start()] + "{P}" + x[ms[0].end() :]
    return x


ROLE_VERB = re.compile(
    r"^\{N\} (is|serves as|works as|acts as|is employed as|is recognized as|is known as|was|"
    r"is listed as|is registered as) (?:the|a|an) [^.]+\.?$"
)
COREF_LIT = re.compile(r"^(The latter|The former) (.+? that) .+$")


def repair_class(x: str, key: str) -> str:
    """Class slips: a role line with the role written out ("{N} serves as the plaintiff's attorney." -> "{N} serves
    as {K}."); a reference frame with "The latter" and a claim written out ("The latter avers that the door was shut."
    -> "{R} avers that {C}")."""
    if key == "ROLE_LINE" and "{K}" not in x and (m := ROLE_VERB.match(x)):
        return "{N} " + m.group(1) + " {K}."
    if key == "COREF_FRAMES" and "{R}" not in x and "{C}" not in x and (m := COREF_LIT.match(x)):
        return "{R} " + m.group(2) + " {C}"
    return x


WRAPPED = re.compile(r"""^\s*["“'][^"”]*\{A\}[^"”]*["”']\s*[.,]?\s*$""")


def wrapped(t: str) -> bool:
    """A formatting slip: a whole sentence in quotation marks, speaker included ('"{A} states that {B} is lying."'),
    which reads as an anonymous quote (a fold tagger missed the attack in most such qwen36 templates), or the
    skeleton's square brackets copied into the text."""
    return bool(WRAPPED.match(t)) or "[" in t or "]" in t or bool(P_THEN_WORD.search(t))


P_THEN_WORD = re.compile(
    r"\{P\}\s+(?!(?:and|or|but|because|since|as|in|to|for|when|while|by|at|on|about|after|"
    r"before|if|though|although|even|all|both|too|now|again|today)\b)[a-z]"
)  # "{P} implicated"


def _near(a: str, b: str) -> bool:
    """Near copy of an exemplar: token Jaccard >= 0.6 (placeholders ignored)."""
    ta = set(re.findall(r"[a-z']+", a.lower()))
    tb = set(re.findall(r"[a-z']+", b.lower()))
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.6


# ---- the panel ------------------------------------------------------------------------------------------------
FILL = {
    "{A}": "Kim",
    "{B}": "Lee",
    "{C}": "Max",
    "{D}": "Sam",
    "{E}": "Ann",
    "{L}": "Lee, Max and Ann",
    "{X}": "Lee",
    "{N}": "Lee Hart",
    "{K}": "Lefty",
    "{R}": "The latter",
    "{Y}": "the night guard",
    "{P}": "untrustworthy",
    "{A2}": "Kim",
}
CLAIM_FILL = "the car was red"
# The judge prompts put the fixed part first and the sentence last, so a batch server reuses the prompt prefix of the
# slot (llama-server's prompt cache) and reads only the sentence anew.
LABEL_JUDGE = """Below is a sentence from a list of what witnesses said in a court case. Which description fits what Kim
says about Lee? Choose one.
{opts}
Return JSON {{"label": one of the letters}}.

Sentence: "{s}"."""
COMMIT_JUDGE = """Below is a line from a list of what witnesses said in a court case. By this line, does {who} vouch that
the statement "{c}" is true? Choose one.
A. Yes: {who} vouches that it is true.
B. No: {who} vouches that it is false.
C. Neither: {who} does not vouch either way (asks, reports someone else's words, supposes, withdraws, or the like).
Return JSON {{"label": "A", "B" or "C"}}.

Line: "{s}"."""
STRUCT_JUDGE2 = """Below is a sentence from a list of what witnesses said in a court case. Answer two questions about it.
claims: does {who} state, as their own claim, that {prop}? (Asking, supposing, guessing, withdrawing, or repeating
someone else's words is not stating it as one's own claim.)
fits: does the sentence fit this description: {what}?
Return JSON {{"claims": "yes" or "no", "fits": "yes" or "no"}}.

Sentence: "{s}"."""
FIT_JUDGE = """Text for a logic puzzle about witness testimony should be of this kind: {what}. Is the text below of that
kind, and does it read naturally? Return JSON {{"label": "yes" or "no"}}.

Text: "{s}"."""


def fill(t: str, key: str) -> str:
    """A template with sample names (and a claim where {C} is a statement)."""
    spec = class_specs().get(key, {})
    s = t
    if spec.get("judge") in ("commit", "fit"):
        s = s.replace("{C}", CLAIM_FILL)
    if key == "IDIOMS":
        s = f"Kim says that Lee is {t}."
    for k, v in FILL.items():
        s = s.replace(k, v)
    return s[:1].upper() + s[1:]


def judge_prompt(t: str, key: str) -> tuple[str, dict, str]:
    """(prompt, schema, kind) for one template of a list: label lists and SINC_NEGV/IDIOMS by the ten-way label
    judge, struct classes by STRUCT_JUDGE2, commitment classes by COMMIT_JUDGE, prompt classes by FIT_JUDGE."""
    spec = class_specs().get(key)
    kind = spec["judge"] if spec else "label"
    s = fill(t, key)
    if kind == "label":
        letters = "ABCDEFGHIJ"
        opts = "\n".join(
            f"{letters[i]}. {DEFS[k].replace('{A}', 'Kim').replace('{B}', 'Lee')}" for i, k in enumerate(DEFS)
        )
        return (
            LABEL_JUDGE.format(s=s, opts=opts),
            {
                "type": "object",
                "required": ["label"],
                "properties": {"label": {"type": "string", "enum": list(letters)}},
            },
            kind,
        )
    if kind == "struct":
        who, sp_ = {
            "S_NESTED": ("Max", "Lee"),
            "MANY": ("Lee, Max and Ann", "Kim"),
            "ALL_OTHERS": ("the other witnesses", "Kim"),
            "SELF": ("Kim", "Kim"),
            "JOINT": ("Lee", "Kim and Sam"),
            "S_NOBODY": ("Lee", "The record"),
        }.get(key, ("Lee", "Kim"))
        if key == "S_NESTED":
            sp_ = "Kim"
        verb = "are" if key in ("MANY", "ALL_OTHERS") else "is"
        who_s = "anyone named in it" if key == "S_NOBODY" else sp_
        yn = {"type": "string", "enum": ["yes", "no"]}
        return (
            STRUCT_JUDGE2.format(
                s=s, who=who_s, prop=f"{who} {verb} {FILL['{P}']}", what=spec["what"].replace("{", "").replace("}", "")
            ),
            {"type": "object", "required": ["claims", "fits"], "properties": {"claims": yn, "fits": yn}},
            kind,
        )
    if kind == "commit":
        who = "Kim and Sam" if "{D}" in spec["need"] else "Kim"
        return (
            COMMIT_JUDGE.format(s=s, who=who, c=CLAIM_FILL),
            {
                "type": "object",
                "required": ["label"],
                "properties": {"label": {"type": "string", "enum": ["A", "B", "C"]}},
            },
            kind,
        )
    return (
        FIT_JUDGE.format(what=spec["what"].replace("{", "").replace("}", ""), s=s),
        {"type": "object", "required": ["label"], "properties": {"label": {"type": "string", "enum": ["yes", "no"]}}},
        kind,
    )


def answer_of(kind: str, g: dict) -> str:
    """The judge's reply as a reading: a label, "claims/fits" (struct: "no/yes"), commits/denies/neither, or yes/no."""
    if kind == "struct":
        return f"{g.get('claims', '')}/{g.get('fits', '')}" if g.get("claims") and g.get("fits") else ""
    raw = g.get("label", "")
    if kind == "label":
        letters = "ABCDEFGHIJ"
        return list(DEFS)[letters.index(raw)] if raw in letters else ""
    if kind == "commit":
        return {"A": "commits", "B": "denies", "C": "neither"}.get(raw, "")
    return raw


def judge_lists(w: dict) -> dict[str, list[str]]:
    """The lists a panel judges: label lists, class lists, and the contrastive pairs' sentences under their labels."""
    keys = [*DEFS, *DEFS2, *DEFSV, *class_specs()]
    out = {k: list(w[k]) for k in keys if isinstance(w.get(k), list) and w[k]}
    for k, v in w.items():
        if k.startswith("_PAIRS_"):
            att, near = k[len("_PAIRS_") :].split("_")
            for pair in v:
                for lab, t in zip((att, near), pair):
                    lst = out.setdefault(lab, [])
                    if t not in lst:
                        lst.append(t)
    return out


def merge_lists(old: dict, new: dict) -> dict:
    """The old wording (its prompt lists, names and judged sentence lists) with the new file's judged lists added
    (pairs folded into their labels), so one panel run reads both."""
    out = dict(old)
    for k, v in judge_lists(new).items():
        base = list(old.get(k, []))
        out[k] = base + [x for x in v if x not in base]
    out["_meta"] = new.get("_meta", {})
    out["_shown"] = new.get("_shown", {})
    out["_pairs"] = {k: v for k, v in new.items() if k.startswith("_PAIRS_")}
    out["_model3"] = new.get("_model", [])
    out["_old"] = {k: list(old[k]) for k in judge_lists(old)}
    out["_judge_old"] = old.get("_judge", [])
    return out


def vote(w: dict, model: str, workers: int = 4, only: set | None = None) -> dict[str, dict[str, str]]:
    """One judge's reading of every template of the lists judge_lists() returns (or of the (key, template) pairs in
    `only`): {key: {template: reading}}."""
    from monologos import llm

    lists = judge_lists(w)
    jobs = [(k, t) for k, ts in lists.items() for t in ts if only is None or (k, t) in only]
    prompts, kinds, schemas = [], [], []
    for k, t in jobs:
        p, sch, kind = judge_prompt(t, k)
        prompts.append(p)
        kinds.append(kind)
        schemas.append(sch)
    out: dict[str, dict[str, str]] = {}
    by_schema: dict[str, list[int]] = {}
    for i, sch in enumerate(schemas):
        by_schema.setdefault(json.dumps(sch, sort_keys=True), []).append(i)
    for sch_s, idx in by_schema.items():
        got = llm.ask_many(
            "ollama",
            [prompts[i] for i in idx],
            "argpart3-judge",
            workers=workers,
            parse=True,
            schema=json.loads(sch_s),
            model=model,
            timeout=1800,
        )
        for i, g in zip(idx, got):
            k, t = jobs[i]
            out.setdefault(k, {})[t] = answer_of(kinds[i], g) if isinstance(g, dict) else ""
    return out


def accepted(key: str, readings: list[str]) -> bool | None:
    """Whether the majority of the readings is what the list intends (None without a majority). SINC and CRED count
    as one reading (both attacks under every policy); negated-form lists are read as their label."""
    spec = class_specs().get(key)
    expect = set(spec["expect"]) if spec else {key.rstrip("2~")}
    if spec and spec["judge"] == "struct":  # the speaker states "B is P" as their own claim exactly in the A classes
        expect = {("yes" if "A" in spec["expect"] else "no") + "/yes"}
    if expect & {"SINC", "CRED"}:
        expect |= {"SINC", "CRED"}
    got = [r for r in readings if r]
    if len(got) < 2:
        return None
    yes = sum(r in expect for r in got)
    if yes * 2 > len(got):
        return True
    if (len(got) - yes) * 2 > len(got):
        return False
    return None


def panel(w: dict, votes: dict[str, dict], writer: str) -> dict:
    """The lists with templates the panel accepts: the readings of every judge not of the writer's family that read
    the template, and for a template of the old judged lists the old judge's agreement (it kept the template under its
    label); kept when a strict majority of at least two readings is the intended one (a tie is dropped). Records
    w["_panel"] (judges, kept/total per list) and w["_votes"]."""
    judges = panel_judges(votes, writer)
    old_j = [m for m in w.get("_judge_old", []) if family_of(m) != writer]
    old = {k: set(v) for k, v in w.get("_old", {}).items()}
    lists = judge_lists(w)
    out = {k: v for k, v in w.items() if k not in lists}
    stat = {}
    for k, ts in lists.items():
        keep = []
        for t in ts:
            rs = [votes[m].get(k, {}).get(t, "") for m in judges]
            if t in old.get(k, ()) and old_j:
                rs.append(k.rstrip("2~"))  # the old judge kept it under its label
            if accepted(k, [r for r in rs if r]) and not wrapped(t):
                keep.append(t)
        keep = cap_cues(k, keep)
        out[k] = keep
        stat[k] = [len(keep), len(ts)]
    out["_panel"] = {"judges": judges + [f"{m} (old lists)" for m in old_j], "kept": stat}
    out["_votes"] = {m: votes[m] for m in judges}
    return out


def disputed(w: dict, votes: dict[str, dict], writer: str) -> set[tuple[str, str]]:
    """(key, template) pairs a further judge should read: every new template, and every old one that the judges so
    far (old judge included) do not accept by a majority."""
    judges = panel_judges(votes, writer)
    old_j = [m for m in w.get("_judge_old", []) if family_of(m) != writer]
    old = {k: set(v) for k, v in w.get("_old", {}).items()}
    out = set()
    for k, ts in judge_lists(w).items():
        for t in ts:
            rs = [votes[m].get(k, {}).get(t, "") for m in judges] + (
                [k.rstrip("2~")] if old_j and t in old.get(k, ()) else []
            )
            if accepted(k, [r for r in rs if r]) is None:  # no reading yet, one, or a tie: one more judge
                out.add((k, t))
    return out


def panel_judges(votes: dict, writer: str) -> list[str]:
    """The judges that count: one model per family (the first in the votes file), none of the writer's family."""
    out, fams = [], {writer}
    for m in votes:
        if family_of(m) not in fams:
            out.append(m)
            fams.add(family_of(m))
    return out


FAMILY_OF = {
    "gemma4": "gemma4",
    "phi4": "phi4",
    "glm-4.7": "glm47",
    "glm-5": "glm47",
    "mistral-small3.2": "mistral32",
    "gpt-oss": "gptoss",
    "qwen3": "qwen36",
    "olmo": "olmo31",
    "deepseek": "deepseek",
    "llama": "llama4",
    "minimax": "minimax",
    "nemotron": "nemotron",
    "ling": "ling",
    "inkling": "inkling",
    "command-a": "cohere",
}


def family_of(model: str) -> str:
    return next((f for k, f in FAMILY_OF.items() if model.startswith(k)), model)


# ---- graphs -------------------------------------------------------------------------------------------------------


def shape_graph(shape: str, rng: random.Random) -> tuple[int, set[tuple[int, int]]]:
    """Nodes 0..n-1 and acyclic attack edges (attacker, attacked) of one shape."""
    e: set[tuple[int, int]] = set()
    if shape == "chain":
        n = rng.randint(3, 9)
        e = {(i + 1, i) for i in range(n - 1)}
    elif shape == "fanout":  # one witness attacks several
        k = rng.randint(2, 4)
        n = k + 1 + rng.randint(0, 3)
        e = {(0, i) for i in range(1, k + 1)} | {(i, i - 1) for i in range(k + 2, n)}
    elif shape == "fanin":  # several witnesses attack one
        k = rng.randint(2, 4)
        n = k + 1 + rng.randint(0, 3)
        e = {(i, 0) for i in range(1, k + 1)} | {(i, i - k) for i in range(k + 1, n)}
    elif shape == "diamond":
        n = 4 + rng.randint(0, 3)
        e = {(0, 1), (0, 2), (1, 3), (2, 3)} | {(i, i - 1) for i in range(4, n)}
    elif shape == "tree":
        n = rng.randint(5, 10)
        e = {(i, rng.randrange(i)) for i in range(1, n)}
    else:  # "dag" and "mixed": random edges along a hidden order, in-degree up to 3
        n = rng.randint(5, 12)
        p = 0.25 if shape == "dag" else 0.35
        for j in range(1, n):
            for i in rng.sample(range(j), min(j, 3)):
                if rng.random() < p:
                    e.add((j, i))
        if not e:
            e = {(1, 0)}
    perm = list(range(n))
    rng.shuffle(perm)
    return n, {(perm[a], perm[b]) for a, b in e}


def train_facts(train_path: Path) -> tuple[list[str], list[str], list[str]]:
    """Names, claims and attack words of the organisers' training set."""
    names, claims, words = set(), set(), set()
    for line in train_path.open(encoding="utf-8"):
        t = stress.truth(json.loads(line))
        names |= set(t["speakers"])
        claims.add(t["claim"])
        words.add(t["attack"])
    return sorted(names), sorted(claims), sorted(words)


NAME = re.compile(r"^[A-Z][\w'’.-]*$")


# ---- rendering ----------------------------------------------------------------------------------------------------


def pick_label(rng: random.Random, level: int) -> str:
    if level < 3:
        return rng.choices(["PRED", "WORD"], [0.8, 0.2])[0]
    return rng.choices(ATTACK_LABELS, [0.3, 0.1, 0.14, 0.14, 0.08, 0.08, 0.1, 0.06])[0]


class Render:
    def __init__(self, w: dict, names: list[str], rng: random.Random, level: int):
        self.w, self.names, self.rng, self.level = w, names, rng, level

    def sent(self, label: str, a: str, targets: list[str], P: str) -> str:
        rng, w = self.rng, self.w
        if label in ("PRED", "WORD"):
            word = P if label == "PRED" else rng.choice([x for x in w["ATTACKS"] if x != P] or [P])
            frame = rng.choice(w["FRAMES"]) if self.level >= 3 else "Witness {A} says that {C}"
            return frame.replace("{A}", a).replace("{C}", f"{targets[0]} is {word}")
        key = label + ("2" if len(targets) == 2 else "")
        t = rng.choice(w[key])
        return t.replace("{A}", a).replace("{B}", targets[0]).replace("{D}", targets[-1])

    def claim(self, a: str, C: str) -> str:
        frame = self.rng.choice(self.w["FRAMES"]) if self.level >= 3 else "Witness {A} says that {C}"
        return frame.replace("{A}", a).replace("{C}", C)


def puzzle(t: dict | None, shape: str, w: dict, facts3: tuple, rng: random.Random, level: int, pid: str) -> dict:
    """One puzzle: graph (from a training graph `t` or a shape), labelled sentences, layout, gold per policy."""
    names, claims, words = facts3
    R = Render(w, names, rng, level)
    used: set[str] = set()
    style = rng.choice(["plain", "plain", "full", "titled", "mixed"]) if level >= 3 else "plain"

    first = [x for x in w.get("NAMES", []) if NAME.match(x)] + names
    last = [x for x in w.get("SURNAMES", []) if NAME.match(x)] or names
    titles = [x for x in w.get("TITLES", []) if len(x.split()) == 1 and x.rstrip(".") != "Witness"] or [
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
    ]
    # "Witness X" would read as the frame "Witness X says" of the training set, where the name is X

    def new_name() -> str:
        for k in range(3000):
            st = rng.choice(["plain", "full", "titled"]) if style == "mixed" and k < 1000 else style
            st = st if k < 1000 else "plain"  # small surname lists run out: plain names then
            n = {
                "plain": lambda: rng.choice(first),
                "full": lambda: f"{rng.choice(first)} {rng.choice(last)}",
                "titled": lambda: f"{rng.choice(titles)} {rng.choice(last)}",
            }[st]()
            clash = any(set(n.split()) & set(u.split()) for u in used)  # "Dr. Silva" vs "Mei Silva", "Mei" vs "Mei Ito"
            if not clash:
                used.add(n)
                return n
        raise ValueError("name pool exhausted")

    if t is not None:
        ids = list(dict.fromkeys(t["speakers"] + [y for _, y in t["attacks"]]))
        nm = {x: new_name() for x in ids}
        edges = [(nm[a], nm[b]) for a, b in t["attacks"]]
        claimers = [nm[c] for c in t["claimers"]]
        C = t["claim"]
        speakers = [nm[s] for s in t["speakers"]]
    else:
        n, e = shape_graph(shape, rng)
        nm = {i: new_name() for i in range(n)}
        edges = sorted((nm[a], nm[b]) for a, b in e)
        attacked = [b for _, b in edges]
        claimers = [nm[rng.randrange(n)]] if rng.random() < 0.5 or not attacked else [rng.choice(attacked)]
        if rng.random() < 0.15:
            claimers.append(nm[rng.randrange(n)])
        claimers = sorted(set(claimers))
        C = rng.choice(claims)
        speakers = list(nm.values())
    P = rng.choice(w["ATTACKS"]) if level >= 2 else rng.choice(words)
    stmts: list[dict] = []  # speaker, label, targets, text
    by_attacker: dict[str, list[str]] = {}
    for a, b in edges:
        by_attacker.setdefault(a, []).append(b)
    for a, tg in by_attacker.items():
        rng.shuffle(tg)
        while tg:
            if len(tg) >= 2 and level >= 3 and rng.random() < 0.35:
                lab = rng.choice(["SINC", "CRED"])
                pair = [tg.pop(), tg.pop()]
                stmts.append({"speaker": a, "label": lab, "targets": pair, "text": R.sent(lab, a, pair, P)})
            else:
                b = tg.pop()
                lab = pick_label(rng, level)
                stmts.append({"speaker": a, "label": lab, "targets": [b], "text": R.sent(lab, a, [b], P)})
    for c in claimers:
        stmts.append({"speaker": c, "label": "CLAIM", "targets": [], "text": R.claim(c, C)})
    if level >= 2:
        for _ in range(rng.randint(1, 4)):  # distractors among the graph's witnesses
            a, b = rng.sample(speakers, 2) if len(speakers) > 1 else (speakers[0], speakers[0])
            if a == b or level < 3 or (a, b) in set(edges) or (b, a) in set(edges):
                e2 = new_name()
                speakers.append(e2)
                stmts.append(
                    {"speaker": e2, "label": "UNREL", "targets": [], "text": R.claim(e2, rng.choice(w["UNRELATED"]))}
                )
                continue
            lab = rng.choice(SAFE_LABELS)
            stmts.append({"speaker": a, "label": lab, "targets": [b], "text": R.sent(lab, a, [b], P)})
    rng.shuffle(stmts)
    for s in stmts:
        s["text"] = s["text"][0].upper() + s["text"][1:]
    witnesses = sorted({s["speaker"] for s in stmts} | {x for e in edges for x in e})
    facts, spans = layout(stmts, witnesses, w, rng, level)
    rule = (rng.choice(w["RULES"]) if level >= 3 and w.get("RULES") else stress.RULES[0]).replace("{P}", P)
    head = f"The following is a reasoning puzzle. {rule} Now consider the\nfollowing facts:\n\n"
    bq = (rng.choice(w["BIN_Q"]) if level >= 3 and w.get("BIN_Q") else stress.BIN_Q[0]).replace("{C}", C)
    mq = rng.choice(w["MULTI_Q"]) if level >= 3 and w.get("MULTI_Q") else stress.MULTI_Q[0]
    binary = head + facts + "\n\n" + bq + '\nEnd your answer with: "Answer: yes or no".'
    multi = (
        head + facts + "\n\n" + mq + '\nEnd your answer with: "Answer: list of names that can be believed".\n'
        "E.g. Answer: ['Alice', 'Bob']"
    )
    for s, (i, j) in zip(stmts, spans):
        s["span"] = [len(head) + i, len(head) + j]
        s["mentions"] = [
            [m.start() + len(head) + i, m.end() + len(head) + i, n]
            for n in witnesses
            for m in re.finditer(rf"(?<!\w){re.escape(n)}(?!\w)", s["text"])
        ]
    lab_edges = sorted({(s["speaker"], b, s["label"]) for s in stmts for b in s["targets"]})
    gold = {}
    wit_speakers = sorted({s["speaker"] for s in stmts})
    for pol, labs in POLICIES.items():
        att = {(a, b) for a, b, lab in lab_edges if lab in labs}
        bel = rules_reader.grounded(set(witnesses), att) & set(wit_speakers)
        gold[pol] = {"binary": "yes" if bel & set(claimers) else "no", "multi_label": sorted(bel)}
    return {
        "id": pid,
        "binary_prompt": binary,
        "multi_label_prompt": multi,
        "binary": gold["R1"]["binary"],
        "multi_label": gold["R1"]["multi_label"],
        "gold": gold,
        "shape": shape if t is None else "train",
        "generator": w.get("_model", ["?"])[0],
        "attack_word": P,
        "claim": C,
        "claimers": claimers,
        "edges": [list(x) for x in lab_edges],
        "statements": stmts,
        "head_len": len(head),
    }


def layout(stmts: list[dict], witnesses: list[str], w: dict, rng: random.Random, level: int):
    """Join sentences into the facts block: lines, numbered lines, prose paragraphs or joined clauses, sometimes
    after a roster sentence. Returns the text and each sentence's (start, end) in it."""
    kind = rng.choice(["lines", "lines", "numbered", "prose", "joined"]) if level >= 3 else "lines"
    out, spans = "", []
    if level >= 3 and w.get("ROSTER") and rng.random() < 0.3:
        names = list(witnesses)
        rng.shuffle(names)
        out = rng.choice(w["ROSTER"]).replace("{LIST}", ", ".join(names[:-1]) + " and " + names[-1]) + "\n\n"
    for k, s in enumerate(stmts):
        text = s["text"].rstrip(".") if kind in ("prose", "joined") else s["text"]
        if kind == "numbered":
            out += f"{k + 1}. "
        spans.append((len(out), len(out) + len(text)))
        out += text
        if k == len(stmts) - 1:
            out += "." if kind in ("prose", "joined") else ""
        elif kind == "prose":
            out += ". " if (k + 1) % 4 else ".\n\n"
        elif kind == "joined":
            out += "; " if rng.random() < 0.3 else ". "
        else:
            out += "\n"
    return out, spans


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["wording", "judge", "render", "wording3", "vote", "panel"])
    ap.add_argument("wording", nargs="?", type=Path, metavar="FILE", help="the wording file the command reads")
    ap.add_argument("--model", default="gemma4:26b", help="the LLM (default %(default)s)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=300, help="puzzles (default 300)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--shapes", default="train,chain,fanout,fanin,diamond,tree,dag,mixed")
    ap.add_argument("--train", type=Path, default=paths.TRAIN)
    ap.add_argument("--family", help="wording3/panel: the writer's family (gemma4, phi4, ...)")
    ap.add_argument("--only", help="wording3: comma-separated keys, or labels, pairs, classes")
    ap.add_argument("--also", type=Path, help="vote/panel: the family's old judged file, merged with the new lists")
    ap.add_argument("--votes", type=Path, help="panel: the votes file (vote --out)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--disputed", action="store_true", help="vote: only new templates and old ones not yet accepted")
    a = ap.parse_args()
    if cmd == "wording3":  # resumes from --out
        base = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
        w = make_wording3(
            a.model,
            a.family,
            paths.WORDING,  # the judged lists of the other families: their sentences are shown as examples
            base,
            a.only.split(",") if a.only else None,
            workers=a.workers,
        )
        w["_model"] = sorted(set(w.get("_model", [])) | {a.model})
        a.out.write_text(json.dumps(w, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    if cmd in ("vote", "panel"):
        w = json.loads(a.wording.read_text(encoding="utf-8"))
        if a.also:
            w = merge_lists(json.loads(a.also.read_text(encoding="utf-8")), w)
        if cmd == "vote":  # adds this judge's readings to the votes file
            votes = json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}
            only = disputed(w, {m: v for m, v in votes.items() if m != a.model}, a.family) if a.disputed else None
            votes[a.model] = vote(w, a.model, a.workers, only)
            a.out.write_text(json.dumps(votes, ensure_ascii=False, indent=1), encoding="utf-8")
            return
        out = panel(w, json.loads(a.votes.read_text(encoding="utf-8")), a.family)
        out["_model"] = sorted(set(out.get("_model", [])) | set(out.get("_model3", [])))
        a.out.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
        print(json.dumps(out["_panel"]["kept"]), file=sys.stderr)
        return
    if cmd == "wording":  # with a wording file, only the lists it lacks are asked for
        w = make_wording(a.model, json.loads(a.wording.read_text(encoding="utf-8")) if a.wording else None)
        w["_model"] = sorted(set(w.get("_model", [])) | {a.model})
        a.out.write_text(json.dumps(w, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    w = json.loads(a.wording.read_text(encoding="utf-8"))
    if cmd == "judge":
        a.out.write_text(json.dumps(judge(w, a.model), ensure_ascii=False, indent=1), encoding="utf-8")
        return
    w = labelnorm.normalise(w, drop_uncertain=True)  # one label per phrase (labelnorm.py); no uncertain readings
    for key in DEFSV:  # negated forms join their label's list
        w[key.rstrip("~")] = w.get(key.rstrip("~"), []) + w.get(key, [])
    rng = random.Random(a.seed)
    facts3 = train_facts(a.train)
    if not w.get("ATTACKS"):  # the wording model returned no usable attack words: use the training set's
        w["ATTACKS"] = facts3[2]
    train = [json.loads(line) for line in a.train.open(encoding="utf-8")]
    shapes = a.shapes.split(",")
    out, k = [], 0
    while len(out) < a.n:
        shape = shapes[k % len(shapes)]
        t = stress.truth(rng.choice(train)) if shape == "train" else None
        p = puzzle(t, shape, w, facts3, rng, a.level, f"g2-{Path(a.wording.stem).stem}-{a.seed}-{k}")
        k += 1
        yes = sum(o["binary"] == "yes" for o in out)
        if (p["binary"] == "yes" and yes > len(out) / 2 + 2) or (p["binary"] == "no" and yes < len(out) / 2 - 2):
            continue  # keep yes and no balanced
        out.append(p)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    print(f"{len(out)} puzzles, yes {sum(o['binary'] == 'yes' for o in out)}", file=sys.stderr)


if __name__ == "__main__":
    main()
