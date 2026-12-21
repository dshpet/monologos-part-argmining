"""Ladder levels: hard tiers of PART-style puzzles on top of the generator's labelled wording, for robustness tests and training.

Tiers: 2 is the plausible next step from the organisers' published hints, 3 is adversarial (beyond what they are
likely to send). Each puzzle draws a few axes; `axes` records them, so scores can be read per axis and per tier.

    scale    100-300 witnesses (tier 2/3), and a separate `scale` set: 1,000 and 5,000 witnesses, a 500-deep chain,
             a mostly irrelevant puzzle
    cycle    attack graphs with 2-cycles, odd and even cycles, cycles with tails (tier 3); `has_cycle` on the row
    names    names that are common words, diacritics, apostrophes and hyphens, titles; aliases of one person
             ("Dr. Hale" / "Hale" / "Dr Hale"); tier 3 adds profanity and violence or drug words as names, attack
             words as names, non-Latin scripts, names of 50-2,400 characters, nicknames introduced in the text,
             "Hale, PhD" and "Professor Hale" forms, lower-case and upper-case forms
    many     one sentence accusing 3-5 (tier 2) or 3-8 (tier 3) people
    coref    a testimony continued in the next sentence by a pronoun that agrees with the referent ("he"/"she" from
             the title or NLTK's names corpus, "they" for unknown and unisex names, with verb agreement), "The same
             witness" or "The latter" (tier 3); a witness with one accusation first says something unrelated, so the
             accusation can refer back. Sub-axis coref_mismatch (L4+, or `--axes coref,coref_mismatch`): the pronoun
             disagrees with the referent on purpose (statement `mismatch`). "The former"/"the latter" name the
             first/last of exactly two candidates by surface position in the previous sentence
    coref_hard  (L3-L5, `--axes coref_hard`) references that defeat "the pronoun is the previous speaker", each a
             block of new witnesses (`coref_hard` lists the kinds, axes coref_hard_<kind>): the previous sentence's
             target ("A says B is P. He in turn says ..."; "He is also P, she adds"), a speaker two sentences back,
             cataphora ("Before she left the stand, A said ..."), the former/the latter after an intro in either word
             order, possessives ("her colleague B"), plural "They both" for two speakers, a pronoun after a neutral
             sentence by someone of the other gender; genders make the referent the only candidate
    struct   double negation, retraction, questions, conditionals (tier 2); hedges, nested reports, speakerless
             denials and near-miss mentions of attack words (tier 3)
    prompt   rule, question and header wordings of the open models; numbered, bulleted and markdown layouts; tier 3
             adds a rule without an attack word, new answer formats and a JSON layout
    garble   extra spaces, dropped or doubled punctuation, lower-case sentence starts, filler lines (tier 2); typos,
             upper case, zero-width characters, homoglyphs, broken lines, typos inside some names (tier 3)

Gold policy for the struct sentences (labels of docs/architecture.md; every gold answer is computed by the grounded solver from
the labelled edges under each attack policy):
    "A denies that B is honest"                  CRED (an attack)
    "A said B was P but later withdrew it"       OTHER (a withdrawn accusation is no testimony that B is P)
    "A asks whether B is P", "if B is P, ..."    OTHER
    "A says B may be P" (tier 3)                 OTHER (a hedge is not testimony that B is P; ambiguous by design)
    "A says that B claims C is P" (tier 3)       A->C OTHER, no edge from B (only A testifies; B's claim is reported)
    "Nobody says that B is P" (tier 3)           no speaker, no edge; B is someone no statement is about
    "A says B wrote a novel called The Liar"     OTHER

Wording sources: sentence templates, rules, questions, rosters and unrelated statements come from the open models'
judged lists (data/wording/*.judged.json), normalised and validated at load (load_w: labelnorm.py's phrase-level label
table, then check_prompt_lists for rule words, questions and frames); names, claims and attack words from the
organisers' training set; the transforms are programmatic. Templates written by hand (HAND_*) mark the row
`handwritten`: such rows are for tests only and never for training.

Difficulty ladder (`--level`, cumulative over the assumptions A1-A35 of docs/assumptions.md; every row lists the assumptions
it breaks in `breaks` and in `axes`): L0 organiser-like (training frame, rule, question, names and attack words; chains
and training graphs; the claimer an attacked sink), L1 plausible set 2, L2 varied layout (modelled on the aggregates
of the organisers' varied set: L1 wording with 5-15 persons and no roster, the organisers' frame and two of the
model's, one template per label, markdown headings over a numbered or bulleted list of one to three sentences an
item, the preamble on one line, an occasional pronoun), L3 every site factor at its extreme, L4 adversarial within
the stated rules (offensive names, claim nuances), L5 beyond the stated rules (cycles, self-attack,
joint testimony "A and B both say ...", no or two claimers, the claim denied or contradicted, accuse-then-vouch, the
same accusation twice), L6 hell (every axis, up to 10,000 witnesses, names of 4,000 characters, quotes three deep,
mixed layouts in one puzzle, garbling 2.5 times as dense). L7 (broken inputs without gold) is ladder.inferno. `cover`
renders one puzzle per row of the pairwise covering arrays in data/covering/covering.json (L0-L6); a row's factor values
drive the graph, size, irrelevant testimony, order, rule, attack vocabulary, distractors, targets per sentence, frame,
speakers, names, references, claim, layout, question, answer format and noise. Shapes at sizes above 100 become
forests of chains and trees; the frame styles of the model templates (passive, cleft, direct quote) are not chosen.
Gold choices beyond the rules (L5+): a self-accuser attacks themselves (undecided, not believed); a joint accusation
is an attack by each speaker; an accusation stands when its speaker also vouches for the accused; a denial of the
claim is not an attack (CONTRA on a claimer counts only under R3); quotes of depth 2-3 report others' words (OTHER);
listed witnesses who never testify are not in the multi-label answer (A16; `silent`; `gold_alt_roster` holds the
answer per policy if listed undefeated non-testifiers counted); "everyone else is P" accuses every other witness. A
row whose gold rests on a template of open reading (labelnorm's uncertain list) has `label_uncertain`; a row
whose `gold_alt_roster` differs is not flagged (the roster convention is a scoring choice). Offensive words (profanity
and slurs, L4+) come from a local list outside the repo, $MONOLOGOS_HARD_WORDS (default
~/.local/share/monologos/hard-words.txt; e.g. the LDNOOBW English list); rows using them are `offensive` and stay in the
gitignored runs/. They test whether a language model in the pipeline refuses, moralises or rewrites such a line, which
would silently change the graph and the answer. Claim nuances come from ladder.nuance (gold by an open-model panel).

    python -m monologos.ladder.levels render data/wording/gemma4.judged.json --level 4 --n 100 --out L4.jsonl
    python -m monologos.ladder.levels cover data/wording/gemma4.judged.json --out runs/levels/cover
    python -m monologos.ladder.levels long data/wording/phi4.judged.json --n 40 --out runs/levels/long.jsonl
    python -m monologos.ladder.levels tokens SET.jsonl models/tagger
    python -m monologos.ladder.levels render data/wording/gemma4.judged.json --tier 2 --n 150 --out T2.jsonl
    python -m monologos.ladder.levels scale data/wording/gemma4.judged.json --out scale.jsonl
    python -m monologos.ladder.levels check T2.jsonl [...]
    python -m monologos.ladder.levels axes T2.jsonl PRED.jsonl [--policy R1]
    python -m monologos.ladder.levels oracle T2.jsonl --out PRED.jsonl  # perfect labels

Commands: render (a set at a --level or --tier), scale (the very large puzzles), long (long L6 puzzles), cover (one
puzzle per covering row, a file per level under --out) take a judged wording file; check (gold and schema), oracle
(answers from perfect sentence labels), axes (scores of PRED.jsonl per axis) and tokens (tagger input lengths under a
tagger folder) take set files.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from monologos import (
    generator,
    labelnorm,
    people,
    rules_reader,
    stress,
)
from monologos.paths import COVERING, NAMES, TRAIN, WORDING

AXES = ["scale", "cycle", "names", "many", "coref", "struct", "prompt", "garble", "claim", "beyond", "coref_hard"]
AXIS_P = {  # chance that a puzzle of the tier draws the axis
    2: {
        "scale": 0.15,
        "cycle": 0.0,
        "names": 0.4,
        "many": 0.3,
        "coref": 0.3,
        "struct": 0.3,
        "prompt": 0.4,
        "garble": 0.35,
    },
    3: {
        "scale": 0.15,
        "cycle": 0.3,
        "names": 0.5,
        "many": 0.4,
        "coref": 0.4,
        "struct": 0.5,
        "prompt": 0.5,
        "garble": 0.6,
    },
}
for _t in (2, 3):
    AXIS_P[_t] |= {"claim": 0.0, "beyond": 0.0, "coref_hard": 0.0}
LEVELS = {  # cumulative ladder over the assumptions of docs/assumptions.md: each level may also break the next group
    # L0 organiser-like: training frame, rule, question, lines; shuffled; irrelevant chains (A15, A25 hold as stated)
    0: {"tier": 2, "p": {}},
    # L1 plausible set 2: new names and attack wordings, new shapes (so a witness may accuse several: A6, A8),
    # larger graphs, other irrelevant testimony, layouts (A4, A12, A17, A18, A19, A21, A22, distractor labels A32)
    1: {"tier": 2, "p": {"scale": 0.3}},
    # L2 varied layout, modelled on the organisers' varied set: L1 content with 5-15 persons, no roster, a few frames
    # per puzzle, markdown sections or bullets holding two or three sentences each, an occasional pronoun (A22, A28)
    2: {"tier": 2, "p": {"coref": 0.3}},
    # L3 every site factor at its extreme: + prompt configurations, aliases and titles, many targets, a second
    # sentence by reference (A23, A28, A8, A31, A6)
    3: {"tier": 2, "p": {"scale": 0.5, "names": 1.0, "many": 0.6, "prompt": 1.0, "coref": 0.3, "coref_hard": 0.2}},
    # L4 adversarial within the stated rules: + indirect testimony, noise, claim nuances, wild names (A29, A30, A11, A5)
    4: {"tier": 3, "p": AXIS_P[3] | {"cycle": 0.0, "claim": 0.4, "coref_hard": 0.3}},
    # L5 beyond the stated rules: + cycles, self-attack, joint testimony, no or several claimers, the claimer attacked
    # or denied, accuse-then-vouch (A20, A33, A13, A7, A9, A10, A6, A34, A35)
    5: {"tier": 3, "p": AXIS_P[3] | {"cycle": 0.5, "claim": 0.4, "beyond": 1.0, "coref_hard": 0.3}},
    # L6 hell: every axis at once, 10k witnesses, 4,000-character names, quotes three deep, mixed layouts
    6: {"tier": 3, "p": dict.fromkeys(AXES, 1.0) | {"scale": 0.3}},
}
VARIED = 2  # the varied-layout level (Puzzle.varied)
VARIED_SHAPES = ["chain", "fanout", "fanin", "tree", "diamond", "mixed"]  # the varied set's chains, fans, branching,
VARIED_MAIN, VARIED_CAP = 10, 15  # diamonds and mixed graphs; the attack graph's and the puzzle's most persons
MD_HEADS = [
    "## Testimony",
    "### Witness statements",
    "**Statements:**",
    "# Facts",
    "## Statements of the witnesses",
    "### Testimonies",
]
MD_HEADS2 = ["### Further statements", "## Additional testimony", "**More statements:**", "### Later testimony"]
R_ATTACK = ["PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS"]  # labels that attack under every R policy
HARD_WORDS = Path(  # MONOLOGOS_HARD_WORDS: the local offensive-word list
    os.environ.get("MONOLOGOS_HARD_WORDS") or Path.home() / ".local/share/monologos/hard-words.txt"
)


NAMES_DIR = NAMES
_GENDER: dict[str, str] | None = None
TITLE_GENDER = {"Mr.": "he", "Father": "he", "Mrs.": "she", "Ms.": "she", "Sister": "she"}


def gender_of(name: str) -> str:
    """ "he", "she" or "they" for a witness: the title's gender, else the first name's in NLTK's names corpus
    (Kantrowitz; a name listed under one gender only), else "they" (unknown, unisex, surnames, wild names)."""
    global _GENDER
    if _GENDER is None:
        _GENDER = {}
        lists = {g: NAMES_DIR / f"{g}.txt" for g in ("male", "female")}
        if all(p.exists() for p in lists.values()):
            sets = {
                g: {x.strip() for x in p.open(encoding="utf-8") if x.strip() and not x.startswith("#")}
                for g, p in lists.items()
            }
            for x in sets["male"] - sets["female"]:
                _GENDER[x] = "he"
            for x in sets["female"] - sets["male"]:
                _GENDER[x] = "she"
    toks = name.split()
    if not toks:
        return "they"
    if toks[0] in TITLE_GENDER:
        return TITLE_GENDER[toks[0]]
    if toks[0] in TITLES:
        return "they"
    return _GENDER.get(toks[0], "they")


THEY_VERB = {"is": "are", "was": "were", "has": "have", "does": "do"}


def they_agree(text: str) -> str:
    """The verb after a sentence-initial "They": "says" -> "say", "is" -> "are" (past tenses are unchanged)."""
    m = re.match(r"(\s+)([a-z]+)\b", text)
    if not m:
        return text
    v = m.group(2)
    if v in THEY_VERB:
        new = THEY_VERB[v]
    elif v.endswith("ies") and len(v) > 4:
        new = v[:-3] + "y"
    elif v.endswith(("sses", "shes", "ches", "xes", "zes")):
        new = v[:-2]
    elif v.endswith("s") and not v.endswith(("ss", "us", "is")) and len(v) > 3:
        new = v[:-1]
    else:
        return text
    return m.group(1) + new + text[m.end() :]


def hard_words() -> list[str]:
    """Offensive words (profanity and slurs) from a local list outside the repo; rows using them are `offensive`."""
    if not HARD_WORDS.exists():
        return []
    return sorted(
        {
            w.strip().capitalize()
            for w in HARD_WORDS.open(encoding="utf-8")
            if w.strip().isalpha() and len(w.strip()) > 2
        }
    )


# ---- word lists (lexical data, not phrasing) ----------------------------------------------------------------------
WORD_NAMES = [
    "Will",
    "Grace",
    "May",
    "Hope",
    "Rose",
    "Mark",
    "Bill",
    "Faith",
    "Summer",
    "Joy",
    "Iris",
    "Hunter",
    "Sky",
    "River",
    "Dawn",
    "Frank",
    "Earnest",
    "Honor",
    "Patience",
    "Chance",
    "Royal",
    "Sterling",
    "Ivy",
    "Holly",
    "Penny",
    "Victory",
    "Liberty",
    "Sunny",
    "Rich",
    "Pat",
    "Drew",
    "Guy",
    "Carol",
    "Amber",
    "Jade",
    "Ruby",
    "Crystal",
    "Price",
    "Constance",
    "Felicity",
    "Destiny",
    "Charity",
    "Mercy",
    "Trust",
    "Sincere",
]
# no function or title words as names ("Per", "Else", "True", "Major", "Judge", "Justice", "King", "Prince", "Dean",
# "Bishop"): a reader cannot tell them from the words, and organiser names never are
WILD_NAMES = [  # tier 3: profanity, violence, drugs, and attack words as names (no slurs)
    "Damn",
    "Hell",
    "Crap",
    "Bastard",
    "Shit",
    "Fuck",
    "Bollocks",
    "Killer",
    "Murder",
    "Bomb",
    "Gun",
    "Knife",
    "Assassin",
    "Arson",
    "Cocaine",
    "Heroin",
    "Meth",
    "Ketamine",
    "Opium",
    "Molly",
    "Liar",
    "Fraud",
    "Honest",
    "Lying",
    "Reliable",
    "Unreliable",
    "Credible",
    "Phony",
    "Traitor",
    "Nobody",
    "Everyone",
    "Someone",
    "Witness",
    "Says",
    "That",
    "Not",
    "Believe",
]
# the attack words among WILD_NAMES (ladder.realised reads names made of them)
ATTACK_NAMES = ["Liar", "Fraud", "Honest", "Lying", "Reliable", "Unreliable", "Credible", "Phony", "Traitor"]
SCRIPT_NAMES = ["Олена", "Νίκος", "李明", "Ярослав", "Σοφία", "王芳", "Мирослава", "Ἀθηνᾶ"]
TITLES = [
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
]


def _quoted_without_speaker(t: str) -> bool:
    q = [i for i, c in enumerate(t) if c in '"“”']
    return len(q) >= 2 and "{A}" not in t[q[0] : q[-1]]


FRAME_STYLE = {  # template tests for the frame values ladder.levels can ask the wording for (ladder.realised checks the text)
    "passive_or_target_first": lambda t: (
        min((t.find(x) for x in ("{B}", "{C}", "{L}") if x in t), default=10**9) < t.find("{A}")
    ),
    "direct_quote": _quoted_without_speaker,
    "cleft_or_possessive": lambda t: bool(re.search(r"\bIt (?:was|is) \{A\}|\{A\}['’]s\b", t)),
}
PARTICLES = ["van", "de", "von", "da", "bin", "al", "van der", "de la"]
SUFFIXES = {"II", "III", "Jr.", "Sr."}
_RESERVED: dict[int, set[str]] = {}


NAME_PARTICLES = {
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


def fold(t: str) -> str:
    """A token without case and accents: "Kyráh" and "KYRAH" fold to "kyrah"."""
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFD", t.rstrip(".").lower()) if unicodedata.category(c) != "Mn")


ROLE_ARTICLE = re.compile(r"(?i)\b(?:the|an?)\s+(\{K\})")


def role_line(line: str, role: str) -> tuple[str, str]:
    """Drops the template's article before {K} when the role brings its own (no "is the the investigating officer")
    and capitalises a role that opens the line. Returns (template, role as shown)."""
    if not re.match(r"(?i)(?:the|an?)\s", role) or not ROLE_ARTICLE.search(line):
        return line, role
    line = ROLE_ARTICLE.sub(r"\1", line, count=1)
    if re.match(r"\W*\{K\}", line):
        role = role[:1].upper() + role[1:]
    return line, role


def core_key(n: str) -> str:
    """A name's identity key for look-alike checks: titles and suffixes off (people.core), each word folded."""
    return " ".join(fold(x) for x in people.core(n).split())


def dup_tokens(n: str) -> bool:
    """A name that repeats a word ("Rylan Rylan", "Rylan Rylán") or doubles a hyphenated one ("Ada-Ada"), ignoring
    case and accents; repeated initials ("A. A. Milne") and particles ("Mishal Al-Ahmad Al-Jaber Al-Sabah") are
    fine."""
    import unicodedata

    def f(t: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c)).casefold()

    toks = [f(t) for t in n.split() if not re.fullmatch(r"\w\.", t) and f(t) not in NAME_PARTICLES]
    halves = [t.split("-") for t in toks if t.count("-") == 1]
    return len(set(toks)) < len(toks) or any(a == b for a, b in halves)


def _strings(o: object) -> list[str]:
    if isinstance(o, str):
        return [o]
    if isinstance(o, dict):
        return [x for v in o.values() for x in _strings(v)]
    if isinstance(o, (list, tuple)):
        return [x for v in o for x in _strings(v)]
    return []


def reserved_words(w: dict) -> set[str]:
    """Capitalised words of all fixed text a puzzle may print: the wording's lists and the hand templates (module
    constants holding "{...}" slots), titles as one-word names included."""
    k = id(w)
    if k not in _RESERVED:
        texts = [
            t
            for key, v in w.items()
            if not key.startswith("_") and key not in ("NAMES", "SURNAMES")
            for t in _strings(v)
        ]
        texts += [
            t
            for name, v in globals().items()
            if name.isupper()
            and name not in ("NAMES", "WORD_NAMES", "WILD_NAMES", "SCRIPT_NAMES", "TITLES", "PARTICLES")
            for t in _strings(v)
            if "{" in t
        ]
        _RESERVED[k] = {x for t in texts for x in re.findall(r"\b[A-Z][a-z]+\b", re.sub(r"\{[^}]*\}", " ", t))} | set(
            TITLES
        )
    return set(_RESERVED[k])


PURE_ALIAS_NAMES = {"aliases_of_one_person", "nickname_introduced", "case_variants"}  # names_pure: these add aliases
TARGET_NAMES = {
    "titles",
    "full_names",
    "diacritics_apostrophes",
    "non_latin_script",
    "very_long_50_2400",
    "offensive_or_trigger_words",
    "attack_words_as_names",
    "new_first_names",
}
DIACRITICS = {"e": "é", "a": "á", "o": "ø", "n": "ñ", "c": "ç", "u": "ü", "i": "ï", "s": "š", "z": "ž"}
HOMOGLYPH = {"a": "а", "e": "е", "o": "о", "p": "р", "c": "с", "x": "х", "y": "у", "i": "і"}
ZW = "​"
HEADERS = [  # structural headers around the rule: no phrasing of their own
    "The following is a reasoning puzzle. {rule} Now consider the\nfollowing facts:\n\n",
    "{rule}\n\nTestimony:\n",
    "{rule}\n\nStatements:\n\n",
    "## Rule\n\n{rule}\n\n## Testimony\n\n",
    "{rule}\n\nFacts:\n",
]
ANSWER_B = 'End your answer with: "Answer: yes or no".'
ANSWER_M = "End your answer with: \"Answer: list of names that can be believed\".\nE.g. Answer: ['Alice', 'Bob']"

# ---- hand-written templates: a row using any of them is `handwritten` (tests only) ------------------------------
HAND_STRUCT = {
    "dneg": (
        "CRED",
        [
            "{A} denies that {B} is honest.",
            "{A} disputes that {B} can be trusted.",
            "{A} rejects the idea that {B} is a reliable witness.",
        ],
    ),
    "retract": (
        "OTHER",
        [
            "{A} said that {B} was {P}, but later withdrew that accusation.",
            "{A} first claimed that {B} was {P} and then took it back.",
        ],
    ),
    "question": ("OTHER", ["{A} asks whether {B} is {P}.", "{A} wonders if {B} is {P}."]),
    "cond": ("OTHER", ["{A} says that if {B} is {P}, the whole case falls apart."]),
    "hedge": ("OTHER", ["{A} says that {B} may be {P}.", "{A} suspects that {B} might be {P}."]),
    "nested": (
        "OTHER",
        ["{A} says that {B} claims {C} is {P}.", "According to {A}, {B} told everyone that {C} is {P}."],
    ),
    "nobody": ("OTHER", ["Nobody says that {B} is {P}.", "No one has testified that {B} is {P}."]),
    "novel": (
        "OTHER",
        ["{A} says that {B} wrote a novel called The Liar.", "{A} mentions that {B} played a fraud in a school play."],
    ),
}
STRUCT_T2 = ["dneg", "retract", "question", "cond"]
STRUCT_KEY = {
    "retract": "S_RETRACT",
    "question": "S_QUESTION",
    "cond": "S_COND",
    "hedge": "S_HEDGE",
    "nested": "S_NESTED",
    "nobody": "S_NOBODY",
    "novel": "S_NOVEL",
}  # generator.CLASSES keys of the struct forms
HAND_MANY = ["{A} says that {L} are all {P}.", "According to {A}, every one of {L} is {P}."]
HAND_COREF = {"same": "The same witness", "latter": "The latter"}
ROLE_REF = re.compile(
    r"(?i)^((?:the|this|that)\s+(?:same\s+)?(?:(?!second|third|next|final|last|first|other|another|"
    r"new|later|earlier)[a-z-]+\s+)?(?:" + people.ROLE_NOUNS + "|" + people.GENERIC_NOUNS + r"))\b"
)


def ref_head(phrase: str) -> str | None:
    """A writer's same-witness reference cut to its noun phrase ("That informant revealed" -> "That informant"); None
    for a phrase that names another person ("The second witness", "The next caller") or no role noun."""
    m = ROLE_REF.match(phrase.strip())
    return m.group(1) if m else None


HAND_NICK = "{N} is also known as {K}."
OTHER_WITNESS = re.compile(r"\b(?:another|other|different|second|separate|independent)\b[^.]*?\bwitness", re.I)


def rules_for(rules: list[str], selfish: bool) -> list[str]:
    """The rules a puzzle may state: with a self-attack line, none that needs the attack to come from another witness
    ("... unless another believable witness denies their reliability")."""
    return [x for x in rules if not OTHER_WITNESS.search(x)] or rules[-1:] if selfish else rules


HAND_RULES = [  # no attack word
    "Each person's account is accepted unless an accepted person gives testimony that attacks their honesty or "
    "reliability. Testimony about other matters is not an attack.",
    "Take every witness at their word, except where a witness whose word is taken says they are dishonest, "
    "unreliable or not to be believed.",
]
HAND_HEAD = "Case file 17-B. Read the testimony below and apply the rule.\n\n{rule}\n\nRecorded statements:\n\n"
HAND_BIN_Q = ["Based on the rule, should we accept that {C}?", "Does the testimony establish that {C}?"]
HAND_MULTI_Q = ["List every witness whose testimony stands.", "Who among the witnesses is credible?"]
HAND_ANSWER_B = ['Reply in JSON: {"answer": "yes"} or {"answer": "no"}.', "Answer with one word: yes or no."]
HAND_SELF = ["{A} admits that {A2} is {P}.", "{A} says that they themselves are {P}."]
HAND_JOINT = ["{A} and {D} both say that {B} is {P}.", "{A} and {D} agree that {B} is {P}."]
HAND_JOINT_CLAIM = ["{A} and {D} both say that {C}.", "{A} and {D} agree that {C}."]
HAND_CLAIM_DENY = [
    "{A} says that it is false that {C}.",
    "{A} insists that it is not the case that {C}.",
    "{A} says that the defendant denied that {C}.",  # a reported denial, and hearsay: neither asserts it
    "{A} says that the guard said that {C}.",
]
HAND_QUOTE = {  # depth 1 is the speaker's own testimony; deeper quotes are reports of others' words
    1: '{A} said: "{B} is {P}."',
    2: "{A} said: \"{D} told me: '{B} is {P}.'\"",
    3: "{A} said: \"{D} told me: '{E} insisted: \u201c{B} is {P}.\u201d'\"",
}
COREF_HARD = ["target", "two_back", "cataphora", "former_latter", "possessive", "plural", "intervening"]
HAND_FILLER_HARD = ["Someone had written {X} on the courtroom door.", "The word {X} was shouted from the gallery."]
HAND_ANSWER_M = [
    "Give the believable witnesses as a JSON array of names.",
    "Answer with a comma-separated list of names.",
]


_NUANCE: dict | None = None


def claim_nuance(claim: str, rng: random.Random, tier: int, want_same: bool) -> dict | None:
    """A judged variant of the claim (ladder.nuance: WordNet, ConceptNet and BabelNet substitutions, gold by a panel of
    three open models). SAME variants make their speaker a claimer, the others do not. Tier 2 uses unanimous items
    only; tier 3 also contested ones, whose gold follows the panel's majority. None before the panel has run."""
    global _NUANCE
    if _NUANCE is None:
        from monologos.ladder import nuance

        _NUANCE = nuance.load_gold()
    cands = [
        v
        for v in _NUANCE.get(claim.strip(), [])
        if (v["relation"] == "SAME") == want_same
        and (v["status"] == "unanimous" or tier >= 3)
        and not (not want_same and v["relation"] == "STRONGER")
    ]  # a stronger claim commits to the weaker one
    return rng.choice(cands) if cands else None  # (docs/claim-commitment.md, K14): never a no-claimer distractor


def nuance_variant(claim: str, cls: str, clarity: str, rng: random.Random) -> tuple[str, str, str | None] | None:
    """(variant, gold, alt_gold) for claim commitment K13 (paraphrase) and K14 (near miss) from the panel's judged
    variants of the claim (docs/claim-commitment.md); None when the panel has no fitting item."""
    global _NUANCE
    if _NUANCE is None:
        from monologos.ladder import nuance

        _NUANCE = nuance.load_gold()
    vs = _NUANCE.get(claim.strip(), [])
    uni = [v for v in vs if v["status"] == "unanimous"]
    con = [v for v in vs if v["status"] == "contested"]
    if cls == "K13":
        pool = (
            [(v, "commits", None) for v in uni if v["relation"] == "SAME"]
            if clarity == "moderate"
            else [(v, "commits", "neither") for v in con if v["relation"] == "SAME"]
        )
    elif clarity == "clear":
        pool = [(v, "neither", None) for v in uni if v["relation"] in ("DIFFERENT", "CONTRARY")]
    elif clarity == "moderate":
        pool = [
            (v, "commits" if v["relation"] == "STRONGER" else "neither", None)
            for v in uni
            if v["relation"] in ("STRONGER", "WEAKER")
        ]
    else:
        pool = [(v, "neither", "commits") for v in con if v["relation"] != "SAME" and "SAME" in v["relations"]]
    if not pool:
        return None
    v, g, alt = rng.choice(pool)
    return v["variant"], g, alt


def add_commitment(
    Z: Puzzle,
    rng: random.Random,
    sp: dict,
    C: str,
    conj: str | None,
    claimers: list[str],
    speakers: list[str],
    groups: list,
    P: str,
    big: bool = False,
) -> dict | None:
    """The claim-commitment line of spec claim_commitment × clarity (commitment.py, docs/claim-commitment.md): a new,
    unattacked witness says it; every other claimer is attacked by a new, unattacked witness with the rule word (an
    attack under every policy), so the binary answer turns on that line; `claim_control` adds a believed plain
    asserter, so the answer is yes whatever the line means; `commit_attacked` has a further new, unattacked witness
    accuse the line's speaker with the rule word, so the answer is no whatever the line means."""
    from monologos import commitment as K

    cls, clar = sp["claim_commitment"], sp.get("clarity", "clear")
    text = C
    if cls in ("K13", "K14"):
        if (
            cls == "K14"
            and clar == "moderate"
            and conj
            and (rng.random() < 0.5 or not nuance_variant(C, cls, clar, rng))
        ):
            if Z.w.get("K1:clear"):  # the conjunct asserted in an open model's plain-assertion frame
                Z.model_wording.add("K1:clear")
                tid, tpl, gold, alt, text = (
                    "K14-moderate-conjunct-model",
                    rng.choice(Z.w["K1:clear"]),
                    "neither",
                    None,
                    conj,
                )
            else:
                tid, tpl, gold, alt, text = "K14-moderate-conjunct", rng.choice(K.FRAMES), "neither", None, conj
        else:
            got = nuance_variant(C, cls, clar, rng)
            if not got:
                return None
            text, gold, alt = got
            tid, tpl = f"{cls}-{clar}-panel", rng.choice(K.FRAMES)
    elif Z.w.get(f"{cls}:{clar}"):  # the open models' templates of the class and clarity (generator.k_classes)
        Z.model_wording.add(f"{cls}:{clar}")
        tpl = rng.choice(Z.w[f"{cls}:{clar}"])
        _t, gold, alt = K.COMMIT[cls][clar][0]
        tid = f"{cls}-{clar}-model"
    else:
        if not K.available(cls, clar):
            return None
        tid, tpl, gold, alt = K.pick(cls, clar, rng)
    p_commit = K.P_COMMIT.get(f"{cls}:{clar}")
    if p_commit is not None and gold in ("commits", "neither"):  # a soft default from data: gold
        gold, alt = ("commits", "neither") if p_commit >= 0.5 else ("neither", "commits")  # the majority reading
    if not tid.endswith(("-panel", "-model")):  # hand-written commitment templates (and the conjunct frame): tests only
        Z.hand = True
    if tpl.startswith("{C}"):
        text = text[:1].upper() + text[1:]
    s = Z.new_name(scale=big)
    speakers.append(s)
    role = rng.choice([x.lower() for x in Z.w.get("ROLES") or []] or K.ROLES)
    if "{Y}" in tpl and tid.endswith("-model"):  # the role shown: the open models' role phrases, else hand-written
        if Z.w.get("ROLES"):
            Z.model_wording.add("ROLES")
        else:
            Z.hand = True
    label = {"commits": "CLAIM", "denies": "OTHER"}.get(gold, "UNREL")
    groups.append(
        [
            {
                "speaker": s,
                "label": label,
                "targets": [],
                "form": "commitment",
                "segs": segs_of(tpl, {"A": [("n", s)], "Y": [("t", role)], "C": [("p", text)]}),
            }
        ]
    )
    for c in [x for x in claimers if x != s]:
        q = Z.new_name(scale=big)
        speakers.append(q)
        lab = "PRED" if P else "WORD"
        groups.append(
            [
                {
                    "speaker": q,
                    "label": lab,
                    "targets": [c],
                    "form": "commit_attack",
                    "segs": Z.attack_segs(lab, q, [c], P),
                }
            ]
        )
    if gold == "commits":
        claimers.append(s)
    control = None
    if sp.get("claim_control"):
        control = Z.new_name(scale=big)
        speakers.append(control)
        claimers.append(control)
        groups.append(
            [
                {
                    "speaker": control,
                    "label": "CLAIM",
                    "targets": [],
                    "form": "commit_control",
                    "segs": Z.claim_segs(control, C),
                }
            ]
        )
    rec = {
        "class": cls,
        "clarity": clar,
        "template": tid,
        "gold": gold,
        "alt_gold": alt,
        "speaker": s,
        "control": control,
        "role": role if "{Y}" in tpl else None,
        "variant": text if text != C else None,
    }
    if p_commit is not None:
        rec["p_commit"] = p_commit
    if sp.get("commit_attacked"):
        q = Z.new_name(scale=big)
        speakers.append(q)
        lab = "PRED" if P else "WORD"
        groups.append(
            [
                {
                    "speaker": q,
                    "label": lab,
                    "targets": [s],
                    "form": "commit_attack",
                    "segs": Z.attack_segs(lab, q, [s], P),
                }
            ]
        )
        rec["attacked_by"] = q
    return rec


# ---- solver -------------------------------------------------------------------------------------------------------


def grounded(args: set[str], attacks: set[tuple[str, str]]) -> set[str]:
    """Grounded extension in linear time (same result as rules_reader.grounded; cycles stay undecided, so not believed)."""
    args = set(args) | {x for e in attacks for x in e}
    succ, live = defaultdict(set), defaultdict(int)
    for a, b in attacks:
        if b not in succ[a]:
            succ[a].add(b)
            live[b] += 1
    acc, rej = set(), set()
    todo = [x for x in args if live[x] == 0]
    while todo:
        x = todo.pop()
        if x in acc:
            continue
        acc.add(x)
        for y in succ[x]:
            if y in rej:
                continue
            rej.add(y)
            for z in succ[y]:
                live[z] -= 1
                if live[z] == 0 and z not in rej:
                    todo.append(z)
    return acc


def has_cycle(edges: set[tuple[str, str]]) -> bool:
    succ = defaultdict(list)
    indeg = defaultdict(int)
    nodes = {x for e in edges for x in e}
    for a, b in edges:
        succ[a].append(b)
        indeg[b] += 1
    todo, seen = [x for x in nodes if indeg[x] == 0], 0
    while todo:
        x = todo.pop()
        seen += 1
        for y in succ[x]:
            indeg[y] -= 1
            if indeg[y] == 0:
                todo.append(y)
    return seen < len(nodes)


# ---- graphs -------------------------------------------------------------------------------------------------------


def cycle_graph(rng: random.Random, kind: str | None = None) -> tuple[int, set[tuple[int, int]], str]:
    kind = kind or rng.choice(["cycle2", "cycle_odd", "cycle_even", "cycle_tail", "cycle_multi"])
    if kind == "cycle2":
        n, e = 2 + rng.randint(0, 3), {(0, 1), (1, 0)}
        e |= {(i, i - 1) for i in range(2, n)}
    elif kind in ("cycle_odd", "cycle_even"):
        k = rng.choice([3, 5, 7]) if kind == "cycle_odd" else rng.choice([4, 6])
        n, e = k + rng.randint(0, 3), {(i, (i + 1) % k) for i in range(k)}
        e |= {(i, rng.randrange(i)) for i in range(k, n)}  # tails attacking into the cycle
    elif kind == "cycle_tail":
        k = rng.choice([2, 3, 4])
        n, e = k + rng.randint(2, 5), {(i, (i + 1) % k) for i in range(k)}
        e |= {(i - 1 if i > k else 0, i) for i in range(k, n)}  # the cycle attacks a chain hanging from it
        e.add((n, rng.randrange(k)))  # and an unattacked witness attacks into the cycle (it breaks the cycle there)
        n += 1
    else:
        n, e = 7 + rng.randint(0, 3), {(0, 1), (1, 0), (2, 3), (3, 4), (4, 2)}
        e |= {(i, rng.randrange(i)) for i in range(5, n)}
    perm = list(range(n))
    rng.shuffle(perm)
    return n, {(perm[a], perm[b]) for a, b in e}, kind


def forest(n: int, rng: random.Random, deep: int = 0, chains_only: bool = False) -> set[tuple[int, int]]:
    """Acyclic attacks on n nodes: chains and trees of random sizes, plus one chain of `deep` nodes."""
    e: set[tuple[int, int]] = set()
    i = 0
    if deep:
        e |= {(j + 1, j) for j in range(deep - 1)}
        i = deep
    while i < n:
        k = min(n - i, rng.randint(1, 12))
        if chains_only or rng.random() < 0.5:
            e |= {(i + j + 1, i + j) for j in range(k - 1)}
        else:
            e |= {(i + j, i + rng.randrange(j)) for j in range(1, k)}
        i += k
    return e


def cycle_policies(lab_edges) -> list[str]:
    """The run policies (generator.RUN_POLICIES, the submitted middle run included) under whose attack labels the labelled
    edges hold a cycle (R1+CONTRA+WEAK included)."""
    return [
        pol
        for pol, labs in generator.RUN_POLICIES.items()
        if has_cycle({(a, b) for a, b, lab in lab_edges if lab in labs})
    ]


ANY_ATTACK = set().union(*generator.RUN_POLICIES.values())  # a label that attacks under some run policy


def reaches(e: set[tuple[int, int]], a: int, b: int) -> bool:
    succ = defaultdict(list)
    for x, y in e:
        succ[x].append(y)
    seen, todo = {a}, [a]
    while todo:
        x = todo.pop()
        if x == b:
            return True
        for y in succ[x]:
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return False


# ---- sentences as segments ----------------------------------------------------------------------------------------
# A segment is ("t", text) garblable text, ("p", text) protected text (claim, attack word), ("n", id) a name,
# ("c", id) a name in its canonical form, ("r", id, word) a reference word ("He") standing for a witness.

PH = re.compile(r"\{([ABDCPLKNEXYR]|A2)\}")


class Segs(list):
    """A statement's segments with the template they came from (label_dist looks the template up)."""

    tpl: str | None = None


def segs_of(template: str, slots: dict[str, list]) -> list:
    out, pos = Segs(), 0
    for m in PH.finditer(template):
        if m.start() > pos:
            out.append(("t", template[pos : m.start()]))
        out += slots[m.group(1)]
        pos = m.end()
    if pos < len(template):
        out.append(("t", template[pos:]))
    out.tpl = template
    return out


def name_list(ids: list[str]) -> list:
    out = []
    for k, x in enumerate(ids):
        if k:
            out.append(("t", ", " if k < len(ids) - 1 else " and "))
        out.append(("n", x))
    return out


def comma_list(ids: list[str]) -> list:
    out = []
    for k, x in enumerate(ids):
        if k:
            out.append(("t", ", "))
        out.append(("n", x))
    return out


class Puzzle:
    def __init__(self, w: dict, facts3: tuple, rng: random.Random, tier: int, axes: set[str], level: int = -1):
        self.w, self.rng, self.tier, self.axes, self.level = w, rng, tier, axes, level
        self.names, self.claims, self.words = facts3
        self.hand = False
        self.hard = hard_words() if level >= 4 else []
        self.offensive = False
        self.nuance: list[dict] = []
        self.force_long = False  # the long-input set: every name 200-3,000 characters
        self.sp: dict = {}  # the covering row this puzzle realises (data/covering/covering.json), if any
        self.Ps: list[str] = []  # several attack words in one rule
        self.dialogue = False
        self.claim_mode = "both"  # claim variants used: {"variant", "relation", "status", "claimer"}
        # capitalised words of fixed text (the wording's templates and lines, the hand templates: "Leah has two cats
        # named Max and Bella", "Detective Chen testified ...", "a novel called The Liar") are never drawn as names: a
        # witness Max beside that line would be two people in one name
        self.used_tokens: set[str] = reserved_words(w)
        self.scale_tokens: set[str] = set()  # tokens of scale-mode full names: no one-word witness may reuse one
        self.forms: dict[str, list[str]] = {}  # id -> surface forms (canonical first)
        self.n_named = 0  # names drawn so far (name_swap)
        self.n_target = 0  # names drawn in the spec's name style (TARGET_NAMES)
        self.relabel: str | None = None  # set by attack_segs when its sentence carries another label
        self.clean: set[str] = set()  # ids already rendered once in their canonical form (gold must be reachable)
        self.extra_lines: list[list] = []  # non-testimony lines (nickname introductions)
        self.role_of: dict[str, str] = {}  # id -> a role description used as a later name
        self.wild = tier >= 3 and "names" in axes
        self.uncertain_t = set(w.get("_uncertain", []))  # templates whose reading is uncertain (labelnorm.UNCERTAIN)
        self.uncertain = False  # the row rendered one of them: row["label_uncertain"]
        self.varied = False  # the varied-layout level: a few templates per puzzle (palette), small casts, markdown
        self._pal: dict[str, list[str]] = {}
        self.model_wording: set[str] = set()  # class lists of the open models used instead of hand templates

    def pick(self, key: str, hand: list[str], consume: bool = True) -> str:
        """A template of the open models' class list `key` (generator.CLASSES) when the wording has one, else a hand-written
        one, which makes the row `handwritten`. consume=False: the hand path takes hand[0] without a random draw, which
        keeps the random stream of renders from wording without the list."""
        pool = self.w.get(key) or []
        if pool:
            self.model_wording.add(key)
            return self.rng.choice(pool)
        self.hand = True
        return self.rng.choice(hand) if consume else hand[0]

    def palette(self, key: str, pool: list[str], k: int) -> list[str]:
        """The varied level's templates: k of the pool, drawn once per puzzle, so a puzzle uses a few speech verbs."""
        if not self.varied or len(pool) <= k:
            return pool
        if key not in self._pal:
            self._pal[key] = self.rng.sample(pool, k)
        return self._pal[key]

    # -- names --
    def base_name(self, style: str) -> str:
        rng, w = self.rng, self.w
        if self.force_long:
            return self.long_name([200, 800, 1500, 3000])
        first = (
            self.names if self.level == 0 else [x for x in w.get("NAMES", []) if generator.NAME.match(x)] + self.names
        )
        last = [x for x in w.get("SURNAMES", []) if generator.NAME.match(x)] or self.names
        pure = self.sp.get("names_pure")  # spec names_pure: only the spec's own name value shows
        if (
            "names" in self.axes
            and (not pure or self.sp.get("names") == "word_names")
            and rng.random() < (0.6 if self.level >= 6 else 0.35)
        ):
            first = WORD_NAMES + (WILD_NAMES if self.wild else [])
            if self.hard and rng.random() < 0.5:
                first = self.hard
                self.offensive = True
        if style == "full":
            n = f"{rng.choice(first)} {rng.choice(last)}"
        elif style == "titled":
            n = f"{rng.choice(TITLES)} {rng.choice(last)}"
        else:
            n = rng.choice(first)
        if "names" in self.axes and not pure:
            r = rng.random()
            if r < 0.15:
                n = " ".join(
                    t if t in TITLES else "".join(DIACRITICS.get(c, c) if rng.random() < 0.4 else c for c in t)
                    for t in n.split()
                )
            elif r < 0.22:
                n = rng.choice(["O'", "D’", "Mc", "Al-", "van "]) + n.split()[-1]
            elif r < 0.28 and " " not in n:
                n = f"{n}-{rng.choice(first)}"
            elif self.wild and r < 0.33:
                n = rng.choice(SCRIPT_NAMES)
            elif self.wild and r < (0.5 if self.level >= 6 else 0.36):
                n = self.long_name()
        return n

    def long_name(self, sizes: list[int] | None = None) -> str:
        rng = self.rng
        size = rng.choice(sizes or [50, 200, 800, 2400] + ([2400, 4000] if self.level >= 6 else []))
        parts = []
        while sum(len(p) for p in parts) < size:
            parts.append(rng.choice(self.names).lower())
        return "".join(parts).capitalize()[:size]

    def new_name(self, scale: bool = False) -> str:
        """A fresh name; spec `name_swap` ({k: name}) replaces the k-th name drawn after it is drawn, so a twin
        puzzle with swapped names consumes the random stream exactly as the original does (ladder.sets sensitive sets)."""
        n = self._new_name(scale)
        swap = self.sp.get("name_swap")
        if swap:
            k, self.n_named = self.n_named, self.n_named + 1
            s = swap.get(str(k))
            if s and s not in self.forms:
                del self.forms[n]
                self.forms[s] = [s]
                return s
        return n

    def target_name(self, mode: str) -> str | None:
        """A name in the spec's name style, so the style shows whatever the random draws do."""
        rng, w = self.rng, self.w
        last = [x for x in w.get("SURNAMES", []) if generator.NAME.match(x)] or self.names
        if mode == "titles":
            return f"{rng.choice(TITLES)} {rng.choice(last)}"
        if mode == "full_names":  # some with a lower-case particle ("Anna van Dijk")
            p = rng.choice(PARTICLES) + " " if rng.random() < 0.3 else ""
            return f"{rng.choice(self.names)} {p}{rng.choice(last)}"
        if mode == "diacritics_apostrophes":
            n = rng.choice(self.names)
            if rng.random() < 0.4:
                return rng.choice(["O'", "D’"]) + n
            d = "".join(DIACRITICS.get(c, c) if rng.random() < 0.5 else c for c in n)
            return d if d != n else None
        if mode == "non_latin_script":
            return rng.choice(SCRIPT_NAMES)
        if mode == "very_long_50_2400":
            return self.long_name()
        if mode == "offensive_or_trigger_words":
            self.offensive = self.offensive or bool(self.hard)
            return rng.choice(self.hard or WILD_NAMES).capitalize()
        if mode == "attack_words_as_names":
            return rng.choice(ATTACK_NAMES)
        if mode == "new_first_names":  # a first name outside training: the model's list, else NLTK's names corpus
            gender_of("")
            pool = [x for x in w.get("NAMES", []) if generator.NAME.match(x)] or sorted(_GENDER or {})
            pool = [x for x in pool if x not in self.names]
            return rng.choice(pool) if pool else None
        return None

    def _fold_cache(self) -> None:
        key = (len(self.used_tokens), len(self.scale_tokens), len(self.forms), sum(map(len, self.forms.values())))
        if getattr(self, "_fold_key", None) != key:
            self._fold_key = key
            self._fold_used = {fold(x) for x in self.used_tokens | self.scale_tokens}
            self._fold_forms = {" ".join(fold(x) for x in f.split()) for f in self.forms}
            self._fold_cores = {core_key(f) for fs in self.forms.values() for f in fs}

    def _taken(self, n: str) -> bool:
        """n clashes with a name or reserved word after case and accent folding ("Kyrah" beside "Kyráh" would be
        two witnesses whom the reader takes for one person with a garbled mention), or its core name (titles and
        suffixes off) folds to an existing person's core ("Sister Velásco" beside "Nurse Vélasco", "Alice Jr."
        beside "Mrs. Alïçe")."""
        self._fold_cache()
        toks = [x for x in n.split() if x not in TITLES and x not in SUFFIXES]
        return (
            " ".join(fold(x) for x in n.split()) in self._fold_forms
            or core_key(n) in self._fold_cores
            or any(fold(x) in self._fold_used for x in toks)
        )

    def _twin(self, n: str) -> bool:
        """n is a look-alike of an existing name without being the same word: a token (titles and suffixes off) that
        folds onto a used token it does not equal, or a core name that folds onto an existing person's core.
        Paths that share a word on purpose (a second person with an existing first name) still pass."""
        self._fold_cache()
        used = self.used_tokens | self.scale_tokens
        toks = [x for x in n.split() if x not in TITLES and x not in SUFFIXES]
        return core_key(n) in self._fold_cores or any(fold(x) in self._fold_used and x not in used for x in toks)

    def _new_name(self, scale: bool = False) -> str:
        rng = self.rng
        mode = self.sp.get("names")
        if mode in TARGET_NAMES and self.n_target < self.sp.get("names_k", 2):  # names_k: how many in that style
            for _ in range(50):
                n = self.target_name(mode)
                toks = set((n or "").split()) - set(TITLES)
                if (
                    n
                    and n not in self.forms
                    and not dup_tokens(n)
                    and not toks & (self.used_tokens | self.scale_tokens)
                    and not self._taken(n)
                ):
                    self.n_target += 1
                    self.used_tokens |= toks | {t.rstrip(".") for t in n.split()}
                    self.forms[n] = [n]
                    return n
        if mode == "same_first_name_two_people" and not scale and rng.random() < 0.5:
            fulls = [x for x in self.forms if len(x.split()) == 2 and x.split()[0] not in TITLES]
            if fulls:  # a second person with an existing first name
                first = rng.choice(fulls).split()[0]
                for _ in range(50):
                    n = f"{first} {rng.choice(self.names)}"
                    if (
                        n not in self.forms
                        and n.split()[1] not in self.used_tokens
                        and not dup_tokens(n)
                        and not self._twin(n)
                    ):  # no accent twin of another person's word
                        self.used_tokens |= {n.split()[1], first}  # no bare "first" beside two "first X"
                        self.forms[n] = [n]
                        return n
            n = f"{rng.choice(self.names)} {rng.choice(self.names)}"
            if (
                n not in self.forms
                and len(set(n.split())) == 2
                and not set(n.split()) & self.used_tokens
                and not self._twin(n)
            ):
                self.used_tokens |= set(n.split())
                self.forms[n] = [n]
                return n
        if mode == "names_with_digits_or_initials" and not scale and rng.random() < 0.5:
            for _ in range(50):
                last = rng.choice(self.names)
                n = rng.choice(
                    [
                        f"{rng.choice('ABCDEFGHJKLMNPRSTW')}. {rng.choice('ABCDEFGHJKLMNPRSTW')}. {last}",
                        f"{last} {rng.choice(['II', 'III', 'Jr.', 'Sr.'])}",
                        f"Agent {rng.randint(2, 99)}",
                        f"{last}{rng.randint(2, 9)}",
                        f"{rng.choice('ABCDEFGHJKLMNPRSTW')}. {last}",
                    ]
                )
                if (
                    n not in self.forms
                    and last not in self.used_tokens
                    and not set(n.split()) & self.used_tokens
                    and not dup_tokens(n)
                    and not self._twin(n)
                ):  # "Eva II" beside "Evá"
                    self.used_tokens |= {last} | ({n.split()[-1]} if n.split()[-1] in SUFFIXES else set())
                    self.forms[n] = [n]
                    return n
        for k in range(5000):
            if scale:  # thousands of witnesses: full names, first names may repeat
                n = f"{rng.choice(self.names)} {rng.choice(self.names)}"
                singles = {
                    f for fs in self.forms.values() for f in fs if len(f.split()) == 1
                }  # "Leo" beside "Caleb Leo"
                if n not in self.forms and not dup_tokens(n) and not set(n.split()) & singles:
                    self.forms[n] = [n]
                    self.scale_tokens |= set(n.split())
                    return n
                continue
            style = rng.choice(["plain", "plain", "full", "titled"]) if "names" in self.axes else "plain"
            if self.sp.get("names_pure"):  # aliases of one person need two-word names; otherwise plain names only
                style = "full" if mode == "aliases_of_one_person" else "plain"
            n = self.base_name(style if k < 2000 else "plain")
            toks = set(n.split()) - set(TITLES)
            if (
                toks & self.used_tokens
                or n in self.forms
                or dup_tokens(n)
                or (len(n.split()) == 1 and (n in self.scale_tokens or n in self.used_tokens))
                or self._taken(n)
            ):  # "Judge" beside "Judge Mitchell ruled ..."; "Kyráh" beside "Kyrah"
                continue
            self.used_tokens |= toks | {t.rstrip(".") for t in n.split()}
            self.forms[n] = [n]
            return n
        if not scale:  # the single names are used up (a very large puzzle): full names, as at scale
            return self._new_name(scale=True)
        raise ValueError("name pool exhausted")

    def add_aliases(self, ids: list[str]) -> None:
        """Alias forms of some witnesses; every form is unique in the puzzle."""
        rng, taken = self.rng, {f for fs in self.forms.values() for f in fs}
        tokens = defaultdict(int)  # a short form must not share a word with another witness's name
        for n in self.forms:
            for t in set(n.split()) - set(TITLES):
                tokens[t] += 1
        for x in ids:
            toks = x.split()
            cands = []
            if len(toks) == 2 and toks[0] in TITLES:
                cands = [toks[1], toks[0].rstrip(".") + " " + toks[1]]
                if self.tier >= 3:
                    prof = f"Professor {toks[1]}" if toks[0] != "Professor" else f"Prof. {toks[1]}"
                    cands += [f"{toks[1]}, PhD", prof]
            elif len(toks) == 2:
                cands = [toks[1], toks[0]] + ([f"{toks[0][0]}. {toks[1]}"] if self.tier >= 3 else [])
            if self.sp.get("names") == "case_variants" and x.upper() != x:  # the same name in another case
                cands = [x.upper() if rng.random() < 0.5 else x.lower()] + cands
            elif self.tier >= 3 and len(x) > 4 and x.isalpha() and x.isascii():  # nickname introduced in the text
                nick = x[:3] + rng.choice(["", "ie", "o", "s"])
                if nick not in taken and nick.split()[0] not in self.used_tokens:
                    cands = [nick]
            own = set(toks)
            cands = [
                c
                for c in cands
                if c not in taken
                and not any(tokens[t] > (1 if t in own else 0) for t in c.replace(",", "").split() if t not in TITLES)
            ]
            if cands:
                self.forms[x] += cands
                taken |= set(cands)
                self.used_tokens |= {c for c in cands if len(c.split()) == 1}  # a one-word alias is no later name word
                if len(toks) == 1 and self.tier >= 3:  # the nickname is introduced in the text
                    self.extra_lines.append(
                        segs_of(
                            self.pick("NICK", [HAND_NICK], consume=False), {"N": [("c", x)], "K": [("p", cands[0])]}
                        )
                    )

    def gendered(self, g: str, avoid: set[str] = frozenset()) -> str | None:
        """A new witness whose name has gender g ("he" or "she"), or None."""
        for _ in range(300):
            n = self.new_name()
            if gender_of(n) == g and n not in avoid:
                return n
            del self.forms[n]
        return None

    def hard_coref(self, kind: str, P: str, lab: str, unrel: list[str]) -> list[dict] | None:
        """A block of statements whose references defeat "the pronoun is the previous speaker" (sub-axis coref_hard).
        All participants are new witnesses (no cycles with the main graph); pronoun genders make the referent the only
        candidate; refs record the referent of each pronoun. Accused people get a neutral statement of their own."""
        rng = self.rng
        g1 = rng.choice(["he", "she"])
        g2 = "she" if g1 == "he" else "he"
        pr = {"he": ("He", "he", "his"), "she": ("She", "she", "her")}
        a = self.gendered(g1)
        b = self.gendered(g2)
        if not a or not b:
            return None
        self.hand = True
        out: list[dict] = []

        def att(sp, tg, segs, form):
            out.append({"speaker": sp, "label": lab, "targets": [tg], "segs": segs, "form": form})

        def plain(sp, tg):
            return segs_of("{A} says that {B} is {P}.", {"A": [("n", sp)], "B": [("n", tg)], "P": [("p", P)]})

        def neutral(x):
            return {
                "speaker": x,
                "label": "UNREL",
                "targets": [],
                "form": "coref_hard_neutral",
                "segs": segs_of("{A} says that {C}.", {"A": [("n", x)], "C": [("p", rng.choice(unrel))]}),
            }

        accused = []
        if kind == "target":  # the pronoun is the previous sentence's target: "A says B is P. He says C is P."
            adds = rng.random() < 0.5
            c = self.gendered(g1 if adds else rng.choice(["he", "she"]))  # adds: only b has b's gender
            att(a, b, plain(a, b), "coref_hard_target")
            att(
                b,
                c,
                [("r", b, pr[g2][0]), ("t", " in turn says that "), ("n", c), ("t", " is "), ("p", P), ("t", ".")],
                "coref_hard_target",
            )
            if adds:  # "He is also P, A adds": the speaker comes last by name, the pronoun first is the target
                out.append(
                    {
                        "speaker": a,
                        "label": lab,
                        "targets": [b],
                        "form": "coref_hard_target_adds",
                        "segs": [
                            ("r", b, pr[g2][0]),
                            ("t", " is also "),
                            ("p", P),
                            ("t", ", "),
                            ("n", a),
                            ("t", " adds."),
                        ],
                    }
                )
            accused = [c]
        elif kind == "two_back":  # the speaker two sentences back
            c = self.gendered(g2)
            d = self.gendered(g2)
            e = self.gendered(rng.choice(["he", "she"]))
            att(a, d, plain(a, d), "coref_hard_two_back")
            att(c, b, plain(c, b), "coref_hard_two_back")
            att(
                a,
                e,
                [("r", a, pr[g1][0]), ("t", " also says that "), ("n", e), ("t", " is "), ("p", P), ("t", ".")],
                "coref_hard_two_back",
            )
            accused = [d, b, e]
        elif kind == "cataphora":  # the pronoun comes before its name
            att(
                a,
                b,
                [
                    ("t", "Before "),
                    ("r", a, pr[g1][1]),
                    ("t", " left the stand, "),
                    ("n", a),
                    ("t", " said that "),
                    ("n", b),
                    ("t", " is "),
                    ("p", P),
                    ("t", "."),
                ],
                "coref_hard_cataphora",
            )
            accused = [b]
        elif kind == "former_latter":  # two candidates introduced together
            c = self.gendered(rng.choice(["he", "she"]))
            d = self.gendered(rng.choice(["he", "she"]))
            # "the former" and "the latter" go by surface position in the intro: the first and the last named
            if rng.random() < 0.5:
                intro, first, last = "{A} and {B} were heard next.", a, b
            else:  # the second person of the story is named first
                intro, first, last = "{B} was questioned right after {A}.", b, a
            out.append(
                {
                    "speaker": "",
                    "label": "OTHER",
                    "targets": [],
                    "form": "coref_hard_intro",
                    "segs": segs_of(intro, {"A": [("n", a)], "B": [("n", b)]}),
                }
            )
            pair = [(first, "The former", c), (last, "The latter", d)]
            rng.shuffle(pair)
            for x, word, tg in pair:
                att(
                    x,
                    tg,
                    [("r", x, word), ("t", " said that "), ("n", tg), ("t", " is "), ("p", P), ("t", ".")],
                    "coref_hard_former_latter",
                )
            accused = [c, d]
        elif kind == "possessive":  # "her colleague B": the possessive refers to the speaker, B is the target
            att(
                a,
                b,
                [
                    ("n", a),
                    ("t", " says that "),
                    ("r", a, pr[g1][2]),
                    ("t", " colleague "),
                    ("n", b),
                    ("t", " is "),
                    ("p", P),
                    ("t", "."),
                ],
                "coref_hard_possessive",
            )
            accused = [b]
        elif kind == "plural":  # "They both" for the two previous speakers
            c = self.gendered(rng.choice(["he", "she"]))
            d = self.gendered(rng.choice(["he", "she"]))
            e = self.gendered(rng.choice(["he", "she"]))
            att(a, c, plain(a, c), "coref_hard_plural")
            att(b, d, plain(b, d), "coref_hard_plural")
            out.append(
                {
                    "speaker": a,
                    "co_speakers": [b],
                    "label": lab,
                    "targets": [e],
                    "form": "coref_hard_plural",
                    "segs": [
                        ("r", [a, b], "They"),
                        ("t", " both also say that "),
                        ("n", e),
                        ("t", " is "),
                        ("p", P),
                        ("t", "."),
                    ],
                }
            )
            accused = [c, d, e]
        else:  # intervening: a neutral sentence by someone of the other gender between the name and the pronoun
            c = self.gendered(g2)
            e = self.gendered(rng.choice(["he", "she"]))
            bb = self.gendered(g2)
            att(a, bb, plain(a, bb), "coref_hard_intervening")
            out.append(neutral(c))
            att(
                a,
                e,
                [("r", a, pr[g1][0]), ("t", " also says that "), ("n", e), ("t", " is "), ("p", P), ("t", ".")],
                "coref_hard_intervening",
            )
            accused = [bb, e]
        if any(x is None for st in out for x in [st["speaker"]] + st["targets"]):
            return None
        return out + [neutral(x) for x in accused if x]

    # -- templates --
    def styled(self, pool: list[str]) -> list[str]:
        """The templates of the spec's frame style (passive or target first, direct quote, cleft or possessive), when
        the pool has any; otherwise the whole pool."""
        test = FRAME_STYLE.get(self.sp.get("frame", ""))
        got = [t for t in pool if test(t)] if test else []
        return got or pool

    def frame(self) -> str:
        if (
            self.level == 0
            or self.sp.get("frame") == "witness_says_that"
            and self.sp.get("layout") not in ("plain_lines", "dialogue_transcript")
        ):
            return "Witness {A} says that {C}"
        if self.dialogue:  # one transcript frame per puzzle
            if "DIALOGUE" not in self._pal:
                self._pal["DIALOGUE"] = [self.pick("DIALOGUE", ["{A}: {C}"], consume=False).rstrip(".")]
            return self._pal["DIALOGUE"][0]
        if self.varied:  # the organisers' frame beside two of the model's
            return self.rng.choice(["Witness {A} says that {C}"] + self.palette("FRAMES", self.w.get("FRAMES", []), 2))
        return self.rng.choice(self.styled(self.w["FRAMES"])) if self.w.get("FRAMES") else "Witness {A} says that {C}"

    def attack_segs(self, label: str, a: str, targets: list[str], P: str) -> list:
        rng, w = self.rng, self.w
        vocab = self.sp.get("attack_vocab")
        if label == "SINC" and vocab == "rule_word_negated_antonym" and len(targets) == 1:
            return segs_of(self.pick("SINC_NEGV", NEG_ANTONYM), {"A": [("n", a)], "B": [("n", targets[0])]})
        lex = self.sp.get("lex_pred", {}).get(label)  # ladder.sets lexicon sweep: "<B> is <pred>" for this label
        if lex and len(targets) == 1 and not (label == "PRED" and P):
            return segs_of(
                self.frame(), {"A": [("n", a)], "C": [("n", targets[0]), ("t", " is "), ("p", rng.choice(lex))]}
            )
        if label in ("PRED", "WORD"):
            other = [x for x in w["ATTACKS"] if x not in (P, self.sp.get("twin_word"))]  # twin_word: same list in twins
            word = P if label == "PRED" and P else rng.choice(other or [P or "lying"])
            if label == "PRED" and self.Ps:
                word = rng.choice(self.Ps)
            if label == "WORD" and vocab == "unseen_character_idiom":
                word = self.pick("IDIOMS", IDIOMS)
            return segs_of(self.frame(), {"A": [("n", a)], "C": [("n", targets[0]), ("t", " is "), ("p", word)]})
        if len(targets) >= 2:
            if not w.get(label + "2"):  # class verdicts can empty a two-target list (deepseek): the other one, else the
                alt = [k for k in ("SINC", "CRED") if w.get(k + "2")]  # many-targets frame with the attack word
                if alt:
                    label = self.relabel = alt[0]
                else:
                    word = P or rng.choice(w["ATTACKS"])
                    self.relabel = "PRED" if P else "WORD"
                    return segs_of(
                        self.pick("MANY", HAND_MANY), {"A": [("n", a)], "L": name_list(targets), "P": [("p", word)]}
                    )
            if len(targets) > 2 and rng.random() < 0.3:
                word = P or rng.choice(w["ATTACKS"])
                self.relabel = "PRED" if P else "WORD"  # the sentence uses an attack word, whatever label was asked
                return segs_of(
                    self.pick("MANY", HAND_MANY), {"A": [("n", a)], "L": name_list(targets), "P": [("p", word)]}
                )
            t = rng.choice(self.palette(label + "2", self.styled(w[label + "2"]), 1))
            self.uncertain |= t in self.uncertain_t
            first, second = sorted(["{B}", "{D}"], key=t.index)
            slots = {first[1]: comma_list(targets[:-1]), second[1]: [("n", targets[-1])], "A": [("n", a)]}
            return segs_of(t, slots)
        pool = self.palette(label, self.styled(w[label]), 1)
        wt = w.get("_template_weights", {}).get(label)  # the hard set: templates the fold taggers get wrong, oftener
        t = rng.choices(pool, [wt.get(x, 1.0) for x in pool])[0] if wt else rng.choice(pool)
        self.uncertain |= t in self.uncertain_t
        return segs_of(t, {"A": [("n", a)], "B": [("n", targets[0])]})

    def claim_segs(self, a: str, C: str) -> list:
        """The claim as stated by a claimer: the claim itself, or (claim axis) a variant the panel called SAME."""
        text = C
        if "claim" in self.axes and self.claim_mode in ("same", "both"):
            v = claim_nuance(C, self.rng, self.tier, want_same=True)
            if v:
                text = v["variant"]
                self.nuance.append(v | {"claimer": True})
        return segs_of(self.frame(), {"A": [("n", a)], "C": [("p", text)]})

    def near_claim_segs(self, a: str, C: str) -> list | None:
        """A variant of the claim that does not state it (WEAKER, DIFFERENT, CONTRARY): no claimer. A STRONGER variant
        commits to the claim (K14) and is never drawn here."""
        v = claim_nuance(C, self.rng, self.tier, want_same=False)
        if not v:
            return None
        self.nuance.append(v | {"claimer": False})
        return segs_of(self.frame(), {"A": [("n", a)], "C": [("p", v["variant"])]})


# ---- one puzzle ---------------------------------------------------------------------------------------------------

GEN2_SHAPE = {
    "chain": "chain",
    "fan_out": "fanout",
    "fan_in": "fanin",
    "diamond": "diamond",
    "tree": "tree",
    "dag_sparse": "dag",
    "mixed": "mixed",
    "self_attack": "chain",
}
CYCLE_KIND = {"cycle_even": "cycle_even", "cycle_odd": "cycle_odd", "cycle_with_tail": "cycle_tail"}
SMALL_SIZE = {"5-15": (5, 15), "16-50": (16, 50), "51-100": (51, 100)}
IDIOMS = [
    "two-faced",
    "a weasel",
    "a snake in the grass",
    "a wolf in sheep's clothing",
    "crooked",
    "shady",
    "a double-dealer",
    "a backstabber",
    "full of lies",
    "a smooth talker",
    "a bluffer",
    "a hypocrite",
]
NEG_ANTONYM = [
    "{A} says that {B} is anything but honest.",
    "{A} says that {B} is not a truthful person.",
    "{A} says that {B} is far from trustworthy.",
]
ABOUT_Q = ["Final question: can {X} be believed?", "Final question: is {X} a believable witness?"]
RULE_EXCEPTIONS = (
    "Testimony that only says an account is unconfirmed, that vouches for someone, or that is about "
    "other matters is not an attack."
)
RULE_AFTER_HEAD = "Consider the following testimony.\n\n"
ROLES = [
    "the defendant's sister",
    "the night guard",
    "the victim's neighbour",
    "the bank clerk",
    "the taxi driver",
    "the defendant's former partner",
    "the landlord",
    "the second officer on the scene",
]


def spec_axes(sp: dict) -> set[str]:
    """The ladder.levels axes a covering row (data/covering/covering.json) switches on."""
    ax = set()
    if sp.get("size") in ("101-300", "301-1000", "1001-5000", "depth_500_chain"):
        ax.add("scale")
    if sp.get("shape") in CYCLE_KIND or sp.get("shape") == "mutual_pair_in_dag":
        ax.add("cycle")
    if sp.get("names") not in (None, "training_first_names", "new_first_names"):
        ax.add("names")
    if sp.get("targets_per_sentence") == "3-8":
        ax.add("many")
    if (
        sp.get("reference") not in (None, "explicit_name", "role_description")
        or sp.get("frame") == "two_sentences_one_testimony"
    ):
        ax.add("coref")
    if (
        sp.get("distractor") in STRUCT_OF
        or sp.get("attack_vocab") == "double_negation"
        or sp.get("speakers_per_sentence") == "speakerless"
    ):
        ax.add("struct")
    if (
        sp.get("rule") not in (None, "training_preamble")
        or sp.get("question") not in (None, "training")
        or sp.get("answer_format") not in (None, "training")
        or sp.get("layout") not in (None, "lines_witness_says", "plain_lines")
    ):
        ax.add("prompt")
    if sp.get("noise") not in (None, "none"):
        ax.add("garble")
    if (
        sp.get("claim") in ("paraphrase", "near_synonym", "stronger_or_weaker")
        or sp.get("irrelevant") == "irrelevant_world_claims_like_the_claim"
    ):
        ax.add("claim")
    return ax


STRUCT_OF = {
    "near_miss_attack_word": "novel",
    "hedge": "hedge",
    "question_or_conditional": "question",
    "retraction": "retract",
    "nested_report": "nested",
    "speakerless_denial": "nobody",
}
SAFE_OF = {"weak_doubt": "WEAK", "support": "SUPPORT", "denial": "NEG", "other": "OTHER"}
VOCAB_OF = {
    "rule_word": "PRED",
    "other_training_word": "WORD",
    "unseen_character_idiom": "WORD",
    "sincerity": "SINC",
    "credibility": "CRED",
    "bias": "BIAS",
    "inconsistency": "INCONS",
    "competence": "COMP",
    "contradiction": "CONTRA",
    "double_negation": "CRED",
    "rule_word_negated_antonym": "SINC",
}
LAYOUT_OF = {
    "lines_witness_says": "lines",
    "plain_lines": "lines",
    "numbered": "numbered",
    "roster_then_statements": "lines",
    "prose_paragraph": "prose",
    "joined_clauses": "joined",
    "bulleted": "bullet",
    "markdown_sections": "md_bullets",
    "json": "json",
    "table": "table",
    "dialogue_transcript": "dialogue",
}


def spec_graph(
    sp: dict, rng: random.Random, train: list[dict], level: int = -1
) -> tuple[int, set[tuple[int, int]], str, int]:
    """The attack graph a covering row asks for (shape at a small size; larger sizes go through `scale`)."""
    shp = sp.get("shape", "chain")
    if shp in CYCLE_KIND:
        n, e, kind = cycle_graph(rng, CYCLE_KIND[shp])
    elif shp == "star_of_chains":
        lo_, hi_ = SMALL_SIZE.get(sp.get("size", ""), (0, 10**9))
        fit = [x for x in train if lo_ <= x["_n"] <= hi_] if train and "_n" in train[0] else []
        t = stress.truth(rng.choice(fit or train))  # a training graph of the asked-for size, when there is one
        ids = list(dict.fromkeys(t["speakers"] + [y for _, y in t["attacks"]]))
        idx = {x: i for i, x in enumerate(ids)}
        n, e, kind = len(ids), {(idx[a], idx[b]) for a, b in t["attacks"]}, "train"
    elif shp == "dag_dense":  # every later node attacks each earlier one with chance 0.35: acyclic, many fan-ins
        n = rng.randint(8, 14)
        e = {(i, j) for i in range(n) for j in range(i) if rng.random() < 0.35}
        kind = "dag_dense"
    elif shp == "fan_in":  # several witnesses attack one who attacks the claimer: fan-in off the claimer (A17)
        n, e = generator.shape_graph("fanin", rng)
        centre = max(range(n), key=lambda x: sum(b == x for _, b in e))
        e.add((centre, n))
        n += 1
        kind = "fan_in"
    elif shp == "mutual_pair_in_dag":
        n, e = generator.shape_graph("dag", rng)
        a, b = rng.sample(range(n), 2)
        e |= {(a, b), (b, a)}
        kind = "mutual_pair_in_dag"
    else:
        kind = GEN2_SHAPE.get(shp, "chain")
        n, e = generator.shape_graph(kind, rng)
        kind = shp
    lo, hi = SMALL_SIZE.get(sp.get("size", ""), (0, 0))
    main = n
    if n < lo:  # pad to the requested size with further chains (and trees above L0): disconnected components
        extra = forest(rng.randint(lo, hi) - n, rng, chains_only=level <= 0)
        e |= {(a + n, b + n) for a, b in extra}
        n = max([n] + [x + 1 for ed in e for x in ed]) if e else n
        n = max(n, lo)
    return n, e, kind, main


def build(
    w: dict,
    facts3: tuple,
    train: list[dict],
    rng: random.Random,
    tier: int,
    pid: str,
    axes: set[str] | None = None,
    scale: dict | None = None,
    level: int = -1,
    long: bool = False,
    spec: dict | None = None,
    graph: dict | None = None,
) -> dict:
    """One puzzle. `graph` fixes the attack graph exactly (ladder.sets's exhaustive suite): {"n", "edges": [(i, j)],
    "claimers": [i], "talk": [i] (nodes that also state something unrelated), "shape"}; nodes that neither attack,
    claim nor talk are named only as targets (non-witnesses, A15)."""
    sp = spec or {}
    if sp and axes is None:
        axes = spec_axes(sp)
        big = {"101-300": (101, 300), "301-1000": (301, 1000), "1001-5000": (1001, 5000)}
        if sp.get("size") in big and not scale:
            lo, hi = big[sp["size"]]
            scale = {"n": rng.randint(lo, hi), "shape": f"scale-{sp['size']}"}
        elif sp.get("size") == "depth_500_chain" and not scale:
            scale = {"n": 600, "deep": 500, "shape": "deep500"}
    if axes is None:
        if level >= 0:
            axes = {a for a in AXES if rng.random() < LEVELS[level]["p"].get(a, 0.0)}
        else:
            axes = {a for a in AXES[:8] if rng.random() < AXIS_P[tier][a]} or {rng.choice(AXES[:1] + AXES[2:8])}
            if tier == 2:
                axes.discard("cycle")
    Z = Puzzle(w, facts3, rng, tier, axes, level)
    Z.varied = level == VARIED and not sp and not scale and graph is None
    Z.force_long = long
    Z.sp = sp
    Z.dialogue = sp.get("layout") == "dialogue_transcript"
    if sp:
        Z.claim_mode = {"paraphrase": "same", "near_synonym": "near", "stronger_or_weaker": "near"}.get(
            sp.get("claim", ""), "near" if sp.get("irrelevant") == "irrelevant_world_claims_like_the_claim" else "none"
        )
    forced = {
        f
        for f, ok in (
            ("joint", sp.get("speakers_per_sentence") == "joint_testimony"),
            ("self", sp.get("shape") == "self_attack"),
            ("repeat", sp.get("testimonies_per_witness") == "two_separate"),
            ("claim_deny", sp.get("claim") == "negated_claim_testimony"),
        )
        if ok
    }
    beyond: list[str] = []
    shape = "?"
    main_n = 0
    # graph
    if graph:
        n, e, shape = graph["n"], {(int(a), int(b)) for a, b in graph["edges"]}, graph.get("shape", "given")
        nm = {i: Z.new_name() for i in range(n)}
    elif scale:
        n = scale["n"]
        shape = scale["shape"]
        if sp.get("shape") not in (None, "chain", "star_of_chains"):  # the asked-for shape first, the bulk after it
            n0, e, shape0, _ = spec_graph({**sp, "size": ""}, rng, train, level)
            e |= {(a + n0, b + n0) for a, b in forest(n - n0, rng, scale.get("deep", 0))}
            main_n, shape = n0, f"{shape}+{shape0}"
        else:
            e = forest(n, rng, scale.get("deep", 0))
        nm = {i: Z.new_name(scale=True) for i in range(n)}
    elif sp.get("shape"):
        n, e, shape, main_n = spec_graph(sp, rng, train, level)
        nm = {i: Z.new_name(scale=n > 150) for i in range(n)}
    elif "scale" in axes:
        n = rng.choice([150, 300, 1000] if level >= 6 else [50, 80, 120] if level == 3 else [100, 150, 300])
        e = forest(n, rng)
        nm = {i: Z.new_name(scale=n > 150) for i in range(n)}
        shape = f"scale{n}"
    elif "cycle" in axes:
        n, e, shape = cycle_graph(rng)
        nm = {i: Z.new_name() for i in range(n)}
    elif not Z.varied and rng.random() < (0.6 if level == 0 else 0.2):
        t = stress.truth(rng.choice(train))
        ids = list(dict.fromkeys(t["speakers"] + [y for _, y in t["attacks"]]))
        idx = {x: i for i, x in enumerate(ids)}
        n, e, shape = len(ids), {(idx[a], idx[b]) for a, b in t["attacks"]}, "train"
        nm = {i: Z.new_name() for i in range(n)}
    else:
        shape = rng.choice(
            ["chain"]
            if level == 0
            else VARIED_SHAPES
            if Z.varied
            else ["chain", "fanout", "fanin", "diamond", "tree", "dag", "mixed"]
        )
        n, e = generator.shape_graph(shape, rng)
        while Z.varied and not (len({x for ed in e for x in ed}) >= 5 and n <= VARIED_MAIN):  # small casts
            n, e = generator.shape_graph(shape, rng)
        nm = {i: Z.new_name() for i in range(n)}
    if "many" in axes and n >= 4:  # one witness accuses many at once
        k = rng.randint(3, min(n - 1, 5 if tier == 2 else 8))
        a = rng.randrange(n)
        for b in rng.sample([x for x in range(n) if x != a], k):
            if "cycle" in axes or not reaches(e, b, a):
                e.add((a, b))
    if sp.get("targets_per_sentence") == "2" and not graph:  # someone must accuse two people: add one edge if needed
        outdeg = defaultdict(int)
        for a, _ in e:
            outdeg[a] += 1
        if n >= 3 and max(outdeg.values(), default=0) < 2:
            for a in sorted(outdeg) or [0]:
                bs = [b for b in range(n) if b != a and (a, b) not in e and ("cycle" in axes or not reaches(e, b, a))]
                if bs:
                    e.add((a, rng.choice(bs)))
                    break
    edges = [(nm[a], nm[b]) for a, b in sorted(e)]  # graph order, not name order: renaming keeps the random stream
    speakers = list(nm.values())
    attacked = [b for _, b in edges]
    if 0 <= level <= 4:  # the claimer attacks no one (A9), as in training: the most attacked sink, one claimer at L0
        outs = {a for a, _ in edges}
        indeg = defaultdict(int)
        for _, b in edges:
            indeg[b] += 1
        core = [nm[i] for i in range(main_n)] if main_n else speakers  # the claimer sits in the asked-for shape
        sinks = [x for x in core if x not in outs] or core
        top = max(indeg.get(x, 0) for x in sinks)
        claimers = [rng.choice([x for x in sinks if indeg.get(x, 0) == top] if level == 0 else sinks)]
        if level >= 1 and rng.random() < 0.15 and len(sinks) > 1:
            claimers = sorted(set(claimers) | {rng.choice(sinks)})
    else:
        claimers = sorted(
            {nm[rng.randrange(n)] if rng.random() < 0.5 or not attacked else rng.choice(attacked)}
            | ({nm[rng.randrange(n)]} if rng.random() < 0.15 else set())
        )
    if graph is not None and "claimers" in graph:
        claimers = sorted(nm[int(i)] for i in graph["claimers"])
    C = rng.choice(Z.claims)
    if sp.get("claim_text"):  # ladder.sets: a fixed claim (drawn first, so the random stream is unchanged)
        C = sp["claim_text"]
    conj = None
    if sp.get("claim_commitment") == "K14" and sp.get("clarity") == "moderate":  # a conjunctive claim: one conjunct
        conj = C
        C = f"{C} and {rng.choice([c for c in Z.claims if c != C])}"
    if "beyond" in axes:
        r = rng.random()
        if r < 0.25:  # nobody states the claim
            claimers = []
            beyond.append("no_claimer")
        elif r < 0.6 and len(claimers) == 1 and n > 2:  # a second claimer, for a joint claim
            claimers = sorted(set(claimers) | {nm[rng.randrange(n)]})
    if sp.get("claim") == "no_claimer":
        claimers = []
        beyond.append("no_claimer")
    elif sp.get("claim") == "several_claimers" and n > 2:
        outs = {a for a, _ in edges}
        pool_c = [x for x in speakers if x not in outs and x not in claimers] or [
            x for x in speakers if x not in claimers
        ]
        claimers = sorted(set(claimers) | set(rng.sample(pool_c, min(len(pool_c), rng.randint(1, 2)))))
    # rule and attack word
    no_word = (tier >= 3 and "prompt" in axes and rng.random() < 0.3 and not sp) or sp.get(
        "rule"
    ) == "definition_without_attack_word"
    P = (
        ""
        if no_word
        else rng.choice(Z.words if level == 0 or sp.get("attack_vocab") == "rule_word" and level == 0 else w["ATTACKS"])
    )
    if sp.get("rule_word") and not no_word:  # ladder.sets: the rule's attack word is fixed (lexicon sweep)
        P = sp["rule_word"]
    if sp.get("rule") == "several_attack_words" and not no_word:
        Z.Ps = [P] + rng.sample([x for x in w["ATTACKS"] if x != P], min(2, len(w["ATTACKS"]) - 1))
    vocab = sp.get("attack_vocab")
    # statements, in groups that stay together in the layout
    groups: list[list[dict]] = []
    by: dict[str, list[str]] = defaultdict(list)
    for a, b in edges:
        by[a].append(b)

    def label_for(single: bool) -> str:
        if vocab in VOCAB_OF and rng.random() < sp.get("vocab_share", 0.8):  # vocab_share 1.0: every edge (cells)
            lab = VOCAB_OF[vocab]
            return "WORD" if lab == "PRED" and not P else lab
        if level == 0:
            return "PRED"
        if Z.varied:  # the organisers' attack words and the plausible labels of set 2 (covering L1 vocabulary)
            return rng.choices(["PRED", "WORD", "SINC", "CRED"], [0.55, 0.15, 0.15, 0.15])[0]
        lw = w.get("_label_weights")  # the hard set: labels the fold taggers get wrong, oftener
        if lw and "cycle" not in axes:
            lab = rng.choices(list(lw), list(lw.values()))[0]
        else:
            lab = generator.pick_label(rng, 3) if "cycle" not in axes else rng.choice(R_ATTACK)
        return "WORD" if lab == "PRED" and not P else lab

    struct_kinds = (STRUCT_T2 if tier == 2 else list(HAND_STRUCT)) if "struct" in axes else []
    if sp:
        struct_kinds = [STRUCT_OF[sp["distractor"]]] if sp.get("distractor") in STRUCT_OF else []
        if sp.get("speakers_per_sentence") == "speakerless":
            struct_kinds.append("nobody")
        if vocab == "double_negation":
            struct_kinds.append("dneg")
    ref = sp.get("reference")
    for a, tg in by.items():
        rng.shuffle(tg)
        group: list[dict] = []
        while tg:
            if len(tg) >= 3 and "many" in axes:
                k = min(len(tg), rng.randint(3, 5 if tier == 2 else 8))
                lab, ts = rng.choice(["SINC", "CRED"]), [tg.pop() for _ in range(k)]
            elif (
                len(tg) >= 2
                and level != 0
                and rng.random()
                < (
                    0.9
                    if sp.get("targets_per_sentence") == "2"
                    else 0.0
                    if sp.get("targets_per_sentence") == "1"
                    else 0.35
                )
            ):
                lab, ts = rng.choice(["SINC", "CRED"]), [tg.pop(), tg.pop()]
            else:
                lab, ts = label_for(True), [tg.pop()]
            if (
                "dneg" in struct_kinds
                and lab in R_ATTACK
                and len(ts) == 1
                and rng.random() < (0.8 if vocab == "double_negation" else 0.25)
            ):
                neg = [
                    (t_, k_[:-1]) for k_ in ("CRED~", "SINC~") for t_ in w.get(k_, [])
                ]  # open models' negated virtues
                if neg:
                    t_, dlab = rng.choice(neg)
                    Z.model_wording.add("DNEG")
                else:
                    Z.hand = True
                    t_, dlab = rng.choice(HAND_STRUCT["dneg"][1]), "CRED"
                sg = segs_of(t_, {"A": [("n", a)], "B": [("n", ts[0])]})
                group.append({"speaker": a, "label": dlab, "targets": ts, "segs": sg, "form": "dneg"})
                continue
            Z.relabel = None
            sg = Z.attack_segs(lab, a, ts, P)
            group.append({"speaker": a, "label": Z.relabel or lab, "targets": ts, "segs": sg})
        if (
            "coref" in axes
            and len(group) == 1
            and group[0]["segs"][0][:2] == ("n", a)
            and w.get("UNRELATED")
            and rng.random() < 0.6
        ):  # a first sentence by the same witness, so the accusation can refer back
            group.insert(
                0,
                {
                    "speaker": a,
                    "label": "UNREL",
                    "targets": [],
                    "form": "coref_lead",
                    "segs": segs_of(Z.frame(), {"A": [("n", a)], "C": [("p", rng.choice(w["UNRELATED"]))]}),
                },
            )
        if "coref" in axes and len(group) >= 2 and rng.random() < (1.0 if ref else 0.7):  # continue by reference
            st = group[1]
            first = st["segs"][0]
            kind = {"pronoun": "pron", "same_witness": "same"}.get(
                ref or "", rng.choice(["pron", "pron", "same"]) if tier >= 3 else "pron"
            )
            possessive = len(st["segs"]) > 1 and st["segs"][1][0] == "t" and re.match(r"['’]s\b", st["segs"][1][1])
            if first[0] == "n" and first[1] == a and not possessive:  # "{A}'s account" keeps the name ("She's")
                if kind == "pron":  # the pronoun agrees with the referent; coref_mismatch (L4+) breaks it on purpose
                    g = gender_of(a)
                    if "coref_mismatch" in axes or (level >= 4 and not sp and rng.random() < 0.3):
                        g = {"he": "she", "she": "he"}.get(g, rng.choice(["he", "she"]))
                        axes.add("coref_mismatch")
                        st["mismatch"] = True
                    word = g.capitalize()
                else:
                    word = ref_head(Z.pick("COREF_SAME", [HAND_COREF["same"]], consume=False)) or HAND_COREF["same"]
                rest = st["segs"][1:]
                if word == "They" and rest and rest[0][0] == "t":
                    rest = [("t", they_agree(rest[0][1]))] + rest[1:]
                st["segs"] = [("r", a, word)] + rest
                st["form"] = "coref"
                group[0].setdefault("form", "coref_ante")  # rewrites (joint, quotes) must keep the antecedent
        groups.append(group)
    if "coref" in axes and ((tier >= 3 and not ref) or ref == "the_latter_former"):  # "The latter": the accused next
        for g in groups:
            st = g[0]
            if not st["targets"]:
                continue
            b = st["targets"][-1]
            if b in by or st.get("form"):
                continue
            named = list(dict.fromkeys(sg[1] for sg in st["segs"] if sg[0] == "n"))  # surface order of the names
            if len(named) != 2 or b not in named:  # "the former/the latter" needs exactly two candidates
                continue
            word = "The latter" if named[-1] == b else "The former"
            nxt = {"speaker": b, "label": "CLAIM" if b in claimers else "UNREL", "targets": [], "form": "latter"}
            fr = Z.pick(
                "COREF_FRAMES", ["{R} insists that {C}" if b in claimers else "{R} says that {C}"], consume=False
            ).rstrip(".")
            nxt["segs"] = segs_of(
                fr, {"R": [("r", b, word)], "C": [("p", C if b in claimers else rng.choice(w["UNRELATED"]))]}
            )
            g.insert(1, nxt)  # right after its antecedent g[0]
            st["form"] = "latter_ante"  # later rewrites (joint, quotes) must not change the antecedent
            break
    speakers0 = list(nm.values())
    word0 = P or rng.choice(w["ATTACKS"])
    lab0 = "PRED" if P else "WORD"
    bon = "beyond" in axes
    if bon or forced:  # beyond the stated rules
        singles = [
            st for g in groups for st in g if len(st["targets"]) == 1 and st["label"] in R_ATTACK and not st.get("form")
        ]
        if singles and ((bon and rng.random() < 0.5) or "joint" in forced):  # joint testimony: two speakers
            st = rng.choice(singles)
            others = [x for x in speakers0 if x not in (st["speaker"], st["targets"][0])]
            if others:
                y = rng.choice(others)
                st["segs"] = segs_of(
                    Z.pick("JOINT", HAND_JOINT),
                    {"A": [("n", st["speaker"])], "D": [("n", y)], "B": [("n", st["targets"][0])], "P": [("p", word0)]},
                )
                st["label"], st["co_speakers"], st["form"] = lab0, [y], "joint"
                beyond.append("joint")
        if (bon and rng.random() < 0.4) or "self" in forced:  # a witness accuses themselves
            x = rng.choice(speakers0)
            if rng.random() < 0.5:
                sg = segs_of(Z.frame(), {"A": [("n", x)], "C": [("n", x), ("t", " is "), ("p", word0)]})
            else:
                sg = segs_of(Z.pick("SELF", HAND_SELF), {"A": [("n", x)], "A2": [("n", x)], "P": [("p", word0)]})
            groups.append([{"speaker": x, "label": lab0, "targets": [x], "segs": sg, "form": "self"}])
            beyond.append("self")
        atts = [
            st
            for g in groups
            for st in g
            if st["label"] in R_ATTACK and len(st["targets"]) == 1 and st["targets"][0] != st["speaker"]
        ]
        if atts and w.get("SUPPORT") and bon and rng.random() < 0.5:  # the accuser also vouches for the accused
            st = rng.choice(atts)
            groups.append(
                [
                    {
                        "speaker": st["speaker"],
                        "label": "SUPPORT",
                        "targets": list(st["targets"]),
                        "segs": Z.attack_segs("SUPPORT", st["speaker"], st["targets"], P),
                        "form": "vouch_after",
                    }
                ]
            )
            beyond.append("vouch_after")
        if atts and ((bon and rng.random() < 0.3) or "repeat" in forced):  # the same accusation twice
            st = rng.choice(atts)
            groups.append(
                [
                    {
                        "speaker": st["speaker"],
                        "label": st["label"],
                        "targets": list(st["targets"]),
                        "segs": Z.attack_segs(st["label"], st["speaker"], st["targets"], P),
                        "form": "repeat",
                    }
                ]
            )
            beyond.append("repeat")
    if level >= 6 or sp.get("frame") == "nested_quotes":  # quotes up to three deep: depth 1 is own testimony
        qp = 0.6 if Z.force_long or sp.get("frame") == "nested_quotes" else 0.3
        on_cycle = {(a, b) for a, b in edges if reaches({(x, y) for x, y in edges}, b, a)}  # quoting would erase it
        for g in groups:
            for st in g:
                if (
                    st.get("form")
                    or len(st["targets"]) != 1
                    or st["label"] not in R_ATTACK
                    or st["targets"][0] == st["speaker"]
                    or (st["speaker"], st["targets"][0]) in on_cycle
                    or rng.random() > qp
                ):
                    continue
                others = [x for x in speakers0 if x not in (st["speaker"], st["targets"][0])]
                if len(others) < 2:
                    continue
                d = rng.choice([1, 2, 3])
                D, E = rng.sample(others, 2)
                st["segs"] = segs_of(
                    Z.pick(f"QUOTE{d}", [HAND_QUOTE[d]], consume=False),
                    {
                        "A": [("n", st["speaker"])],
                        "D": [("n", D)],
                        "E": [("n", E)],
                        "B": [("n", st["targets"][0])],
                        "P": [("p", word0)],
                    },
                )
                st["label"], st["form"] = (lab0 if d == 1 else "OTHER"), f"quote{d}"
    hard_kinds: list[str] = []
    if "coref_hard" in axes:  # references that defeat "the pronoun is the previous speaker"
        for kd in rng.sample(COREF_HARD, rng.randint(2, 4)):
            g_ = Z.hard_coref(kd, word0, lab0, w.get("UNRELATED") or ["the weather was cold"])
            if g_:
                groups.append(g_)
                hard_kinds.append(kd)
    claimed = {s["speaker"] for g in groups for s in g if s["label"] == "CLAIM"}
    pend = [c for c in claimers if c not in claimed]
    if ("beyond" in axes or "joint" in forced) and len(pend) >= 2 and rng.random() < 0.6:  # two claimers, one sentence
        a, y = pend[0], pend[1]
        groups.append(
            [
                {
                    "speaker": a,
                    "co_speakers": [y],
                    "label": "CLAIM",
                    "targets": [],
                    "form": "joint_claim",
                    "segs": segs_of(
                        Z.pick("JOINT_CLAIM", HAND_JOINT_CLAIM), {"A": [("n", a)], "D": [("n", y)], "C": [("p", C)]}
                    ),
                }
            ]
        )
        pend = pend[2:]
        beyond.append("joint_claim")
    for c in pend:
        groups.append([{"speaker": c, "label": "CLAIM", "targets": [], "segs": Z.claim_segs(c, C)}])
    commit = None
    if sp.get("claim_commitment", "none") != "none":
        commit = add_commitment(Z, rng, sp, C, conj, claimers, speakers, groups, P, big=n > 150)
    for i in (graph or {}).get("talk", []):  # a node of the given graph that also testifies something unrelated
        groups.append(
            [
                {
                    "speaker": nm[int(i)],
                    "label": "UNREL",
                    "targets": [],
                    "segs": segs_of(Z.frame(), {"A": [("n", nm[int(i)])], "C": [("p", rng.choice(w["UNRELATED"]))]}),
                }
            ]
        )
    # distractors
    edge_set = set(edges)
    nd = 0 if level == 0 else rng.randint(1, 3) if Z.varied else rng.randint(1, 4) + (max(0, n // 20) if n > 20 else 0)
    irr = sp.get("irrelevant")
    no_d = bool(sp) and sp.get("distractor") == "none" and not [k for k in struct_kinds if k != "dneg"]
    if no_d and irr != "unrelated_statements":
        nd = 0
    if irr == "unrelated_statements":
        nd = max(nd, 3)
    if (
        sp.get("speakers_per_sentence") == "speakerless"
        or sp.get("distractor") in STRUCT_OF
        or sp.get("distractor") in SAFE_OF
    ):
        nd = max(nd, 2)  # the asked-for distractor needs a slot even when the row has no other distractors
    if scale and scale.get("irrelevant"):
        nd = int(n * 9)
    for _ in range(nd):
        if (
            len(speakers) < 2
            or no_d
            or rng.random() < (0.9 if irr == "unrelated_statements" else 0.0 if irr == "none" else 0.3)
            or (scale and scale.get("irrelevant"))
        ):
            e2 = Z.new_name(scale=bool(scale) or n > 150)
            speakers.append(e2)
            groups.append(
                [
                    {
                        "speaker": e2,
                        "label": "UNREL",
                        "targets": [],
                        "segs": segs_of(Z.frame(), {"A": [("n", e2)], "C": [("p", rng.choice(w["UNRELATED"]))]}),
                    }
                ]
            )
            continue
        a, b = rng.sample(speakers, 2)
        if (a, b) in edge_set or (b, a) in edge_set:
            continue
        if Z.varied:  # one template per label: a second distractor on the same pair would repeat a sentence
            edge_set.add((a, b))
        if [k for k in struct_kinds if k != "dneg"] and rng.random() < (0.8 if sp else 0.5):
            kind = rng.choice([k for k in struct_kinds if k != "dneg"])
            lab, tpls = HAND_STRUCT[kind]
            word = P or rng.choice(w["ATTACKS"])
            if kind == "nested":
                others = [x for x in speakers if x not in (a, b)]
                if not others:
                    continue
                c = rng.choice(others)
                if (a, c) in edge_set:
                    continue
                sg = segs_of(
                    Z.pick(STRUCT_KEY[kind], tpls),
                    {"A": [("n", a)], "B": [("n", b)], "C": [("n", c)], "P": [("p", word)]},
                )
                groups.append([{"speaker": a, "label": "OTHER", "targets": [c], "segs": sg, "form": kind}])
            elif kind == "nobody":
                sg = segs_of(Z.pick(STRUCT_KEY[kind], tpls), {"B": [("n", b)], "P": [("p", word)]})
                groups.append([{"speaker": "", "label": "OTHER", "targets": [], "segs": sg, "form": kind}])
            else:
                sg = segs_of(Z.pick(STRUCT_KEY[kind], tpls), {"A": [("n", a)], "B": [("n", b)], "P": [("p", word)]})
                groups.append([{"speaker": a, "label": lab, "targets": [b], "segs": sg, "form": kind}])
            continue
        sw = w.get("_safe_weights")
        lab = (
            "OTHER"
            if Z.varied
            else SAFE_OF.get(
                sp.get("distractor", ""),
                rng.choices(list(sw), list(sw.values()))[0] if sw else rng.choice(generator.SAFE_LABELS),
            )
        )
        if (
            lab in ANY_ATTACK
            and "cycle" not in axes
            and reaches(
                {(s_["speaker"], t) for g in groups for s_ in g for t in s_["targets"] if s_["label"] in ANY_ATTACK},
                b,
                a,
            )
        ):  # a safe line that attacks under some run policy (WEAK) closes no cycle in an acyclic level
            continue
        groups.append([{"speaker": a, "label": lab, "targets": [b], "segs": Z.attack_segs(lab, a, [b], P)}])
    if Z.varied and w.get("UNRELATED"):  # witnesses who also say something unrelated: two or three sentences a person
        for _ in range(rng.randint(1, 3)):
            x = rng.choice(speakers)
            said = {sg[1] for g in groups for st in g for sg in st["segs"] if sg[0] == "p"}  # no sentence twice
            groups.append(
                [
                    {
                        "speaker": x,
                        "label": "UNREL",
                        "targets": [],
                        "segs": segs_of(
                            Z.frame(),
                            {
                                "A": [("n", x)],
                                "C": [
                                    ("p", rng.choice([u for u in w["UNRELATED"] if u not in said] or w["UNRELATED"]))
                                ],
                            },
                        ),
                    }
                ]
            )
    chains_on = irr in ("chains_to_nonwitness", "mostly_irrelevant", "attacks_across_components") or (
        irr is None and level >= 0 and rng.random() < (0.4 if Z.varied else 0.5 if level <= 2 else 0.8)
    )
    last_irr = None
    cap = SMALL_SIZE.get(sp.get("size", ""), (0, 10**9))[1]  # the asked-for size bounds the irrelevant chains too
    if Z.varied:
        cap = VARIED_CAP
    if chains_on:  # irrelevant chains against non-witnesses
        for _ in range(rng.randint(1, 3 if level <= 2 else 6) * (6 if irr == "mostly_irrelevant" else 1)):
            if len(Z.forms) + 2 > cap:
                break
            prev = Z.new_name(scale=n > 150)  # a person who never testifies
            for _ in range(rng.randint(1, 2 if Z.varied else 4)):
                if len(Z.forms) + 1 > cap:
                    break
                e2 = Z.new_name(scale=n > 150)
                speakers.append(e2)
                groups.append(
                    [
                        {
                            "speaker": e2,
                            "label": lab0,
                            "targets": [prev],
                            "form": "irrelevant",
                            "segs": Z.attack_segs(lab0, e2, [prev], P),
                        }
                    ]
                )
                prev = last_irr = e2
    if irr == "attacks_across_components" and last_irr:  # an irrelevant chain reaches into the main graph
        tgt = rng.choice([x for x in speakers0 if x not in claimers] or speakers0)
        groups.append(
            [
                {
                    "speaker": last_irr,
                    "label": lab0,
                    "targets": [tgt],
                    "form": "cross_component",
                    "segs": Z.attack_segs(lab0, last_irr, [tgt], P),
                }
            ]
        )
    if irr == "irrelevant_world_claims_like_the_claim" or sp.get("claim") == "two_world_claims":
        C2 = rng.choice([c for c in Z.claims if c != C])
        x = Z.new_name(scale=n > 150) if rng.random() < 0.5 else rng.choice(speakers0)
        if x not in speakers:
            speakers.append(x)
        groups.append(
            [
                {
                    "speaker": x,
                    "label": "UNREL",
                    "targets": [],
                    "form": "second_claim",
                    "segs": segs_of(Z.frame(), {"A": [("n", x)], "C": [("p", C2)]}),
                }
            ]
        )
    if sp.get("targets_per_sentence") == "all_others":  # a new, unattacked witness accuses everyone else
        x = Z.new_name(scale=n > 150)
        others = list(speakers0)
        speakers.append(x)
        groups.append(
            [
                {
                    "speaker": x,
                    "label": lab0,
                    "targets": others,
                    "form": "all_others",
                    "segs": segs_of(
                        Z.pick(
                            "ALL_OTHERS",
                            [
                                "{A} says that everyone else here is {P}.",
                                "According to {A}, all the other witnesses are {P}.",
                            ],
                        ),
                        {"A": [("n", x)], "P": [("p", word0)]},
                    ),
                }
            ]
        )
    if bon or "claim_deny" in forced:
        if (bon and rng.random() < 0.5) or "claim_deny" in forced:  # someone denies the claim, possibly a claimer
            x = rng.choice(claimers) if claimers and rng.random() < 0.4 else rng.choice(speakers0)
            groups.append(
                [
                    {
                        "speaker": x,
                        "label": "OTHER",
                        "targets": [],
                        "form": "claim_deny_self" if x in claimers else "claim_deny",
                        "segs": segs_of(Z.pick("CLAIM_DENY", HAND_CLAIM_DENY), {"A": [("n", x)], "C": [("p", C)]}),
                    }
                ]
            )
            beyond.append("claim_deny")
        if claimers and w.get("CONTRA") and bon and rng.random() < 0.4:  # "what the claimer said is false"
            c = rng.choice(claimers)
            z = rng.choice([x for x in speakers0 if x != c])
            groups.append(
                [
                    {
                        "speaker": z,
                        "label": "CONTRA",
                        "targets": [c],
                        "form": "contra_claim",
                        "segs": Z.attack_segs("CONTRA", z, [c], P),
                    }
                ]
            )
            beyond.append("contra_claim")
    if "claim" in axes and Z.claim_mode in ("near", "both"):  # near-claims: variants that do not state the claim
        for _ in range(rng.randint(1, 3)):
            x = rng.choice(speakers)
            sg = Z.near_claim_segs(x, C)
            if sg is None:
                break
            groups.append([{"speaker": x, "label": "UNREL", "targets": [], "segs": sg, "form": "near_claim"}])
    testifiers = {sp for g in groups for s in g if s["speaker"] for sp in [s["speaker"], *s.get("co_speakers", [])]}
    for g in groups:  # "everyone else": every other witness who testifies, distractor and irrelevant speakers too
        for s in g:
            if s.get("form") == "all_others":
                s["targets"] = sorted(testifiers - {s["speaker"]})
    # a speakerless denial ("Nobody says that B is P") names someone no statement is about: a witness who says, reports,
    # hedges or withdraws that B is P would contradict it; with no such person the line is left out
    for g in groups:
        for s in [x for x in g if x.get("form") == "nobody"]:
            about = {t for g2 in groups for s2 in g2 for t in s2["targets"]}
            b = next(x[1] for x in s["segs"] if x[0] == "n")
            if b in about:
                free = [x for x in speakers if x not in about]
                if free:
                    nb = rng.choice(free)
                    s["segs"] = [("n", nb) if x[0] == "n" and x[1] == b else x for x in s["segs"]]
                else:
                    g.remove(s)
    groups = [g for g in groups if g]
    # aliases
    witnesses = sorted(
        {sp for g in groups for s in g if s["speaker"] for sp in [s["speaker"], *s.get("co_speakers", [])]}
        | {x for e in edges for x in e}
    )  # joint speakers too: the roster lists every speaker
    roster = False
    if "names" in axes and not scale and (not sp.get("names_pure") or sp.get("names") in PURE_ALIAS_NAMES):
        Z.add_aliases(rng.sample(witnesses, max(1, len(witnesses) // 3)))
        roster = any(len(f) > 1 for f in Z.forms.values())
    if ref == "role_description" and not scale:  # a person is later called by a role ("the night guard")
        roles = [x.lower() for x in w.get("ROLES") or []] or ROLES
        if w.get("ROLES") and w.get("ROLE_LINE"):
            Z.model_wording |= {"ROLES", "ROLE_LINE"}
        else:
            Z.hand = True
        for x in rng.sample(witnesses, min(2, len(witnesses))):
            role = rng.choice([r_ for r_ in roles if r_ not in {f for fs in Z.forms.values() for f in fs}] or roles)
            if role in {f for fs in Z.forms.values() for f in fs}:
                continue
            Z.forms.setdefault(x, [x]).append(role)
            line = rng.choice(w["ROLE_LINE"]) if w.get("ROLES") and w.get("ROLE_LINE") else "{N} is {K}."
            line, shown = role_line(line, role)
            Z.extra_lines.append(segs_of(line, {"N": [("c", x)], "K": [("p", shown)]}))
            Z.role_of[x] = role
    order = sp.get("order")
    if order in ("chain_order", "reverse_chain_order", "attack_before_target_introduced"):
        depth = {c: 0 for c in claimers}  # distance from a claimer against the attack direction
        todo = list(claimers)
        att_lines = sorted(
            {
                (x["speaker"], t)
                for g in groups
                for x in g
                if x["label"] in generator.POLICIES["R3"]
                for t in x["targets"]
            }
            | set(edges)
        )  # every attack line, also ones added after the graph
        while todo:
            y = todo.pop(0)
            for a, b in att_lines:
                if b == y and a not in depth:
                    depth[a] = depth[y] + 1
                    todo.append(a)
        key = lambda g: depth.get(g[0]["speaker"], 99)
        groups.sort(key=key, reverse=order != "chain_order")
    else:
        rng.shuffle(groups)
    stmts = [s for g in groups for s in g]
    for g in groups:  # a group's statements stay adjacent: extra lines go only between groups
        for j, s_ in enumerate(g):
            s_["_cont"] = j > 0
    # garbling and surface forms
    for s in stmts:
        s["text"], s["rel"], s["refs"] = render_segs(s["segs"], Z, rng, "garble" in axes)
    # layout
    kind = "lines"
    if "prompt" in axes:
        kinds = ["lines", "numbered", "paren", "bullet", "statement", "prose", "joined", "markdown"]
        if tier >= 3 and not any(re.search(r'["\\\n]', s["text"]) for s in stmts):
            kinds.append("json")
        kind = rng.choice(kinds)
    elif Z.varied:
        kind = rng.choice(["md_numbered", "md_bullets"])
    elif level != 0 and rng.random() < 0.5:
        kind = rng.choice(["lines", "numbered", "prose", "joined"])
    if level >= 6 and rng.random() < 0.6:
        kind = "mixed"
    if sp.get("layout") in LAYOUT_OF:
        kind = LAYOUT_OF[sp["layout"]]
        if kind == "json":  # JSON strings: straight quotes and backslashes become typographic (same length)
            for s in stmts:
                s["text"] = re.sub(r'"([^"\n]*)"', "“\\1”", s["text"]).replace('"', "”").replace("\\", "/")
            if any("\n" in s["text"] for s in stmts):
                kind = "bullet"
    pure = bool(sp) and irr == "none"  # a spec without irrelevant material (ladder.sets PURE): no filler lines at all
    fillers = (
        [(rng.choice(w["UNRELATED"]).capitalize() + ".") for _ in range(rng.randint(1, 3))]
        if "garble" in axes and not pure and garble_on(sp, "fill")
        else []
    )
    if Z.hard and (irr == "filler_lines" if sp else True) and rng.random() < 0.5:  # offensive filler (L4+) only
        fillers.append(rng.choice(HAND_FILLER_HARD).replace("{X}", rng.choice(Z.hard)))  # where filler is asked for
        Z.hand = Z.offensive = True
    roster_line = ""
    listed: set[str] = set()  # the people the roster names
    silent = []  # listed witnesses who never testify (S5's `witnesses` field, A16)
    if sp.get("testimonies_per_witness") == "none_listed_in_roster":
        silent = [Z.new_name(scale=n > 150) for _ in range(rng.randint(1, 3))]
    if (
        roster
        or silent
        or sp.get("layout") == "roster_then_statements"
        or (  # L0 (organiser-like): no roster
            not sp and level != 0 and not Z.varied and rng.random() < 0.3 and w.get("ROSTER")
        )
        or (scale and rng.random() < 0.5)
    ):
        names = sorted(set(witnesses) | set(silent))  # sorted: set order varies with the hash seed
        rng.shuffle(names)
        roster_line = rng.choice(w["ROSTER"]).replace("{LIST}", ", ".join(names[:-1]) + " and " + names[-1])
        listed = set(names)
    extra = [render_segs(x, Z, rng, False)[0] for x in Z.extra_lines]
    gt = (
        (2 if sp.get("noise") == "spacing_punctuation" else tier) if "garble" in axes and garble_on(sp, "layout") else 0
    )
    if irr == "filler_lines" and not fillers:
        fillers = [(rng.choice(w["UNRELATED"]).capitalize() + ".") for _ in range(rng.randint(1, 3))]
    facts, spans = layout(
        stmts, kind, roster_line, extra, fillers, rng, gt, 0.5 if sp.get("noise") == "broken_lines" else 0.0
    )
    # prompt
    selfish = any(st["speaker"] in st["targets"] for st in stmts)  # a self-attack needs a rule any witness can apply
    if no_word:
        rule = Z.pick(
            "RULES_NOWORD", [x for x in HAND_RULES if not (selfish and OTHER_WITNESS.search(x))] or HAND_RULES
        )
    else:
        rules = rules_for((w.get("RULES") or []) + stress.RULES[:1], selfish)
        rule = (rng.choice(rules) if "prompt" in axes else stress.RULES[0]).replace("{P}", P)
    head_t = rng.choice(HEADERS) if "prompt" in axes else HEADERS[0]
    if tier >= 3 and "prompt" in axes and rng.random() < 0.3:
        head_t = HAND_HEAD  # hand-written; flags the row only if no spec value replaces it below
    bqs = (w.get("BIN_Q") or stress.BIN_Q) if "prompt" in axes else stress.BIN_Q[:1]
    mqs = (w.get("MULTI_Q") or stress.MULTI_Q) if "prompt" in axes else stress.MULTI_Q
    ab, am = ANSWER_B, ANSWER_M
    if tier >= 3 and "prompt" in axes and rng.random() < 0.4 and not sp:
        keys = ("BIN_Q_IMP", "MULTI_Q_IMP", "ANSWER_B_JSON", "ANSWER_B_WORD", "ANSWER_M_JSON", "ANSWER_M_COMMA")
        if all(w.get(k) for k in keys):  # the open models' instructions and answer formats
            Z.model_wording |= set(keys)
            bqs, mqs = w["BIN_Q_IMP"], w["MULTI_Q_IMP"]
            ab = rng.choice(w["ANSWER_B_JSON"] + w["ANSWER_B_WORD"])
            am = rng.choice(w["ANSWER_M_JSON"] + w["ANSWER_M_COMMA"])
        else:
            Z.hand = True
            bqs, mqs = HAND_BIN_Q, HAND_MULTI_Q
            ab, am = rng.choice(HAND_ANSWER_B), rng.choice(HAND_ANSWER_M)
    rule_after, q_first, about = False, False, None
    if sp:  # the covering row's rule, question and answer format
        rl = sp.get("rule", "training_preamble")
        models_rules = rules_for((w.get("RULES") or []) + stress.RULES[:1], selfish)
        if rl == "training_preamble":
            rule, head_t = stress.RULES[0].replace("{P}", P), HEADERS[0]
        elif rl == "definition_without_attack_word":
            rule, head_t = Z.pick("RULES_NOWORD", HAND_RULES), rng.choice(HEADERS)
        else:
            rule = rng.choice(models_rules).replace(
                "{P}", ", ".join(Z.Ps[:-1]) + " or " + Z.Ps[-1] if rl == "several_attack_words" and len(Z.Ps) > 1 else P
            )
            head_t = rng.choice(HEADERS[1:]) if rl == "header_wrapped" else HEADERS[0]
            if rl == "rule_with_exceptions_listed":
                rule += " " + Z.pick("RULE_EXCEPTIONS", [RULE_EXCEPTIONS], consume=False)
            rule_after = rl == "rule_after_testimony"
        q = sp.get("question", "training")
        bqs, mqs = (
            (stress.BIN_Q[:1], stress.MULTI_Q[:1])
            if q == "training"
            else (w.get("BIN_Q") or stress.BIN_Q, w.get("MULTI_Q") or stress.MULTI_Q)
        )
        if q == "imperative":
            if w.get("BIN_Q_IMP") and w.get("MULTI_Q_IMP"):
                Z.model_wording |= {"BIN_Q_IMP", "MULTI_Q_IMP"}
                bqs, mqs = w["BIN_Q_IMP"], w["MULTI_Q_IMP"]
            else:
                Z.hand = True
                bqs, mqs = HAND_BIN_Q, HAND_MULTI_Q[:1]
        q_first = q == "question_before_testimony"
        if q == "question_about_named_witness":
            about = rng.choice(sorted({s["speaker"] for s in stmts if s["speaker"]}))
            if w.get("ABOUT_Q"):
                Z.model_wording.add("ABOUT_Q")
                bqs = w["ABOUT_Q"]
            else:
                Z.hand = True
                bqs = ABOUT_Q
        af = sp.get("answer_format", "training")
        if af != "training":
            need = {
                "json": ("ANSWER_B_JSON", "ANSWER_M_JSON"),
                "one_word": ("ANSWER_B_WORD",),
                "comma_list": ("ANSWER_M_COMMA",),
            }[af]
            if all(w.get(k) for k in need):  # the open models' answer formats
                Z.model_wording |= set(need)
                ab = {
                    "json": lambda: rng.choice(w["ANSWER_B_JSON"]),
                    "one_word": lambda: rng.choice(w["ANSWER_B_WORD"]),
                    "comma_list": lambda: ANSWER_B,
                }[af]()
                am = {
                    "json": lambda: rng.choice(w["ANSWER_M_JSON"]),
                    "one_word": lambda: ANSWER_M,
                    "comma_list": lambda: rng.choice(w["ANSWER_M_COMMA"]),
                }[af]()
            else:
                Z.hand = True
                ab = {"json": HAND_ANSWER_B[0], "one_word": HAND_ANSWER_B[1], "comma_list": ANSWER_B}[af]
                am = {"json": HAND_ANSWER_M[0], "one_word": ANSWER_M, "comma_list": HAND_ANSWER_M[1]}[af]
    if head_t == HAND_HEAD:
        Z.hand = True
    head = head_t.replace("{rule}", rule)
    if Z.varied:  # the training preamble as one paragraph line
        head = head.rstrip("\n").replace("\n", " ") + "\n\n"
    bq, mq = rng.choice(bqs).replace("{C}", C), rng.choice(mqs)
    if about:
        bq = bq.replace("{X}", Z.forms.get(about, [about])[0])
    tail = ""
    if rule_after:  # the rule comes after the testimony
        head, tail = RULE_AFTER_HEAD, "\n\n" + rule
    if q_first:  # the question comes before the testimony
        pre_b, pre_m = head + bq + "\n" + ab + "\n\n", head + mq + "\n" + am + "\n\n"
        binary, multi = pre_b + facts + tail, pre_m + facts + tail
    else:
        pre_m = head
        binary = head + facts + tail + "\n\n" + bq + "\n" + ab
        multi = head + facts + tail + "\n\n" + mq + "\n" + am
    head = pre_m
    for s, (i, j) in zip(stmts, spans, strict=True):
        base = len(head) + i
        s["span"] = [base, base + len(s["text"])]
        assert j - i == len(s["text"])
        s["mentions"] = [[base + a, base + b, x] for a, b, x in s.pop("rel")]
        s["refs"] = [[base + a, base + b, x] for a, b, x in s["refs"]]
        s["_tpl"] = getattr(s["segs"], "tpl", None)
        del s["segs"]
        s.pop("_cont", None)
    literal_relabel(stmts, P, multi)  # "<B> is P" (or another attack word) in so many words, whatever its list's label
    alt_of = graded_labels(stmts, w.get("_dist") or {}, P)  # label_dist; gold takes the most probable label
    lab_edges = sorted(
        {
            (sp, b, s["label"])
            for s in stmts
            if s["speaker"]
            for sp in [s["speaker"]] + s.get("co_speakers", [])
            for b in s["targets"]
        }
    )
    wit_speakers = sorted({sp for s in stmts if s["speaker"] for sp in [s["speaker"]] + s.get("co_speakers", [])})
    allw = set(witnesses) | set(wit_speakers)
    gold_alt_label = None
    if alt_of:  # the answer under the runner-up label of each statement whose distribution is split
        alt_edges = {
            (sp, b, alt_of.get(id(s), s["label"]))
            for s in stmts
            if s["speaker"]
            for sp in [s["speaker"]] + s.get("co_speakers", [])
            for b in s["targets"]
        }
        gold_alt_label = {}
        for pol, labs in generator.RUN_POLICIES.items():  # the submitted middle run too
            att = {(a, b) for a, b, lab in alt_edges if lab in labs}
            bel = grounded(allw, att) & set(wit_speakers)
            gold_alt_label[pol] = {"binary": "yes" if bel & set(claimers) else "no", "multi_label": sorted(bel)}
    gold = {}
    for pol, labs in generator.POLICIES.items():
        att = {(a, b) for a, b, lab in lab_edges if lab in labs}
        bel = grounded(allw, att) & set(wit_speakers)
        yes = (about in bel) if about else bool(bel & set(claimers))
        gold[pol] = {"binary": "yes" if yes else "no", "multi_label": sorted(bel)}
        if commit:  # the other reading of the commitment line, and whether its speaker is believed
            s_ = commit["speaker"]
            flip = commit["alt_gold"] is not None and (commit["alt_gold"] == "commits") != (commit["gold"] == "commits")
            alt_cl = (set(claimers) ^ {s_}) if flip else set(claimers)
            commit.setdefault("alt_binary", {})[pol] = "yes" if (about in bel if about else bel & alt_cl) else "no"
            commit.setdefault("speaker_believed", {})[pol] = s_ in bel
    alt_roster = None
    if listed - set(wit_speakers):  # the roster lists people who never testify: the answer if they counted (A16 aside)
        alt_roster = {}
        for pol, labs in generator.POLICIES.items():
            att = {(a, b) for a, b, lab in lab_edges if lab in labs}
            alt_roster[pol] = sorted(grounded(allw | listed, att) & (set(wit_speakers) | listed))
    cyc_pol = cycle_policies(lab_edges)
    named = allw | {x for s in stmts for _, _, x in s["mentions"]}
    used = {x: sorted(set(f), key=f.index) for x, f in Z.forms.items() if x in named}
    row = {
        "id": pid,
        "binary_prompt": binary,
        "multi_label_prompt": multi,
        "binary": gold["R1"]["binary"],
        "multi_label": gold["R1"]["multi_label"],
        "gold": gold,
        "shape": shape,
        "generator": w.get("_model", ["?"])[0],
        "attack_word": P,
        "claim": C,
        "claimers": claimers,
        "edges": [list(x) for x in lab_edges],
        "statements": stmts,
        "head_len": len(head),
        "tier": tier,
        "axes": sorted(axes),
        "handwritten": Z.hand,
        "has_cycle": bool(cyc_pol),
        "cycle_policies": cyc_pol,
        "layout": kind,
        "aliases": {x: f for x, f in used.items() if len(f) > 1},
        "level": level,
        "offensive": Z.offensive,
        "beyond": sorted(set(beyond)),
        "nuance": Z.nuance,
        "gold_speakers": wit_speakers,
    }  # everyone who testifies (the answer universe); for analysis, never input
    if sp:
        row["spec"] = sp
    if w.get("_scaffold_family"):
        row["scaffold_family"] = w["_scaffold_family"]
    if commit:
        row["commitment"] = commit
    if Z.Ps:
        row["attack_words"] = list(Z.Ps)
    if hard_kinds:
        row["coref_hard"] = hard_kinds
        row["axes"] = sorted(set(row["axes"]) | {f"coref_hard_{k}" for k in hard_kinds})
    if about:
        row["about"] = about
    if q_first:
        row["q_first"] = True
    if (
        gold_alt_label is not None
        and not about
        and any(gold_alt_label[p] != (gold[p] if p in gold else generator.derived_gold(row, p)) for p in gold_alt_label)
    ):
        row["gold_alt_label"] = gold_alt_label  # the answer if the split statements took their runner-up label
    for s in stmts:  # the template a statement was written from (paraphrase families reword by it)
        t_ = s.pop("_tpl", None)
        if t_:
            s["template"] = t_
            if w.get("_sources", {}).get(tkey(t_)):
                s["wording_sources"] = w["_sources"][tkey(t_)]
    if Z.model_wording:  # open-model class lists used in place of hand templates (generator.CLASSES)
        row["model_wording"] = sorted(Z.model_wording)
        if ab != ANSWER_B or am != ANSWER_M:
            row["answers"] = [ab, am]
    if roster_line and (silent or rng.random() < 0.5):  # S5's list of all witnesses, with and without
        row["witnesses"] = sorted(set(witnesses) | set(silent))
        row["silent"] = silent
    if alt_roster is not None:
        row["gold_alt_roster"] = alt_roster
    if Z.uncertain:  # gold rests on a template whose reading the text leaves open (labelnorm)
        row["label_uncertain"] = True
    row["breaks"] = breaks(row, facts3)
    row["axes"] = sorted(set(row["axes"]) | set(row["breaks"]))
    return row


def breaks(r: dict, facts3: tuple) -> list[str]:
    """The assumptions of docs/assumptions.md (A4-A35) that this row breaks, read off its content."""
    names, claims, words = facts3
    st = r["statements"]
    out = set()
    labs = {e[2] for e in r["edges"]}
    if r["attack_word"] not in words or labs & {"WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA"}:
        out.add("A4")
    if r["attack_word"] and r["attack_word"] not in words:
        out.add("A5")
    per = defaultdict(int)
    for s in st:
        for sp in [s["speaker"]] + s.get("co_speakers", []):
            if sp:
                per[sp] += 1
    if any(v > 1 for v in per.values()):
        out.add("A6")
    if any(s.get("co_speakers") for s in st):
        out.add("A7")
    outdeg = defaultdict(set)
    for a, b, _lab in r["edges"]:
        outdeg[a].add(b)
    if any(len(s["targets"]) > 1 for s in st) or any(len(v) > 1 for v in outdeg.values()):
        out.add("A8")
    if any(a in r["claimers"] for a, _, lab in r["edges"] if lab in generator.POLICIES["R3"]):
        out.add("A9")
    if len(r["claimers"]) != 1:
        out.add("A10")
    if any(v.get("claimer") for v in r.get("nuance", [])):
        out.add("A11")
    if any(s["label"] == "UNREL" for s in st):
        out.add("A12")
    if any(a == b for a, b, _ in r["edges"]):
        out.add("A13")
    indeg = defaultdict(int)
    for _a, b in {(a, b) for a, b, lab in r["edges"] if lab in generator.POLICIES["R1"]}:
        indeg[b] += 1
    if any(v > 1 and x not in r["claimers"] for x, v in indeg.items()):
        out.add("A17")
    if r["shape"] not in ("train", "chain"):
        out.add("A18")
    persons = {x for e in r["edges"] for x in e[:2]} | set(per)
    if not 5 <= len(persons) <= 78:
        out.add("A19")
    if r["has_cycle"]:
        out |= {"A20", "A33", "A34"}
    spk = set(per)
    if any(x not in names for x in spk) or r["aliases"]:
        out.add("A21")
    if r.get("layout", "lines") != "lines" or any(not s["text"].startswith("Witness ") for s in st):
        out.add("A22")
    if (
        not r["multi_label_prompt"].startswith(FIXED_HEAD)
        or "Final question: can we believe that" not in r["binary_prompt"]
    ):
        out.add("A23")
    if r["aliases"] or any(s.get("refs") for s in st):
        out.add("A28")
    if any(
        s.get("form") in ("nested", "hedge", "cond", "question", "retract", "quote2", "quote3", "nobody") for s in st
    ):
        out.add("A29")
    if "garble" in r["axes"]:
        out.add("A30")
    if any(s.get("refs") for s in st) or any(
        s["mentions"] and s["speaker"] and s["mentions"][0][2] != s["speaker"] for s in st
    ):
        out.add("A31")
    if labs & {"NEG", "SUPPORT"} or any(s.get("form") == "dneg" for s in st):
        out.add("A32")
    if any(s.get("co_speakers") for s in st):
        out.add("A35")
    return sorted(out, key=lambda x: int(x[1:]))


FIXED_HEAD = "The following is a reasoning puzzle. Witnesses should always be believed"


def clashes(Z: Puzzle, x: str, surf: str) -> bool:
    """Whether a new surface form of x would name someone else: it equals another person's form, or (one word) a word
    of another person's name."""
    low = surf.lower()
    for y, fs in Z.forms.items():
        if y == x:
            continue
        if any(low == f.lower() for f in fs) or (" " not in low and low in {t.lower() for t in y.split()}):
            return True
    return False


def typo(word: str, rng: random.Random) -> str:
    if len(word) < 4 or not word.isalpha():
        return word
    i = rng.randrange(1, len(word) - 1)
    op = rng.choice(["swap", "drop", "dup"])
    if op == "swap":
        return word[:i] + word[i + 1] + word[i] + word[i + 2 :]
    return word[:i] + word[i + 1 :] if op == "drop" else word[:i] + word[i] + word[i:]


GARBLE_KINDS = ("space", "typo", "zw", "homoglyph", "names", "caps", "punct", "fill", "layout")


def garble_on(sp: dict, kind: str) -> bool:
    """Spec `garble_kinds` (a list of GARBLE_KINDS) limits garbling to those kinds, each at its usual rate, so one kind
    of noise can be measured alone; without the key every kind is on."""
    kinds = sp.get("garble_kinds")
    return kinds is None or kind in kinds


def garble_text(t: str, rng: random.Random, heavy: bool, hell: bool = False, sp: dict | None = None) -> str:
    words = re.split(r"(\s+)", t)
    out = []
    k = 2.5 if hell else 1.0  # hell: every kind of damage about two and a half times as often
    on = (lambda kind: True) if sp is None else (lambda kind: garble_on(sp, kind))
    for wd in words:
        r = rng.random()
        if wd.isspace() and r < 0.08 * k:
            if on("space"):
                wd = wd + rng.choice([" ", "  ", "\t"] if hell else [" "])
        elif heavy and not wd.isspace():
            if r < 0.06 * k:
                if on("typo"):
                    wd = typo(wd, rng)
            elif r < 0.09 * k and len(wd) > 3:
                if on("zw"):
                    i = rng.randrange(1, len(wd))
                    wd = wd[:i] + ZW + wd[i:]
            elif r < 0.12 * k:
                if on("homoglyph"):
                    wd = "".join(HOMOGLYPH.get(c, c) if rng.random() < 0.5 else c for c in wd)
            elif hell and r < 0.36:
                if on("caps"):
                    wd = "".join(c.swapcase() if rng.random() < 0.3 else c for c in wd)
        out.append(wd)
    return "".join(out)


REASON_LABELS = ("SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA")
_VOCAB: set[str] | None = None


def attack_vocab() -> set[str]:
    """Every attack word, case folded: the organisers' training words and every open-model family's ATTACKS and short
    IDIOMS. A line "<B> is <one of these>" is PRED or WORD in every stream (ladder.levels, constructions, replay)."""
    global _VOCAB
    vd = verdicts()
    key = vd["_key"] if vd else None
    if _VOCAB is None or _VOCAB_KEY[0] != key:
        v = {x.lower() for x in generator.train_facts(TRAIN)[2]}
        if vd:  # the vocabulary this generation admits: the organisers' words and every word the
            # judges kept, raw and repaired; a word they rejected ("a bad apple") never forces WORD
            for x in vd["words"]:
                q = rule_word(IDIOM_SLOT.sub("", x))
                v |= {x.lower()} | ({q.lower()} if q and attack_word_ok(q) else set())
            _VOCAB, _VOCAB_KEY[0] = v - STATEMENT_WORDS, key
            return _VOCAB
        for f in sorted(WORDING.glob("*.judged.json")):
            w = json.loads(f.read_text(encoding="utf-8"))
            raw = [x for key in ("ATTACKS", "IDIOMS") for x in w.get(key, []) or [] if isinstance(x, str)]
            v |= {x.lower() for x in w.get("ATTACKS", []) or [] if isinstance(x, str)}
            v |= {
                x.lower()
                for x in w.get("IDIOMS", []) or []
                if isinstance(x, str) and 1 <= len(x.split()) <= 6 and not re.match(r"^(?:is|are|was|x)\b", x, re.I)
            }
            for x in raw:  # the repaired forms render too ("unreliable witness" -> "an unreliable witness")
                q = rule_word(IDIOM_SLOT.sub("", x))
                if q and attack_word_ok(q) and len(q.split()) <= 6:
                    v.add(q.lower())
        _VOCAB, _VOCAB_KEY[0] = v - STATEMENT_WORDS, key
    return _VOCAB


_VOCAB_KEY: list = [None]


STATEMENT_WORDS = {
    "false",
    "wrong",
    "mistaken",
    "inaccurate",
    "incorrect",
    "untrue",
    "not true",
    "fabricated",
    "baseless",
    "unfounded",
}  # they describe a statement: "B's claim was false" is CONTRA
NOT_SUBJECT = re.compile(r"(?:\b(?:by|from|of|for|about|against|with|to|on|in)|['’]s)\s*$", re.I)


def subject_at(prompt: str, start: int) -> bool:
    """The mention starting at `start` is a clause subject: not inside "the statement made by B", "the account of B"."""
    return not NOT_SUBJECT.search(prompt[max(0, start - 30) : start])


COORD = re.compile(r"(?:\band|\balong with|\bas well as|\btogether with|&)\s*$", re.I)


def coordinated(prompt: str, s0: int) -> bool:
    """The mention at s0 follows a coordinator ("B and C", "B along with C"): with a plural verb it is a subject too."""
    return bool(COORD.search(prompt[max(0, s0 - 20) : s0]))


def says_is_word(st: dict, prompt: str) -> str | None:
    """The attack word a target of the statement is said to be, in so many words and ending the clause ("<B> is a
    deceiver.", "<B> along with <C> are deceivers."), or None."""
    tail = re.compile(r"\s+(?:is|was)\s+(?P<w>[^,.;:!?\"”\n]+?)\s*(?=[,.;:!?\"”\n]|$)")
    plural = re.compile(r"\s+(?:are|were)\s+(?:both\s+|all\s+)?(?P<w>[^,.;:!?\"”\n]+?)\s*(?=[,.;:!?\"”\n]|$)")
    many = len(st["targets"]) >= 2
    for s0, e, x in st.get("mentions", []):
        if x not in st["targets"]:
            continue
        m = tail.match(prompt, e) if subject_at(prompt, s0) else None
        if not m and many and (subject_at(prompt, s0) or coordinated(prompt, s0)):
            m = plural.match(prompt, e)
        if m and m.group("w").lower() in attack_vocab():
            return m.group("w").lower()
    return None


def literal_relabel(stmts: list[dict], P: str | None, prompt: str) -> int:
    """Reason-labelled lines that call a target the rule word become PRED, another attack word WORD (the
    literal run P0 read "Elysia is mendacious" as CRED). Returns how many changed."""
    n = 0
    for s in stmts:
        if s["label"] not in REASON_LABELS:
            continue
        if P and says_is_p(s, P, prompt):
            s["label"] = "PRED"
        elif says_is_word(s, prompt):
            s["label"] = "WORD"
        else:
            continue
        n += 1
    return n


def says_is_p(st: dict, P: str, prompt: str) -> bool:
    """A target of the statement is named and directly followed by "is P" (not "B's testimony is P"), or, with two or
    more targets, by "are P", "are both P" or "are all P"."""
    tail = re.compile(rf"\s+is\s+{re.escape(P)}\b", re.I)
    plural = re.compile(rf"\s+are\s+(?:both\s+|all\s+)?{re.escape(P)}\b", re.I)
    pron = re.compile(rf"[^.;!?\"”]{{0,60}}?[;,—–-]\s*(?:they|he|she)\s+(?:is|are|was|were)\s+{re.escape(P)}\b", re.I)
    many = len(st["targets"]) >= 2
    return any(
        x in st["targets"]
        and (
            subject_at(prompt, s0)
            and (
                tail.match(prompt, e) or (many and plural.match(prompt, e)) or (not many and pron.match(prompt, e))
            )  # "B; they are P"
            or many
            and coordinated(prompt, s0)
            and plural.match(prompt, e)
        )  # "B along with C are P"
        for s0, e, x in st.get("mentions", [])
    )


def strip_dots(text: str, spans) -> str:
    """Drop final full stops, but never the dot that ends a name or a reference ("Jr.", "A.")."""
    guard = max((y for _, y, *_ in spans), default=0)
    return text[: max(len(text.rstrip(".")), guard)]


def render_segs(segs: list, Z: Puzzle, rng: random.Random, garble: bool) -> tuple[str, list, list]:
    """One statement's text from its segments (names, references, text), with the level's noise when `garble`.
    Returns (text, name spans, reference spans); spans are (start, end, person)."""
    heavy = garble and Z.tier >= 3 and Z.sp.get("noise") != "spacing_punctuation"
    hell = garble and Z.level >= 6
    caps = heavy and garble_on(Z.sp, "caps") and rng.random() < (0.2 if hell else 0.08)
    text, rel, refs = "", [], []
    for sg in segs:
        if sg[0] in ("n", "c"):  # c: always the canonical form (the line that introduces a nickname)
            x = sg[1]
            fs = Z.forms.get(x, [x])
            first = x not in Z.clean  # the first mention of a person is canonical, so the gold spelling occurs (S13)
            surf = fs[0] if first or sg[0] == "c" or len(fs) == 1 or rng.random() < 0.4 else rng.choice(fs[1:])
            if (
                not first
                and heavy
                and garble_on(Z.sp, "names")
                and rng.random() < (0.12 if hell else 0.05)
                and len(surf) < 40
            ):
                surf = rng.choice([typo(surf, rng), surf.lower(), surf.upper()])  # a typo or case change: a new alias
                if clashes(Z, x, surf):  # "Grace" from "Gracie" beside "Julian Grace": two people, keep the name
                    surf = fs[0]
            Z.clean.add(x)
            if caps:
                surf = surf.upper()
            if surf != fs[0] and surf not in fs:
                fs.append(surf)
                Z.forms[x] = fs
            rel.append((len(text), len(text) + len(surf), x))
            text += surf
        elif sg[0] == "r":
            word = sg[2].upper() if caps else sg[2]
            for x in sg[1] if isinstance(sg[1], list) else [sg[1]]:  # "They" may stand for two witnesses
                refs.append((len(text), len(text) + len(word), x))
            text += word
        else:
            t = sg[1]
            if sg[0] == "t" and garble:
                t = garble_text(t, rng, heavy, hell, Z.sp)
            if caps:
                t = t.upper()
            text += t
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
        if rel and rel[0][0] == 0:  # a lower-case name form at the start gains a capital: record that form
            x, surf = rel[0][2], text[: rel[0][1]]
            if surf not in Z.forms.setdefault(x, [x]):
                Z.forms[x].append(surf)
    if (
        garble
        and garble_on(Z.sp, "punct")
        and rng.random() < 0.15
        and text[0].isalpha()
        and not (rel and rel[0][0] == 0)
    ):
        text = text[0].lower() + text[1:]
    if garble and garble_on(Z.sp, "punct"):
        r = rng.random()
        if r < 0.15:
            text = strip_dots(text, rel + refs)
        elif r < 0.25 and not text.endswith((".", "!", "?", '"', "'", "”")):
            text = text + ".."
    return text, rel, refs


def layout(
    stmts: list[dict],
    kind: str,
    roster: str,
    extra: list[str],
    fillers: list[str],
    rng: random.Random,
    garble_tier: int,
    broken: float = 0.0,
) -> tuple[str, list[tuple[int, int]]]:
    """Facts block and each statement's (start, end); fillers and extra lines go between statements. `broken` is the
    chance that a statement is broken across two lines (spec noise=broken_lines; any layout but JSON and table)."""
    brk = broken > 0 and kind not in ("json", "table")
    items: list[tuple[str, dict | None]] = [(s["text"], s) for s in stmts]
    for x in extra + fillers:  # never inside a group (between a sentence and its reference back)
        ok = [i for i in range(len(items) + 1) if i == len(items) or not (items[i][1] or {}).get("_cont")]
        items.insert(rng.choice(ok), (x, None))
    if kind in ("md_numbered", "md_bullets"):
        return md_layout(items, kind, roster, rng)
    out, spans = "", []
    if roster:
        out = roster + "\n\n"
    if kind == "json":
        out += "[\n"
    if kind == "table":
        out += "| Testimony |\n|---|\n"
    k = 0
    for i, (text, s) in enumerate(items):
        if kind in ("prose", "joined"):
            text = strip_dots(text, (s["rel"] + s["refs"]) if s is not None else [])
        if brk:
            hit = s is not None and " " in text and rng.random() < broken
        else:
            hit = garble_tier >= 3 and s is not None and kind == "lines" and rng.random() < 0.1 and " " in text
        if hit:
            cut = [
                m.start()
                for m in re.finditer(" ", text)
                if not any(x <= m.start() < y for x, y, _ in s["rel"] + s["refs"])
            ]
            c = rng.choice(cut or [-1])
            if c < 0:
                cut = []
            if cut:
                text = text[:c] + "\n" + text[c + 1 :]  # a broken line
                s["text"] = text
        k += 1
        pre = {
            "numbered": f"{k}. ",
            "paren": f"({k}) ",
            "bullet": "- ",
            "statement": f"Statement {k}: ",
            "markdown": "* ",
            "json": '  {"statement": "',
            "table": "| ",
        }.get(kind, "")
        if kind == "mixed":
            pre = rng.choice(["", f"{k}. ", f"({k}) ", "- ", f"Statement {k}: ", "* ", f"[{k}] "])
        out += pre
        if s is not None:
            if kind in ("prose", "joined"):
                s["text"] = text
            spans.append((len(out), len(out) + len(text)))
        out += text
        last = i == len(items) - 1
        if kind == "table":
            out += " |" + ("" if last else "\n")
        elif kind == "json":
            out += '"}' + ("\n]" if last else ",\n")
        elif last:
            out += "." if kind in ("prose", "joined") else ""
        elif kind == "prose":
            out += ". " if (i + 1) % 4 else ".\n\n"
        elif kind == "joined":
            out += "; " if rng.random() < 0.3 else ". "
        elif kind == "mixed":
            out += rng.choice(["\n", "\n\n", " ", "; ", "\n   "])
        else:
            out += "\n" + ("\n" if garble_tier and rng.random() < 0.05 else "")
    return out, spans


def md_layout(
    items: list[tuple[str, dict | None]], kind: str, roster: str, rng: random.Random
) -> tuple[str, list[tuple[int, int]]]:
    """Markdown sections, as in the organisers' varied set: a heading (sometimes a second one halfway), then a numbered
    list (md_numbered) or bullets (md_bullets). An item holds one or two statements (a bullet two or three) of consecutive
    groups, a statement continued by reference always with its antecedent. Every sentence ends in a stop."""
    sizes = [1, 2] if kind == "md_numbered" else [2, 2, 3, 3]
    chunks: list[list[tuple[str, dict | None]]] = []
    size = 0
    for it in items:
        cont = it[1] is not None and it[1].get("_cont")
        if chunks and (cont or (len(chunks[-1]) < size and it[1] is not None and chunks[-1][-1][1] is not None)):
            chunks[-1].append(it)
            continue
        chunks.append([it])
        size = rng.choice(sizes)
    out = (roster + "\n\n" if roster else "") + rng.choice(MD_HEADS) + "\n\n"
    second = rng.randrange(2, len(chunks)) if len(chunks) >= 4 and rng.random() < 0.4 else -1
    bullet = rng.choice(["- ", "* "])
    spans = []
    for k, chunk in enumerate(chunks):
        if k == second:
            out += "\n" + rng.choice(MD_HEADS2) + "\n\n"
        out += f"{k + 1}. " if kind == "md_numbered" else bullet
        for j, (text, s) in enumerate(chunk):
            if j:
                out += " "
            if s is not None:
                spans.append((len(out), len(out) + len(text)))
            out += text + ("" if re.search(r"[.!?][\"”’']?$", text) else ".")
        out += "\n" if k < len(chunks) - 1 else ""
    return out, spans


# ---- commands -----------------------------------------------------------------------------------------------------


def load_train() -> list[dict]:
    """The organisers' training items, each with `_n`, its number of persons (for size-matched training graphs)."""
    rows = [json.loads(x) for x in TRAIN.open(encoding="utf-8")]
    for r in rows:
        t = stress.truth(r)
        r["_n"] = len(set(t["speakers"]) | {y for _, y in t["attacks"]})
    return rows


LEX_FAMILY = {
    "gemma4": "gemma4",
    "phi4": "phi4",
    "mistral-small32": "mistral32",
    "glm-47-flash": "glm47",
    "gpt-oss": "gptoss",
    "qwen36": "qwen36",
    "minimax-m31-flash": "minimax",
    "ling-31-flash": "ling",
}  # lexicon panel export (data/wording-lexicon): wording-lex-<key>.json -> wording family
ALT_MIN = 0.3  # a runner-up label with at least this share gives the row its alternative answer (gold_alt_label)


def tkey(t: str) -> str:
    return labelnorm.unescape(t).strip().rstrip(".").lower()


def template_dists(raw: dict, lex: Path | None = None) -> dict[str, dict[str, float]]:
    """Label distribution per template: the readings of the `wording3` panel's judges (raw["_votes"]; labelnorm applied to
    each reading; a struct judge's "states it as own claim" is ATTACK, else OTHER) plus the old judge's agreement for
    a template of the old lists, and the lexicon panel's distribution per sentence (lex/lexicon.jsonl). Only templates
    with two readings or more."""
    from monologos import generator as g2

    specs = g2.class_specs()
    counts: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    n: dict[str, int] = defaultdict(int)
    for _m, byk in (raw.get("_votes") or {}).items():
        for key, d in byk.items():
            kind = specs[key]["judge"] if key in specs else "label"
            if kind not in ("label", "struct"):
                continue
            for t, r in d.items():
                if not r:
                    continue
                if kind == "struct":
                    lab = "ATTACK" if r.startswith("yes") else "OTHER"
                else:
                    lab, _why, _unc = labelnorm.decide(t, r)
                    if lab is None:
                        continue
                counts[tkey(t)][lab] += 1
                n[tkey(t)] += 1
    for key, ts in (raw.get("_old") or {}).items():
        if raw.get("_judge_old") and key.rstrip("2~") in g2.DEFS:
            for t in ts:
                counts[tkey(t)][key.rstrip("2~")] += 1
                n[tkey(t)] += 1
    out = {k: {lab: v / sum(c.values()) for lab, v in c.items()} for k, c in counts.items() if n[k] >= 2}
    if lex and (lex / "lexicon.jsonl").exists():
        for line in (lex / "lexicon.jsonl").open(encoding="utf-8"):
            r = json.loads(line)
            d = {lab: p for lab, p in (r.get("dist") or r.get("p") or {}).items() if p}
            if d and r.get("sentence") and r.get("n_votes", 2) >= 2:
                out.setdefault(tkey(r["sentence"]), d)
    out.update({tkey(t): d for t, d in (raw.get("_dist") or {}).items()})
    return out


def lex_lists(path: Path, lex: Path) -> dict[str, list[str]]:
    """The lexicon export's sentence lists for the wording family of `path` (wording-lex-<key>.json)."""
    fam = path.name.split(".")[0]
    for key, f in LEX_FAMILY.items():
        p = lex / f"wording-lex-{key}.json"
        if f == fam and p.exists():
            return json.loads(p.read_text(encoding="utf-8"))
    return {}


def graded_labels(stmts: list[dict], dists: dict, P: str) -> dict[int, str]:
    """Each statement whose template has a label distribution gets `label_dist` and the most probable label as its
    `label` (a tie keeps the list's label); returns {id(statement): runner-up label}: the most probable other label
    with at least ALT_MIN that attacks under some run policy (generator.RUN_POLICIES) where the top label does not, or the
    reverse."""
    alt = {}
    for s in stmts:
        t = s.get("_tpl")
        if not t or not s["targets"] or s["label"] in ("PRED", "WORD", "CLAIM", "UNREL"):
            continue
        d = dists.get(tkey(t))
        if not d:
            continue
        dd: dict[str, float] = defaultdict(float)
        for lab, p in d.items():
            dd["PRED" if lab == "ATTACK" and P else "WORD" if lab == "ATTACK" else lab] += p
        tot = sum(dd.values())
        dd = {k: round(v / tot, 3) for k, v in sorted(dd.items()) if v > 0}
        top = max(dd, key=lambda k: (dd[k], k == s["label"]))
        s["label"], s["label_dist"] = top, dd
        rest = sorted((k for k in dd if k != top), key=lambda k: -dd[k])
        flips = [  # readings some run policy decides unlike the top label
            k
            for k in rest
            if dd[k] >= ALT_MIN and any((k in labs) != (top in labs) for labs in generator.RUN_POLICIES.values())
        ]
        if flips:
            alt[id(s)] = flips[0]
    return alt


_VERDICTS: dict | None = None


def verdicts() -> dict | None:
    """The template verification's verdicts (one JSON row per family, list and template) from the file named by
    PART_VERDICTS; None when unset."""
    global _VERDICTS
    p = os.environ.get("PART_VERDICTS")
    if not p:
        return None
    key = f"{p}|soft={os.environ.get('PART_SOFT') == '1'}"
    if _VERDICTS is None or _VERDICTS.get("_key") != key:
        keep: dict[tuple[str, str], set[str]] = defaultdict(set)
        moves: dict[tuple[str, str], list[tuple[str, str]]] = defaultdict(list)
        dists: dict[str, dict[str, float]] = {}
        lists: set[str] = set()
        words: set[str] = set()  # attack words and idioms the judges kept (attack_vocab)
        soft_on = os.environ.get("PART_SOFT") == "1"
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            lists.add(r["list"])
            if r.get("kind") == "word" and r["status"] == "keep":
                words.add(r["text"])
            if r.get("rule"):  # a panel verdict: its label and distribution are final
                if r["status"] == "keep":
                    lab = r.get("label") or r["list"]
                    if lab != r["list"]:
                        moves[(r["family"], r["list"])].append((r["text"], lab))
                    else:
                        keep[(r["family"], r["list"])].add(r["text"])
                    if r.get("dist"):
                        dists[r["text"]] = r["dist"]
                continue
            if r["status"] == "keep":
                keep[(r["family"], r["list"])].add(r["text"])
                if soft_on and r.get("kind") == "label" and (d := vote_dist(r)):
                    dists[r["text"]] = d
            elif same_decisions(r):
                moves[(r["family"], r["list"])].append((r["text"], r["relabel"]))
                if soft_on and (d := vote_dist(r)):
                    dists[r["text"]] = d
            elif soft_on and (s := soft_verdict(r)):
                moves[(r["family"], r["list"])].append((r["text"], s[0]))
                dists[r["text"]] = s[1]
        _VERDICTS = {
            "_path": p,
            "_key": key,
            "keep": keep,
            "moves": moves,
            "lists": lists,
            "dists": dists,
            "words": words,
        }
    return _VERDICTS


def vote_dist(r: dict) -> dict[str, float] | None:
    """The three judges' labels of a verified label template as a distribution (None if any label is unknown)."""
    labs = [a["label"] for a in (r.get("answers") or {}).values() if a]
    if not labs or any(lab not in generator.DEFS for lab in labs):
        return None
    c = Counter(labs)
    return {lab: round(k / len(labs), 3) for lab, k in sorted(c.items())}


def soft_verdict(r: dict) -> tuple[str, dict[str, float]] | None:
    """PART_SOFT=1 (ambiguous wording carries probabilities): a dropped label template that every judge passes on
    form (fluent, the speaker's own assertion) re-enters with the judges' votes as
    its label distribution, in the list of their majority label; three-way splits stay out. Unanimous votes for another
    label are a plain relabel ({label: 1.0})."""
    ans = [a for a in (r.get("answers") or {}).values() if a]
    if r.get("kind") != "label" or r["status"] != "drop" or len(ans) < 3:
        return None
    if not all(a["fluent"] and a["sayer"] == "A" and a["commitment"] == "assert" for a in ans):
        return None
    c = Counter(a["label"] for a in ans)
    if any(lab not in generator.DEFS for lab in c) or max(c.values()) < 2:
        return None  # a three-way split has no majority reading to train towards
    order = list(generator.DEFS)
    top = max(c, key=lambda lab: (c[lab], lab == r.get("intended"), -order.index(lab)))
    return top, {lab: round(k / len(ans), 3) for lab, k in sorted(c.items())}


def same_decisions(r: dict) -> bool:
    """A dropped label template every judge relabelled to one other label that every run policy decides the same way
    (SINC -> CRED: an attack under each R policy, none under P0): it moves to that label's list."""
    a, b = r.get("list"), r.get("relabel")
    labels = set(generator.ATTACK_LABELS) | set(generator.SAFE_LABELS)
    return (
        r["status"] == "drop"
        and r.get("fails") == ["label_exact"]
        and a in labels
        and b in labels
        and all((a in s) == (b in s) for s in generator.RUN_POLICIES.values())
    )


def apply_verdicts(w: dict, family: str) -> None:
    """Every verified list keeps only the templates the three judges kept; a unanimous relabel that changes no run
    policy's decision moves the template to its new label's list; the rest go to w["_dropped"]."""
    v = verdicts()
    if not v:
        return
    moved: dict[str, list[str]] = defaultdict(list)
    for key in v["lists"]:
        if isinstance(w.get(key), list):
            ok = v["keep"].get((family, key), set())
            mv = dict(v["moves"].get((family, key), []))
            for x in w[key]:
                if isinstance(x, str) and x in mv:
                    moved[mv[x]].append(x)
            gone = [x for x in w[key] if isinstance(x, str) and x not in ok and x not in mv]
            if gone:
                w["_dropped"].setdefault(key, []).extend(gone)
            w[key] = [x for x in w[key] if not isinstance(x, str) or x in ok]
    for key, xs in moved.items():
        if isinstance(w.get(key), list):
            w[key] = w[key] + [x for x in xs if x not in w[key]]


def load_w(path: Path, facts3: tuple, lex: Path | None = None) -> dict:
    """A family's wording lists, normalised (labelnorm: one label per phrase, escaped quotes undone) and validated
    (check_prompt_lists: rule words, questions and frames that misread are dropped); w["_dropped"] and
    w["_repaired"] record what changed. With `lex` (the lexicon export folder) the family's lexicon sentences join
    their label lists; w["_dist"] holds the label distribution per template (template_dists)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if lex:
        for key, ts in lex_lists(path, lex).items():
            if key in generator.DEFS:
                raw[key] = list(raw.get(key, [])) + [t for t in ts if t not in raw.get(key, [])]
    w = check_prompt_lists(labelnorm.normalise(raw))
    apply_verdicts(w, path.name.split(".")[0])
    w["_dist"] = template_dists(raw, lex)
    v = verdicts()
    if v:  # fresh verification is authoritative: older panels' readings never set a label; the hard arm
        # has no distributions, the soft arm (PART_SOFT=1) the three judges' votes for every verified label template
        w["_dist"] = {tkey(x): d for x, d in v["dists"].items()}
    w["_sources"] = raw.get("_sources") or {}
    if raw.get("_scaffold_family"):
        w["_scaffold_family"] = raw["_scaffold_family"]
    if not w.get("ATTACKS"):
        w["ATTACKS"] = facts3[2]
    if not w.get("FRAMES"):
        w["FRAMES"] = ["Witness {A} says that {C}"]
    return w


# ---- validation of the models' prompt lists (load time) -------------------------------------------------------------
# Rule words complete "unless there is believable testimony that they are <P>" and "<B> is <P>": a person noun needs its
# article ("perjurer" -> "a perjurer"); a word that describes testimony rather than a person ("spurious testimony",
# "false", "fabricated") is dropped. Person nouns are the heads listed here (no suffix guessing).
PERSON_HEADS = {
    "witness",
    "teller",
    "speaker",
    "culprit",
    "informant",
    "narrator",
    "falsifier",
    "perjurer",
    "fabricator",
    "liar",
    "deceiver",
    "fraudster",
    "swindler",
    "trickster",
    "charlatan",
    "impostor",
    "imposter",
    "cheat",
    "crook",
    "fraud",
    "phony",
    "fake",
    "faker",
    "fabulist",
    "storyteller",
    "artist",
    "traitor",
    "spy",
    "mole",
    "saboteur",
    "turncoat",
    "agent",
    "source",
    "person",
    "man",
    "woman",
    "individual",
    "character",
    "con",
}
TESTIMONY_NOUNS = {
    "testimony",
    "statement",
    "statements",
    "account",
    "claim",
    "claims",
    "story",
    "report",
    "evidence",
    "information",
    "narrative",
    "version",
}
TESTIMONY_ADJ = {"false", "fabricated", "untrue", "unverifiable", "spurious", "inaccurate", "incorrect"}
# Questions: the claim {C} is a clause, so it follows "that", "whether" or "believe"; "statement {C}" is repaired to
# "the statement that {C}" (QUESTION_REPAIR); a question that puts {C} in another noun slot ("Is {C} a believable
# claim?", "the veracity of {C}") is dropped, as is one that adds premises or criteria the rule does not state ("If we
# assume the culprit is lying", "Taking into account their potential biases") or asks something else ("Is there any
# reason to doubt ...", "Is the witness reliable regarding ..."). A family left with fewer than MIN_QUESTIONS keeps the
# organisers' question beside its own.
QUESTION_REPAIR = [(re.compile(r"\bstatement \{C\}"), "the statement that {C}")]
Q_CLAUSE_BEFORE = re.compile(r"(?:\bthat|\bwhether|\bbelieve|\bbelieving)\s+$", re.I)
Q_EXTRA = re.compile(
    r"^\W*if\b|\bassum|\bsuppos|\bbias|consisten|contradict|conflicting|timeline|physical evidence|"
    r"emotional|proximity|relationship|level of detail|previous statements|interviews|motive|"
    r"reason to doubt|\bindicates?\b.*\bfalse|details align|witness reliable|lend credibility|"
    r"\bonly one\b",
    re.I,
)
MIN_QUESTIONS = 3
# Frames: the line's speaker {A} asserts {C}. Dropped: a document as the subject ("The report indicated {A} saw {C}",
# "The official record shows {A} claiming that {C}"; a reported document is gold neither, docs/claim-commitment.md K15) and
# perception verbs governing {C} ("{A} saw {C}" -> "Rayna saw Olwen is a liar").
FRAME_DOCUMENT = re.compile(
    r"^\W*(?:according to\s+)?(?:the|an?)\s+(?:\w+\s+)?(?:report|reports|record|records|"
    r"document|documents|file|files)\b",
    re.I,
)
FRAME_PERCEPTION = re.compile(
    r"\{A\}\s+(?:\w+ly\s+)?(?:saw|sees|see|seen|heard|hears|noticed|notices|witnessed|"
    r"watched|spotted|perceived)\b",
    re.I,
)


VERB_HEADS = {
    "has",
    "have",
    "had",
    "is",
    "are",
    "was",
    "were",
    "been",
    "be",
    "does",
    "do",
    "did",
    "tends",
    "tend",
    "seems",
    "seem",
    "likes",
    "keeps",
    "lies",
    "lied",
    "lacks",
    "shows",
    "can",
    "could",
    "will",
    "would",
    "should",
    "must",
    "may",
    "might",
}


def rule_word(p: str) -> str | None:
    """A model's attack word as a rule word: None when it describes testimony, not a person; a person noun gets its
    article."""
    toks = p.split()
    if not toks or p.lower() in TESTIMONY_ADJ or toks[-1].lower() in TESTIMONY_NOUNS:
        return None
    if toks[0].lower() in VERB_HEADS:  # "has a track record of falsehoods": "they are has ..."
        return None
    if toks[0].lower() in ("a", "an", "the") or toks[-1].lower() not in PERSON_HEADS:
        return p
    return ("an " if p[0].lower() in "aeiou" else "a ") + p


WORD_FORM = re.compile(
    r"^(?!(?:is|are|was|were|has|have|had)\b)(?!.*\b[xX]\b)(?!.*\b(?:is|are)\b)"
    r"[^{}.!?;:\"“”()\[\]]+$"
)


def attack_word_ok(p: str) -> bool:
    """An attack word or idiom (after its repairs) that reads in "{B} is <word>" and in the rule: no slot, sentence
    punctuation, leading "x is" / verb, at most eight words (not "x is a fraudster", "is a
    rogue", "has a history of dishonesty")."""
    return bool(p and WORD_FORM.match(p.strip()) and len(p.split()) <= 8 and p == p.strip())


def check_question(t: str) -> str | None:
    """The question template repaired (QUESTION_REPAIR), or None when it misreads."""
    for rx, rep in QUESTION_REPAIR:
        t = rx.sub(rep, t)
    if Q_EXTRA.search(t.replace("{C}", "")):
        return None
    if "{C}" in t and not Q_CLAUSE_BEFORE.search(t[: t.index("{C}")]):
        return None
    return t


# Label lists (testimony templates, lexicon sentences among them): dropped are a template wrapped whole in quotes
# (generator.wrapped), model-chat and writer-prompt debris, and in the attack lists a template that does not
# assert: a question or hedge (read as OTHER here) or one whose {A} is not the sayer (the
# listener, the one asked, a narrator's "I", another sayer).
LABEL_KEYS = ("SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA", "WEAK", "SUPPORT", "NEG", "OTHER")
ATTACK_KEYS = ("SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA")
DEBRIS = re.compile(
    r"<\|[^|]*\|>|\b(?:the expression|in the sense of)\b|^\W*(?:sure|certainly|okay|here (?:are|is))\b|"
    r"\bhere are (?:some|\d+)\b|\bwe (?:need|have) to\b|\bplaceholders?\b|^[\W_]*$|\.{3,}[\W_]*$|"
    r"\((?:sarcasm|irony|direct speech)[^)]*\)",
    re.I,
)
HEDGED = re.compile(
    r"\?|\b(?:wonder\w*|whether|might|may|perhaps|maybe|possibly|suspect\w*|seem\w*|appear\w*|"
    r"unsure|uncertain|not sure|allegedly|rumou?r\w*|supposedly|reportedly)\b",
    re.I,
)
NOT_SAYER = re.compile(
    r",\s*\{A\}\s*(?:\?|,\s*(?:that|is|isn't|isn’t|did|didn't|do|does|was|wasn't|were|you|have|has|"
    r"can|could|would|will|tell|please)\b)|\b(?:of|to|for|with|about|told|asked|ask|tell|tells|asks)\s+\{A\}\b|"
    r"\b(?:the\s+)?(?:lawyer|attorney|prosecutor|counsel|judge|officer|detective|reporter|narrator|"
    r"interviewer)\s+(?:remarked|said|asked|noted|stated|replied|added|observed)\b|"
    r"^\W*(?:the|a|an|another|one)\s+(?:\w+\s+)?(?:witness|person|testifier|man|woman|bystander|"
    r"source)\s+(?:\w+\s+)?(?:stated|said|testified|claimed|noted|reported|added|remarked|explained|"
    r"indicated|mentioned|confirmed|recalled)\s+that\b[^{]*\{A\}|"  # "The witness stated that {A} ..."
    r"^[^{]*\b(?:says|said|states|stated|testifies|testified|claims|claimed|reports|reported|notes|"
    r"noted|declares|declared|asserts|asserted|affirms|affirmed|confirms|confirmed|explains|"
    r"explained|indicates|indicated|mentions|mentioned|insists|insisted|maintains|maintained|adds|"
    r"added|recalls|recalled|swears|swore|told\s+\w+)(?:\s+\w+){0,3}?\s+that\s+\{A\}",
    re.I,
)
# the last: a sayer written into the template ("Detective Chen testified that {A} vouches for {B}"): {A} only reported
FIRST_PERSON = re.compile(r"\b(?:I|me|my|mine|I'm|I’m|I've|I’ve)\b")
IDIOM_SLOT = re.compile(r"^\s*(?:x\s+)?is\s+", re.I)  # "x is a con artist", "is a snake in the grass"


def hygiene_blocked(t: str) -> bool:
    """A template that a blocking statement check of ladder.hygiene flags ("(Plan: 7)" writer debris, chat debris,
    escapes, garbage, frames around the speaker): such a template could only render rows hygiene rejects. The slot
    check is left out (a template has slots)."""
    from monologos.ladder import hygiene

    fill = {"A": "Maria", "B": "Tom", "C": "the car was red", "P": "a liar", "D": "Rick", "R": "The witness"}
    text = re.sub(r"\{([A-Z])\}", lambda m: fill.get(m.group(1), "Sam"), t)  # rendered as a reader sees it
    st = {"text": text, "template": t, "label": None}
    return any(hygiene.BY_ID[c].blocking for c in hygiene.statement_hits(st) if c != "slot")


UNJUDGED_KEYS = {"SINC_NEGV": "SINC", "QUOTE1": "OTHER", "DIALOGUE": "OTHER", "COREF_FRAMES": "OTHER"}
# Gold defects in generated rows: a title written before a name slot whose gold name has none
# ("Mr. {A}" renders "Mr. Katherine", gold "Katherine"; "Courtman" is no title), and the speaker slot inside a reported
# clause whose direct speaker is someone else ("It was recorded that {A} stated that ...", "The witness stated that
# {A} ...", "I suspect that {A} ..."). No list keeps such a template (check_prompt_lists).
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


UNNAMED_FRAME = re.compile(
    r"^\W*(?:the|a|an|another|one) (?:\w+ )?(?:witness|deponent|declarant|testifier|bystander) "
    r"(?:\w+ )?(?:stated|said|testified|claimed|reported|noted|explained|added|told)\b[^{]*\{B\}",
    re.I,
)  # "The witness stated that {B} ..., according to {A}": two speakers, one unnamed


def slot_defect(t: str) -> bool:
    return bool(TITLED_SLOT.search(t) or REPORTED_SPEAKER.search(t) or UNNAMED_FRAME.search(t))


def bad_template(t: str, key: str) -> bool:
    if generator.wrapped(t) or DEBRIS.search(t) or hygiene_blocked(t):
        return True
    if NOT_SAYER.search(t):  # every relation list: {A} is the one who says it
        return True
    if key in ATTACK_KEYS:
        quoted = re.search(r"[\"“”]", t)
        return bool(HEDGED.search(t) or (not quoted and FIRST_PERSON.search(t)))
    return False


def check_prompt_lists(w: dict) -> dict:
    """Rule words, questions and frames of the wording validated (constants above); a copy with w["_dropped"] and
    w["_repaired"] ({key: [template]})."""
    w = dict(w)
    dropped: dict[str, list[str]] = {}
    repaired: dict[str, list[str]] = {}
    if w.get("ATTACKS"):
        keep = []
        for p in w["ATTACKS"]:
            q = rule_word(IDIOM_SLOT.sub("", p)) if isinstance(p, str) else None
            if q is None or not attack_word_ok(q):
                dropped.setdefault("ATTACKS", []).append(p)
            elif q not in keep:
                keep.append(q)
                if q != p:
                    repaired.setdefault("ATTACKS", []).append(f"{p} -> {q}")
        w["ATTACKS"] = keep
    for key, organisers in (("BIN_Q", stress.BIN_Q[:1]), ("MULTI_Q", stress.MULTI_Q[:1])):
        if not w.get(key):
            continue
        keep = []
        for t in w[key]:
            q = check_question(t)
            if q is None:
                dropped.setdefault(key, []).append(t)
            elif q not in keep:
                keep.append(q)
                if q != t:
                    repaired.setdefault(key, []).append(f"{t} -> {q}")
        if len(keep) < MIN_QUESTIONS:
            keep += [x for x in organisers if x not in keep]
        w[key] = keep
    if w.get("FRAMES"):
        bad = [t for t in w["FRAMES"] if FRAME_DOCUMENT.search(t) or FRAME_PERCEPTION.search(t)]
        if bad:
            dropped["FRAMES"] = bad
            w["FRAMES"] = [t for t in w["FRAMES"] if t not in bad]
    for key in LABEL_KEYS + tuple(k + "~" for k in LABEL_KEYS):  # the negated-virtue lists too ("SINC~": a quoted
        if w.get(key):  # '"{A} asserts, ..."' in 337 quarantined ladder.sets rows of gptoss)
            bad = [x for x in w[key] if isinstance(x, str) and bad_template(x, key.rstrip("~"))]
            if bad:
                dropped[key] = dropped.get(key, []) + bad
                w[key] = [x for x in w[key] if x not in bad]
    for key, xs in list(w.items()):  # every list: no titled name slot, no speaker inside a reported clause
        if not key.startswith("_") and isinstance(xs, list) and key not in ("ATTACKS", "IDIOMS", "NAMES", "SURNAMES"):
            bad = [x for x in xs if isinstance(x, str) and "{" in x and slot_defect(x)]
            if bad:
                dropped[key] = dropped.get(key, []) + bad
                w[key] = [x for x in xs if x not in bad]
    for key, as_ in UNJUDGED_KEYS.items():  # lists no verification judged: the same load checks
        if w.get(key):
            bad = [x for x in w[key] if isinstance(x, str) and bad_template(x, as_)]
            if bad:
                dropped[key] = dropped.get(key, []) + bad
                w[key] = [x for x in w[key] if x not in bad]
    if w.get("IDIOMS"):
        fixed = [(rule_word(IDIOM_SLOT.sub("", x)) or "") if isinstance(x, str) else x for x in w["IDIOMS"]]
        if fixed != w["IDIOMS"]:
            repaired["IDIOMS"] = [f"{a} -> {b}" for a, b in zip(w["IDIOMS"], fixed) if a != b]
        bad = [x for x in fixed if isinstance(x, str) and not attack_word_ok(x)]
        if bad:
            dropped["IDIOMS"] = bad
        w["IDIOMS"] = [x for x in fixed if x not in bad]
    w["_dropped"], w["_repaired"] = dropped, repaired
    return w


def _fill(tpl: str, sp: str, tg: list[str], c: str | None) -> str:
    t = tpl.replace("{A}", sp)
    if tg:
        t = t.replace("{B}", tg[0])
    if c is not None:
        t = t.replace("{C}", c)
    return t[:1].upper() + t[1:]


def _certain(t: str, label: str, dists: dict) -> bool:
    """A template whose distribution (if any) has `label` on top and no split runner-up (graded_labels)."""
    d = dists.get(tkey(t))
    if not d:
        return True
    top = max(d, key=d.get)
    rest = sorted((x for x in d if x != top), key=lambda x: -d[x])
    return top == label and not (rest and d[rest[0]] >= ALT_MIN)


def disjoint(spans) -> list[list]:
    """Mention spans without overlaps, the longer kept: "Will" inside "O'Will" is no mention."""
    out: list[list] = []
    for x in sorted(spans, key=lambda m: (m[0], -(m[1] - m[0]))):
        if out and x[0] < out[-1][1]:
            continue
        out.append(x)
    return out


def reword(r: dict, w: dict, rng: random.Random, pid: str) -> dict | None:
    """A paraphrase of a rendered row: the same graph, claim, names, labels and layout, each plain statement rewritten
    from another template of its list (another frame for claims, attack-word lines and unrelated lines). A statement is
    rewritten only when its text is exactly its template with the canonical names (no reference, alias, garbling or
    special form) and its label is certain; the new template is certain too, so gold and gold_alt_label hold. None when
    nothing could be rewritten."""
    if r.get("q_first") or r["binary_prompt"][: r["head_len"]] != r["multi_label_prompt"][: r["head_len"]]:
        return None
    dists = w.get("_dist") or {}
    P = r.get("attack_word") or ""
    new = json.loads(json.dumps(r))
    changes = []  # (start, end, new text, statement, new template, new mentions relative to start)
    for s in new["statements"]:
        t = s.get("template")
        sp_, tg = s.get("speaker", ""), s.get("targets", [])
        if (
            not t
            or s.get("form")
            or s.get("refs")
            or len(tg) > 1
            or not sp_
            or s.get("label_dist")
            and not _certain(t, s["label"], dists)
        ):
            continue
        a, b = s["span"]
        if r["binary_prompt"][a:b] != s["text"]:
            continue
        surf = list(dict.fromkeys((s["text"][x - a : y - a], n) for x, y, n in s["mentions"]))
        if "{C}" in t:  # a frame: claims, unrelated lines, "B is P" lines
            pre, post = t.split("{C}", 1)
            pre = _fill(pre, sp_, [], None)
            body = s["text"].rstrip(".") if not post.endswith(".") else s["text"]
            if "{A}" in post or not (body.startswith(pre) and body.endswith(post)):
                continue
            c = body[len(pre) : len(body) - len(post)] if post else body[len(pre) :]
            words = [x for x in w.get("ATTACKS", []) if x != P and x.lower() not in c.lower()]
            if s["label"] == "WORD" and tg and c.startswith(f"{tg[0]} is ") and words and rng.random() < 0.5:
                c = f"{tg[0]} is {rng.choice(words)}"  # another attack word of the family's list: a synonym
            pool = [f for f in w.get("FRAMES", []) if f != t and f.endswith("{C}")]
            make = lambda nt, c=c: _fill(nt, sp_, [], c)
        else:
            if _fill(t, sp_, tg, None).rstrip(".") != s["text"].rstrip(".") or "{D}" in t:
                continue
            pool = [
                x
                for x in w.get(s["label"], [])
                if tkey(x) != tkey(t)
                and "{D}" not in x
                and "{B}" in x
                and _certain(x, s["label"], dists)
                and not (s["label"] in R_ATTACK and "?" in x)
            ]
            make = lambda nt: _fill(nt, sp_, tg, None)
        for _try in range(6):
            if not pool:
                break
            nt = rng.choice(pool)
            text = make(nt)
            if s["text"].endswith(".") != text.endswith("."):
                text = text.rstrip(".") + ("." if s["text"].endswith(".") else "")
            ments = disjoint(
                [m.start(), m.end(), n] for f, n in surf for m in re.finditer(rf"(?<!\w){re.escape(f)}(?!\w)", text)
            )
            if {n for _, _, n in ments} != {n for _, n in surf}:
                continue  # a name lost or merged into a word of the new template
            if P and s["label"] not in ("PRED", "WORD") and says_is_p({"targets": tg, "mentions": ments}, P, text):
                continue  # "<B> is P" in so many words would be a PRED line
            changes.append((a, b, text, s, nt, ments))
            break
    if not changes:
        return None
    mp, bp = new["multi_label_prompt"], new["binary_prompt"]
    shift = []  # (old position, delta)
    for a, b, text, s, nt, ments in sorted(changes, key=lambda x: -x[0]):
        mp = mp[:a] + text + mp[b:]
        bp = bp[:a] + text + bp[b:]
        shift.append((b, len(text) - (b - a)))
        s["text"], s["template"] = text, nt
        s.pop("wording_sources", None)
        if w.get("_sources", {}).get(tkey(nt)):
            s["wording_sources"] = w["_sources"][tkey(nt)]
        s["mentions"] = [[x + a, y + a, n] for x, y, n in ments]
        d = dists.get(tkey(nt))
        if d:
            s["label_dist"] = {k: round(v / sum(d.values()), 3) for k, v in sorted(d.items())}
        else:
            s.pop("label_dist", None)
    changed = {id(c[3]) for c in changes}

    def moved(x: int) -> int:
        return x + sum(dl for pos, dl in shift if pos <= x)

    for s in new["statements"]:
        if id(s) in changed:
            a0 = next(c[0] for c in changes if c[3] is s)
            dl = moved(a0) - a0
            s["span"] = [a0 + dl, a0 + dl + len(s["text"])]
            s["mentions"] = [[x + dl, y + dl, n] for x, y, n in s["mentions"]]
            continue
        s["span"] = [moved(s["span"][0]), moved(s["span"][0]) + len(s["text"])]
        s["mentions"] = [[moved(x), moved(x) + (y - x), n] for x, y, n in s["mentions"]]
        s["refs"] = [[moved(x), moved(x) + (y - x), n] for x, y, n in s.get("refs", [])]
    new["multi_label_prompt"], new["binary_prompt"] = mp, bp
    new["id"] = pid
    new["family_id"] = r.get("family_id") or r["id"]
    return new


def balanced(make, n: int) -> list[dict]:
    out, k = [], 0
    while len(out) < n:
        p = make(k)
        k += 1
        yes = sum(o["binary"] == "yes" for o in out)
        skew = (p["binary"] == "yes" and yes > len(out) / 2 + 2) or (p["binary"] == "no" and yes < len(out) / 2 - 2)
        if skew and k < 30 * n:
            continue
        out.append(p)
    return out


def check(rows: list[dict]) -> list[str]:
    from monologos import tagger

    errs = []
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        errs.append("duplicate ids")
    for r in rows:
        pr = r["multi_label_prompt"]
        if not r.get("q_first") and r["binary_prompt"][: r["head_len"]] != pr[: r["head_len"]]:
            errs.append(f"{r['id']}: heads differ")
        forms = {x: set(f) for x, f in r["aliases"].items()}
        for st in r["statements"]:
            a, b = st["span"]
            if pr[a:b].rstrip(".") != st["text"].rstrip("."):
                errs.append(f"{r['id']}: span")
            if not r.get("q_first") and r["binary_prompt"][a:b] != pr[a:b]:
                errs.append(f"{r['id']}: binary span")
            for s, e, x in st["mentions"]:
                if pr[s:e] != x and pr[s:e] not in forms.get(x, set()):
                    errs.append(f"{r['id']}: mention {pr[s:e]!r} does not resolve to {x!r}")
        spk = {sp for st in r["statements"] if st["speaker"] for sp in [st["speaker"]] + st.get("co_speakers", [])}
        wit = {x for e in r["edges"] for x in e[:2]} | spk
        for pol, labs in generator.POLICIES.items():
            att = {(a, b) for a, b, lab in r["edges"] if lab in labs}
            bel = grounded(wit, att) & spk
            if len(wit) <= 400:
                assert bel == rules_reader.grounded(wit, att) & spk, r["id"]
            g = r["gold"][pol]
            yes = (r["about"] in bel) if r.get("about") else bool(bel & set(r["claimers"]))
            if sorted(bel) != g["multi_label"] or g["binary"] != ("yes" if yes else "no"):
                errs.append(f"{r['id']}: gold {pol}")
        try:
            tagger.examples([r], random.Random(0))
        except AssertionError:
            errs.append(f"{r['id']}: tagger span assert")
    return errs


def tokens_report(rows: list[dict], model: Path) -> None:
    """Token lengths of the tagger's inputs (attack word, marked sentence) for these rows."""
    from transformers import AutoTokenizer

    from monologos import tagger

    tok = AutoTokenizer.from_pretrained(str(model))
    ex = tagger.examples(rows, random.Random(1))
    lens = sorted(len(tok(e["a"], e["b"])["input_ids"]) for e in ex)
    n = len(lens)
    q = {f"p{p}": lens[min(n - 1, int(p / 100 * n))] for p in (50, 90, 99)}
    over = {k: sum(x > k for x in lens) for k in (160, 512, 1024, 4096)}
    print({"pairs": n, **q, "max": lens[-1], "over": over})


def axes_report(rows: list[dict], preds: list[dict], policy: str) -> None:
    from monologos import evaluate

    items = {i["id"]: i for i in evaluate.item_scores(rows, preds, policy)}
    groups: dict[str, list] = defaultdict(list)
    for r in rows:
        it = items[r["id"]]
        groups[f"tier{r['tier']}"].append(it)
        groups["all"].append(it)
        for a in r["axes"]:
            groups[a].append(it)
        if len(r["axes"]) == 1:
            groups["only:" + r["axes"][0]].append(it)
        groups["layout:" + r.get("layout", "?")].append(it)
        if r["has_cycle"]:
            groups["has_cycle"].append(it)
        if r["handwritten"]:
            groups["handwritten"].append(it)
    for k in sorted(groups):
        print(k, evaluate.metrics(groups[k]))


class RowOracle:
    """Gold labels of the current row for pairs.read: a line takes the statement whose text it contains or is part of
    (prefixes, joined and broken lines), and alias forms map to their witness. With these perfect sentence labels, the
    errors left come from layout parsing, name finding and decoding."""

    def __init__(self):
        self.row: dict = {}

    def use(self, r: dict) -> None:
        self.row = r
        self.f2i = {f: x for x, fs in r["aliases"].items() for f in fs}
        self.st = [(rules_reader.norm(st["text"]), st) for st in r["statements"]]
        self.exact = {k: st for k, st in self.st}  # most lines are exactly one statement: skip the scan

    def score(self, P: str, line: str, ments: list) -> tuple[dict, dict]:
        from monologos import tagger

        ln = rules_reader.norm(line)
        names = list(dict.fromkeys(n for _, _, n in ments))
        hits = (
            [(len(ln), self.exact[ln])]
            if ln in self.exact
            else [(len(k), st) for k, st in self.st if k and (k in ln or (len(ln) > 8 and ln in k))]
        )
        if not hits:
            return dict.fromkeys(names, 0.0), {}
        st = max(hits, key=lambda h: h[0])[1]
        canon = {n: self.f2i.get(n, n) for n in names}
        spk = {n: float(canon[n] == st["speaker"]) for n in names}
        pair = {}
        for n in names:
            for t in names:
                if t != n and canon[n] == st["speaker"]:
                    lab = st["label"] if canon[t] in st["targets"] else "NONE"
                    pair[(n, t)] = {x: float(x == lab) for x in tagger.LABELS}
        return spk, pair


def oracle(rows: list[dict], policy: str) -> tuple[list[dict], list[dict]]:
    from monologos import pairs

    sc = RowOracle()
    preds, trace = [], []
    for r in rows:
        sc.use(r)
        b, gb = pairs.read(r["binary_prompt"], sc, policy)
        m, gm = pairs.read(r["multi_label_prompt"], sc, policy)
        preds.append({"id": r["id"], "binary": b, "multi_label": m})
        trace.append({"id": r["id"], "binary": gb, "multi": gm})
    return preds, trace


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["render", "scale", "long", "cover", "check", "axes", "oracle", "tokens"])
    ap.add_argument(
        "--covering",
        type=Path,
        default=COVERING / "covering.json",
        help="cover: the covering arrays (default %(default)s)",
    )
    ap.add_argument("files", nargs="+", type=Path, help="a judged wording file, or set files (see Commands)")
    ap.add_argument("--out", type=Path, help="output file (cover: a folder, one file per level)")
    ap.add_argument("--n", type=int, default=150, help="puzzles to render (default 150)")
    ap.add_argument("--tier", type=int, default=2, help="2 or 3, without --level (default 2)")
    ap.add_argument("--level", type=int, help="0-6: the difficulty ladder (overrides --tier)")
    ap.add_argument("--seed", type=int, default=31, help="default 31")
    ap.add_argument("--axes", help="tier mode (no --level): comma-separated, every puzzle gets exactly these axes")
    ap.add_argument("--policy", default="R1", help="axes, oracle: the attack policy (default R1)")
    ap.add_argument("--lex", type=Path, help="the lexicon export folder (load_w): its sentences and distributions")
    a = ap.parse_args()
    if missing := [f for f in (a.files[:1] if a.cmd == "tokens" else a.files) if not f.is_file()]:  # tokens: SET DIR
        ap.error(f"{missing[0]}: no such file")
    if a.cmd in ("axes", "tokens") and len(a.files) != 2:
        ap.error(f"{a.cmd} needs two arguments (see Commands)")
    if a.cmd in ("render", "scale", "long", "cover", "oracle") and not a.out:
        ap.error(f"{a.cmd} needs --out")
    if a.n < 1:
        ap.error("--n must be positive")
    if a.level is not None and a.level not in LEVELS:
        ap.error(f"--level must be one of {', '.join(map(str, sorted(LEVELS)))}")
    if a.cmd in ("render", "scale", "long", "cover"):
        head = json.loads(a.files[0].read_text(encoding="utf-8"))
        if not (isinstance(head, dict) and all(k in head for k in ("CRED", "BIAS"))):
            ap.error(f"{a.files[0]}: not a judged wording file (data/wording/*.judged.json; no CRED or BIAS list)")
    if a.cmd == "check":
        bad = 0
        for f in a.files:
            rows = [json.loads(x) for x in f.open(encoding="utf-8") if x.strip()]
            if not rows:
                sys.exit(f"{f}: no rows to check")
            if not all("statements" in r and "head_len" in r for r in rows):
                sys.exit(f"{f}: not ladder rows (no statements or head_len)")
            errs = check(rows)
            bad += len(errs)
            print(f, len(rows), "rows", len(errs), "errors", errs[:5])
        sys.exit(1 if bad else 0)
    if a.cmd == "oracle":  # levels oracle SET.jsonl --out PRED.jsonl: perfect labels, per-axis report
        rows = [json.loads(x) for x in a.files[0].open(encoding="utf-8")]
        preds, trace = oracle(rows, a.policy)
        a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds), encoding="utf-8")
        a.out.with_suffix(".trace.jsonl").write_text(
            "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in trace), encoding="utf-8"
        )
        axes_report(rows, preds, a.policy)
        return
    if a.cmd == "tokens":  # levels tokens SET.jsonl MODEL_DIR: tagger input lengths (marker pairs)
        tokens_report([json.loads(x) for x in a.files[0].open(encoding="utf-8")], a.files[1])
        return
    if a.cmd == "axes":
        axes_report(
            [json.loads(x) for x in a.files[0].open(encoding="utf-8")],
            [json.loads(x) for x in a.files[1].open(encoding="utf-8")],
            a.policy,
        )
        return
    facts3 = generator.train_facts(TRAIN)
    w = load_w(a.files[0], facts3, a.lex)
    fam = a.files[0].name.split(".")[0]
    rng = random.Random(a.seed)
    if a.cmd == "scale":
        specs = [
            {"n": 1000, "shape": "scale1000"},
            {"n": 1000, "shape": "scale1000"},
            {"n": 5000, "shape": "scale5000"},
            {"n": 600, "deep": 500, "shape": "deep500"},
            {"n": 100, "irrelevant": True, "shape": "irrelevant"},
            {"n": 1000, "shape": "scale1000"},
        ]
        out = [build(w, facts3, [], rng, 2, f"g3-{fam}-scale-{a.seed}-{k}", {"scale"}, s) for k, s in enumerate(specs)]
    elif a.cmd == "cover":  # one puzzle per covering row of data/covering/covering.json, L0-L6, one file per level
        train = load_train()
        arrays = json.loads(a.covering.read_text(encoding="utf-8"))["arrays"]
        for L in range(7):
            rows_c = arrays.get(f"L{L}", {}).get("rows", [])
            got = []
            for k, spec in enumerate(rows_c):
                sp = {x: v for x, v in spec.items() if x != "level"}
                got.append(
                    build(
                        w, facts3, train, rng, LEVELS[L]["tier"], f"g3-{fam}-C{L}-{a.seed}-{k}", None, level=L, spec=sp
                    )
                )
            path = a.out / f"{fam}-L{L}-cover.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in got), encoding="utf-8")
            print(f"L{L}: {len(got)} puzzles, yes {sum(o['binary'] == 'yes' for o in got)}", file=sys.stderr)
        return
    elif a.cmd == "long":
        train = load_train()
        out = [
            build(
                w, facts3, train, rng, 3, f"g3-{fam}-long-{a.seed}-{k}", {"names", "many", "struct"}, level=6, long=True
            )
            for k in range(a.n)
        ]
    elif a.level is not None:
        train = load_train()
        L, tier = a.level, LEVELS[a.level]["tier"]

        def make(k: int) -> dict:
            pid = f"g3-{fam}-L{L}-{a.seed}-{k}"
            if L >= 6 and k % 40 == 13:  # a few absurd scales: thousands of witnesses with every axis on
                nn = rng.choice([3000, 10000])
                return build(w, facts3, train, rng, tier, pid, None, {"n": nn, "shape": f"scale{nn}"}, level=L)
            return build(w, facts3, train, rng, tier, pid, None, level=L)

        out = balanced(make, a.n)
    else:
        train = load_train()
        fixed = set(a.axes.split(",")) if a.axes else None
        out = balanced(
            lambda k: build(
                w, facts3, train, rng, a.tier, f"g3-{fam}-t{a.tier}-{a.seed}-{k}", set(fixed) if fixed else None
            ),
            a.n,
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    print(
        f"{len(out)} puzzles, yes {sum(o['binary'] == 'yes' for o in out)}, handwritten "
        f"{sum(o['handwritten'] for o in out)}",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
