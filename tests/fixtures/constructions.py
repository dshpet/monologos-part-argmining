"""Construction generator for PART testimony lines (docs/constructions.md): lines built cell by cell over relation,
polarity, commitment, frame and target structure, each statement carrying its cell in `cx`, gold by the formal rules of
that document. Wording comes only from the organisers' training data, the open models' validated lists
(ladder.levels.load_w: FRAMES, the relation label lists, the class lists S_HEDGE, S_QUESTION, S_COND, S_RETRACT,
S_NESTED, QUOTE1-3, MANY, ALL_OTHERS, JOINT, NEG) and the open-model commitment verb panel
(runs/lexvar/commitverbs.json); code adds only "not", coordination and the substitution of a clause into a wrapper. A
cell without source wording is a lacuna, reported by `inventory`, never written by hand.

    python tests/fixtures/constructions.py inventory            # realisable cells and lacunae
    python tests/fixtures/constructions.py build --out DIR [--n 4000] [--seed 13]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import contrast  # noqa: E402
from monologos import generator  # noqa: E402
from monologos.ladder import levels  # noqa: E402
from monologos import rules_reader  # noqa: E402
from monologos import polarity  # noqa: E402

RELATIONS = ["rule", "attack_word", "virtue", "sincerity", "credibility", "bias", "inconsistency", "competence",
             "contradiction", "weak", "neutral"]
PREDICATE_RELATIONS = {"rule", "attack_word", "virtue"}
POLARITIES = ["affirmed", "negated", "double_negated", "denied", "false_that"]
COMMITMENTS = ["K1", "K2n", "K6", "K7", "K10", "K11", "K12"]  # K2n: an attitude verb the panel reads as not committing
COMMITS = {"K1"}
FRAMES = ["organiser", "speech_verb", "passive_agent", "according_to", "quote_before", "quote_after", "fronted",
          "label_colon", "template"]  # template: the relation list's own sentence
TARGETS = ["one", "two", "neither", "all_others"]
SPEAKERS = ["named", "joint"]
LABEL_OF = {"sincerity": "SINC", "credibility": "CRED", "bias": "BIAS", "inconsistency": "INCONS",
            "competence": "COMP", "contradiction": "CONTRA", "weak": "WEAK", "neutral": "OTHER"}
LIST_OF = {v: k for k, v in LABEL_OF.items()}  # label list -> relation
POLICY_ATTACKS = {  # relation -> policies under which an affirmed, committed line attacks (spec: Gold, 2)
    "rule": {"R1", "R2", "R3", "P0", "R1+CONTRA+WEAK"}, "attack_word": {"R1", "R2", "R3", "P0", "R1+CONTRA+WEAK"},
    "sincerity": {"R1", "R2", "R3", "R1+CONTRA+WEAK"}, "credibility": {"R1", "R2", "R3", "R1+CONTRA+WEAK"},
    "bias": {"R1", "R2", "R3", "R1+CONTRA+WEAK"}, "inconsistency": {"R1", "R2", "R3", "R1+CONTRA+WEAK"},
    "competence": {"R1", "R3", "R1+CONTRA+WEAK"}, "contradiction": {"R3", "R1+CONTRA+WEAK"},
    "weak": {"R1+CONTRA+WEAK"}, "virtue": set(), "neutral": set()}
FLIPPABLE = {"rule", "attack_word", "sincerity", "credibility", "virtue"}
NEGATIONS = {"affirmed": 0, "negated": 1, "double_negated": 1, "denied": 1, "false_that": 1}


def gold(cx: dict, policy: str) -> bool:
    """Whether a line of cell cx attacks its targets under policy (docs/constructions.md, Gold)."""
    if cx["commitment"] not in COMMITS:
        return False
    rel, odd = cx["relation"], NEGATIONS[cx["polarity"]] % 2 == 1
    if rel == "virtue":
        return odd and policy in POLICY_ATTACKS["credibility"]
    if odd:
        return False  # a negated or denied attack (or reason) is no attack
    return policy in POLICY_ATTACKS[rel]


def label(cx: dict) -> str:
    if cx["commitment"] not in COMMITS:
        return "OTHER"
    rel, odd = cx["relation"], NEGATIONS[cx["polarity"]] % 2 == 1
    if rel == "virtue":
        return "CRED" if odd else "SUPPORT"
    if odd:
        return "NEG" if rel in FLIPPABLE else "OTHER" if rel == "neutral" else "NEG"
    return {"rule": "PRED", "attack_word": "WORD"}.get(rel) or LABEL_OF[rel]


# ---- wording inventory ------------------------------------------------------------------------------------------------
SAYING = (r"(?:says|said|states|stated|claims|claimed|testifies|testified|reports|reported|maintains|maintained|asserts|"
          r"asserted|insists|insisted|argues|argued|declares|declared|alleges|alleged|swears|swore|notes|noted|affirms|"
          r"affirmed|confirms|confirmed|explains|explained|indicates|indicated|mentions|mentioned|adds|added|told [\w ]+?|"
          r"remarked|observed|recounted|recalled|stressed|emphasized|emphasised|warned|suggested|contends|contended)")


def frame_type(t: str) -> str:
    if t.strip() in ("Witness {A} says that {C}", "Witness {A} says that {C}."):
        return "organiser"
    s = t.replace("{C}", "C")
    if re.search(r"[\"“].*C.*[\"”]", s):
        return "quote_after" if s.find("{A}") > s.find("C") else "quote_before"
    if re.match(r"^\W*(?:according to|as per|per|in the (?:words|view|account|opinion) of)\s+\{A\}", s, re.I):
        return "according_to"
    if re.match(r"^\W*that\s+C", s, re.I):
        return "fronted"
    if re.search(r"\b(?:was|were|been)\s+\w+\s+by\s+\{A\}", s) or re.match(r"^\W*it was \w+", s, re.I):
        return "passive_agent"
    if re.match(r"^\W*(?:witness\s+)?\{A\}\s*:\s*C", s, re.I):
        return "label_colon"
    return "speech_verb"


def wrapper(t: str) -> str | None:
    """A class template whose content is literally "{B} is {P}" (or "{B} was {P}") as a wrapper with a clause slot."""
    m = re.search(r"\{B\}\s+(?:is|was)\s+\{P\}", t)
    if not m or t.count("{B}") != 1 or t.count("{P}") != 1:
        return None
    return t[:m.start()] + "{C}" + t[m.end():]


def clause_of(t: str) -> str | None:
    """The content clause of a relation template "<A says> that {B} ...": "{B} ...", when {A} speaks before it."""
    m = re.match(rf"^(?P<pre>[^{{}}]*\{{A\}}[^{{}}]*?\b{SAYING}(?:,)?\s+(?:that\s+)?)(?P<c>\{{B\}}[^{{}}\"“”]*)$",
                 t.rstrip("."))
    return m.group("c") if m else None


FRAME_MINERS = [  # a relation template whose content about {B} sits in one slot: the rest is a frame with {C}
    re.compile(r'^(?P<pre>[^{}"“”]*\{A\}[^{}"“”]*?(?:\bthat|:)\s*)\{B\}(?P<rest>[^{}"“”]*)$'),
    re.compile(r'^(?P<pre>[^{}"“”]*\{A\}[^{}"“”]*?(?:,|:)?\s*["“])\{B\}(?P<rest>[^{}"“”]*?)(?P<post>[.,!]?["”][^{}"“”]*)$'),
    re.compile(r'^(?P<pre>["“])\{B\}(?P<rest>[^{}"“”]*?)(?P<post>[,.!]?["”],?\s+[^{}"“”]*\{A\}[^{}"“”]*)$'),
    re.compile(r'^(?P<pre>That\s+)\{B\}(?P<rest>[^{}]*?)(?P<post>\s+(?:was|were|has been)\s+\w+(?:\s+\w+)?\s+by\s+'
               r'(?:witness\s+)?\{A\}[^{}]*)$', re.I),
]


def mine_frames(t: str) -> str | None:
    for rx in FRAME_MINERS:
        m = rx.match(t.rstrip("."))
        if m and len(m.group("rest").split()) >= 1:
            return m.group("pre") + "{C}" + (m.groupdict().get("post") or "")
    return None


# Verbs of the commitment panel's "neither" class, sorted by hand: only these clearly leave the content
# unasserted (imagining, pretending, wishing, joking, open guessing, hearsay). Writing verbs commit; belief and
# implicature verbs are disputed and are left out of hard-labelled data altogether.
K2N_VERBS = {"daydreamed", "dreamed", "fantasized", "hallucinated", "imagined", "pictured", "visualized", "envisioned",
             "pretended", "hoped", "prayed", "conjectured", "guessed",
             "mused", "jested", "joked", "teased", "heard", "overheard"}
K1_WRITING = {"wrote", "posted", "recorded", "logged", "specified", "complained", "shared"}
# An assertion frame (K1) carries no operator before its clause: a denial, negation, hedge, belief or implicature verb,
# question, retraction or hearsay there changes what the clause commits to ("denied that" frames were mined from NEG)
OPERATOR = re.compile(
    r"\b(?:(?:reject|disput|refut|contest|rebut|repudiat|possibl|probabl|likel|seem|appear|suggest|wonder|doubt|"
    r"suspect|guess|believ|assum|suppos|imagin|speculat|hypothe|hint|insinuat|retract|withdr|recant|rumou?r|"
    r"impl(?:y|ie|ied))\w*|den(?:y|ies|ied|ials?)|false|untrue|wrong|mistaken|not|never|no one|nobody|neither|nor|"
    r"cannot|can't|\w+n't|may|might|could|would|should|perhaps|maybe|whether|if|unsure|uncertain|thinks?|thought|"
    r"feels?|felt|hope[sd]?|fear(?:s|ed)?|later|heard|reportedly|allegedly|apparently|someone|somebody|they say|"
    r"t(?:ook|ake)s? back)\b|\?", re.I)
STRONG_HEDGE = re.compile(r"\b(?:probabl[ey]|likel(?:y|ihood)|sure|certain(?:ly)?|confident|convinced|no doubt|"
                          r"undoubtedly|clearly|evident(?:ly)?|(?:believes?|thinks?|feels?) that)\b", re.I)
ACCORDING_OK = re.compile(r"^(?:According to|As per|Per|In the (?:view|words|opinion|account) of) \{A\}"
                          r"(?:['’]s (?:statement|testimony|account))?, \{C\}\.?$")


FIRST_PERSON_ASSERT = re.compile(r"\bI\s+(?:hereby\s+)?(?:certify|confirm|state|swear|testify|declare|assert|affirm|"
                                 r"attest|maintain|say|know|saw)\b")
FINITE = re.compile(r"\b(?:is|was|are|were|has|had|have|did|does|do|can|could|would|should|will|may|might|must|cannot|"
                    r"\w+n['’]t)\b|(?<!\bthe )(?<!\bThe )(?<!\ba )(?<!\ban )(?<!\bhis )(?<!\bher )(?<!\bits )"
                    r"(?<!\btheir )\b\w+ed\b", re.I)  # "the accused" is no verb
CLAUSE_NEG = re.compile(r"\b(?:not|never|no|nothing|nobody|neither|nor|none)\b|n['’]t\b", re.I)
AWKWARD = re.compile(r"\{C\}\s+is\s+(?:true|false|untrue)\b|^\W*(?:Whether|Is it|Does|Did|Could|Was)\b[^?]*\{C\}[^?]*,\s*"
                     r"(?:witness\s+)?\{A\}", re.I)
WRITER_DEBRIS = re.compile(r"quotation marks?|single quotes?|double quotes?|placeholder|\btemplate\b|\bslot\b", re.I)
EMOTIVE = re.compile(r"\b(?:annoyed|surprised|shocked|upset|glad|happy|angry|sad|sorry|relieved|pleased|amazed|"
                     r"astonished|disappointed|frustrated|worried|concerned|afraid|delighted|thrilled)\b", re.I)


def assertive(frame: str) -> bool:
    """A K1 frame: no operator outside {C}, no emotive verb (it presupposes, not asserts), one "that" before {C}, balanced
    quotes, a bare {A}, and a clean "according to" shape."""
    if OPERATOR.search(frame.replace("{C}", " ")) or EMOTIVE.search(frame):
        return False
    head = frame[:frame.find("{C}")]
    if head.lower().split().count("that") > 1 or re.search(r"['\"“”‘’]\{A\}|\{A\}['\"“”‘’](?!s\b)", frame):
        return False
    if frame.count('"') % 2 or (frame.count("“") != frame.count("”")):
        return False
    if re.search(r"[,:]\s*['‘]", frame) and not re.search(r"['’]\W*$", frame):
        return False  # an opened single quote never closed
    return frame_type(frame) != "according_to" or bool(ACCORDING_OK.match(frame))


FACTIVE = {"regretted", "resented", "lamented", "deplored", "rued", "bemoaned", "celebrated", "welcomed", "forgot",
           "discovered", "realized", "realised", "noticed", "learned", "learnt", "found", "knew", "remembered"}


def commit_frames() -> dict[str, list[str]]:
    """Unanimous verbs of the commitment panel as frames: commits (K1), neither (K2n), denies (denial)."""
    p = HERE / "runs/lexvar/commitverbs.json"
    out: dict[str, list[str]] = defaultdict(list)
    if not p.exists():
        return out
    for _, frames in json.loads(p.read_text()).items():
        for info in frames.values():
            if info.get("status") != "unanimous":
                continue
            m = re.match(r"^Witness \w+ (?P<v>.+? that) .+$", info.get("example", ""))
            if m and info["gold"] == "neither" and (re.match(r"^was\b", m.group("v")) or m.group("v").split()[0] in FACTIVE):
                continue  # "was updated that", "was shocked that": hearsay or a factive that presupposes the content
            if not m:
                continue
            verb = m.group("v").split()[0]
            kind = {"commits": "K1", "neither": "K2n", "denies": "denied"}[info["gold"]]
            if info["gold"] == "neither":
                kind = "K2n" if verb in K2N_VERBS else "K1" if verb in K1_WRITING else ""
            if kind:
                out[kind].append("Witness {A} " + m.group("v") + " {C}")
    return out


class Inventory:
    """Every wording source by role, over a list of families (open-model lists validated by ladder.levels.load_w)."""

    def __init__(self, families: list[str], verdicts: dict | None = None, held_words: set[str] | None = None):
        self.held_words = set(held_words or ())
        lists = contrast.family_lists(families)
        self.frames: dict[str, list[str]] = defaultdict(list)
        self.wrappers: dict[str, list[str]] = defaultdict(list)
        self.clauses: dict[str, list[str]] = defaultdict(list)
        self.templates: dict[str, list[str]] = defaultdict(list)
        self.attacks: list[str] = []
        self.many, self.all_others, self.joint = [], [], []
        mined = contrast.mine(lists)
        for t in mined["deny"]:
            self.wrappers["false_that" if re.search(r"false|untrue|not true|not the case", t) else "denied"].append(t)
        for t in [contrast.ORG_FRAME] + mined["frames"]:
            self.frames[frame_type(t)].append(t)
        cf = commit_frames()
        self.frames["speech_verb"] += cf.get("K1", [])
        self.wrappers["K2n"] += cf.get("K2n", [])
        self.wrappers["denied"] += cf.get("denied", [])
        cls = {"S_HEDGE": "K6", "S_QUESTION": "K10", "S_COND": "K11", "S_RETRACT": "K12", "S_NESTED": "K7",
               "QUOTE2": "K7", "QUOTE3": "K7"}
        for w in lists.values():
            for key, k in cls.items():
                for t in w.get(key, []) or []:
                    if isinstance(t, str) and "{A}" in t:
                        x = wrapper(t.replace("{C}", "{N}").replace("{D}", "{N}").replace("{E}", "{N}"))
                        if x and "{A}" in x:
                            self.wrappers[k].append(x)
            for t in w.get("DIALOGUE", []) or []:
                if isinstance(t, str) and t.count("{A}") == 1 and t.count("{C}") == 1:
                    self.frames[frame_type(t)].append(t)
            for t in w.get("QUOTE1", []) or []:
                x = wrapper(t) if isinstance(t, str) else None
                if x and "{A}" in x:
                    self.frames[frame_type(x) if frame_type(x).startswith("quote") else "quote_before"].append(x)
            for key in list(LIST_OF) + ["SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA", "WEAK", "SUPPORT",
                                        "NEG", "OTHER"]:
                for t in w.get(key, []) or []:
                    if isinstance(t, str) and t.count("{A}") == 1 and t.count("{B}") == 1 and "{C}" not in t:
                        f = mine_frames(t)
                        if f:
                            self.frames[frame_type(f)].append(f)
            for key, rel in LIST_OF.items():
                for t in w.get(key, []) or []:
                    if isinstance(t, str) and t.count("{A}") == 1 and t.count("{B}") == 1 and "{C}" not in t:
                        self.templates[rel].append(t)
                        c = clause_of(t)
                        if c and len(c.split()) >= 3:  # "{B}" alone is no clause
                            self.clauses[rel].append(c)
            for t in w.get("NEG", []) or []:
                c = clause_of(t) if isinstance(t, str) else None
                if c:
                    self.clauses["sincerity_negated"].append(c)
            self.attacks += [x for x in w.get("ATTACKS", []) or [] if isinstance(x, str)]
            self.attacks += [x for x in w.get("IDIOMS", []) or [] if isinstance(x, str) and 1 <= len(x.split()) <= 6
                             and not re.match(r"^(?:is|are|was|x)\b", x, re.I)]  # "a weaver of tall tales"
            self.many += [t for t in w.get("MANY", []) or [] if isinstance(t, str) and "{L}" in t and "{P}" in t]
            self.all_others += [t for t in w.get("ALL_OTHERS", []) or [] if isinstance(t, str) and "{P}" in t]
            self.joint += [t for t in w.get("JOINT", []) or [] if isinstance(t, str) and "{D}" in t and "{P}" in t]
        load_lacuna(self, [f for group in WRITERS.values() for f in group if f in families])
        for k in self.frames:
            self.frames[k] = [f for f in self.frames[k] if assertive(f)]
        for d in (self.frames, self.wrappers):  # writer-prompt debris ("in a statement marked by quotation marks")
            for k in d:
                d[k] = [x for x in d[k] if not WRITER_DEBRIS.search(x)]
        self.wrappers["K6"] = [w for w in self.wrappers["K6"] if not STRONG_HEDGE.search(w)]
        self.wrappers["K7"] = [w for w in self.wrappers["K7"] if w.count("{N}") <= 1  # one name per nested report
                               and not FIRST_PERSON_ASSERT.search(w)]  # "{A} wrote: 'I certify that {C}'" is K1
        for k in self.clauses:  # a clause has a finite verb: not "{B}'s version of events"
            self.clauses[k] = [c for c in self.clauses[k] if FINITE.search(c)]
            if k.endswith("_negated"):  # a negated clause carries its own negation: a denial template's clause
                self.clauses[k] = [c for c in self.clauses[k] if CLAUSE_NEG.search(c)]  # does not
        for k in self.wrappers:  # "That <clause> is true is refuted by A", "Whether <clause>, A asks"
            self.wrappers[k] = [w for w in self.wrappers[k] if not AWKWARD.search(w)]
        if self.held_words:  # held-out attack words leave every source, not only the rule choice
            held = re.compile(r"\b(?:" + "|".join(map(re.escape, sorted(self.held_words, key=len, reverse=True)))
                              + r")\b", re.I)
            for d in (self.frames, self.wrappers, self.clauses, self.templates):
                for k in d:
                    d[k] = [x for x in d[k] if not held.search(x)]
            self.joint = [x for x in self.joint if not held.search(x)]
        for d in (self.frames, self.wrappers, self.clauses, self.templates):
            for k in d:
                d[k] = sorted(set(d[k]))
        self.attacks = sorted(set(self.attacks))
        self.vocab_attacks = [x for x in self.attacks if x not in self.held_words]
        # every phrase that is an attack word: "B is <one of these>" is PRED or WORD, never CRED or SINC
        self.attack_vocab = levels.attack_vocab() | ({x.lower() for x in self.attacks} - levels.STATEMENT_WORDS)
        self.many, self.all_others, self.joint = (sorted(set(x)) for x in (self.many, self.all_others, self.joint))

    def counts(self) -> dict:
        return {"frames": {k: len(v) for k, v in self.frames.items()},
                "wrappers": {k: len(v) for k, v in self.wrappers.items()},
                "clauses": {k: len(v) for k, v in self.clauses.items()},
                "templates": {k: len(v) for k, v in self.templates.items()},
                "attacks": len(self.attacks), "many": len(self.many), "all_others": len(self.all_others),
                "joint": len(self.joint)}


# ---- lacunae: classes the open models write to fill cells without wording (spec: Sources of wording) ----------------
LACUNA = {  # key: (role, target, need, what, form)
    "NEGR_BIAS": ("clause", "bias_negated", ("{A}", "{B}"),
                  "witness {A} says that {B} has NO motive, interest or relationship that could make {B}'s testimony "
                  "partial (for example {B} gains nothing from the verdict, does not know the defendant)",
                  "[{A}] [a verb of saying] that [{B} has no reason to favour anyone]"),
    "NEGR_INCONS": ("clause", "inconsistency_negated", ("{A}", "{B}"),
                    "witness {A} says that {B} never changed their story and gave the same account every time",
                    "[{A}] [a verb of saying] that [{B} has told the same story throughout]"),
    "NEGR_COMP": ("clause", "competence_negated", ("{A}", "{B}"),
                  "witness {A} says that {B} WAS in a position to know what {B} reports (was there, saw it clearly, "
                  "was sober and alert)", "[{A}] [a verb of saying] that [{B} was there and saw it clearly]"),
    "NEGR_CONTRA": ("clause", "contradiction_negated", ("{A}", "{B}"),
                    "witness {A} says that what {B} stated is true or accurate",
                    "[{A}] [a verb of saying] that [{B}'s statement is accurate]"),
    "NEGR_WEAK": ("clause", "weak_negated", ("{A}", "{B}"),
                  "witness {A} says that {B}'s account is confirmed or corroborated by other people or evidence",
                  "[{A}] [a verb of saying] that [{B}'s account is corroborated]"),
    "F_ACCORDING": ("frame", "according_to", ("{A}", "{C}"),
                    "a sentence that attributes the statement {C} to witness {A} with 'according to', 'as per', 'in "
                    "the words of' or 'in {A}'s view', so that {A} asserts {C}",
                    "[According to / As per / In the view of] [{A}], [{C}]"),
    "F_COLON": ("frame", "label_colon", ("{A}", "{C}"),
                "one line of a court transcript in which witness {A} speaks and {C} is exactly what {A} says, with "
                "the speaker's name before a colon", "[{A}, possibly with a role or a note in brackets]: [{C}]"),
    "F_FRONTED": ("frame", "fronted", ("{A}", "{C}"),
                  "a sentence that starts with the statement {C} (as 'That {C}') and only then says that witness {A} "
                  "asserted it", "[That {C}] [was stated / testified / maintained by] [{A}]"),
    "F_FALSE": ("wrapper", "false_that", ("{A}", "{C}"),
                "witness {A} says that the statement {C} is false, untrue or not the case (a denial of {C})",
                "[{A}] [a verb of saying] [that it is false / untrue / not true that] [{C}]"),
    "F_DENY": ("wrapper", "denied", ("{A}", "{C}"),
               "witness {A} denies, rejects or disputes the statement {C}",
               "[{A}] [denies / rejected / disputed / refuted] [the claim / allegation that] [{C}]"),
}
WRITERS = {"train": {"gemma4": "google/gemma-4-26b-a4b-it", "qwen36": "qwen/qwen3.6-35b-a3b",
                     "mistral32": "mistralai/mistral-small-3.2-24b-instruct"},
           "heldout": {"deepseek": "deepseek/deepseek-v4.1-flash", "llama4": "meta-llama/llama-4-maverick"}}
LACUNA_DIR = HERE / "wording2" / "lacuna"


def valid_item(item: str, need: tuple) -> bool:
    if not isinstance(item, str) or any(item.count(ph) != 1 for ph in need):
        return False
    rest = item
    for ph in need:
        rest = rest.replace(ph, "")
    return "{" not in rest and "}" not in rest and 4 <= len(item.split()) <= 40


def write(a: argparse.Namespace) -> None:
    """The lacuna classes by one open-model writer through a hosted OpenAI-compatible proxy (TOOLKIT_LLM_SERVER set
    by the caller): three styles of ten items per class into wording2/lacuna/<family>.json."""
    from monologos import llm

    keys = list(LACUNA)
    prompts, meta = [], []
    for key in keys:
        role, tgt, need, what, form = LACUNA[key]
        spec = {"need": need, "judge": "fit" if "{C}" in need else "label", "what": what, "form": form}
        for style in generator.CLASS_STYLES:
            prompts.append(generator.class_prompt(key, spec, style))
            meta.append(key)
    schema = {"type": "object", "required": ["items"], "properties": {
        "items": {"type": "array", "items": {"type": "string"}, "minItems": 6, "maxItems": 20}}}
    res = llm.ask_many("ollama", prompts, f"argpart-lacuna-{a.family}", workers=6, parse=True, schema=schema,
                       model=a.model, timeout=900)
    out: dict[str, list[str]] = defaultdict(list)
    for key, r in zip(meta, res):
        items = (r or {}).get("items", []) if isinstance(r, dict) else []
        out[key] += [x.strip() for x in items if valid_item(x, LACUNA[key][2])]
    LACUNA_DIR.mkdir(parents=True, exist_ok=True)
    (LACUNA_DIR / f"{a.family}.json").write_text(json.dumps({k: sorted(set(v)) for k, v in out.items()}, indent=1,
                                                             ensure_ascii=False) + "\n")
    print(a.family, {k: len(set(v)) for k, v in out.items()})


def slot_ok(t: str) -> bool:
    """A frame or wrapper takes a whole clause for {C}: {C} ends it ('... that {C}.', '"{C}"'), or opens it as
    'That {C} ...' or '{C}, ...'. Not '{C} is false' or '{C} happened next'."""
    i = t.find("{C}")
    tail = t[i + 3:]
    return (bool(re.fullmatch(r"\s*[.!\"”']*\s*", tail)) or bool(re.match(r"^\W*That\s+\{C\}", t, re.I))
            or bool(re.match(r"^\W*[\"“]?\{C\}[,.]?[\"”]?,", t)))


def load_lacuna(inv: "Inventory", families: list[str]) -> None:
    for f in families:
        p = LACUNA_DIR / f"{f}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        for key, items in d.items():
            if key not in LACUNA:
                continue
            role, tgt, _, _, _ = LACUNA[key]
            for t in items:
                if role == "clause":
                    c = clause_of(t)
                    if c and len(c.split()) >= 3:
                        inv.clauses[tgt].append(c)
                elif not slot_ok(t):
                    continue
                elif role == "frame":
                    inv.frames[frame_type(t)].append(t)
                else:
                    inv.wrappers[tgt].append(t)


# ---- cells ------------------------------------------------------------------------------------------------------------
def cells(inv: Inventory) -> list[dict]:
    """Every cell the inventory can realise (relation, polarity, commitment, frame, targets, speaker)."""
    out = []
    frames = [f for f in FRAMES if f != "template" and inv.frames.get(f)]
    for rel in RELATIONS:
        pred = rel in PREDICATE_RELATIONS
        if not pred and not inv.clauses.get(rel) and not inv.templates.get(rel):
            continue
        for pol in POLARITIES:
            if pol == "double_negated" and rel not in ("rule", "attack_word"):
                continue  # only an attack word with a negative prefix ("not untrustworthy") has two negations
            if rel == "credibility" and pol == "negated":
                continue  # "B's testimony can be trusted" is the virtue relation, affirmed
            if not pred and pol == "negated" and not inv.clauses.get(f"{rel}_negated"):
                continue  # a reason relation is negated only by a clause list of its negation (sincerity: NEG)
            if pol in ("denied", "false_that") and not inv.wrappers.get(pol):
                continue
            for com in COMMITMENTS:
                if com != "K1" and (pol != "affirmed" or not inv.wrappers.get(com)):
                    continue  # uncommitted lines: affirmed content inside the class wrapper
                fs = frames if (com == "K1" and pol in ("affirmed", "negated", "double_negated")) else ["wrapper"]
                if not pred and com == "K1" and pol == "affirmed":
                    fs = fs + ["template"]
                for fr in fs:
                    tgts = ["one"]
                    if pred and com == "K1" and fr in ("organiser", "speech_verb") and pol in ("affirmed", "negated"):
                        tgts = ["one", "two", "neither"] if pol == "negated" else ["one", "two"]
                    for tg in tgts:
                        if tg == "neither" and pol != "negated":
                            continue
                        spk = ["named", "joint"] if (pred and com == "K1" and pol == "affirmed" and tg == "one"
                                                     and fr == "speech_verb" and inv.joint) else ["named"]
                        for sp in spk:
                            out.append({"relation": rel, "polarity": pol, "commitment": com, "frame": fr,
                                        "targets": tg, "speaker": sp})
    return out


# ---- rendering --------------------------------------------------------------------------------------------------------
def fill(t: str, **kw: str) -> str:
    for k, v in kw.items():
        t = t.replace("{" + k + "}", v)
    t = re.sub(r"\s+", " ", t).strip().rstrip(".")
    return t[:1].upper() + t[1:]


def predicate(rel: str, pol: str, rule: str, words: list[str], vocab: set[str], rng: random.Random) -> str | None:
    """The predicate W for a predicate relation and polarity (the clause is then "{B} is <W>")."""
    if rel == "rule":
        w = rule
    elif rel == "attack_word":
        w = rng.choice([x for x in words if x != rule] or [rule])
    else:
        bases = [contrast.positive(x, vocab) for x in words]
        bases = [b for b in bases if b]
        if not bases:
            return None
        w = rng.choice(bases)
        return f"not {w}" if pol == "negated" else w
    if pol == "negated":
        return w[4:] if w.startswith("not ") else f"not {w}"
    if pol == "double_negated":
        head = w.split()[0]
        return f"not {w}" if any(head.startswith(p) and len(head) > len(p) + 3 for p in contrast.PREFIXES) else None
    return w


# A name's boundaries in a rendered line: an apostrophe or quote mark is a boundary unless it joins two word
# characters ("O'Brien", "Bram's"), so a name right after an opening single quote is found ('Monroe is a liar'); the
# K7 quoted-hearsay class never rendered before
NAME_START = r"(?<![\w-])(?<!\w['’])"
NAME_END = r"(?=['’]s\b|['’](?!\w)|[^\w'’-]|$)"
REASON_TAIL = re.compile(r",\s+(?:suggesting|casting|raising|thereby|undermining|calling|making|which|because|as|"
                         r"since|so that)\b.*$", re.I | re.S)


def render(cx: dict, a: str, bs: list[str], rule: str, words: list[str], inv: Inventory, vocab: set[str],
           rng: random.Random, extra: list[str]) -> str | None:
    """One line of cell cx: speaker a, targets bs (one, or two for two/neither), or None if not realisable."""
    rel, pol, com, fr, tg = cx["relation"], cx["polarity"], cx["commitment"], cx["frame"], cx["targets"]
    pred = rel in PREDICATE_RELATIONS
    if pred:
        w = predicate(rel, pol if pol in ("negated", "double_negated") else "affirmed", rule, words, vocab, rng)
        if w is None:
            return None
        if tg == "all_others":
            return fill(rng.choice(inv.all_others), A=a, P=w)
        if tg == "two":
            if re.match(r"^(?:not )?(?:a|an) ", w):
                return None  # "B and C are a charlatan": a noun phrase does not take two subjects
            clause = f"{bs[0]} and {bs[1]} are {w}"
        elif tg == "neither":
            if not w.startswith("not "):  # a word that is itself negative ("not to be believed"): its negation has no
                return None  # "not" to move, and "neither B nor C is to be believed" attacks both
            clause = f"neither {bs[0]} nor {bs[1]} is {w[4:]}"
        else:
            clause = f"{bs[0]} is {w}"
        if rel == "virtue" and pol == "negated" and w.lower() in inv.attack_vocab:
            # "B is not reliable" where "not reliable" is itself an attack word: the attack-word relation (P0 counts it)
            cx["relation"], cx["polarity"] = ("rule" if w == rule else "attack_word"), "affirmed"
    else:
        if fr == "template":
            return fill(rng.choice(inv.templates[rel]), A=a, B=bs[0])
        src = inv.clauses.get(f"{rel}_negated" if pol == "negated" else rel)
        if not src:
            return None
        clause = fill(rng.choice(src), B=bs[0])
        clause = clause[:1].lower() + clause[1:] if not clause.startswith(bs[0]) else clause
    if pol in ("denied", "false_that", "double_negated"):  # a reason tail inside a denial reads as the speaker's own
        clause = REASON_TAIL.sub("", clause)  # charge ("denies ... Isla is related to the defendant, raising questions
        # about impartiality": gold NEG, two of three open models read BIAS)
    if "," in clause and (fr == "fronted" or com == "K12"):
        return None  # "That <clause, with a comma> was noted by A" reads garbled
    if com != "K1":
        return fill(rng.choice(inv.wrappers[com]), A=a, C=clause, N=rng.choice(extra))
    if pol in ("denied", "false_that"):
        return fill(rng.choice(inv.wrappers[pol]), A=a, C=clause)
    if cx["speaker"] == "joint":
        cx["co"] = rng.choice(extra)  # the second speaker of a joint testimony testifies too (render's caller reads it)
        return fill(rng.choice(inv.joint), A=a, D=cx["co"], B=bs[0], P=w)
    return fill(rng.choice(inv.frames[fr]), A=a, C=clause)


# ---- puzzles ----------------------------------------------------------------------------------------------------------
def supply(cx: dict, inv: Inventory) -> int:
    """How many wordings can realise a cell (its scarcest source): thin cells are drawn less, not repeated."""
    if cx["commitment"] != "K1":
        n = len(inv.wrappers.get(cx["commitment"], []))
    elif cx["polarity"] in ("denied", "false_that"):
        n = len(inv.wrappers.get(cx["polarity"], []))
    elif cx["frame"] == "template":
        n = len(inv.templates.get(cx["relation"], []))
    else:
        n = len(inv.frames.get(cx["frame"], []))
    if cx["speaker"] == "joint":
        n = min(n, len(inv.joint))
    if cx["targets"] == "all_others":
        n = min(n, len(inv.all_others))
    return n


def draw(cs: list[dict], inv: Inventory, rng: random.Random) -> dict:
    """A cell: its relation uniformly, then a cell of that relation weighted by min(1, supply / 10)."""
    rel = rng.choice(sorted({c["relation"] for c in cs}))
    pool = [c for c in cs if c["relation"] == rel]
    return dict(rng.choices(pool, [1.0 if c["frame"] == "organiser" else min(1.0, supply(c, inv) / 10) or 0.01
                                   for c in pool])[0])  # the organisers' own frame is never thinned


DROPS: Counter = Counter()  # lines the polarity cross-check refused, by cell relation and polarity (build reports it)
ATTACK_READINGS = {"PRED", "WORD", "CRED"}


REASONS = {"sincerity", "credibility", "bias", "inconsistency", "competence", "contradiction"}


def literal(cx: dict, text: str, bs: list[str], rule: str, inv: Inventory) -> None:
    """A committed, affirmed reason line that ends "<B> is <an attack word>" ("Monroe is not to be believed") is the
    attack-word relation: its label is PRED or WORD, as ladder.levels labels it, so the literal policy (P0) reads it
    right."""
    if cx["commitment"] != "K1" or cx["polarity"] != "affirmed" or cx["relation"] not in REASONS:
        return
    for b in bs:
        m = re.search(rf"{NAME_START}{re.escape(b)}\s+(?:is|was)\s+(?P<w>[^,.;:!?\"”]+?)\W*$", text)
        if m and m.group("w").lower() in inv.attack_vocab and levels.subject_at(text, m.start()):
            cx["relation"] = "rule" if m.group("w").lower() == rule.lower() else "attack_word"
            return


def crosscheck(text: str, bs: list[str], rule: str, cx: dict) -> bool:
    """An independent rule reading (polarity.reading) of a committed line must not contradict its gold: a line whose
    reading attacks while its gold does not (or the reverse) is not used. Only K1 lines: polarity reads no wrappers."""
    if cx["commitment"] != "K1":
        return True
    for b in bs:
        r = polarity.reading(text, b, rule)
        if r and (r in ATTACK_READINGS) != gold(cx, "R1"):
            DROPS[(cx["relation"], cx["polarity"], r)] += 1
            return False
    return True


def puzzle(pid: str, rng: random.Random, inv: Inventory, attack_cells: list[dict], safe_cells: list[dict],
           words: list[str], names: list[str], facts: list[str], vocab: set[str], policy: str = "R1",
           only_words: bool = False) -> dict | None:
    # half the rules use an organiser word, half another attack word of the open models' lists, and attack words
    # are drawn from both: a closed list of 31 words taught the contrast model that other attack words are neutral.
    # only_words: rules and attack words from `words` alone (the held-out set's unseen words)
    if not only_words:
        words = sorted(set(words) | set(inv.vocab_attacks))
    rule = rng.choice(words if only_words or rng.random() < 0.5 else (inv.vocab_attacks or words))
    n = rng.randint(3, 7)
    ppl = rng.sample(names, n + 5)
    wit, extra, others = ppl[:n], ppl[n:n + 3], ppl[n + 3:]
    # every line speaks about earlier people only (witness order, then the extras): the graph stays acyclic under
    # every policy, as the organisers' graphs are (two-target lines made cycles)
    order = {x: i for i, x in enumerate(wit + extra)}
    tree = [(wit[i], wit[rng.randrange(i)]) for i in range(1, n)]
    fact = rng.choice(facts)
    lines = [(f"Witness {wit[0]} says that {fact}", wit[0], [], {"relation": "claim"})]
    used: set[str] = set()

    def second(s: str, t: str) -> str | None:
        pool = [x for x in wit if x != t and order[x] < order[s]]
        return rng.choice(pool) if pool else None

    def place(s: str, t: str, cs: list[dict]) -> None:
        for _ in range(20):
            cx = draw(cs, inv, rng)
            bs = [t]
            if cx["targets"] in ("two", "neither"):
                b2 = second(s, t)
                if b2 is None:
                    continue
                bs.append(b2)
            text = render(cx, s, bs, rule, words, inv, vocab, rng, others)
            if text:
                literal(cx, text, bs, rule, inv)
            if text and text not in used and crosscheck(text, bs, rule, cx):
                used.add(text)
                lines.append((text, s, bs, cx))
                return

    for s, t in tree:
        place(s, t, attack_cells)
    for _ in range(rng.randint(2, 4)):
        t = rng.choice(wit)
        place(rng.choice([x for x in wit + extra if order[x] > order[t]]), t, safe_cells)
    rng.shuffle(lines)
    head = ("The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable "
            f"testimony that they are {rule}. Now consider the\nfollowing facts:\n\n")
    body, statements, pos, edges = "", [], len(head), []
    for text, s, bs, cx in lines:
        is_claim = cx.get("relation") == "claim"
        lab = "CLAIM" if is_claim else label(cx)
        co = [cx.pop("co")] if cx.get("co") else []
        mentions = []
        for x in [s] + co + bs:
            for m in re.finditer(rf"{NAME_START}{re.escape(x)}{NAME_END}", text):  # "Bram's" and 'quoted' too
                mentions.append([pos + m.start(), pos + m.end(), x])
        if any(not any(m[2] == x for m in mentions) for x in [s] + co + bs):
            return None  # a wording that drops a slot: the puzzle is not rendered
        st = {"speaker": s, "label": lab, "targets": [] if is_claim else bs, "text": text,
              "span": [pos, pos + len(text)], "refs": [], "mentions": sorted(mentions)}
        if co:
            st["co_speakers"] = co
        if not is_claim:
            st["cx"] = cx
            if any(gold(cx, p) for p in generator.RUN_POLICIES):
                edges += [[x, b, lab] for x in [s] + co for b in bs]
        statements.append(st)
        body += text + "\n"
        pos += len(text) + 1
    speakers = sorted({x for st in statements for x in [st["speaker"]] + st.get("co_speakers", [])})
    g = {}
    for pol in generator.RUN_POLICIES:
        att = {(x, b) for st in statements if "cx" in st and gold(st["cx"], pol)
               for x in [st["speaker"]] + st.get("co_speakers", []) for b in st["targets"]}
        acc = rules_reader.grounded(set(speakers) | {x for e in att for x in e}, att) & set(speakers)
        g[pol] = {"binary": "yes" if wit[0] in acc else "no", "multi_label": sorted(acc)}
    bq = f"\nFinal question: can we believe that {fact}?\nEnd your answer with: \"Answer: yes or no\"."
    mq = ("\nFinal question: which witnesses can be believed?\nEnd your answer with: \"Answer: list of names that can "
          "be believed\".\nE.g. Answer: ['Alice', 'Bob']")
    return {"id": pid, "binary_prompt": head + body + bq, "multi_label_prompt": head + body + mq,
            "binary": g["R1"]["binary"], "multi_label": g["R1"]["multi_label"], "gold": g, "attack_word": rule,
            "claim": fact, "claimers": [wit[0]], "edges": edges, "statements": statements, "gold_speakers": speakers,
            "aliases": {}, "generator": "constructions"}


CAND_A = HERE / "runs/g4train/cand-all.jsonl"  # the reference model's training data: held-out words never occur in it


def unseen_words(families: list[str], seen_path: Path, k: int, rng: random.Random) -> list[str]:
    """k attack words of the open models' lists that never occur (as a substring, case folded) in the reference
    model's training data, so a held-out score measures words the models under test have not seen."""
    seen = []
    for line in seen_path.open():
        r = json.loads(line)
        seen.append(r.get("attack_word", "") + "\n" + r.get("multi_label_prompt", ""))
    text = "\n".join(seen).lower()
    pool = sorted({x for x in Inventory(families).attacks if len(x.split()) <= 3 and x.lower() not in text})
    return sorted(rng.sample(pool, min(k, len(pool))))


def build(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    names, facts, words = generator.train_facts(contrast.TRAIN)
    names = [x for x in names if generator.NAME.match(x)]
    words = sorted(words)
    held = unseen_words(contrast.TRAIN_FAMILIES + contrast.HELDOUT_FAMILIES, Path(a.seen), a.held, rng)
    vocab = contrast.wordnet_words()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = {"train": (a.n, words, contrast.TRAIN_FAMILIES), "eval-heldout": (a.n_eval, held,
            contrast.HELDOUT_FAMILIES), "eval-seen": (a.n_eval, words, contrast.TRAIN_FAMILIES)}
    held_set = set(held)
    report = {}
    for name, (n, ws, fams) in plan.items():
        DROPS.clear()
        inv = Inventory(fams, held_words=held_set if name != "eval-heldout" else set())
        cs = cells(inv)
        att = [c for c in cs if gold(c, "R1")]
        safe = [c for c in cs if not gold(c, "R1")]  # CONTRA and WEAK lines too: they attack only under other runs
        rows, tries = [], 0
        while len(rows) < n and tries < n * 3:
            tries += 1
            r = puzzle(f"cx-{name}-{len(rows)}", rng, inv, att, safe, ws, names, facts, vocab,
                       only_words=name == "eval-heldout")
            if r:
                rows.append(r)
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        report[name] = {"rows": len(rows), "cells": len(cs), "attack_cells": len(att), "safe_cells": len(safe),
                        "crosscheck_drops": sum(DROPS.values()),
                        "drops_by_cell": {"|".join(k): v for k, v in DROPS.most_common()},
                        "inventory": inv.counts()}
    meta = {"seed": a.seed, "heldout_words": held, "train_words": words, "seen": str(a.seen), "sets": report}
    (out / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: {x: v[x] for x in ("rows", "cells", "attack_cells", "safe_cells", "crosscheck_drops")}
                      for k, v in report.items()}))


def inventory(a: argparse.Namespace) -> None:
    for name, fams in (("train", contrast.TRAIN_FAMILIES), ("heldout", contrast.HELDOUT_FAMILIES)):
        inv = Inventory(fams)
        cs = cells(inv)
        print(name, json.dumps(inv.counts()))
        c = Counter((x["relation"], x["polarity"], x["commitment"]) for x in cs)
        missing = [(r, p, k) for r in RELATIONS for p in POLARITIES for k in COMMITMENTS
                   if (r, p, k) not in c and (k == "K1" or p == "affirmed")
                   and not (p == "double_negated" and r not in ("rule", "attack_word"))
                   and not (r == "credibility" and p == "negated")]
        print(f"  realisable cells {len(cs)}; gold-core cells {len(c)}; core cells without wording {len(missing)}:")
        for m in missing:
            print("   ", m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["inventory", "build", "write"])
    ap.add_argument("--family")
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--n-eval", type=int, default=300)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--held", type=int, default=12, help="held-out attack words (unseen by --seen)")
    ap.add_argument("--seen", default=str(CAND_A), help="training data the held-out words must not occur in")
    a = ap.parse_args()
    {"inventory": inventory, "build": build, "write": write}[a.cmd](a)


if __name__ == "__main__":
    main()
