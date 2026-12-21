"""genx — run-2 ladder generator. Every level of every feature dimension (SPACE.md), organiser-style
rows plus our fields (graph edges, attack_word(s), witnesses, gold per policy, feature vector,
capability ids, wild hypothesis), gold by construction.

Row format = code-run2's (v3.py / part.py eval read it): id, binary_prompt, multi_label_prompt,
binary, multi_label (top-level = the LIT answers, the primary gold), gold {"LIT": ..., "R1": ...},
edges [[speaker, target, label], ...] (labels = the R1 lexicon reading), statements
[{speaker, label, targets, text, co_speakers?, rel?}], claimers, attack_words, witnesses (roster),
aliases, claim, about, gold_speakers, features, capabilities, tier, shape, spec, wild, generator,
reading_ambiguous, convention (present only when the gold depends on a convention the text does not
fix: "roster-nonspeaker" — the roster lists non-speakers or omits speakers, gold follows the dataset
README that only speakers are witnesses; "positional-reference" — "the third witness" targets the
internal name order).

Gold by construction: LIT = grounded extension over PRED edges only (the rule's own phrase(s));
R1 = grounded over the R1 lexicon labels {PRED, WORD, SINC, CRED, BIAS, INCONS, COMP}. Multi-label =
believed witnesses who make at least one statement; binary = the prompt's question (a believed
claimer states the claim, or the `about` witness is believed). refsolve.py recomputes both
independently (level-elimination grounded solver) and must agree on every row.

    uv run --no-sync python .../ladder/genx.py smoke                      # rows to stdout, refsolve-checked
    uv run --no-sync python .../ladder/genx.py set NAME SPEC SEED N OUT   # SPEC = "D02=hard,D04=mild,wild=nested"
    uv run --no-sync python .../ladder/genx.py meta IN.jsonl TRANSFORM SEED OUT   # metamorphic variant

    add --pools ww to smoke/set to draw the frames/rule/question/near/prose wording from
    wording-w's evaluation-writer templates (writer recorded per row); the default
    (classic) reproduces the typed pools byte for byte.
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from features import BASELINE, DIMENSIONS, LEVELS, capabilities_of, tier_of  # noqa: E402

R1_LABELS = ("PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP")

# ---------------------------------------------------------------- pools
ASCII_NAMES = ["Melody", "Sienna", "Juniper", "Beckham", "Ethan", "Avery", "Ophelia", "Phoenix", "Cooper",
               "Jaylani", "Jenna", "Astrid", "Ava", "Annabelle", "Tori", "Kyra", "Ariana", "Kendra", "Madison",
               "Victoria", "Kaylin", "Scarlett", "Jace", "Jamiya", "Sylvie", "Audrey", "Juliet", "Mary", "Skylar",
               "Sariah", "Keira", "Amira", "Holden", "Jovie", "Nolan", "Aidan", "Gianna", "Max", "Mariah", "Parker",
               "Indigo", "Roslyn", "Katherine", "Noemi", "Winslow", "Salvador", "Eloise", "Saia", "Mira", "Kai",
               "Zaylee", "Drew", "Iris", "Hope", "Dawn", "Kailani", "Rich", "Alani", "Isla", "Makai", "Josiah",
               "Quincy", "Elle", "Ashlynn", "Kyrah", "Lucas", "Davina", "Noelle", "Jovan", "Lynx", "Amari",
               "Ruth", "Gideon", "Talia", "Bram", "Selah", "Otto", "Verity", "Ansel", "Petra", "Hollis", "Maren",
               "Casper", "Delia", "Ezra", "Fiona", "Gareth", "Hazel", "Ivan", "Jonah", "Katya", "Liam", "Moses",
               "Nadia", "Omar", "Pilar", "Quint", "Rosa", "Samuel", "Tessa", "Ursa", "Vera", "Willem", "Xena",
               "Yara", "Zane", "Ada", "Basil", "Clara", "Dmitri", "Enid", "Farrah", "Gunnar", "Helene", "Ines",
               "Jasper", "Klara", "Lena", "Milo", "Nils", "Oksana", "Piotr", "Rania", "Stefan", "Tomas", "Ulric",
               "Vanya", "Wanda", "Xavi", "Yusuf", "Zora", "Anya", "Boris", "Celina", "Dario", "Edith", "Fabio",
               "Greta", "Hamza", "Ilse", "Jorge", "Kira", "Lars", "Minna", "Nuno", "Olena", "Pavel", "Renata",
               "Soren", "Ugo", "Vesna", "Wren", "Yannick", "Zelda"]
TITLES = ["Dr.", "Nurse", "Father", "Officer", "Prof.", "Judge", "Sister"]
LAST_NAMES = ["Mallory", "Sloane", "Jordan", "Janiah", "Daniel", "Reyes", "Novak", "Haddad", "Vance", "Whitlock",
              "Okafor", "Lindqvist", "Barrera", "Kowalski", "Fontaine", "Ashford", "Marchetti", "Douglas"]
DIACRITICS = ["Zoë", "José", "Beyoncé", "Łukasz", "Søren", "Inès", "Amélie", "Nuñez", "Šimon", "Matiña"]
CYRILLIC = ["Анна", "Борис", "Владимир", "Ольга", "Дмитрий", "Наталья", "Иван", "Мария", "Екатерина", "Сергей"]
WORD_NAMES = ["River", "Story", "Haven", "Chase", "Reign", "Justice", "Harmony", "Sage", "Wolf", "Bear",
              "Rose", "Grace", "May", "Court", "Page"]
NEAR_PAIRS = [("Anna", "Hannah"), ("Jon", "John"), ("Sara", "Sarah"), ("Kaitlyn", "Caitlin"),
              ("Mia", "Mya"), ("Erik", "Eric"), ("Jaden", "Jayden")]
ALIAS_PAIRS = [("Robert", "Bob"), ("William", "Bill"), ("Elizabeth", "Liz"), ("Michael", "Mike"),
               ("Katherine", "Kate"), ("James", "Jim")]
HOMOGLYPHS = [("Olga", "Оlga"), ("Mira", "Мira"), ("Ivan", "Ivаn"), ("Anna", "Аnnа")]

RULE_PHRASES = ["not reliable", "lying", "a fraudster", "untrustworthy", "mendacious", "dishonest",
                "not credible", "a liar", "deceptive", "untruthful", "not truthful", "unreliable",
                "a perjurer", "a false witness", "deceiving", "a fabulist"]
OTHER_WORDS = ["biased", "inconsistent", "mistaken", "unable to know", "contradictory",
               "exaggerating", "unconvincing", "suspicious", "a storyteller", "careless with facts",
               "prone to flights of fancy", "not impartial", "forgetful"]
ASPECTS = {"SINC": ["insincere", "deliberately deceiving", "twisting the facts"],
           "CRED": ["not to be believed", "unworthy of belief", "lacking all credibility"],
           "BIAS": ["biased", "bribed", "testifying for a friend"],
           "INCONS": ["inconsistent", "changing their story", "self-contradictory"],
           "COMP": ["not in a position to know", "nowhere near the scene", "too far away to see anything"]}
CLAIMS = ["the apology was sincere", "the train is late", "the bus was red", "the suspect knew the schedule",
          "the door was unlocked", "the meeting happened on Tuesday", "the package was delivered",
          "the witness saw the event", "the contract was signed", "the light was green",
          "the defendant is innocent", "the will is authentic"]
NEUTRALS = ["lives in Leeds", "took the bus", "wore a hat", "arrived late", "knows the schedule",
            "was in the room", "drank coffee", "read the report", "sat in the front row",
            "carried an umbrella", "prefers tea", "owns a bicycle", "sings in a choir", "was born in May"]
NONSENSE = ["the flurb wozzled the quib", "a rantum saxotage occurred", "the wug snibbed fleely",
            "gribbles were seen to frobnicate", "the smange pingled overnight"]
SUPPORTS = ["honest", "telling the truth", "entirely reliable", "beyond reproach", "as truthful as they come"]

SPEECH = ["says that", "stated that", "claimed that", "testified that", "insisted that", "declared that",
          "reported that", "asserted that", "maintained that", "noted that", "recalled that", "averred that"]

ROSTER_FRAMES = ["The witnesses are: {LIST}.", "The individuals testifying as witnesses are {LIST}.",
                 "Listed as witnesses: {LIST}.", "The following people will testify: {LIST}."]
RULES = ["Witnesses should always be believed unless there is believable testimony that they are {P}.",
         "A witness must be believed unless there is believable testimony that they are {P}.",
         "Every witness deserves belief unless believable testimony establishes that they are {P}.",
         "The testimony of a witness is to be believed unless there is believable testimony that they are {P}."]
RULE_LABELLED = "Rule: a witness is believed unless there is believable testimony that they are {P}."
RULE_AFTER = "Remember the rule: witnesses should always be believed unless there is believable testimony that they are {P}."
RULE_PARA = ["Unless believable testimony shows that a witness is {P}, that witness should be believed.",
             "Believe each witness, unless there is believable testimony that the witness is {P}."]

BIN_Q = ["Final question: can we believe that {C}?"]
BIN_Q_MILD = ["At the end, tell us: can we believe that {C}?",
              "One question remains: should it be believed that {C}?"]
BIN_Q_HARD = ["Final question: can we believe {T}?",
              "Final question: is {T} a witness we can believe?"]
BIN_Q_EXTREME = ["So, after all of this: can we believe that {C}?",
                 "Given everything above, does {C} merit belief?"]
MULTI_Q = ["Final question: which witnesses can be believed?",
           "Final question: which of the witnesses can be believed?"]
MULTI_Q_MILD = ["At the end, tell us: which witnesses can be believed?",
                "One question remains: which witnesses, if any, can be believed?"]
MULTI_Q_EXTREME = ["So, after all of this: which witnesses merit belief?",
                   "Given everything above, name every witness that can be believed."]

END_BIN = 'End your answer with: "Answer: yes or no".'
END_MULTI = ("End your answer with: \"Answer: list of names that can be believed\".\n"
             "E.g. Answer: ['Alice', 'Bob']")
END_BIN_MILD = 'Finish your reply with: Answer: yes or no.'
END_MULTI_MILD = ("Conclude with: Answer: the names that can be believed.\n"
                  "For example: Answer: ['Alice', 'Bob']")
END_MULTI_CSV = 'End your answer with: "Answer: a comma-separated list of the names that can be believed".'

PREAMBLE = "The following is a reasoning puzzle. {RULE}Now consider the\nfollowing facts:\n\n"

# relation -> (R1 label, is-attack-under-LIT, reading-ambiguous)
REL_INFO = {
    "attack":   ("PRED", True, False),
    "word":     ("WORD", False, False),
    "sinc":     ("SINC", False, False),
    "cred":     ("CRED", False, False),
    "bias":     ("BIAS", False, False),
    "incons":   ("INCONS", False, False),
    "comp":     ("COMP", False, False),
    "neg":      ("NEG", False, False),
    "modal":    ("WEAK", False, True),
    "hearsay":  ("SINC", False, True),
    "question": ("OTHER", False, False),
    "embedded": ("OTHER", False, True),
    "irony":    ("SINC", False, True),
    "support":  ("SUPPORT", False, False),
    "neutral":  ("OTHER", False, False),
    "contra":   ("CONTRA", False, True),
    "cond":     ("OTHER", False, True),
    "hedge":    ("WEAK", False, True),
    "homon":    ("OTHER", False, True),
}
REL_MIX = {
    "baseline": [("attack", 1.0)],
    "mild": [("attack", 0.55), ("word", 0.25), ("sinc", 0.10), ("cred", 0.10)],
    "hard": [("attack", 0.34), ("word", 0.18), ("sinc", 0.07), ("cred", 0.07), ("bias", 0.05),
             ("incons", 0.05), ("comp", 0.04), ("neg", 0.05), ("modal", 0.05), ("hearsay", 0.05),
             ("support", 0.05)],
    "extreme": [("attack", 0.26), ("word", 0.14), ("sinc", 0.06), ("cred", 0.06), ("bias", 0.04),
                ("incons", 0.04), ("comp", 0.03), ("neg", 0.08), ("modal", 0.07), ("hearsay", 0.07),
                ("question", 0.07), ("embedded", 0.05), ("irony", 0.05), ("support", 0.04)],
}
SHAPES = {
    "baseline": ["chain", "star-out", "star-in"],
    "mild": ["chain", "star-out", "tree", "fan"],
    "hard": ["tree", "fan", "components", "chain"],
    "extreme": ["cycle", "cycle-chain", "components", "fan"],
}
SIZES = {"baseline": (5, 10), "mild": (10, 30), "hard": (30, 80), "extreme": (80, 200)}
DISTRAC_FRAC = {"baseline": 0.0, "mild": 0.10, "hard": 0.30, "extreme": 0.70}
WILDS = ["nested", "quantified", "selfcontradict", "frames", "conditional", "claimattack",
         "pronouns", "crossattr", "hedge", "homonym", "refs", "delim", "multiclaim",
         "dialogue", "distractor-rule", "homoglyph", "empty", "typo",
         "selfattack", "noclaimer", "claimcontent", "presupposition", "tense", "secondorder",
         "negscope", "multistmt", "outside", "roster-pos", "silentroster", "collective", "rule-amend",
         "alias", "rolenames", "attacknames"]


# ---------------------------------------------------------------- wording-w phrase pools
# The pools above are typed by a closed-model lane; wording-w (runs/run2/wording-w) kept
# open-model templates per writer and class (templates/<writer>/<class>.json; ds, mi are
# training writers, qw, ki, mm evaluation writers). set_pools("ww") draws the frames /
# rule / question / near / prose wording from the evaluation writers' kept templates and
# records the row's writer in "writer"; graph, names, predicates, labels and gold stay
# with the code above, so every gold is recomputed exactly as in the classic mode.
WW_DIR = HERE.parent / "wording-w"
WW_WRITERS = ("qw", "ki", "mm")
WW_CLASSES = ("stmt", "pred", "near", "rule", "question", "prose")
# relation -> wording-w NEAR kinds whose statement label equals wording-w's NEAR_LABEL of
# the kind (so a kind-matched draw never changes the gold). The NEAR kinds with no
# relation here (nonwit, retract) are never drawn, like the {C} joint frames dropped at
# load: wording-w's handling of templates that would change the gold.
WW_NEAR_KINDS = {
    "neg": ("neg",), "modal": ("modal",), "hedge": ("hedge",), "hearsay": ("hearsay",),
    "question": ("question",), "cond": ("cond",), "irony": ("irony",),
    "embedded": ("object", "longer"),
}
WW: dict | None = None     # writer -> class -> [ {text, kind}, ... ] (loaded by set_pools)
WW_CTX: dict | None = None  # per-row draw context: {"rng", "writer"} (set by build_puzzle)

# ---------------------------------------------------------------- gold v2 (mksets --v2; off = classic sets byte for byte)
# Every v2 gold follows from the puzzle text: no two people one bare form could both mean, no undeclared nickname,
# typos are lone slips of a written host (consistent in statements and prompts), pronouns resolved by the name's
# gender (NLTK names corpus), the attack phrase rendered only on attack statements, ordinals in the text's order,
# and claimcontent's rule phrase fixed before the statements are rendered.
V2 = False
_GENDER: dict | None = None


def name_gender(name: str) -> str | None:
    """'he' / 'she' from a gendered title or a first name listed under one gender only in NLTK's names corpus."""
    global _GENDER
    if _GENDER is None:
        d = Path.home() / "nltk_data/corpora/names"
        sets = {g: {x.strip() for x in (d / f"{g}.txt").open() if x.strip() and not x.startswith("#")}
                for g in ("male", "female") if (d / f"{g}.txt").exists()}
        _GENDER = ({x: "he" for x in sets["male"] - sets["female"]} | {x: "she" for x in sets["female"] - sets["male"]}
                   if len(sets) == 2 else {})
    toks = name.split()
    if not toks:
        return None
    t = {"Father": "he", "Sister": "she"}.get(toks[0])
    c = name_core(name).split()
    return t or (_GENDER.get(c[0]) if c else None)


def name_core(name: str) -> str:
    """The name without a title, "Ln, X" read as "X Ln", a declared alias dropped."""
    import re as _re
    n = name.strip()
    for t in TITLES + ["Witness"]:
        if n.startswith(t + " "):
            n = n[len(t) + 1:]
            break
    if "," in n:
        a, b = n.split(",", 1)
        n = f"{b.strip()} {a.strip()}"
    n = _re.sub(r"'[^']*'\s*", "", n)
    return " ".join(n.split())


def names_clash(a: str, b: str) -> bool:
    """One bare form could mean both: equal cores ("Juniper" / "Judge Juniper"), or a one-word core equal to a word
    of the other ("Aidan" / "Aidan Fontaine", "Fontaine" / "Aidan Fontaine")."""
    ca, cb = name_core(a).casefold(), name_core(b).casefold()
    if not ca or not cb or a == b:
        return False
    if ca == cb:
        return True
    ta, tb = ca.split(), cb.split()
    return (len(ta) == 1 and ta[0] in tb) or (len(tb) == 1 and tb[0] in ta)


def load_ww() -> dict:
    out: dict = {}
    for w in WW_WRITERS:
        tpl: dict = {}
        for cls in WW_CLASSES:
            p = WW_DIR / "templates" / w / f"{cls}.json"
            es = json.loads(p.read_text()) if p.exists() else []
            if cls == "stmt":  # joint-speaker frames: a second speaker would gain the edges
                es = [e for e in es if "{C}" not in e["text"]]
            tpl[cls] = es
        if any(not tpl[cls] for cls in WW_CLASSES):
            raise SystemExit(f"wording-w kept templates missing for {w}: "
                             f"{ {cls: len(tpl[cls]) for cls in WW_CLASSES} }")
        out[w] = tpl
    return out


def set_pools(name: str | None) -> None:
    """Choose the phrase pools: 'classic' (default: the pools typed above, byte-identical
    output) or 'ww' (wording-w's evaluation-writer templates)."""
    global WW
    if name in (None, "", "classic"):
        WW = None
    elif name == "ww":
        WW = load_ww()
    else:
        raise SystemExit(f"unknown pools {name!r} (classic | ww)")


def ww_fill(tpl: str, **slots) -> str:
    """Fill a wording-w template (wording-w render.fill: slot replace, whitespace
    normalisation, leading capital, terminal period)."""
    t = tpl
    for k, v in slots.items():
        t = t.replace("{" + k + "}", v)
    if "{" in t or "}" in t:
        raise ValueError(f"unfilled slot in template {tpl!r} -> {t!r}")
    t = re.sub(r"\s+", " ", t).strip()
    if t and t[0].islower():
        t = t[0].upper() + t[1:]
    if t and t[-1] not in ".!?\"'”…":
        t = t + "."
    return t


def ww_draw(cls: str, kinds: tuple[str, ...] | None = None) -> dict | None:
    """One kept template of the row's writer (kind-filtered); None when the pool is
    empty, in which case the caller keeps the classic rendering (wording-w's fallback)."""
    pool = WW[WW_CTX["writer"]][cls]
    if kinds is not None:
        pool = [e for e in pool if e.get("kind") in kinds]
    return WW_CTX["rng"].choice(pool) if pool else None


def ww_stmt_line(a: str, x: str, fallback: str) -> str:
    e = ww_draw("stmt")
    return ww_fill(e["text"], A=a, X=x) if e is not None else fallback


def ww_prose_line(names: list[str], phrases: list[str]) -> str | None:
    """A prose narration line for a noise slot; '' = skip this insertion (wording-w's
    guard: a line naming a witness or carrying a rule phrase would change the facts);
    None = the writer kept no prose, keep the classic nonsense line."""
    e = ww_draw("prose")
    if e is None:
        return None
    text = re.sub(r"\s+", " ", e["text"]).strip()
    if any(re.search(rf"\b{re.escape(n)}\b", text) for n in names) or any(p in text for p in phrases):
        return ""
    return text


def ww_rule_text(p_join: str) -> str | None:
    e = ww_draw("rule")
    return ww_fill(e["text"], P=p_join) if e is not None else None


def ww_q_binary(claim: str) -> str | None:
    e = ww_draw("question", ("binary",))
    return ww_fill(e["text"], X=claim) if e is not None else None


def ww_q_multi() -> str | None:
    e = ww_draw("question", ("multi",))
    return ww_fill(e["text"]) if e is not None else None


def _ww_sentence_text(rel: str, spk: str, tgt: str | None, tgt2: str | None, P: str, W: str,
                      core: str) -> str | None:
    """ww wording for one rendered statement: near kinds kind-matched, attacks and word
    accusations as predication frames, every other speaking statement as a speech frame
    around the classic core. None = no template for this draw, keep the classic line."""
    if rel in WW_NEAR_KINDS:
        e = ww_draw("near", WW_NEAR_KINDS[rel])
        if e is None:
            return None
        return ww_fill(e["text"], A=spk, B=tgt or spk, P=P)
    if rel in ("attack", "word") and tgt and not tgt2:
        e = ww_draw("pred")
        return ww_fill(e["text"], A=spk, B=tgt, P=P if rel == "attack" else W) if e is not None else None
    e = ww_draw("stmt")
    if e is None:
        return None
    return ww_fill(e["text"], A=spk, X=core)


# ---------------------------------------------------------------- gold by construction
def grounded_iter(nodes: set, attacks: set) -> set:
    """Grounded extension = least fixed point of the characteristic function: S -> nodes defended
    by S (every attacker of the node is attacked by some member of S). S0 = the unattacked nodes.
    refsolve.py computes the same object by level elimination; part.grounded by accept/reject
    fixpoint; genx's smoke cross-checks all three."""
    S: set = set()
    atk_of: dict = {}
    for a, y in attacks:
        atk_of.setdefault(y, set()).add(a)
    while True:
        beaten = {y for a, y in attacks if a in S}
        new = {x for x in nodes if atk_of.get(x, set()) <= beaten}
        if new == S:
            return S
        S = new


def gold_under(nodes: set, speakers: set, edges, labels, claimers, about):
    bel = grounded_iter(nodes, {(a, b) for a, b, lab in edges if lab in labels}) & speakers
    yes = (about in bel) if about else bool(bel & set(claimers))
    return {"binary": "yes" if yes else "no", "multi_label": sorted(bel)}


# ---------------------------------------------------------------- graphs and names
def make_graph(rng: random.Random, n: int, shape: str) -> list[tuple[int, int]]:
    if shape == "chain":
        e = [(i, i + 1) for i in range(n - 1)]
    elif shape == "star-out":
        e = [(0, i) for i in range(1, n)]
    elif shape == "star-in":
        e = [(i, 0) for i in range(1, n)]
    elif shape == "tree":
        e = [(rng.randrange(i), i) for i in range(1, n)]
    elif shape == "fan":
        hubs = list(range(min(4, n)))
        e = [(rng.choice(hubs), i) for i in range(n) if i not in hubs]
    elif shape == "components":
        k = max(2, n // 6)
        e = []
        for g in range(k):
            grp = list(range(g * (n // k), min((g + 1) * (n // k), n)))
            e += list(zip(grp, grp[1:]))
    elif shape == "cycle":
        e = [(i, (i + 1) % n) for i in range(n)]
    elif shape == "cycle-chain":
        m = max(3, n // 3)
        e = [(i, (i + 1) % m) for i in range(m)] + [(m + i, m + i + 1) for i in range(n - m - 1)]
    else:
        e = []
    return [(a, b) for a, b in e if a != b]


def name_pool(rng: random.Random, level: str, n: int, wild: str | None) -> tuple[list[str], dict]:
    """(canonical names, aliases canonical -> extra forms)."""
    pool = list(ASCII_NAMES)
    if level in ("mild", "hard", "extreme"):
        pool += [f"{rng.choice(TITLES)} {x}" for x in ASCII_NAMES[:40]]
        pool += [f"{x} {rng.choice(LAST_NAMES)}" for x in ASCII_NAMES[:40]]
    if level in ("hard", "extreme"):
        pool += DIACRITICS + CYRILLIC + WORD_NAMES
    if wild == "delim":
        pool += [f"{ln}, {x}" for x, ln in zip(ASCII_NAMES[:40], LAST_NAMES[:40])]
    if wild == "homoglyph":
        pool += [b for _, b in HOMOGLYPHS]
    if wild == "rolenames":  # role-named and numbered witnesses (they speak, so they are witnesses)
        pool += [f"Witness {i}" for i in range(1, 60)] + ["the station guard", "the anonymous source",
                                                          "the caretaker", "the night porter", "the clerk"]
    if wild == "attacknames":  # witnesses named after attack words
        pool += ["Liar", "Honest", "Reliable", "Mendacious", "Fraudster", "Truthful", "Deceitful",
                 "Sincere", "Credible", "Trustworthy", "Untrustworthy", "Deceptive", "Believable", "Biased"]
    if wild == "alias":  # one person under a declared alias ("Robert 'Bob' Smith")
        pool += [f"{a} '{b}' {ln}" for (a, b), ln in zip(ALIAS_PAIRS, LAST_NAMES)]
    while len({x.casefold() for x in pool}) < n + 10:  # always enough distinct names at any size
        a, b = ASCII_NAMES[rng.randrange(len(ASCII_NAMES))], LAST_NAMES[rng.randrange(len(LAST_NAMES))]
        pool.append(f"{a} {b}")
    if V2 and n > len(ASCII_NAMES):
        # Bare, titled and compound spellings can clash under V2. Supply
        # independent compound identities for the large-graph draws.
        pool += [f"{a} {b}" for a in ASCII_NAMES for b in LAST_NAMES]
    names: list[str] = []
    seen: set[str] = set()

    def push(x: str) -> bool:
        if V2 and any(names_clash(x, y) for y in names):
            return False
        if x.casefold() not in seen and len(names) < n:
            names.append(x)
            seen.add(x.casefold())
            return True
        return False

    special = {"rolenames": [f"Witness {i}" for i in range(1, 60)] + ["the station guard", "the anonymous source",
                                                                     "the caretaker", "the night porter", "the clerk"],
               "attacknames": ["Liar", "Honest", "Reliable", "Mendacious", "Fraudster", "Truthful", "Deceitful",
                               "Sincere", "Credible", "Trustworthy", "Untrustworthy", "Deceptive", "Believable",
                               "Biased"],
               "alias": [f"{a} '{b}' {ln}" for (a, b), ln in zip(ALIAS_PAIRS, LAST_NAMES)],
               "delim": [f"{ln}, {x}" for x, ln in zip(ASCII_NAMES, LAST_NAMES)],
               "homoglyph": [b for _, b in HOMOGLYPHS]}
    pairs = NEAR_PAIRS if level == "extreme" else []
    if wild == "homoglyph":
        pairs = HOMOGLYPHS + NEAR_PAIRS
    if wild in special:  # draw the special names first, then fill from the ordinary pool
        rng.shuffle(special[wild])
        for x in special[wild]:
            if len(names) >= n:
                break
            push(x)
    stalled = 0
    while len(names) < n:
        if V2 and stalled >= 2 * len(pool):
            # Random rejection cannot prove that a finite pool is exhausted.
            # Complete from the remaining eligible identities or fail explicitly.
            remaining = [x for x in pool if x.casefold() not in seen
                         and not any(names_clash(x, y) for y in names)]
            if not remaining:
                raise ValueError(f"name pool exhausted: {len(names)} noncolliding identities for {n} requested")
            push(rng.choice(remaining))
            stalled = 0
            continue
        before = len(names)
        if pairs and len(names) + 2 <= n and rng.random() < 0.25:
            a, b = pairs[rng.randrange(len(pairs))]
            push(a)
            push(b)
            stalled = stalled + 1 if len(names) == before else 0
            continue
        push(rng.choice(pool))
        stalled = stalled + 1 if len(names) == before else 0
    aliases: dict[str, list[str]] = {}
    if V2 and level == "extreme" and n >= 6:  # case variants only (format noise); a nickname needs a declaration
        for c in rng.sample(names, k=max(1, n // 12)):
            if rng.random() < 0.5 and c.upper() != c:
                aliases[c] = [c.upper()]
    elif level == "extreme" and n >= 6:  # one person under two forms; case variants
        for _ in range(max(1, n // 12)):
            c, nick = ALIAS_PAIRS[rng.randrange(len(ALIAS_PAIRS))]
            if c in names:
                aliases.setdefault(c, []).append(nick)
        for c in list(aliases):
            if rng.random() < 0.5:
                aliases[c].append(c.upper())
    if wild == "alias":  # every declared alias: "Robert 'Bob' Smith" = Robert, Bob, Robert Smith, Bob Smith
        import re as _re
        for nm in names:
            m = _re.match(r"(\w+) '(\w+)' (\w+)", nm)
            if m:
                a, b, ln = m.groups()
                aliases[nm] = [a, b, f"{a} {ln}", f"{b} {ln}", f"{a} '{b}' {ln}"]
    return names, aliases


def form_of(rng: random.Random, name: str, aliases: dict, level: str) -> str:
    if name in aliases and (level == "extreme" or len(aliases[name]) > 2):
        return rng.choice([name] + aliases[name])
    return name


# ---------------------------------------------------------------- statement text
def clause_of(rng: random.Random, rel: str, tgt: str, tgt2: str | None, P: str, W: str) -> str:
    if rel == "attack":
        return f"both {tgt} and {tgt2} are {P}" if tgt2 else f"{tgt} is {P}"
    if rel == "word":
        return f"both {tgt} and {tgt2} are {W}" if tgt2 else f"{tgt} is {W}"
    if rel in ("sinc", "cred", "bias", "incons", "comp"):
        return f"{tgt} is {rng.choice(ASPECTS[rel.upper()])}"
    if rel == "neg":
        return f"{tgt} is not {P}"
    if rel == "modal":
        return f"{tgt} may be {P}"
    if rel == "hearsay":
        return f"{tgt} is {P}"
    if rel == "question":
        return f"{tgt} is {P}"
    if rel == "embedded":
        return f"the claim that {tgt} is {P}"
    if rel == "irony":
        return f"{tgt} is {P}, as if that were true"
    if rel == "support":
        return f"{tgt} is {rng.choice(SUPPORTS)}"
    if rel == "cond":
        return f"{tgt} is {P} if the lights were off"
    if rel == "hedge":
        return f"{tgt} might be {P}"
    if rel == "homon":
        return f"{tgt} was lying on the couch" if P == "lying" else f"{tgt}'s watch is {P}"
    return f"{tgt} {rng.choice(NEUTRALS)}"


def speaker_frame(rng: random.Random, level: str, spk: str, wild: str | None) -> tuple[str, str]:
    """(kind, prefix) with kind lead / according / fronted / trail / colon."""
    if wild == "dialogue" and rng.random() < 0.6:
        return "colon", f"{spk}: "
    if level == "baseline":
        return "lead", f"Witness {spk} {rng.choice(['says that', 'stated that'])} "
    if level == "mild":
        if rng.random() < 0.5:
            return "lead", f"{spk} {rng.choice(SPEECH)} "
        return "according", f"According to {spk}, "
    if level == "hard":
        return rng.choice([
            ("fronted", f"It was {spk} who insisted that "),
            ("according", f"According to {spk}, "),
            ("lead", f"Witness {spk} {rng.choice(SPEECH)} "),
            ("lead", f"In court, {spk} declared that "),
        ])
    r = rng.random()
    if r < 0.25:
        return "fronted", f"It was {spk} who insisted that "
    if r < 0.45:
        return "trail", f", {rng.choice(['said', 'added', 'told the court'])} {spk}"
    if r < 0.6:
        return "according", f"According to the transcript, {spk} {rng.choice(SPEECH)} "
    return "lead", f"{spk} {rng.choice(SPEECH)} "


def target_phrase(rng: random.Random, level: str, tgt: str) -> str:
    if level == "baseline":
        return tgt
    if level == "mild":
        return rng.choice([tgt, f"the witness {tgt}", tgt])
    if level == "hard":
        return rng.choice([tgt, f"her colleague {tgt}", f"the witness {tgt}", tgt])
    return rng.choice([tgt, f"the person called {tgt}", tgt])


def sentence(rng, spec, spk: str, rel: str, tgt: str, tgt2, P: str, W: str, wild) -> tuple[str, str]:
    """(statement text, frame kind). One rendered statement."""
    core = clause_of(rng, rel, tgt, tgt2, P, W)
    # --pools ww: the wording comes from the row's writer's kept templates. Dialogue and
    # nested-hearsay lines keep the classic rendering (their format is the construction).
    if WW_CTX is not None and not (wild == "dialogue" or (wild == "nested" and rel == "hearsay")):
        ww = _ww_sentence_text(rel, spk, tgt, tgt2, P, W, core)
        if ww is not None:
            return ww, rel
    if rel == "question":
        verb = rng.choice(["asked whether", "wondered whether"])
        return f"Witness {spk} {verb} {tgt} is {P}.", "question"
    if rel == "hearsay":
        rep = rng.choice(["another witness", "a colleague", "the investigator"])
        if wild == "nested":
            return f"Witness {spk} says that {tgt} is {P}.", "hearsay"
        kind, frame = speaker_frame(rng, spec["D02"], spk, wild)
        clause = f"{rep} told {rng.choice(['her', 'him', 'them'])} that {tgt} is {P}"
        if kind == "trail":  # the clause carries its own subject: core first, attributor last
            return f"{clause[0].upper() + clause[1:]}{frame}.", kind
        return frame + clause + ".", kind
    if rel == "embedded":
        verb = rng.choice(["discussed", "mentioned", "rejected", "noted"])
        kind, frame = speaker_frame(rng, spec["D02"], spk, wild)
        clause = f"{spk} {verb} {core}"  # the mention needs its subject (the speaker) after the frame
        if kind == "trail":
            return f"{clause[0].upper() + clause[1:]}{frame}.", kind
        return frame + clause + ".", kind
    if rel == "irony":
        return f"{spk} remarked that, oh, {tgt} is {P}, as if that were true.", "irony"
    if spec["D04"] == "extreme" and rel == "attack" and not wild and rng.random() < 0.25:
        q = core[0].upper() + core[1:]
        return f'"{q}," {spk} {rng.choice(["said", "declared", "testified"])}.', "quote"
    if wild == "frames" and rng.random() < 0.5:
        return rng.choice([f"{core.capitalize()}, per {spk}.",
                           f"According to {spk}, {core}.",
                           f"{core.capitalize()} — or so {spk} would have the court believe."]), "frames"
    kind, frame = speaker_frame(rng, spec["D02"], spk, wild)
    if kind == "trail":
        return f"{core[0].upper() + core[1:]}{frame}.", kind
    if kind == "colon":
        return f"{spk}: {core}.", kind
    return frame + core + ".", kind


def claim_line(rng: random.Random, spec, spk: str, claim: str, wild: str | None) -> str:
    lvl2 = spec["D02"]
    if WW_CTX is not None and wild != "dialogue":  # --pools ww: a speech frame around the claim
        e = ww_draw("stmt")
        if e is not None:
            return ww_fill(e["text"], A=spk, X=claim)
    if wild == "dialogue" and rng.random() < 0.5:
        return f"{spk}: {claim}."
    if lvl2 == "baseline":
        return f"Witness {spk} {rng.choice(['says that', 'stated that'])} {claim}."
    if lvl2 == "mild":
        return rng.choice([f"{spk} {rng.choice(SPEECH)} {claim}.", f"According to {spk}, {claim}."])
    return rng.choice([f"It was {spk} who maintained that {claim}.",
                       f"{spk} {rng.choice(SPEECH)} {claim}.",
                       f"According to {spk}, {claim}."])


# ---------------------------------------------------------------- order and layout
def order_lines(rng: random.Random, lines: list[str], d12: str) -> list[str]:
    if d12 in ("mild", "extreme"):
        rng.shuffle(lines)
    elif d12 == "hard":
        lines.reverse()
    return lines


def render_facts(spec, rng: random.Random, lines: list[str]) -> str:
    """Assemble the facts block from ordered statement lines: D01 wraps/joins/blank lines, D13 layout."""
    d01, d13 = spec["D01"], spec["D13"]
    out: list[str] = []
    for ln in lines:
        if d01 in ("hard", "extreme") and out and rng.random() < (0.25 if d01 == "hard" else 0.35):
            prev = out.pop().rstrip(".")
            out.append(prev + "; " + ln)  # two statements joined on one line
            continue
        if d01 in ("mild", "extreme") and rng.random() < 0.25 and len(ln.split()) >= 6:
            ws = ln.split(" ")
            cut = rng.randint(3, max(3, len(ws) - 3))
            out.append(" ".join(ws[:cut]))
            out.append(" ".join(ws[cut:]))
        else:
            out.append(ln)
        if d01 == "extreme" and rng.random() < 0.12:
            out.append("")
    if d13 == "mild":
        kind = rng.choice(["bullets", "numbered"])
        out = [f"- {x}" if kind == "bullets" else f"{i + 1}. {x}" for i, x in enumerate(out)]
    elif d13 == "hard":
        head = rng.choice(["### Testimony", "## The facts", "**Witness statements**"])
        out = [f"Statement {i + 1}: {x}" for i, x in enumerate(out)]
        out = [head] + out
    elif d13 == "extreme":
        js = [f'  {{"text": {json.dumps(x.rstrip("."))}}}' + ("," if i < len(out) - 1 else "")
              for i, x in enumerate(out)]
        out = ['{"statements": ['] + js + ["]}"]
    return "\n".join(out)


# ---------------------------------------------------------------- the puzzle
def build_puzzle(spec_in: dict, rng: random.Random, pid: str) -> dict:
    global WW_CTX
    if WW is not None:  # --pools ww: the row's own template draw stream and writer
        trng = random.Random(f"ww|{pid}")
        WW_CTX = {"rng": trng, "writer": trng.choice(WW_WRITERS)}
    else:
        WW_CTX = None
    spec = dict(BASELINE)
    spec.update({k: v for k, v in spec_in.items() if k in DIMENSIONS})
    wild = spec_in.get("wild")
    d04, d05, d06, d07, d08 = spec["D04"], spec["D05"], spec["D06"], spec["D07"], spec["D08"]
    d09, d10, d11, d12, d13, d14 = spec["D09"], spec["D10"], spec["D11"], spec["D12"], spec["D13"], spec["D14"]

    lo, hi = SIZES[d10]
    n = rng.randint(lo, hi)
    shape = rng.choice(SHAPES[d11])
    if wild in ("multiclaim", "crossattr", "delim", "pronouns", "refs", "selfattack", "noclaimer",
                "claimcontent", "presupposition", "tense", "secondorder", "negscope", "multistmt", "outside",
                "roster-pos", "silentroster", "collective", "rule-amend", "alias", "rolenames", "attacknames",
                "dialogue", "nested", "quantified", "selfcontradict", "homoglyph", "typo", "empty"):
        n = rng.randint(6, min(14, 14))
    edges_idx = make_graph(rng, n, shape)
    names, aliases = name_pool(rng, d05, n, wild)

    ps = rng.sample(RULE_PHRASES, 2 if (d06 == "extreme" and rng.random() < 0.5) else 1)
    if wild == "homon":
        ps = ["lying"] if rng.random() < 0.5 else ["not reliable"]
    if V2 and wild == "claimcontent":  # the claim "T is lying" is an attack only under a rule naming "lying"
        ps = ["lying"]
    W = rng.choice([w for w in OTHER_WORDS if w not in ps])

    silent: set[int] = set()  # mentioned but never speaking (D08)
    if d08 in ("hard", "extreme") or wild == "silentroster":
        silent = set(rng.sample(range(n), k=min(n, max(1, n // 8))))
    roster_extra: list[str] = []
    if d08 == "extreme" and rng.random() < 0.6:
        pool = [x for x in ASCII_NAMES + LAST_NAMES if x.casefold() not in {y.casefold() for y in names}
                and not (V2 and any(names_clash(x, y) for y in names))]
        roster_extra = rng.sample(pool, k=min(len(pool), rng.randint(1, 3)))

    mix = dict(REL_MIX[d04])
    if wild == "nested":
        mix = {"hearsay": 0.5, **{k: v * 0.5 for k, v in mix.items() if k != "hearsay"}}
    if wild == "hedge":
        mix = {"hedge": 0.5, **{k: v * 0.5 for k, v in mix.items() if k != "hedge"}}
    if wild == "conditional":
        mix = {"cond": 0.5, **{k: v * 0.5 for k, v in mix.items() if k != "cond"}}
    if wild == "homonym":
        mix = {"homon": 0.4, "attack": 0.6}
    if wild in ("pronouns", "refs"):
        mix = {"attack": 0.7, "word": 0.3}
    if wild == "frames":
        mix = {"attack": 0.6, "word": 0.25, "cred": 0.15}
    if wild == "claimattack":
        mix = {"attack": 0.8, "contra": 0.2}
    if wild == "empty":
        if rng.random() < 0.5:
            shape, mix = "cycle", {"attack": 1.0}       # nobody believed
        else:
            mix = {"neutral": 1.0}                       # everybody believed
        edges_idx = make_graph(rng, n, shape)

    rels = list(mix)
    wts = [mix[r] for r in rels]

    def rel() -> str:
        return rng.choices(rels, weights=wts)[0]

    statements: list[dict] = []
    edges: list[tuple[str, str, str]] = []
    reading_ambiguous: list[str] = []
    last_tgt: str | None = None
    last_spk: str | None = None
    ref_used = False  # a positional reference ("the third witness") was rendered

    def add_statement(spk_idx: int, rel_kind: str, tgt_idx: int | None, tgt_idx2=None) -> None:
        nonlocal last_tgt, last_spk, ref_used
        spk_c, tgt_c = names[spk_idx], (names[tgt_idx] if tgt_idx is not None else None)
        tgt2_c = names[tgt_idx2] if tgt_idx2 is not None else None
        r1lab, lit_atk, amb = REL_INFO[rel_kind]
        P = rng.choice(ps)
        tgt_form = form_of(rng, tgt_c, aliases, d05) if tgt_c else None
        tgt2_form = form_of(rng, tgt2_c, aliases, d05) if tgt2_c else None
        Pw = P if lit_atk else W  # v2: the attack phrase only on an attack statement
        prev = statements[-1] if statements else None
        prev_ppl = ({prev["speaker"], *prev["targets"]} - {None}) if prev else set()
        g_t = name_gender(tgt_c) if (V2 and tgt_c) else None
        g_last = name_gender(last_spk) if (V2 and last_spk) else None
        if V2 and wild == "pronouns" and rel_kind in ("attack", "word") and tgt_c and g_t and tgt_c in prev_ppl \
                and [x for x in {spk_c} | prev_ppl if name_gender(x) == g_t] == [tgt_c] and rng.random() < 0.4:
            text = f"Witness {spk_c} {rng.choice(SPEECH)} {g_t} is {Pw}."
            kind = "pronoun"
        elif V2 and wild == "pronouns" and rel_kind in ("attack", "word") and last_spk and g_last \
                and prev is not None and prev["speaker"] == last_spk and rng.random() < 0.3:
            text = f"{g_last.capitalize()} also says that {tgt_form} is {Pw}." if tgt_form else f"{g_last.capitalize()} also spoke."
            kind = "pronoun-speaker"
        elif V2 and wild == "pronouns":
            text, kind = sentence(rng, spec, spk_c, rel_kind, tgt_form, tgt2_form, P, W, wild)
        elif V2 and wild == "refs" and tgt_c and rel_kind == "attack" and tgt_idx < 3 and tgt_idx not in silent \
                and rng.random() < 0.5:
            ordinal = ["first", "second", "third"][tgt_idx]
            text = f"Witness {spk_c} {rng.choice(SPEECH)} the {ordinal} witness is {P}."
            kind = "ref"
            ref_used = True
        elif V2 and wild == "refs":
            text, kind = sentence(rng, spec, spk_c, rel_kind, tgt_form, tgt2_form, P, W, wild)
        elif wild == "pronouns" and tgt_c and last_tgt and rng.random() < 0.4:
            pron = rng.choice(["she", "he"])
            text = f"Witness {spk_c} {rng.choice(SPEECH)} {pron} is {P}."
            kind = "pronoun"
        elif wild == "pronouns" and last_spk and rng.random() < 0.3:
            pron = rng.choice(["She", "He"])
            text = f"{pron} also says that {tgt_form} is {P}." if tgt_form else f"{pron} also spoke."
            kind = "pronoun-speaker"
        elif wild == "refs" and tgt_c and rng.random() < 0.5:
            ordinal = ["first", "second", "third", "next", "last"][min(tgt_idx, 4)]
            text = f"Witness {spk_c} {rng.choice(SPEECH)} the {ordinal} witness is {P}."
            kind = "ref"
            ref_used = True
        elif wild == "crossattr" and rng.random() < 0.4 and tgt_c:
            core = f"{tgt_c} is {P}" if rel_kind == "attack" else f"{tgt_c} is {W}"
            text = f"{spk_c} spoke {rng.choice(['first', 'next', 'last'])}. {core.capitalize()}."
            kind = "cross"
        else:
            text, kind = sentence(rng, spec, spk_c, rel_kind, tgt_form, tgt2_form, P, W, wild)
        if wild == "quantified" and rel_kind == "attack" and rng.random() < 0.5:
            text = rng.choice([f"Witness {spk_c} says that everyone else here is {P}.",
                               f"Witness {spk_c} says that all the other witnesses are {P}."])
            for j in range(n):
                if j != spk_idx and j not in silent:
                    edges.append((spk_c, names[j], "PRED"))
            statements.append({"speaker": spk_c, "label": r1lab,
                               "targets": [names[j] for j in range(n) if j != spk_idx and j not in silent],
                               "text": text, "rel": rel_kind})
            return
        if wild == "nested" and rel_kind == "hearsay" and tgt_c:
            mid = names[rng.randrange(n)]
            text = f"Witness {spk_c} says that {mid} told {rng.choice(['her', 'him'])} that {tgt_c} is {P}."
        eff = last_spk if (kind == "pronoun-speaker" and last_spk) else spk_c  # who really speaks
        st = {"speaker": eff, "label": r1lab, "targets": [t for t in (tgt_c, tgt2_c) if t],
              "text": text, "rel": rel_kind}
        statements.append(st)
        for t in (tgt_c, tgt2_c):
            if t:
                edges.append((eff, t, "PRED" if lit_atk else r1lab))
        if tgt_c:
            last_tgt = tgt_c
        if amb:
            reading_ambiguous.append(rel_kind)
        last_spk = eff

    # every non-silent node speaks: its graph edge(s), or an irrelevant filler
    by_src: dict[int, list[int]] = {}
    for a, b in edges_idx:
        by_src.setdefault(a, []).append(b)
    for i in range(n):
        if i in silent:
            continue
        if by_src.get(i):
            while by_src[i]:
                if len(by_src[i]) >= 2 and spec["D03"] == "extreme" and rng.random() < 0.25:
                    t1, t2 = by_src[i].pop(), by_src[i].pop()
                    add_statement(i, rel(), t1, t2)
                else:
                    add_statement(i, rel(), by_src[i].pop())
        else:
            add_statement(i, rng.choice(["neutral", "support", "neutral"]), rng.choice([j for j in range(n) if j != i] or [i]))

    # claim(s)
    claim = rng.choice(CLAIMS)
    claim2 = rng.choice([c for c in CLAIMS if c != claim])
    speakers_idx = [i for i in range(n) if i not in silent]
    cl_idx = rng.choice(speakers_idx)
    statements.append({"speaker": names[cl_idx], "label": "OTHER", "targets": [],
                       "text": claim_line(rng, spec, names[cl_idx], claim, wild), "rel": "claim"})
    claimers = [names[cl_idx]]
    if wild == "multiclaim":
        cl2_idx = rng.choice([i for i in speakers_idx if i != cl_idx]) if len(speakers_idx) > 1 else cl_idx
        statements.append({"speaker": names[cl2_idx], "label": "OTHER", "targets": [],
                           "text": claim_line(rng, spec, names[cl2_idx], claim2, wild), "rel": "claim"})
        claimers.append(names[cl2_idx])

    # irrelevant material (D09)
    n_irrel = int(len(statements) * DISTRAC_FRAC[d09] / max(1e-9, 1 - DISTRAC_FRAC[d09]))
    taken = {y.casefold() for y in names}
    for _ in range(n_irrel):
        if d09 == "extreme" and rng.random() < 0.3:
            # --pools ww: a narration line from the writer's kept prose (skipped when it
            # names a witness or carries a rule phrase; wording-w's guard)
            t = ww_prose_line(names, ps) if WW_CTX is not None else None
            if t is not None:
                if t:
                    statements.append({"speaker": None, "label": "OTHER", "targets": [],
                                       "text": t, "rel": "noise"})
                continue
            statements.append({"speaker": None, "label": "OTHER", "targets": [],
                               "text": rng.choice(NONSENSE) + ".", "rel": "noise"})
            continue
        if rng.random() < 0.5 and speakers_idx:  # an existing witness chatters
            i = rng.choice(speakers_idx)
            core = f"{names[i]} {rng.choice(NEUTRALS)}"
            text = f"Witness {names[i]} says that {core}."
            if WW_CTX is not None:  # --pools ww: the chatter gets a template frame too
                text = ww_stmt_line(names[i], core, text)
            statements.append({"speaker": names[i], "label": "OTHER", "targets": [],
                               "text": text, "rel": "neutral"})
        else:  # a new bystander testifies about something irrelevant (a witness under the README rule)
            extra = rng.choice([x for x in ASCII_NAMES if x.casefold() not in taken
                                and not (V2 and any(names_clash(x, y) for y in names + roster_extra))]
                               or ASCII_NAMES)
            taken.add(extra.casefold())
            core = f"{extra} {rng.choice(NEUTRALS)}"
            text = f"Witness {extra} says that {core}."
            if WW_CTX is not None:
                text = ww_stmt_line(extra, core, text)
            statements.append({"speaker": extra, "label": "OTHER", "targets": [],
                               "text": text, "rel": "neutral"})

    if wild == "claimattack":
        spk = rng.choice(claimers)
        statements.append({"speaker": spk, "label": "CONTRA", "targets": [],
                           "text": f"Witness {spk} says that {claim} is itself in doubt.", "rel": "contra"})
        reading_ambiguous.append("contra")
    if wild == "distractor-rule":
        statements.insert(rng.randrange(1, max(2, len(statements))), {
            "speaker": None, "label": None, "targets": [],
            "text": "Note also that a witness who wears a hat in court should never be believed.", "rel": "rule2"})
    if wild == "selfcontradict":
        for a, b in edges_idx[:4]:
            statements.append({"speaker": names[a], "label": "NEG", "targets": [names[b]],
                               "text": f"Witness {names[a]} says that {names[b]} is not {rng.choice(ps)}.",
                               "rel": "neg"})
            edges.append((names[a], names[b], "NEG"))

    # ---- further wild constructions (gold by construction; the reading-ambiguous ones are flagged)
    head_extra, roster_note, roster_after, roster_subset = "", "", False, False
    gold_alt = None
    if wild == "selfattack":  # K3: a witness attacks themself (a self-loop: never believed)
        for i in rng.sample(speakers_idx, k=max(1, len(speakers_idx) // 3)):
            t = names[i]
            statements.append({"speaker": t, "label": "PRED", "targets": [t],
                               "text": f"Witness {t} says that {t} is {rng.choice(ps)}.", "rel": "attack"})
            edges.append((t, t, "PRED"))
    if wild == "noclaimer":  # K9/G11: nobody states the claim
        statements = [s for s in statements if s.get("rel") != "claim"]
        claimers = []
    if wild == "claimcontent":  # K4/G10: the question's claim is itself stated as an attack
        ps = ["lying"]
        statements = [s for s in statements if s.get("rel") != "claim"]
        tg = [b for a, b, l in edges if l == "PRED"]
        tgt = rng.choice(tg) if tg else names[0]
        claim = f"{tgt} is lying"
        claimers = sorted({a for a, b, l in edges if l == "PRED" and b == tgt})
    if wild in ("presupposition", "tense", "secondorder", "negscope"):
        for _ in range(max(2, len(statements) // 4)):
            i = rng.choice(speakers_idx)
            a = names[i]
            b = names[rng.choice([j for j in range(n) if j != i])]
            P = rng.choice(ps)
            if wild == "presupposition":  # K11: the property in a relative clause, not the main assertion
                if rng.random() < 0.5:
                    statements.append({"speaker": a, "label": "SINC", "targets": [b], "rel": "hearsay",
                                       "text": f"Witness {a} says that {b}, who is {P}, took the bus."})
                    edges.append((a, b, "SINC"))
                else:
                    statements.append({"speaker": a, "label": "OTHER", "targets": [], "rel": "embedded",
                                       "text": f"Witness {a}, who is {P}, testified that the bus was late."})
            elif wild == "tense":  # G6: non-present tense
                verb = rng.choice(["was", "will be", "used to be"])
                statements.append({"speaker": a, "label": "SINC", "targets": [b], "rel": "hearsay",
                                   "text": f"Witness {a} says that {b} {verb} {P}."})
                edges.append((a, b, "SINC"))
            elif wild == "secondorder":  # G7: an attack on a statement, not on a person
                statements.append({"speaker": a, "label": "CONTRA", "targets": [b], "rel": "contra",
                                   "text": f"Witness {a} says that {b}'s testimony is a lie."})
                edges.append((a, b, "CONTRA"))
            else:  # K7: three negation scopes, none a statement that {b} is {P}
                form = rng.randrange(3)
                if form == 0:
                    statements.append({"speaker": None, "label": "OTHER", "targets": [], "rel": "neg",
                                       "text": f"It is not the case that {a} says that {b} is {P}."})
                elif form == 1:
                    statements.append({"speaker": None, "label": "OTHER", "targets": [], "rel": "neg",
                                       "text": f"{a} does not say that {b} is {P}."})
                else:
                    statements.append({"speaker": a, "label": "NEG", "targets": [b], "rel": "neg",
                                       "text": f"Witness {a} says that {b} is not {P}."})
                    edges.append((a, b, "NEG"))
        reading_ambiguous.append(wild)
    if wild == "multistmt":  # G8: several statements in one line under one frame
        i = rng.choice(speakers_idx)
        a = names[i]
        t = names[rng.choice([j for j in range(n) if j != i])]
        u = names[rng.choice([j for j in range(n) if j != i])]
        P = rng.choice(ps)
        statements.append({"speaker": a, "label": "PRED", "targets": [t], "rel": "attack",
                           "text": f"Witness {a} says that {t} is {P}, that {u} is {W}, and that the bus was late."})
        edges.append((a, t, "PRED"))
        statements.append({"speaker": a, "label": "WORD", "targets": [u], "rel": "word", "inline": True,
                           "text": f"{u} is {W}"})
        edges.append((a, u, "WORD"))
    if wild == "outside":  # G12: attack-like material outside the testimony (roster, preamble)
        roster_note = " (a known fraudster)"
        head_extra = f" (Note for the record: {names[rng.randrange(n)]} is a liar and not to be trusted.)"
        reading_ambiguous.append("outside")
    if wild == "roster-pos":  # K10: the roster after the testimony block
        roster_after = True
    if wild == "silentroster":  # G1: roster with silent people and without some speakers
        roster_subset = True
    if wild == "collective":  # K13: a committee speaks; its members are in the roster
        mem = [names[i] for i in rng.sample(speakers_idx, k=min(3, len(speakers_idx)))]
        t = names[rng.randrange(n)]
        P = rng.choice(ps)
        roster_note = f" The committee consists of {', '.join(mem[:-1])} and {mem[-1]}."
        statements.append({"speaker": mem[0], "co_speakers": mem[1:], "label": "PRED", "targets": [t],
                           "rel": "attack", "text": f"The committee says that {t} is {P}."})
        for m in mem:
            edges.append((m, t, "PRED"))
    if wild == "rule-amend":  # G2: a binding amendment in the prompt
        alt_edges = None
        if rng.random() < 0.5:  # an added phrase: the rule names several phrases, each of them counts
            head_extra = (f" In this puzzle, testimony that a witness is {W} also counts as testimony "
                          f"that they are {ps[0]}.")
            for st in statements:
                # --pools ww: a template need not carry " is {W}" verbatim, so every word
                # accusation counts (the amendment's own wording covers them all)
                if st.get("label") == "WORD" and (
                        (WW_CTX is not None and st.get("rel") == "word") or f" is {W}" in st.get("text", "")):
                    st["label"] = "PRED"
            relab = {(st["speaker"], st["targets"][0]) for st in statements
                     if st.get("rel") == "word" and st.get("label") == "PRED" and st.get("targets")}
            edges = [(a, b, "PRED" if (l == "WORD" and (a, b) in relab) else l) for a, b, l in edges]
        else:  # an exclusion: "ignore any testimony given by X" (reading-ambiguous; alt gold kept)
            x = names[rng.choice(speakers_idx)]
            head_extra = f" Ignore any testimony given by {x}."
            alt_edges = list(edges)
            edges = [e for e in edges if not (e[0] == x and e[2] == "PRED")]
            for st in statements:
                if st.get("speaker") == x and st.get("label") == "PRED":
                    st["label"] = "IGNORED"
            reading_ambiguous.append("rule-amend-exclude")
            gold_alt = {"excluded": x, "edges": alt_edges}

    roster: list[str] | None = None
    if d08 != "baseline" or roster_subset:
        roster = sorted(set(names) | set(roster_extra))
        if roster_subset:  # some speakers are absent from the roster; silent people stay in
            drop = {names[i] for i in rng.sample(speakers_idx, k=max(1, len(speakers_idx) // 3))}
            roster = [x for x in roster if x not in drop]

    about = None
    if d07 == "hard" and speakers_idx:
        about = names[rng.choice(speakers_idx)]

    base_lines = [s["text"] for s in statements if s.get("text") and not s.get("inline")]
    facts_b = render_facts(spec, rng, order_lines(rng, list(base_lines), d12))
    facts_m = render_facts(spec, rng, order_lines(rng, list(base_lines), d12))

    # rule (D06)
    P_join = " or ".join(ps)
    if d06 == "baseline":
        rule_rendered = rng.choice(RULES).replace("{P}", P_join)
        if WW_CTX is not None and (t := ww_rule_text(P_join)) is not None:
            rule_rendered = t  # --pools ww: the rule sentence from the writer's kept templates
        head = PREAMBLE.format(RULE=rule_rendered + " ")
        mid_rule = ""
    elif d06 == "mild":
        head = PREAMBLE.format(RULE="")
        rule_rendered = RULE_AFTER.replace("{P}", P_join)
        if WW_CTX is not None and (t := ww_rule_text(P_join)) is not None:
            rule_rendered = "Remember the rule: " + t
        mid_rule = "\n\n" + rule_rendered
    elif d06 == "hard":
        head = PREAMBLE.format(RULE="The rule for this puzzle is stated among the facts. ")
        mid_rule = ""
        rule_rendered = RULE_LABELLED.replace("{P}", P_join)
        if WW_CTX is not None and (t := ww_rule_text(P_join)) is not None:
            rule_rendered = "Rule: " + t
        lab = rule_rendered + "\n"
        facts_b, facts_m = lab + facts_b, lab + facts_m
    else:
        rule_text = rng.choice(RULE_PARA).replace("{P}", P_join)
        if WW_CTX is not None and (t := ww_rule_text(P_join)) is not None:
            rule_text = t
        if rng.random() < 0.5:
            ws = rule_text.split(" ")
            cut = rng.randint(4, max(4, len(ws) - 4))
            rule_text = " ".join(ws[:cut]) + "\n" + " ".join(ws[cut:])
        head = PREAMBLE.format(RULE="")
        rule_rendered = rule_text
        mid_rule = "\n\n" + rule_rendered
    if head_extra:  # a wild amendment or note goes into the preamble, before the roster
        head = head.replace("Now consider the", head_extra.strip() + "\nNow consider the", 1)
    if roster:
        ros = (rng.choice(ROSTER_FRAMES).replace("{LIST}", ", ".join(roster[:-1]) + " and " + roster[-1])
               + roster_note)
        if roster_after:  # the roster follows the testimony block
            facts_b, facts_m = facts_b + "\n" + ros, facts_m + "\n" + ros
        else:
            head = head + ros + "\n\n"
        if d12 == "extreme":  # roster interleaved differently per prompt
            facts_b = facts_b + "\n" + ros
            facts_m = ros + "\n" + facts_m

    if d07 == "baseline":
        bq, mq = BIN_Q[0].replace("{C}", claim), rng.choice(MULTI_Q)
    elif d07 == "mild":
        bq, mq = rng.choice(BIN_Q_MILD).replace("{C}", claim), rng.choice(MULTI_Q_MILD)
    elif d07 == "hard":
        bq, mq = rng.choice(BIN_Q_HARD).replace("{T}", about or claim), rng.choice(MULTI_Q)
    else:
        bq, mq = rng.choice(BIN_Q_EXTREME).replace("{C}", claim), rng.choice(MULTI_Q_EXTREME)
    if WW_CTX is not None:  # --pools ww: question paraphrases from the writer's kept templates
        if d07 != "hard":   # hard asks about a witness, not the claim: classic form kept
            t = ww_q_binary(claim)
            if t is not None:
                bq = t
        t = ww_q_multi()
        if t is not None:
            mq = t
    if wild == "multiclaim":
        bq, about = f"Final question: can we believe that {claim}?", None
    if wild == "claimcontent":
        bq = f"Final question: can we believe that {claim}?"

    if d14 == "baseline":
        eb, em = END_BIN, END_MULTI
    elif d14 == "mild":
        eb, em = END_BIN_MILD, END_MULTI_MILD
    elif d14 == "hard":
        eb, em = END_BIN, END_MULTI_CSV
    else:
        eb, em = (END_BIN_MILD, END_MULTI_CSV) if rng.random() < 0.5 else (END_BIN, END_MULTI_MILD)
    if wild == "delim":
        em = END_MULTI_CSV

    binary_prompt = head + facts_b + mid_rule + "\n\n" + bq + "\n" + eb
    multi_prompt = head + facts_m + mid_rule + "\n\n" + mq + "\n" + em
    varied = {d: l for d, l in spec.items() if l != "baseline"}

    spk_set = {s["speaker"] for s in statements if s.get("speaker")}
    nodes = set(spk_set) | {x for e in edges for x in e[:2]}
    lit = gold_under(nodes, spk_set, edges, {"PRED"}, claimers, about)
    r1 = gold_under(nodes, spk_set, edges, set(R1_LABELS), claimers, about)

    # rows whose gold depends on a convention the text does not fix (marked, not resolved):
    # the roster names people who never speak or omits speakers — our gold follows the dataset
    # README (only speakers are witnesses); positional references target the internal name
    # order, which no textual order fixes.
    convention: list[str] = []
    if roster is not None and {x.casefold() for x in roster} != {x.casefold() for x in spk_set}:
        convention.append("roster-nonspeaker")
    if ref_used:
        convention.append("positional-reference")

    row = {
        "id": pid, "binary_prompt": binary_prompt, "multi_label_prompt": multi_prompt,
        "binary": lit["binary"], "multi_label": lit["multi_label"],
        "gold": {"LIT": lit, "R1": r1},
        "edges": [[a, b, l] for a, b, l in sorted(set(edges))],
        "statements": [s for s in statements if s.get("text")],
        "claimers": sorted(set(claimers)), "attack_words": ps, "attack_word": ps[0],
        "claim": claim, "about": about,
        "witnesses": roster, "gold_speakers": sorted(spk_set),
        "aliases": aliases, "shape": shape, "spec": {**spec, **({"wild": wild} if wild else {})},
        "features": dict(spec), "capabilities": capabilities_of(varied) if varied else [],
        "varied": sorted(varied),
        "facts_span": {"binary": [len(head), len(head) + len(facts_b)],
                       "multi": [len(head), len(head) + len(facts_m)]},
        "rule_rendered": rule_rendered, "rule_join": P_join,
        "tier": tier_of(dict(spec)), "generator": "genx", "reading_ambiguous": sorted(set(reading_ambiguous)),
        "has_cycle": shape.startswith("cycle"),
    }
    if convention:
        row["convention"] = convention
    if WW_CTX is not None:  # --pools ww: the row's writer (evaluation writers qw, ki, mm)
        row["writer"] = WW_CTX["writer"]
        row["pools"] = "ww"
    if isinstance(gold_alt, dict) and "edges" in gold_alt:  # the reading without the exclusion amendment
        row["gold_alt"] = {"LIT": gold_under(nodes, spk_set, gold_alt["edges"], {"PRED"}, claimers, about),
                           "R1": gold_under(nodes, spk_set, gold_alt["edges"], set(R1_LABELS), claimers, about)}
        row["amendment"] = {"ignore_witness": gold_alt["excluded"]}
    if wild == "typo":
        row = _apply_typos_v2(row, rng) if V2 else _apply_typos(row, rng)
    return row


def _apply_typos_v2(row: dict, rng: random.Random) -> dict:
    """A lone one-letter slip of a written host: one statement (not the host's first mention) gets the typo in its
    text and in both prompts at that statement's line; the host stays written elsewhere in each prompt; the typo is
    no other name and clashes with none (DECISIONS 2026-12-08: a lone one-slip form of a frequent host)."""
    import re as _re

    def count(t: str, x: str) -> int:
        return len(_re.findall(rf"(?<![\w'])\b{_re.escape(x)}(?!\w)", t))

    people = sorted({s["speaker"] for s in row["statements"] if s.get("speaker")})
    every = set(people) | {x for e in row["edges"] for x in e[:2]} | set(row.get("witnesses") or [])
    for nm in rng.sample(people, k=max(1, len(people) // 5)):
        if " " in nm or not nm.isalpha():
            continue
        i = rng.randrange(len(nm))
        typo = nm[:i] + rng.choice("abcdekmnrsu") + nm[i + 1:]
        if typo == nm or typo.casefold() in {x.casefold() for x in ASCII_NAMES} or \
                any(names_clash(typo, y) or typo.casefold() == y.casefold() for y in every):
            continue
        cands = [s for s in row["statements"] if count(s.get("text", ""), nm) == 1]
        rng.shuffle(cands)
        for s in cands:
            core = s["text"].rstrip(".")
            if not all(row[k].count(core) == 1 and count(row[k], nm) >= 2 for k in ("binary_prompt", "multi_label_prompt")):
                continue
            new = _re.sub(rf"(?<![\w'])\b{_re.escape(nm)}(?!\w)", typo, core, count=1)
            for k in ("binary_prompt", "multi_label_prompt"):
                row[k] = row[k].replace(core, new, 1)
            s["text"] = new + s["text"][len(core):]
            row["aliases"].setdefault(nm, []).append(typo)
            break
    return row


def _apply_typos(row: dict, rng: random.Random) -> dict:
    """One-edit typos in some name mentions (same person; aliases carry the typo form)."""
    names = [s["speaker"] for s in row["statements"] if s.get("speaker")]
    for nm in rng.sample(sorted(set(names)), k=max(1, len(set(names)) // 5)):
        i = rng.randrange(len(nm))
        typo = nm[:i] + rng.choice("abcdekmnrsu") + nm[i + 1:]
        if typo == nm:
            continue
        row["aliases"].setdefault(nm, []).append(typo)
        for key in ("binary_prompt", "multi_label_prompt"):
            text = row[key]
            if nm in text and rng.random() < 0.5:
                j = text.find(nm)
                row[key] = text[:j] + typo + text[j + len(nm):]
        for s in row["statements"]:
            if nm in s.get("text", "") and rng.random() < 0.5:
                s["text"] = s["text"].replace(nm, typo, 1)
    return row


# ---------------------------------------------------------------- CLI
def parse_spec(text: str) -> dict:
    spec: dict = {}
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if part.startswith("wild="):
            spec["wild"] = part[5:]
        elif "=" in part:
            k, v = part.split("=", 1)
            if k in DIMENSIONS and v in LEVELS:
                spec[k] = v
            else:
                raise SystemExit(f"bad spec part {part!r}")
        else:
            raise SystemExit(f"bad spec part {part!r}")
    return spec


ROW_OK = None  # v2: a text-fixedness audit (row -> list of defect kinds); set by mksets --v2


def build_checked(spec_in: dict, seed_key: str, pid: str) -> dict:
    """build_puzzle; under v2 a row whose gold the text does not fix is regenerated from a derived seed (up to 60
    tries); a row still defective keeps its defect list in `gold_unfixed` (reported, never hand-fixed)."""
    bad: list = []
    for t in range(60 if (V2 and ROW_OK) else 1):
        row = build_puzzle(spec_in, random.Random(seed_key if t == 0 else f"{seed_key}|v2r{t}"), pid)
        bad = ROW_OK(row) if (V2 and ROW_OK) else []
        if not bad:
            if t:
                row["regenerated"] = t
            return row
    row["gold_unfixed"] = bad
    return row


def gen_set(name: str, spec_in: dict, seed: int, count: int) -> list[dict]:
    out = []
    for k in range(count):
        if V2:
            out.append(build_checked(spec_in, f"{seed}|{name}|{k}", f"gx-{name}-{seed}-{k}"))
            continue
        rng = random.Random(f"{seed}|{name}|{k}")
        out.append(build_puzzle(spec_in, rng, f"gx-{name}-{seed}-{k}"))
    return out


def main() -> None:
    argv = list(sys.argv)
    pools = "classic"
    if "--pools" in argv:  # classic (default) | ww (wording-w evaluation-writer templates)
        i = argv.index("--pools")
        if i + 1 >= len(argv):
            raise SystemExit("--pools needs a value (classic | ww)")
        pools = argv[i + 1]
        del argv[i:i + 2]
    set_pools(pools)
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "smoke":
        import refsolve
        sys.path.insert(0, str(HERE.parents[1] / "testday" / "code-run2"))
        from monologos import rules_reader  # code-run2's solver: the semantics the scored system uses
        import random as _r
        for t in range(300):  # triple cross-check of the grounded semantics on random digraphs
            ns = set(range(_r.randint(1, 8)))
            at = {(_r.randrange(8) % max(1, len(ns)), _r.choice(sorted(ns))) for _ in range(_r.randint(0, 10))}
            at = {(a, b) for a, b in at if a in ns and b in ns}
            g1, g2, g3 = grounded_iter(ns, at), refsolve.grounded_levels(ns, at), rules_reader.grounded(ns, at)
            assert g1 == g2 == g3, (ns, at, g1, g2, g3)
        rows = []
        for lvl in LEVELS:
            for d in DIMENSIONS:
                rows += gen_set(f"sm-{d}-{lvl}", {d: lvl}, 99, 2)
        rows += [build_puzzle({"D04": "hard", "wild": w}, random.Random(f"w|{w}"), f"gx-w-{w}") for w in WILDS]
        rows += [build_puzzle({d: "extreme" for d in DIMENSIONS}, random.Random("allx"), "gx-allx-1")]
        bad = 0
        for r in rows:
            ok = refsolve.check(r)
            if ok is not True:
                bad += 1
                print("REFSOLVE MISMATCH", r["id"], ok, file=sys.stderr)
        print(json.dumps({"rows": len(rows), "refsolve_mismatches": bad}))
        return
    if cmd == "set":
        name, spec, seed, n, out = argv[2], parse_spec(argv[3]), int(argv[4]), int(argv[5]), Path(argv[6])
        rows = gen_set(name, spec, seed, n)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        print(f"{out}: {len(rows)} rows")
        return
    if cmd == "meta":
        src, transform, seed, out = Path(argv[2]), argv[3], int(argv[4]), Path(argv[5])
        import metamorph
        rows = [json.loads(l) for l in src.open()]
        out.write_text("".join(
            json.dumps(metamorph.apply(r, transform, random.Random(f"{seed}|{r['id']}")), ensure_ascii=False) + "\n"
            for r in rows))
        print(f"{out}: {len(rows)} rows")
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
