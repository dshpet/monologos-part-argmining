"""The parser's input space for PART, as test inputs: a small grammar of surface forms (name shapes, attack-line frames,
layouts, claim frames, question forms), gold rows rendered from it with a solver that shares no code with the parser,
and gold-aware metamorphic transforms of any labelled row (rename, case, shuffle, layout, irrelevant lines, duplicate).

The parser is read through the pipeline (pipeline.py) with the OraclePairs scorer (gold labels, the parser's own names,
speakers, references, segmentation and claims), so a wrong answer is a parser error. Used by test_parser_space.py.

    python tests/fixtures/pspace.py grid --out G.jsonl [--frames ..] [--layouts ..]
    python tests/fixtures/pspace.py claims --out C.jsonl
    python tests/fixtures/pspace.py questions --out Q.jsonl
    python tests/fixtures/pspace.py meta SET.jsonl ... --per 12 --out M.jsonl [--jobs 8]
    python tests/fixtures/pspace.py report M.jsonl [--shrink 3]
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

# ---- grammar ---------------------------------------------------------------------------------------------------------

# Name shapes: three names each (speaker, target, third person). The answer must give each name as written.
NAME_SHAPES: dict[str, list[str]] = {  # no token is shared between two names, so no two persons can merge by a core
    "first": ["Kamara", "Odessa", "Brielle"],
    "first_last": ["Ann Lopez", "Rhea Barton", "Milo Hart"],
    "title_first": ["Dr. Saoirse", "Mrs. Tamsin", "Professor Ines"],
    "title_last": ["Mr. Okafor", "Judge Whitlock", "Officer Brandt"],
    "title_full": ["Dr. Lena Ruiz", "Mrs. Cora Vance", "Inspector Hugo Pratt"],
    "initial_last": ["R. Hale", "J. Moss", "T. Quill"],
    "initials_last": ["H. F. Olwen", "A. J. Kerr", "K. T. Reed"],
    "first_initial_last": ["Iris R. Dunn", "Theo J. Marsh", "Nina T. Cole"],
    "particle": ["Anna van Dijk", "Evelyn de la Cruz", "Jace bin Omar"],
    "suffix": ["Mallory Sr.", "Ian Jr.", "Jorja II"],
    "suffix_full": ["Paul Grant III", "Leo Byrne Jr.", "Max Ford Sr."],
    "hyphen": ["Hanna-Lise", "Ava Stone-Diaz", "Jean-Luc"],
    "apostrophe": ["O'Neil", "D'Grace", "Ka'iulani"],
    "diacritic": ["Zoë", "Güy", "Kyráh"],
    "caps": ["ZORA", "ELLIS WADE", "BRONWYN"],
    "lower": ["tamar", "ofelia", "birgit"],
    "word": ["Hope", "Justice", "Story"],
    "word_month": ["May", "June", "August"],
    "digits": ["Agent 47", "Maverick7", "Juror 3"],
    "cyrillic": ["Олена", "Богдан", "Ярина"],
    "cjk": ["李雷", "王芳", "张伟"],
    "long": ["Lianachristianthomaswrenna", "Octaviajackbrooksjulian", "Arianaeverettleaninorah"],
}
PLAIN = ["Quincy", "Davina", "Nolan", "Juniper", "Elle"]  # third persons and fillers: training-style first names

# Attack-line frames: S speaks, T is accused. Each is one testimony item (one line).
FRAMES: dict[str, str] = {
    "organiser": "Witness {S} says that {T} is not truthful",
    "bare": "{S} says that {T} is not truthful",
    "testified": "{S} testified that {T} is not truthful",
    "no_that": "{S} claims {T} is not truthful",
    "adverb_lead": "Under oath, {S} stated that {T} is not truthful",
    "according": "According to {S}, {T} is not truthful",
    "colon": "{S}: {T} is not truthful",
    "quote_after": '{S} said, "{T} is not truthful."',
    "quote_before": '"{T} is not truthful," {S} said',
    "quote_before_inv": '"{T} is not truthful," said {S}',
    "passive": "{T} was described as not truthful by {S}",
    "possessive_passive": "{T}'s account was rejected as untruthful by {S}",
    "cleft": "It was {S} who said that {T} is not truthful",
    "in_view": "In {S}'s view, {T} is not truthful",
    "as_observed": "{T} is not truthful, as {S} observed",
    "possessive_subject": "{S}'s statement was that {T} is not truthful",
    "noun_target": "Witness {S} says that {T} is a liar",
    "possessive_target": "Witness {S} says that {T}'s testimony is not truthful",
}
REF_FRAMES: dict[str, tuple[str, str]] = {  # (introducing line, attack line referring to its speaker)
    "ref_same": ("Witness {S} says that the bus was late", "The same witness says that {T} is not truthful"),
    "ref_this": ("Witness {S} says that the bus was late", "This witness also says that {T} is not truthful"),
    "ref_they": ("Witness {S} says that the bus was late", "They also say that {T} is not truthful"),
}
LAYOUTS = ["lines", "numbered", "numbered_paren", "bulleted", "markdown", "prose", "semicolons"]
RULE = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable "
    "testimony that they are not truthful. Now consider the\nfollowing facts:"
)
Q_MULTI = (
    'Final question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be '
    "believed\".\nE.g. Answer: ['Alice', 'Bob']"
)
Q_BINARY = 'Final question: can we believe that {C}?\nEnd your answer with: "Answer: yes or no".'
CLAIM = "the defendant is innocent"


def layout(items: list[str], kind: str) -> str:
    items = [x.rstrip() for x in items]
    if kind == "lines":
        return "\n".join(items)
    if kind == "numbered":
        return "\n".join(f"{i}. {x}" for i, x in enumerate(items, 1))
    if kind == "numbered_paren":
        return "\n".join(f"({i}) {x}" for i, x in enumerate(items, 1))
    if kind == "bulleted":
        return "\n".join(f"- {x}" for x in items)
    if kind == "markdown":
        return "## Testimony\n\n" + "\n".join(f"* **Statement {i}:** {x}" for i, x in enumerate(items, 1))
    if kind == "prose":
        return " ".join(x if re.search(r"[.!?\"”']$", x) else x + "." for x in items)
    if kind == "semicolons":  # a final dot goes, unless it ends an abbreviation ("Mallory Sr.")
        return "; ".join(re.sub(r"(?<!\b[SJDM][rsx])\.$", "", x) for x in items) + "."
    raise ValueError(kind)


def grounded(args: set[str], attacks: set[tuple[str, str]]) -> set[str]:
    """Grounded extension by the least fixed point of the characteristic function (independent of part.grounded)."""
    att_of = defaultdict(set)
    for a, b in attacks:
        att_of[b].add(a)
    ext: set[str] = set()
    while True:
        defeated = {b for a, b in attacks if a in ext}
        new = {x for x in args if att_of[x] <= defeated}
        if new == ext:
            return ext
        ext = new


def make_row(items: list, kind: str = "lines", rid: str = "ps", policy: str = "R1") -> dict:
    """A gold row from testimony items (text, speaker, targets, label); speaker None for a line nobody testifies.
    Gold: grounded extension over the labelled edges; multi = believed testifiers, binary = some believed claimer."""
    from monologos import generator

    labs = generator.RUN_POLICIES[policy]
    sts = [{"speaker": s, "targets": t, "label": lab, "text": x, "refs": []} for x, s, t, lab in items if s]
    edges = [[st["speaker"], t, st["label"]] for st in sts for t in st["targets"]]
    testifiers = {st["speaker"] for st in sts}
    args = testifiers | {t for e in edges for t in e[:2]}
    g = grounded(args, {(a, b) for a, b, lab in edges if lab in labs})
    claimers = sorted({st["speaker"] for st in sts if st["label"] == "CLAIM"})
    multi = sorted(g & testifiers)
    binary = "yes" if any(c in g for c in claimers) else "no"
    block = layout([x for x, *_ in items], kind)
    return {
        "id": rid,
        "multi_label_prompt": f"{RULE}\n\n{block}\n\n{Q_MULTI}",
        "binary_prompt": f"{RULE}\n\n{block}\n\n{Q_BINARY.format(C=CLAIM)}",
        "statements": sts,
        "edges": edges,
        "claimers": claimers,
        "claim": CLAIM,
        "aliases": {},
        "multi_label": multi,
        "binary": binary,
        "gold": {policy: {"multi_label": multi, "binary": binary}},
    }


def chain_row(frame: str, s_shape: str, t_shape: str, kind: str = "lines", rid: str = "ps") -> dict:
    """A -> B -> C, C claims: A (shape s_shape) accuses B (shape t_shape) in `frame`, B accuses C in `frame`.
    Gold: multi [A, C], binary yes."""
    a = NAME_SHAPES[s_shape][0]
    b = NAME_SHAPES[t_shape][1]
    c = PLAIN[0]
    items = []
    for s, t in ((a, b), (b, c)):
        if frame in REF_FRAMES:
            intro, att = REF_FRAMES[frame]
            items += [(intro.format(S=s), s, [], "OTHER"), (att.format(T=t), s, [t], "PRED")]
        else:
            items.append((FRAMES[frame].format(S=s, T=t), s, [t], "PRED"))
    items.append((f"Witness {c} says that {CLAIM}", c, [], "CLAIM"))
    return make_row(items, kind, rid)


def same_answer(got, gold) -> bool:
    """The official multi-label comparison: case-insensitive, duplicate-free sets."""
    if isinstance(gold, list):  # bare answers (PART_BARE_NAMES) drop titles (a grammar puzzle never parts two people
        from monologos import people  # by a title alone)
        bare = people.untitled if people.BARE_ANSWERS else (lambda x: x)  # noqa: E731
        return isinstance(got, list) and {x.casefold() for x in got} == {bare(x).casefold() for x in gold}
    return got == gold


def dag_row(
    names: list[str],
    edges: list[tuple[int, int]],
    frames: dict[tuple[int, int], str],
    claimer: int,
    unrelated: list[int],
    kind: str = "lines",
    order: list[int] | None = None,
    rid: str = "ps-dag",
) -> dict:
    """A puzzle over persons `names`: each edge (a, b) is a line in which a accuses b (frame per edge), the claimer
    states the claim, each person in `unrelated` gives an unrelated statement; `order` permutes the units (a reference
    frame's two lines are one unit). Gold by `grounded`."""
    units = []
    for a, b in edges:
        s, t, fr = names[a], names[b], frames[(a, b)]
        if fr in REF_FRAMES:
            intro, att = REF_FRAMES[fr]
            units.append([(intro.format(S=s), s, [], "OTHER"), (att.format(T=t), s, [t], "PRED")])
        else:
            units.append([(FRAMES[fr].format(S=s, T=t), s, [t], "PRED")])
    units.append([(f"Witness {names[claimer]} says that {CLAIM}", names[claimer], [], "CLAIM")])
    units += [[(f"Witness {names[u]} says that the bus was late", names[u], [], "OTHER")] for u in unrelated]
    if order is not None:
        units = [units[k] for k in order]
    return make_row([x for u in units for x in u], kind, rid)


def oracle_answer(row: dict, multi: bool = True, policy: str = "R1", budget: float = 60, **kw):
    """The pipeline's answer to the row with gold labels and the parser's own speakers (OraclePairs), and its trace."""
    from monologos import driver, pipeline

    orc = pipeline.OraclePairs()
    orc.use(row)
    prompt = row["multi_label_prompt" if multi else "binary_prompt"]
    ans, trace = driver.answer(prompt, orc, policy, multi, budget, **kw)
    return (sorted(ans) if isinstance(ans, list) else ans), trace


def grid(frames=None, shapes=None, layouts=None, pairs_only=True) -> list[tuple]:
    """The chain puzzles of the grammar: every frame x speaker shape x target shape x layout, or (pairs_only) a
    set that covers every pair of values of the four factors (greedy covering array, deterministic)."""
    frames = frames or list(FRAMES) + list(REF_FRAMES)
    shapes = shapes or list(NAME_SHAPES)
    layouts = layouts or LAYOUTS
    factors = [frames, shapes, shapes, layouts]
    if not pairs_only:
        return list(itertools.product(*factors))
    want = {(i, a, j, b) for i, j in itertools.combinations(range(4), 2) for a in factors[i] for b in factors[j]}
    rows = []
    rng = random.Random(0)
    while want:
        best: list = []
        gain = -1
        for _ in range(60):
            cand = [rng.choice(f) for f in factors]
            i0, a0, j0, b0 = next(iter(sorted(want, key=str)))
            cand[i0], cand[j0] = a0, b0
            g = sum((i, cand[i], j, cand[j]) in want for i, j in itertools.combinations(range(4), 2))
            if g > gain:
                best, gain = cand, g
        rows.append(tuple(best))
        want -= {(i, best[i], j, best[j]) for i, j in itertools.combinations(range(4), 2)}
    return rows


# ---- claim frames (docs/claim-commitment.md classes; gold by that document, not by the parser) ----------------------

CLAIM_FRAMES: list[tuple[str, str, str]] = [  # (class, template with {X} speaker, {Y} other person, {C}; gold)
    ("K1", "Witness {X} says that {C}", "commits"),
    ("K1", "According to {X}, {C}", "commits"),
    ("K1", "{X} testified that {C}", "commits"),
    ("K1", "{X} stated under oath that {C}", "commits"),
    ("K1", "{X}: {C}", "commits"),
    ("K1", '{X} said, "{Cc}."', "commits"),
    ("K1", "{Cc}, {X} told the court", "commits"),
    ("K1", "It was {X} who insisted that {C}", "commits"),
    ("K2", "{X} is certain that {C}", "commits"),
    ("K2", "{X} knows that {C}", "commits"),
    ("K2", "{X} has no doubt that {C}", "commits"),
    ("K2", "In {X}'s view, {C}", "commits"),
    ("K3", "{X} confirms {Y}'s statement that {C}", "commits"),
    ("K3", "{X} agrees with {Y} that {C}", "commits"),
    ("K4", "{X} agrees that {C}", "commits"),
    ("K4", "{X} admits that {C}", "commits"),
    ("K5", "{X} never doubted that {C}", "commits"),
    ("K5", "{X} says nobody could deny that {C}", "commits"),
    ("K6", "{X} believes that {C}, though not with full certainty", "commits"),
    ("K6", "{X} is fairly sure that {C}", "commits"),
    ("K7", "{X} says {Y} said that {C}", "neither"),
    ("K7", "{X} heard {Y} say that {C}", "neither"),
    ("K7", "{X} was told by {Y} that {C}", "neither"),
    ("K7", "{X} reports that {Y} claimed that {C}", "neither"),
    ("K8", "{X} denies that {C}", "denies"),
    ("K8", "{X} says it is not true that {C}", "denies"),
    ("K8", "{X} says it is false that {C}", "denies"),
    ("K8", "{X} disputes that {C}", "denies"),
    ("K8", "{X} rejects the claim that {C}", "denies"),
    ("K9", "{X} says {Y} denied that {C}", "neither"),
    ("K9", "{X} says {Y} disputed that {C}", "neither"),
    ("K10", "{X} asked whether {C}", "neither"),
    ("K10", "{X} wondered if {C}", "neither"),
    ("K10", "{X} wanted to know if {C}", "neither"),
    ("K11", "{X} says that if {C}, the alarm would have rung", "neither"),
    ("K11", "{X} says that, supposing {C}, the timeline changes", "neither"),
    ("K12", "{X} first said that {C}, then withdrew it", "neither"),
    ("K12", "{X} said that {C} but later corrected that", "neither"),
    ("K12", "{X} initially claimed that {C} before retracting the statement", "neither"),
    ("K15", "{X} says the record states that {C}", "neither"),
    ("K15", "{X} read in the file that {C}", "neither"),
    ("NEGB", "{X} does not believe that {C}", "neither"),
    ("NEGB", "{X} doubts that {C}", "denies"),
    ("MODAL", "{X} says that {C} might be the case", "neither"),
    ("DISJ", "{X} says that either {C} or the guard lied", "neither"),
    ("DISJ", "{X} says that {C} or the guard is mistaken", "neither"),
]
CLAIMS = [  # claim clauses of different shapes: plain, negated inside, with "that", a name, a comma, a conjunction
    "the defendant is innocent",
    "the door was not locked",
    "the guard said that the vault was empty",
    "Quincy left before midnight",
    "the car, a red sedan, was parked outside",
    "the safe was open and the alarm was off",
    "the meeting happened on Monday",
]


def claim_cases():
    """Every claim frame x claim clause, with the frame's gold."""
    for (k, tpl, gold), c in itertools.product(CLAIM_FRAMES, CLAIMS):
        cc = c[:1].upper() + c[1:]
        yield {
            "class": k,
            "frame": tpl,
            "claim": c,
            "gold": gold,
            "line": tpl.format(X="Davina", Y="Nolan", C=c, Cc=cc),
        }


# ---- question forms --------------------------------------------------------------------------------------------------

ABOUT_QUESTIONS = [  # a binary question about one witness: (template with {N}), the name asked about is the answer key
    "Can {N} be believed?",
    "Can we believe {N}?",
    "Is {N} a believable witness?",
    "Should {N} be trusted?",
    "Is {N} credible?",
    "Can the testimony of {N} be believed?",
    "Is {N}'s testimony believable?",
    "Should we believe what {N} says?",
    "Is witness {N} trustworthy?",
    "Can {N}'s account be trusted?",
]
CLAIM_QUESTIONS = [  # a binary question about the claim C
    "can we believe that {C}?",
    "Can it be believed that {C}?",
    "Is it true that {C}?",
    "Should we accept that {C}?",
    "Can we conclude that {C}?",
    "Is it established that {C}?",
    "Can the statement that {C} be believed?",
    "Should we believe that {C}?",
]


# ---- gold-aware metamorphic transforms -------------------------------------------------------------------------------

MARK = re.compile(r"^\s*(?:\d+[.)]|\(\d+\)|[-*•]|#+)\s*(?:\*\*[^*]{0,40}\*\*\s*)?")


def gold_ids(r: dict) -> set[str]:
    ids = {x for e in r.get("edges", []) for x in e[:2]} | set(r.get("gold_speakers") or [])
    for st in r.get("statements", []):
        ids |= {st.get("speaker")} | set(st.get("targets", [])) | set(st.get("co_speakers", []))
    return {x for x in ids if x}


def _sub_names(text: str, mapping: dict[str, str]) -> str:
    if not mapping or not isinstance(text, str):
        return text
    pat = re.compile(
        r"(?<![\w-])(?<!\w['’])("
        + "|".join(re.escape(k) for k in sorted(mapping, key=len, reverse=True))
        + r")(?![\w-])"
    )
    return pat.sub(lambda m: mapping[m.group(1)], text)


def _map_row(r: dict, mapping: dict[str, str]) -> dict:
    f = lambda x: mapping.get(x, x)  # noqa: E731
    out = json.loads(json.dumps(r))
    for k in ("binary_prompt", "multi_label_prompt", "claim"):
        if k in out:
            out[k] = _sub_names(out[k], mapping)
    for st in out.get("statements", []):
        st["text"] = _sub_names(st["text"], mapping)
        st["speaker"] = f(st.get("speaker"))
        st["targets"] = [f(t) for t in st.get("targets", [])]
        if "co_speakers" in st:
            st["co_speakers"] = [f(t) for t in st["co_speakers"]]
        st.pop("span", None), st.pop("mentions", None)
    out["edges"] = [[f(a), f(b), *rest] for a, b, *rest in out.get("edges", [])]
    for k in ("claimers", "gold_speakers", "witnesses", "silent", "multi_label"):
        if isinstance(out.get(k), list):
            out[k] = [f(x) for x in out[k]]
    for g in (out.get("gold") or {}).values():
        g["multi_label"] = [f(x) for x in g.get("multi_label", [])]
    if isinstance(out.get("gold_alt_roster"), dict):
        for g in out["gold_alt_roster"].values():
            if isinstance(g, dict) and "multi_label" in g:
                g["multi_label"] = [f(x) for x in g["multi_label"]]
    out["aliases"] = {f(k): [mapping.get(v, v) for v in vs] for k, vs in (out.get("aliases") or {}).items()}
    return out


def renameable(r: dict) -> list[str]:
    """Gold witnesses that can be renamed safely: a plain one-word name (no title, initial, particle or other form
    that could stand for the person), no alias forms, and no token of another witness's name."""
    al = set(r.get("aliases") or {}) | {f for fs in (r.get("aliases") or {}).values() for f in fs}
    ids = gold_ids(r)
    toks = {t for y in ids for t in re.split(r"[\s'’-]+", y) if re.search(r"[\s'’-]", y)}
    return sorted(x for x in ids - al if re.fullmatch(r"[A-Z][a-z]{2,}", x) and x not in toks)


def t_rename(r: dict, rng: random.Random, style: str = "plain"):
    """Every renameable witness gets a fresh plain name (style plain), or its own name in capitals (upper) or lower
    case (lower). Returns (row, back-map) or None."""
    from monologos import pipeline

    ids = renameable(r)
    if not ids:
        return None
    text = r.get("multi_label_prompt", "") + " " + r.get("binary_prompt", "")
    if style == "plain":
        words = {_fold(w) for w in re.findall(r"[^\W\d_]+", text)}  # "Kyráh's" -> Kyráh, s
        pool = [n for n in pipeline.pool() if not any(_near(_fold(n), w) for w in words)]
        if len(pool) < len(ids):
            return None
        rng.shuffle(pool)
        mapping = dict(zip(ids, pool, strict=False))
    elif style == "upper":
        pick = [x for x in ids if x.upper() != x and x.upper() not in text]
        if not pick:
            return None
        mapping = {x: x.upper() for x in rng.sample(pick, min(2, len(pick)))}
    elif style == "lower":
        pick = [x for x in ids if x.lower() != x and not re.search(rf"\b{re.escape(x.lower())}\b", text)]
        if not pick:
            return None
        mapping = {x: x.lower() for x in rng.sample(pick, 1)}
    else:
        raise ValueError(style)
    return _map_row(r, mapping), {v: k for k, v in mapping.items()}


def _statement_lines(prompt: str, r: dict) -> dict[int, list[int]]:
    """Prompt line index -> indices of the statements whose text the line contains."""
    lines = prompt.split("\n")
    out: dict[int, list[int]] = {}
    for k, st in enumerate(r.get("statements", [])):
        t = st["text"].strip().rstrip(".")
        if len(t) < 8:
            continue
        hits = [i for i, ln in enumerate(lines) if t in ln]
        if len(hits) == 1:
            out.setdefault(hits[0], []).append(k)
    return out


def _all_on_lines(prompt: str, r: dict) -> bool:
    """Every statement's text lies within one line of the prompt (no statement broken over lines or rewritten)."""
    lines = prompt.split("\n")
    return all(
        any(st["text"].strip().rstrip(".") in ln for ln in lines)
        for st in r.get("statements", [])
        if len(st["text"].strip()) >= 8
    )


HEADER = re.compile(r"^\s*(?:#+\s|\*\*[^*]+\*\*\s*:?\s*$|__[^_]+__\s*$|[A-Z][\w ]{0,40}:\s*$)")


STRUCTURED = re.compile(r"^\s*[{\[|]|\"statement\"\s*:")  # JSON or table rows: no line re-layout


def _block(prompt: str, r: dict) -> tuple[list[str], int, int] | None:
    if not _all_on_lines(prompt, r) or any(STRUCTURED.search(ln) for ln in prompt.split("\n")):
        return None
    sl = _statement_lines(prompt, r)
    if len(sl) < 2:
        return None
    lines = prompt.split("\n")
    return lines, min(sl), max(sl)


def t_shuffle(r: dict, rng: random.Random, field: str = "multi_label_prompt"):
    """Testimony lines that hold one statement each are permuted among their slots; a line with a reference and the
    line before it stay."""
    from monologos import people

    prompt = r[field]
    if not _all_on_lines(prompt, r):
        return None
    sl = _statement_lines(prompt, r)
    lines = prompt.split("\n")
    sts = r["statements"]
    one = {i: ks[0] for i, ks in sl.items() if len(ks) == 1}
    pinned = set()
    for i, k in one.items():
        body = MARK.sub("", lines[i])
        if sts[k].get("refs") or people.REF.match(body):
            pinned |= {i, i - 1}
    movable = sorted(i for i in one if i not in pinned)
    if len(movable) < 2:
        return None
    texts = [lines[i] for i in movable]
    bodies = [MARK.sub("", t) for t in texts]
    marks = [t[: len(t) - len(b)] for t, b in zip(texts, bodies, strict=True)]
    order = bodies[:]
    for _ in range(10):
        rng.shuffle(order)
        if order != bodies:
            break
    else:
        return None
    for i, m, b in zip(movable, marks, order, strict=True):
        lines[i] = m + b
    out = json.loads(json.dumps(r))
    out[field] = "\n".join(lines)
    return out, {}


def t_layout(r: dict, kind: str, field: str = "multi_label_prompt"):
    """The testimony block (first to last line holding a statement) re-laid out as `kind`; list marks and markdown
    headings inside the block are dropped."""
    got = _block(r[field], r)
    if not got:
        return None
    lines, a, b = got
    items = [MARK.sub("", ln).strip() for ln in lines[a : b + 1] if not HEADER.match(ln)]
    items = [x for x in items if x]
    new = layout(items, kind)
    out = json.loads(json.dumps(r))
    out[field] = "\n".join(lines[:a] + [new] + lines[b + 1 :])
    return out, {}


WORLD = [
    "The weather was cold that morning.",
    "The courthouse clock was five minutes fast.",
    "Rain had fallen during the night.",
]


def _insert_after_block(r: dict, field: str, text: str):
    got = _block(r[field], r)
    if not got:
        return None
    lines, a, b = got
    last = lines[b]
    body = MARK.sub("", last)
    mark = last[: len(last) - len(body)]
    m = re.match(r"^(\s*)(\d+)([.)])", mark)
    if m:
        mark = f"{m.group(1)}{int(m.group(2)) + 1}{m.group(3)} "
    m = re.match(r"^(\s*)\((\d+)\)", mark)
    if m:
        mark = f"{m.group(1)}({int(m.group(2)) + 1}) "
    out = json.loads(json.dumps(r))
    out[field] = "\n".join(lines[: b + 1] + [mark + text] + lines[b + 1 :])
    return out


def t_world(r: dict, rng: random.Random, field: str = "multi_label_prompt"):
    """A line that names nobody, after the last testimony line: the answer stays."""
    out = _insert_after_block(r, field, rng.choice(WORLD))
    return (out, {}) if out else None


def _fold(w: str) -> str:
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFKD", w) if not unicodedata.combining(c)).casefold()


def _near(a: str, b: str) -> bool:
    """Equal or one edit apart (the people pass merges such look-alikes as one person)."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) <= 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(s == t[:i] + t[i + 1 :] for i in range(len(t)))


def fresh_name(text: str, rng: random.Random) -> str | None:
    """A training first name that is no look-alike of any word of the text."""
    from monologos import pipeline

    words = {_fold(w) for w in re.findall(r"[^\W\d_]+", text)}  # "Kyráh's" -> Kyráh, s
    return next((n for n in rng.sample(pipeline.pool(), 80) if not any(_near(_fold(n), w) for w in words)), None)


def t_witness(r: dict, rng: random.Random, field: str = "multi_label_prompt"):
    """A new witness with an unrelated statement: believed (nobody accuses them), so the multi answer gains them."""
    from monologos import pipeline

    text = r.get("multi_label_prompt", "") + r.get("binary_prompt", "")
    if pipeline.ALL_OTHERS.search(text):  # "everyone else is P" accuses the newcomer too
        return None
    name = fresh_name(text, rng)
    if not name:
        return None
    line = f"Witness {name} says that the bus was late that morning."
    out = _insert_after_block(r, field, line)
    if not out:
        return None
    out["statements"].append({"speaker": name, "targets": [], "label": "OTHER", "text": line.rstrip("."), "refs": []})
    return out, {"__added__": name}


def t_dup(r: dict, rng: random.Random, field: str = "multi_label_prompt"):
    """The last testimony line repeated after itself: the answer stays."""
    got = _block(r[field], r)
    if not got:
        return None
    lines, a, b = got
    body = MARK.sub("", lines[b]).strip()
    if not body:
        return None
    out = _insert_after_block(r, field, body)
    return (out, {}) if out else None


TRANSFORMS = {
    "rename": lambda r, g: t_rename(r, g, "plain"),
    "upper": lambda r, g: t_rename(r, g, "upper"),
    "lower": lambda r, g: t_rename(r, g, "lower"),
    "shuffle": t_shuffle,
    "lines": lambda r, g: t_layout(r, "lines"),
    "numbered": lambda r, g: t_layout(r, "numbered"),
    "bulleted": lambda r, g: t_layout(r, "bulleted"),
    "prose": lambda r, g: t_layout(r, "prose"),
    "world": t_world,
    "witness": t_witness,
    "dup": t_dup,
}


def map_back(ans, back: dict):
    if not isinstance(ans, list):
        return ans
    added = (back.get("__added__") or "").casefold()
    low = {k.casefold(): v for k, v in back.items()}
    return sorted(low.get(x.casefold(), x) for x in ans if x.casefold() != added)


def expected_ok(ans, back: dict) -> bool:
    """A transform that adds a witness expects them in the multi answer."""
    added = back.get("__added__")
    return added is None or not isinstance(ans, list) or added.casefold() in {x.casefold() for x in ans}


def meta_row(r: dict, transforms: list[str], seed: int, budget: float = 30, policy: str = "R1") -> dict:
    """The original multi answer and each transform's answer mapped back, with gold."""
    gold = sorted((r.get("gold") or {}).get(policy, {}).get("multi_label", r.get("multi_label", [])))
    orig, tr = oracle_answer(r, True, policy, budget)
    out: dict = {"id": r["id"], "gold": gold, "orig": orig, "fallback": tr.get("fallback"), "t": {}}
    for t in transforms:
        rng = random.Random(f"{seed}-{r['id']}-{t}")
        try:
            got = TRANSFORMS[t](r, rng)
        except Exception as e:  # noqa: BLE001 - a transform that cannot apply is recorded, not fatal
            out["t"][t] = {"error": f"{type(e).__name__}: {e}"[:200]}
            continue
        if not got:
            continue
        r2, back = got
        ans, tr2 = oracle_answer(r2, True, policy, budget)
        out["t"][t] = {"ans": map_back(ans, back), "added_ok": expected_ok(ans, back), "fallback": tr2.get("fallback")}
    return out


def _meta_set(args):
    path, per, seed, transforms, maxst = args
    rows = [json.loads(x) for x in open(path)]
    rows = [
        r
        for r in rows
        if r.get("statements")
        and r.get("edges") is not None
        and len(r["statements"]) <= maxst
        and isinstance(r.get("multi_label_prompt"), str)
    ]
    rng = random.Random(f"{seed}-{path}")
    pick = rng.sample(rows, min(per, len(rows)))
    res = []
    for r in pick:
        try:
            x = meta_row(r, transforms, seed)
        except Exception as e:  # noqa: BLE001
            x = {"id": r["id"], "error": f"{type(e).__name__}: {e}"[:300]}
        x["set"] = ("r3b-" if "gen4-r3b" in path else "") + Path(path).parent.name + "__" + Path(path).stem
        res.append(x)
    return res


def cmd_meta(a) -> None:
    from concurrent.futures import ProcessPoolExecutor

    done = set()
    if a.out.exists():
        done = {json.loads(x)["set"] for x in a.out.open()}
    tag = lambda p: ("r3b-" if "gen4-r3b" in str(p) else "") + p.parent.name + "__" + p.stem  # noqa: E731
    todo = [p for p in a.sets if tag(p) not in done]
    transforms = a.transforms.split(",")
    with ProcessPoolExecutor(a.jobs) as ex, a.out.open("a") as f:
        for res in ex.map(_meta_set, [(str(p), a.per, a.seed, transforms, a.max_statements) for p in todo]):
            for x in res:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
            f.flush()
            print(res[0]["set"] if res else "-", len(res), file=sys.stderr, flush=True)


def cmd_report(a) -> None:
    rows = [json.loads(x) for x in a.results.open()]
    rows = [r for r in rows if "orig" in r and not r.get("fallback")]
    c: dict[str, Counter] = defaultdict(Counter)
    per_set: dict[str, Counter] = defaultdict(Counter)
    ex: dict[str, list] = defaultdict(list)
    for r in rows:
        ok0 = same_answer(r["orig"], r["gold"])
        c["orig"]["n"] += 1
        c["orig"]["ok"] += ok0
        for t, v in r["t"].items():
            if "ans" not in v or v.get("fallback"):
                continue
            same = same_answer(v["ans"], r["orig"]) and v["added_ok"]
            ok1 = same_answer(v["ans"], r["gold"]) and v["added_ok"]
            c[t]["n"] += 1
            c[t]["violation"] += not same
            c[t]["broken"] += ok0 and not ok1
            c[t]["fixed"] += ok1 and not ok0
            per_set[r["set"]][t + "_n"] += 1
            per_set[r["set"]][t + "_v"] += not same
            if ok0 and not ok1:
                ex[t].append({"set": r["set"], "id": r["id"], "gold": r["gold"], "got": v["ans"]})
    print(json.dumps({t: dict(v) for t, v in c.items()}, indent=1))
    if a.json:
        a.json.write_text(
            json.dumps(
                {
                    "totals": {t: dict(v) for t, v in c.items()},
                    "per_set": {k: dict(v) for k, v in per_set.items()},
                    "broken": {t: v[:50] for t, v in ex.items()},
                },
                ensure_ascii=False,
                indent=1,
            )
        )


def _grid_part(combos):
    out = []
    for fr, s1, s2, lay in combos:
        r = chain_row(fr, s1, s2, lay)
        ans, tr = oracle_answer(r, True)
        out.append(
            {
                "frame": fr,
                "s_shape": s1,
                "t_shape": s2,
                "layout": lay,
                "gold": r["multi_label"],
                "got": ans,
                "ok": same_answer(ans, r["multi_label"]),
                "exact": ans == r["multi_label"],
                "fallback": tr.get("fallback"),
            }
        )
    return out


def cmd_grid(a) -> None:
    from concurrent.futures import ProcessPoolExecutor

    combos = grid(pairs_only=not a.full)
    chunks = [combos[k :: a.jobs * 8] for k in range(a.jobs * 8)]
    with ProcessPoolExecutor(a.jobs) as ex, a.out.open("w") as f:
        for res in ex.map(_grid_part, chunks):
            for x in res:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    print(a.out, len(combos))


def cmd_claims(a) -> None:
    from monologos import rules_reader

    with a.out.open("w") as f:
        for case in claim_cases():
            got = rules_reader.commits_to(case["line"], case["claim"])
            f.write(
                json.dumps({**case, "commits_to": got, "ok": got == (case["gold"] == "commits")}, ensure_ascii=False)
                + "\n"
            )
    print(a.out)


def cmd_questions(a) -> None:
    """Binary questions end to end: every about-question x name shape (asked about a believed and an accused person),
    and every claim question x claim shape (claimer believed or accused)."""
    with a.out.open("w") as f:
        for q, shape, who in itertools.product(ABOUT_QUESTIONS, NAME_SHAPES, (0, 1)):
            r = chain_row("organiser", shape, shape)
            r["binary_prompt"] = r["binary_prompt"].replace(
                f"can we believe that {CLAIM}?", q.format(N=NAME_SHAPES[shape][who])
            )
            got, _ = oracle_answer(r, False)
            gold = "yes" if who == 0 else "no"
            f.write(
                json.dumps(
                    {"kind": "about", "q": q, "shape": shape, "who": who, "gold": gold, "got": got, "ok": got == gold},
                    ensure_ascii=False,
                )
                + "\n"
            )
        for q, c, gold in itertools.product(CLAIM_QUESTIONS, CLAIMS, ("yes", "no")):
            items = [(f"Witness Quincy says that {c}", "Quincy", [], "CLAIM")]
            if gold == "no":
                items.append(("Witness Nolan says that Quincy is not truthful", "Nolan", ["Quincy"], "PRED"))
            r = make_row(items)
            r["binary_prompt"] = r["binary_prompt"].replace(f"can we believe that {CLAIM}?", q.format(C=c))
            got, _ = oracle_answer(r, False)
            f.write(
                json.dumps(
                    {"kind": "claim", "q": q, "claim": c, "gold": gold, "got": got, "ok": got == gold},
                    ensure_ascii=False,
                )
                + "\n"
            )
    print(a.out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["grid", "claims", "questions", "meta", "report"])
    ap.add_argument("sets", nargs="*", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--per", type=int, default=12)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--max-statements", type=int, default=60)
    ap.add_argument("--transforms", default=",".join(TRANSFORMS))
    ap.add_argument("--results", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    if a.cmd == "report" and a.results is None and a.sets:
        a.results = a.sets[0]
    {"grid": cmd_grid, "claims": cmd_claims, "questions": cmd_questions, "meta": cmd_meta, "report": cmd_report}[a.cmd](
        a
    )


if __name__ == "__main__":
    main()
