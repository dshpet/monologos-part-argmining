"""Attack and vouching wordings with fixed labels, from curated synonym lists, for ladder.sets's lexicon sweeps.

Wiktionary's thesaurus pages group synonyms by sense ("Thesaurus:drunk", "Thesaurus:deceiver"), so a page fixes the
polarity and the label of all its words, with no model in the loop. PAGES maps each page to a generator label and a kind:

    pred      an adjective or person noun that completes "<B> is ___" ("hammered", "a bamboozler")
    testimony a noun for a statement ("porky", "balderdash"): A dismisses B's testimony as "<w>"
    verb      a verb of deceiving: A accuses B of trying to <w>
    bribe     a noun for a bribe: A says that B was given "<w>"
    verb_*    each verb (and the training words lying, deceiving, fabricating as tense_*) inflected by LemmInflect:
              past "B deceived the court", perfect progressive "B has been deceiving the court", present "B deceives
              the court", future "B will deceive the court"; the expression is the inflected phrase

Roget's Thesaurus categories and Datamuse synonyms (harvested separately, same page shape) are read the same way. Further
rows: the organisers' 41 training attack words (PRED/WORD), ladder.levels's IDIOMS and EMOJI_SLANG (labels hand-set,
so `handwritten`: tests only). Testimony, verb and bribe frames are hand-written too; pred rows use only the
organisers' and the open models' frames at render time, so pred rows may train. The second, larger source is the
open-model lexicon panel (sentences per expression): once runs/lexicon/lexicon.jsonl exists, `build` adds each of its
sentences as a `sentence` variant (template the open model's sentence, label the panel's top label, `certain` when the
panel was unanimous; not handwritten, so it may train).

    python -m monologos.ladder.lexvar thesaurus      # scan the Wiktionary dump -> runs/lexvar/thesaurus.json
    python -m monologos.ladder.lexvar build          # -> runs/lexvar/variants.jsonl
    python -m monologos.ladder.lexvar stats
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from monologos import paths

OUT = paths.RUNS / "lexvar"
WIKT = paths.LEXICON_SOURCES / "wiktionary/kaikki.org-dictionary-English.jsonl"
TRAIN = paths.TRAIN

# page -> (label, kind, certain): certain False marks a label that is a judgement call (exaggerating as SINC)
PAGES = {
    "deceiver": ("SINC", "pred_person", True),
    "fraudster": ("SINC", "pred_person", True),
    "con artist": ("SINC", "pred_person", True),
    "confidence trickster": ("SINC", "pred_person", True),
    "treacherous": ("SINC", "pred", True),
    "fake": ("SINC", "pred", False),
    "lie": ("SINC", "testimony", True),
    "falsehood": ("SINC", "testimony", True),
    "deceive": ("SINC", "verb", True),
    "exaggerate": ("SINC", "verb", False),
    "untrue": ("CONTRA", "testimony_adj", True),
    "nonsense": ("CONTRA", "testimony", True),
    "gossiper": ("CRED", "pred_person", False),
    "bribe": ("BIAS", "bribe", True),
    "drunk": ("COMP", "pred", True),
    "stoned": ("COMP", "pred", True),
    "drunkard": ("COMP", "pred_person", True),
    "confused": ("COMP", "pred", True),
    "asleep": ("COMP", "pred", True),
    "honest": ("SUPPORT", "pred", True),
    "genuine": ("SUPPORT", "pred", True),
    "sober": ("SUPPORT", "pred", True),
}
EMOJI_LABEL = {
    "🧢": "SINC",
    "🐍": "SINC",
    "🐀": "SINC",
    "🎭": "SINC",
    "🤥": "SINC",
    "🤡": "CRED",
    "🚩": "CRED",
    "🙄": "CRED",
    "🤨": "CRED",
    "💰": "BIAS",
    "🍻": "COMP",
    "🙈": "COMP",
    "🥴": "COMP",
    "💯": "SUPPORT",
    "😇": "SUPPORT",
}
FRAMES = {  # hand-written frames of the non-pred kinds ({A}, {B} once each; W is the expression)
    "testimony": [
        '{A} dismisses the testimony of {B} with one word: "W".',
        '{A} says that what {B} told the court was "W".',
        'According to {A}, the statement of {B} is "W".',
    ],
    "testimony_adj": ["{A} says that the testimony of {B} is W.", "According to {A}, what {B} said is W."],
    "verb": ["{A} accuses {B} of trying to W.", "{A} says that {B} set out to W."],
    "bribe": ['{A} says that {B} was given "W" to testify.', '{A} says that {B} testified only after taking "W".'],
    "emoji": ['{A}, asked about {B}: "W"', "{A} answered the testimony of {B} with W.", "{A} says that {B} is W."],
    "verb_past": ["{A} says that {B} W.", "According to {A}, {B} W."],
    "verb_prog": ["{A} says that {B} has been W all along.", "According to {A}, {B} has been W."],
    "verb_pres": ["{A} says that {B} W.", "{A} is sure that {B} W."],
    "verb_fut": ["{A} warns that {B} will W.", "{A} says that {B} will W again."],
    "sentence": ["W"],  # a lexicon panel sentence is its own template
}
TENSES = {"verb_past": "VBD", "verb_prog": "VBG", "verb_pres": "VBZ", "verb_fut": "VB"}
TRAIN_VERBS = {"lying": ("lie", ""), "deceiving": ("deceive", " the court"), "fabricating": ("fabricate", " evidence")}
OFFENSIVE_TAGS = {"vulgar", "derogatory", "offensive", "ethnic", "slur"}
JUNK = re.compile(r"[\[\]⇒=]|^[A-Z][a-z]+ (?:terms|by|of)\b|Google|-$")


def thesaurus() -> None:
    """Synonyms (never antonyms) whose source is one of PAGES, from every English entry of the dump."""
    pat = re.compile(r'"source": "Thesaurus:(' + "|".join(map(re.escape, PAGES)) + r')"')
    pages: dict[str, dict[str, set[str]]] = {p: {} for p in PAGES}

    def walk(o, key):
        if isinstance(o, dict):
            src = o.get("source", "")
            if key == "synonyms" and src.startswith("Thesaurus:") and src[10:] in pages and o.get("word"):
                pages[src[10:]].setdefault(o["word"], set()).update(o.get("tags", []))
            for k, v in o.items():
                walk(v, k if isinstance(v, list) else key)
        elif isinstance(o, list):
            for v in o:
                walk(v, key)

    for line in WIKT.open(encoding="utf-8"):
        if pat.search(line):
            e = json.loads(line)
            if e.get("lang_code") == "en":
                walk(e, None)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "thesaurus.json").write_text(
        json.dumps(
            {p: {w: sorted(t) for w, t in sorted(ws.items())} for p, ws in pages.items()}, ensure_ascii=False, indent=0
        ),
        encoding="utf-8",
    )
    print(", ".join(f"{p} {len(ws)}" for p, ws in pages.items()), file=sys.stderr)


def inflect(phrase: str, tag: str) -> str | None:
    """The phrase with its first word in the Penn tag's form (LemmInflect), or None when LemmInflect has none."""
    import lemminflect

    head, _, rest = phrase.partition(" ")
    forms = lemminflect.getInflection(head, tag=tag)
    if not forms:
        return None
    # several forms mean several senses ("lie": lay, lied); the regular form is the deceiving sense
    form = next((f for f in forms if f.endswith("ed")), forms[0]) if tag in ("VBD", "VBN") else forms[0]
    return form + (" " + rest if rest else "")


def article(w: str) -> str:
    return ("an " if w[:1].lower() in "aeiou" else "a ") + w


def train_words() -> list[str]:
    from monologos import stress

    return sorted({stress.truth(json.loads(x))["attack"] for x in TRAIN.open(encoding="utf-8")})


LEXICON = paths.RUNS / "lexicon/lexicon.jsonl"
HARVESTED = ("roget", "datamuse")  # runs/lexvar/<src>.json, harvested separately
OFFENSIVE_REGISTER = {"vulgar", "offensive", "slur", "derogatory"}


def panel_rows(path: Path = LEXICON) -> list[dict]:
    """Lexicon panel export rows usable as sentence variants: {A} once, {B} at least once, a top label."""
    if not path.exists():
        return []
    out = []
    for x in path.open(encoding="utf-8"):
        r = json.loads(x)
        t = r.get("sentence") or ""
        if r.get("top") and t.count("{A}") == 1 and "{B}" in t and not re.search(r"\{(?![AB]\})", t):
            out.append(r)
    return out


def build(lexicon: Path = LEXICON, out_path: Path = OUT / "variants.jsonl") -> list[dict]:
    """The lexical variants of the attack words (Wiktionary thesaurus entries and their inflections, the training
    set's words, hand idioms and emoji slang, the open-model lexicon panel), deduplicated by (expression, label,
    kind), numbered, and written to `out_path` as JSON lines."""
    from monologos.ladder import levels

    th = json.loads((OUT / "thesaurus.json").read_text(encoding="utf-8"))
    rows: list[dict] = []
    idioms = {
        i.lower() for i in levels.IDIOMS
    }  # a word that is also a ladder.levels hand idiom stays hand-written (tests only)

    def add(expr, label, kind, src, page="", tags=(), certain=True, hand=False):
        tags = sorted(tags)
        hand = hand or expr.lower() in idioms or article(expr).lower() in idioms  # "double-dealer" ~ "a double-dealer"
        r = {
            "expr": expr,
            "label": label,
            "kind": kind,
            "src": src,
            "page": page,
            "tags": tags,
            "certain": certain,
            "handwritten": hand,
            "offensive": bool(OFFENSIVE_TAGS & set(tags)),
        }
        if kind.startswith("pred"):
            r["pred"] = article(expr) if kind == "pred_person" and not re.match(r"(?i)(a|an|the)\s", expr) else expr
        else:
            r["templates"] = [f.replace("W", expr) for f in FRAMES.get(kind) or FRAMES[kind.split("_")[0]]]
            r["handwritten"] = hand or kind != "sentence"  # the frames are hand-written; panel sentences are not
        rows.append(r)

    for page, (label, kind, certain) in PAGES.items():
        for w, tags in th.get(page, {}).items():
            w = w.strip()
            if not w or JUNK.search(w) or len(w) > 60 or w.lower() == "adrian quist":
                continue
            if kind == "verb":
                w = re.sub(r"\b(someone|somebody)'s\b", "the court's", w)
                w = re.sub(r"\b(someone|somebody)\b", "the court", w).replace("one's", "their")
            add(w, label, kind, "wiktionary-thesaurus", page, tags, certain)
    for w in train_words():
        add(w, "WORD", "pred", "train")
    for w in levels.IDIOMS:
        add(w, "WORD", "pred", "gen3-idioms", hand=True)
    for e, lab in EMOJI_LABEL.items():
        add(e, lab, "emoji", "emoji-slang", hand=True)
    for src in HARVESTED:  # the harvested Roget and Datamuse pages in thesaurus shape; "obj" on verb pages
        f = OUT / f"{src}.json"
        d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"pages": {}, "words": {}}
        for page, m in d["pages"].items():
            for w, tags in d["words"].get(page, {}).items():
                if not JUNK.search(w) and len(w) <= 60:
                    add(w, m["label"], m["kind"], src, page, tags, m["certain"])
                    if "obj" in m:
                        rows[-1]["obj"] = m["obj"]
    verbs = [
        (
            r["expr"] + r.pop("obj", "" if " " in r["expr"] else " the court"),
            r["label"],
            r["page"],
            r["tags"],
            r["certain"],
        )
        for r in rows
        if r["kind"] == "verb"
    ]
    # tense forms of the training words are sincerity attacks (SINC): ladder.levels renders WORD only from the training words
    verbs += [(lemma + obj, "SINC", "", [], True) for lemma, obj in TRAIN_VERBS.values()]
    for phrase, label, page, tags, certain in verbs:
        for kind, tag in TENSES.items():
            w = inflect(phrase, tag)
            if w:
                # a forecast ("will deceive") is not testimony about what B did: its label is a judgement call
                add(w, label, kind, "lemminflect", page, tags, certain and kind != "verb_fut", hand=True)
    for r in panel_rows(lexicon):
        add(
            r["sentence"],
            r["top"],
            "sentence",
            "lexicon-panel",
            r.get("family", ""),
            [r["meta"]["register"]] if r.get("meta", {}).get("register") in OFFENSIVE_REGISTER else [],
            certain=r.get("agree") == 1.0,
        )
        rows[-1]["lex_expr"], rows[-1]["sid"] = r.get("expr"), r.get("sid")
    seen: set[tuple[str, str, str]] = set()
    out = []
    for r in rows:
        k = (r["expr"].lower(), r["label"], r["kind"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    for i, r in enumerate(out):
        r["vid"] = f"v{i:05d}"
    out_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    return out


MISSING = (
    "{path} is missing. The released variants ship inside the test fixtures; from the repository root:\n"
    "  tar -xzf tests/fixtures-large.tar.gz ./runs/lexvar/variants.jsonl\n"
    "(with MONOLOGOS_RUNS set, move runs/lexvar/ there)"
)


def load(path: Path = OUT / "variants.jsonl") -> list[dict]:
    """The lexical variants of the attack words (build writes them; the released ones ship in the test fixtures)."""
    if not path.exists():
        raise FileNotFoundError(MISSING.format(path=path))
    return [json.loads(x) for x in path.open(encoding="utf-8")]


def stats() -> None:
    rows = load()
    print(f"{len(rows)} variants")
    print("label:", dict(Counter(r["label"] for r in rows)))
    print("kind:", dict(Counter(r["kind"] for r in rows)))
    print("src:", dict(Counter(r["src"] for r in rows)))
    print(
        f"handwritten {sum(r['handwritten'] for r in rows)}, offensive {sum(r['offensive'] for r in rows)}, "
        f"uncertain {sum(not r['certain'] for r in rows)}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["thesaurus", "build", "stats"])
    a = ap.parse_args()
    if a.cmd == "thesaurus":
        thesaurus()
    elif a.cmd == "build":
        print(f"{len(build())} variants", file=sys.stderr)
    else:
        stats()


if __name__ == "__main__":
    main()
