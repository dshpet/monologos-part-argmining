"""Speech verbs mined from open lexical resources (src/monologos/lexwords.json, scripts/lexicon/build.py and
SOURCES.tsv) parse in both readers. Each class is tested with code-made variants of generated ladder rows: every
"<speech verb> that" of a row is replaced by one mined verb, inflected as the verb it replaces (Wiktionary forms in
lexwords.json), in both prompts and the statement texts, and both readers must still give the row's gold answers.
The guards are tested too: every mined form is speech only before "that" or a colon, a noun-guarded form
("remarks") never after a determiner or a possessive, no mined form is a person name, and the excluded classes
(polarity, question, hedge, hearsay, person name) stay out.
Run from the repository root."""

import json
import os
import re
import subprocess
import sys

import pytest
from paths import FIX, SRC  # noqa: E402

if os.environ.get("PART_LEXWORDS") != "1":  # the switch is read at import; the suite's default process has it off
    pytest.skip(
        "mined speech verbs are an option: run with PART_LEXWORDS=1 pytest tests/test_speech_lexicon.py",
        allow_module_level=True,
    )
TREE = SRC
from monologos import (
    claim_nli,  # noqa: E402
    driver,  # noqa: E402
    pipeline,  # noqa: E402
    reference_reader,  # noqa: E402
    rules_reader,  # noqa: E402
)

claim_nli.configure("off")
reference_reader.configure("off")
RUN = FIX / "runs/run2"  # fixtures taken from the submitted system's development sets
LW = json.loads((SRC / "lexwords.json").read_text())
SOURCES = [
    dict(zip(h, r))
    for h, *rs in [[ln.split("\t") for ln in (RUN / "lexicon/SOURCES.tsv").read_text().splitlines()]]
    for r in rs
]
SET = RUN / "ladder/sets/unit/u-D01-hard.jsonl"
SEEN = "says|stated"
VERB_AT = re.compile(rf"\b({SEEN})(?= that\b)")
SPEECH = re.compile(rf"\b(?:{rules_reader.SPEECH})\b", re.I)


def forms_of(lemma: str) -> dict[str, str]:
    """{"VBZ": ..., "VBD": ...} of a mined lemma, from lexwords.json (3rd person present ends in -s)."""
    fs = [
        f
        for tier in ("speech_plain", "speech_that", "speech_noun_guarded")
        for f, lem in LW[tier].items()
        if lem == lemma
    ]
    fs += [r["form"] for r in SOURCES if r["lemma"] == lemma and r["decision"] == "known"]
    pres = [f for f in fs if f.endswith("s") and not f.endswith("ed")]
    past = [f for f in fs if f not in pres]
    return {"says": pres[0] if pres else "", "stated": past[0] if past else ""}


def variant(row: dict, lemma: str) -> dict:
    fs = forms_of(lemma)
    sub = lambda s: VERB_AT.sub(lambda m: fs[m.group(1)], s)  # noqa: E731
    r = dict(row, statements=[dict(st, text=sub(st["text"])) for st in row["statements"]])
    for k in ("binary_prompt", "multi_label_prompt"):
        for old, new in zip(row["statements"], r["statements"]):
            r[k] = r[k].replace(old["text"].rstrip("."), new["text"].rstrip("."))
    return r


def rows(n: int = 2) -> list[dict]:
    out = [json.loads(x) for x in SET.open() if x.strip()]
    return [r for r in out if {"says", "stated"} <= set(VERB_AT.findall(r["multi_label_prompt"]))][:n]


ROWS = rows()


def answers(row: dict) -> tuple[str, list[str], list[str]]:
    sc = pipeline.OraclePairs()
    sc.use(row)
    b, _ = driver.answer(row["binary_prompt"], sc, "LIT", False, 300)
    m, _ = driver.answer(row["multi_label_prompt"], sc, "LIT", True, 300)
    rm, _ = rules_reader.answer(
        row["multi_label_prompt"], mode="rules", model="", memo={}, policy="literal", multi=True
    )
    return b, m, rm


def lemmas(tier: str) -> list[str]:
    return sorted({lem for lem in LW[tier].values() if all(forms_of(lem).values())})


@pytest.mark.parametrize("tier", ["speech_plain", "speech_that", "speech_noun_guarded"])
def test_tier_not_empty(tier):
    assert len(lemmas(tier)) >= 20, tier


@pytest.mark.parametrize(
    "lemma", sorted(set(lemmas("speech_plain") + lemmas("speech_that") + lemmas("speech_noun_guarded")))
)
def test_variant_rows_keep_gold(lemma):
    for row in ROWS:
        v = variant(row, lemma)
        assert v["multi_label_prompt"] != row["multi_label_prompt"], lemma
        gold = v["gold"]["LIT"]
        b, m, rm = answers(v)
        assert (b, sorted(m)) == (gold["binary"], sorted(gold["multi_label"])), (lemma, row["id"], "v3", b, m)
        assert sorted(rm) == sorted(gold["multi_label"]), (lemma, row["id"], "rules", rm)


@pytest.mark.parametrize("form", sorted(LW["speech_plain"]) + sorted(LW["speech_that"]))
def test_mined_form_only_before_that_or_colon(form):
    assert SPEECH.search(f"Bo {form} that Cy is lying"), form
    assert SPEECH.search(f"Bo {form}: Cy is lying"), form
    assert not SPEECH.search(f"Bo {form} the letter"), form
    assert not SPEECH.search(f"Bo {form} some corroborating circumstances"), form
    assert not re.fullmatch(rf"(?:{rules_reader.SPEECH})", form, re.I), form
    assert rules_reader.speech_frame(f"Bo {form} the letter to Cy.") is None, form


def _build():
    import importlib.util

    spec = importlib.util.spec_from_file_location("lexbuild", SRC.parents[1] / "scripts/lexicon/build.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def NAMES():
    """Person names from the lexicon build inputs (MONOLOGOS_LEXICONS: NLTK names, nicknames); skipped without them."""
    try:
        return _build().person_names()
    except FileNotFoundError as e:
        pytest.skip(f"lexicon build inputs not present: {e.filename}")


def test_names_sources_loaded(NAMES):
    srcs = set(NAMES.values())
    assert {"nltk-names", "nicknames", "train-names"} <= srcs, srcs
    assert "miles" in NAMES


@pytest.mark.parametrize("tier", ["speech_plain", "speech_that", "speech_noun_guarded"])
def test_no_listed_form_is_a_person_name(tier, NAMES):
    clash = sorted(f for f, lem in LW[tier].items() if f.lower() in NAMES or lem.lower() in NAMES)
    assert not clash, clash


def test_name_excluded_forms_are_not_speech():
    rows = [r for r in SOURCES if r["decision"] == "excluded" and r["reason"].startswith("person name")]
    assert rows
    for r in rows:
        assert not re.fullmatch(rf"(?:{rules_reader.SPEECH})", r["form"], re.I), r["form"]
        assert not SPEECH.search(f"Bo {r['form']} that Cy is lying"), r["form"]


@pytest.mark.parametrize("name", ["Miles", "Mark", "Bill", "Grant", "Will", "Carol", "Faith"])
def test_name_before_that_keeps_its_speaker(name):
    """A witness whose first name is a word: "Witness Miles Corinna observed that ..." reads Miles Corinna as one
    speaker in both readers' frames, lower case too."""
    for line in (
        f"Witness {name} Corinna observed that Bo is lying.",
        f"Witness {name.lower()} corinna observed that Bo is lying.",
    ):
        fr = rules_reader.speech_frame(line)
        if fr is not None and "name" in fr.re.groupindex:
            assert fr.group("name").lower().endswith("corinna"), (line, fr.group("name"))


DETERMINERS = [
    "Bo's",
    "Bo’s",
    "the",
    "The",
    "a",
    "an",
    "his",
    "her",
    "their",
    "its",
    "our",
    "my",
    "your",
    "these",
    "those",
]


@pytest.mark.parametrize("form", sorted(LW["speech_noun_guarded"]))
def test_noun_guarded_form(form):
    assert SPEECH.search(f"Bo {form} that Cy is lying"), form
    for d in DETERMINERS:
        assert not SPEECH.search(f"{d} {form} that Cy is lying"), (d, form)
    assert not SPEECH.search(f"Bo {form} the letter"), form


def noun_variant(row: dict, form: str) -> dict | None:
    """A non-attack statement of the row with "<another witness>'s <form> that" put before its content: the noun
    reading, after a possessive, makes no statement by that witness, so the row keeps its gold."""
    st = next((s for s in row["statements"] if s.get("rel") != "attack" and VERB_AT.search(s["text"])), None)
    if st is None:
        return None
    other = next(s["speaker"] for s in row["statements"] if s["speaker"] != st["speaker"])
    m = VERB_AT.search(st["text"])
    text2 = st["text"][: m.end()] + f" that {other}'s {form}" + st["text"][m.end() :]
    v = dict(row, statements=[dict(s, text=text2) if s is st else s for s in row["statements"]])
    for k in ("binary_prompt", "multi_label_prompt"):
        v[k] = row[k].replace(st["text"].rstrip("."), text2.rstrip("."))
        assert v[k] != row[k]
    return v


@pytest.mark.parametrize("form", sorted(LW["speech_noun_guarded"])[::10])
def test_noun_reading_makes_no_speaker(form):
    for row in ROWS:
        v = noun_variant(row, form)
        assert v is not None
        b, m, rm = answers(v)
        gold = row["gold"]["LIT"]
        assert sorted(m) == sorted(gold["multi_label"]) and b == gold["binary"], (form, b, m)
        assert sorted(rm) == sorted(gold["multi_label"]), (form, rm)


@pytest.mark.parametrize("reason", ["polarity", "question", "hedge", "hearsay"])
def test_excluded_classes_stay_out(reason):
    lem = [r["lemma"] for r in SOURCES if r["decision"] == "excluded" and r["reason"] == reason]
    assert lem, reason
    for x in lem:
        for f in {__import__("lemminflect").getInflection(x, tag=t)[0] for t in ("VBZ", "VBD")}:
            if not re.fullmatch(
                rf"(?:{rules_reader.SPEECH_BASE if hasattr(rules_reader, 'SPEECH_BASE') else rules_reader.SPEECH})",
                f,
                re.I,
            ):
                assert not SPEECH.search(f"Bo {f} that Cy is lying"), (reason, x, f)


def test_every_form_sourced():
    """every listed form has its row in SOURCES.tsv with at least one proposing lexical resource."""
    listed = {r["form"]: r for r in SOURCES if r["decision"] in ("plain", "that-only", "noun-guarded")}
    for tier in ("speech_plain", "speech_that", "speech_noun_guarded"):
        for f, lem in LW[tier].items():
            assert f in listed and listed[f]["lemma"] == lem, f
            assert re.search(r"(?:^|;)(?:framenet|verbnet):", listed[f]["sources"]), f


def test_switch_off():
    out = subprocess.run(
        [sys.executable, "-c", "from monologos import rules_reader as r; print(r.SPEECH == r.SPEECH_BASE)"],
        cwd=TREE.parent,
        env=dict(os.environ, PART_LEXWORDS="0"),
        capture_output=True,
        text=True,
    )
    assert out.stdout.strip() == "True", out.stderr[-500:]
