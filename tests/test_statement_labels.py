"""The rules reader (rules_reader) on "Statement N:" labels and the speaker frames "It was X who ...",
"In court, X declared ...". Every puzzle is ladder data (tests/fixtures/runs/run2/ladder/sets) or built by the
ladder's generator (ladder/genx.py, fresh seeds 9401-9410), gold by construction and checked with ladder/refsolve.py.
Rows are chosen by construction fields (genx dimensions D13 = label layout, D02 = speaker frame), never by their
words."""

import json
import re
import sys

import pytest
from paths import FIX  # noqa: E402

RUN = FIX / "runs/run2"  # fixtures taken from the submitted system's development sets
from monologos import (
    claim_nli,  # noqa: E402
    reference_reader,  # noqa: E402
)

claim_nli.configure("off")
reference_reader.configure("off")
import genx  # noqa: E402
import refsolve  # noqa: E402

from monologos import rules_reader  # noqa: E402

SETS = RUN / "ladder" / "sets"
LABEL = re.compile(r"(?i)^(?:statement|testimony|fact|item|line|claim)\s*#?\d+\s*[:.)-]")


def rows(rel: str) -> list[dict]:
    return [json.loads(x) for x in (SETS / rel).open() if x.strip()]


def built(spec: str, seed: int, n: int) -> list[dict]:
    out = genx.gen_set("stmt", genx.parse_spec(spec), seed, n)
    assert all(refsolve.check(r) is True for r in out)
    return out


def read(row: dict, multi: bool):
    got, _ = rules_reader.answer(
        row["multi_label_prompt" if multi else "binary_prompt"],
        mode="rules",
        model="",
        memo={},
        policy="literal",
        multi=multi,
    )
    if multi and isinstance(got, str) and got.startswith("["):
        got = json.loads(got)
    return sorted(got) if isinstance(got, list) else got


def gold(row: dict, multi: bool):
    g = row["gold"]["LIT"]
    return sorted(g["multi_label"]) if multi else g["binary"]


# ---------------------------------------------------------------- 1. "Statement N:" labels (D13 hard)
LABEL_LADDER = [
    r
    for rel in ("meta/base-T2.jsonl", "meta/base-T3.jsonl", "meta/base-T4.jsonl")
    for r in rows(rel)
    if r["spec"].get("D13") == "hard"
][:40]
LABEL_BUILT = built("D13=hard", 9401, 30)


def test_label_rows_exist():
    assert len(LABEL_LADDER) >= 10 and len(LABEL_BUILT) == 30


@pytest.mark.parametrize("row", LABEL_LADDER + LABEL_BUILT, ids=lambda r: r["id"])
@pytest.mark.parametrize("multi", [True, False])
def test_no_parsed_line_keeps_its_label(row, multi):
    p = rules_reader.parse(row["multi_label_prompt" if multi else "binary_prompt"], multi, frames=True)
    assert not [ln for ln in p.lines if LABEL.match(ln)]


@pytest.mark.parametrize("row", LABEL_BUILT, ids=lambda r: r["id"])
def test_label_only_rows_read_like_unlabelled(row):
    """D13=hard with every other dim at baseline: the labels are the only difficulty."""
    assert read(row, True) == gold(row, True)
    assert read(row, False) == gold(row, False)


def test_label_strip_keeps_list_and_bold_forms():
    """The label after a list mark and in bold (pipeline); text built from a generated row's statement."""
    text = LABEL_BUILT[0]["statements"][0]["text"]
    for raw in (f"Statement 1: {text}", f"- Statement 12: {text}", f"**Statement 3:** {text}", f"3. Fact 3. {text}"):
        assert rules_reader.clean(raw, frames=True) == rules_reader.clean(text, frames=True)


# ---------------------------------------------------------------- 2. speaker frames (D02 hard)
FRAME_BUILT = built("D02=hard", 9402, 40)
FRAME_BUILT += built("D02=extreme", 9403, 40)
KINDS = re.compile(r"^It was |^In court, |^According to the transcript, |, (?:said|added|told the court) [^,]+\.$")


def test_frame_rows_exist():
    assert sum(bool(KINDS.search(st["text"])) for r in FRAME_BUILT for st in r["statements"]) >= 20


@pytest.mark.parametrize("row", FRAME_BUILT, ids=lambda r: r["id"])
def test_every_framed_speaker_is_read(row):
    """Each statement written with a cleft or court frame yields its construction speaker."""
    p = rules_reader.parse(row["multi_label_prompt"], True, frames=True)
    for st in row["statements"]:
        if st.get("speaker") and KINDS.search(st["text"]):
            text = st["text"].rstrip(".")
            trail = re.search(r", (?:said|added|told the court) [^,]+$", text)
            content = text[: trail.start()] if trail else re.split(r" that |, ", text, maxsplit=1)[-1]
            content = content.split(" that ", 1)[
                -1
            ]  # "In court, A averred that C": the rules path reads "A said that C"
            heads = {n for ln in p.lines if content in ln for _, _, n in rules_reader.speech_names(ln)[:1]}
            assert st["speaker"] in heads, (content, heads)


@pytest.mark.parametrize("row", FRAME_BUILT, ids=lambda r: r["id"])
def test_frame_rows_multi(row):
    assert read(row, True) == gold(row, True)


# ---------------------------------------------------------------- 3. ladder rows with both
BOTH_LADDER = [
    r
    for rel in ("meta/base-T2.jsonl", "meta/base-T3.jsonl")
    for r in rows(rel)
    if r["spec"].get("D13") == "hard"
    and r["spec"].get("D02") == "hard"
    and r["spec"].get("D01") in ("baseline", "hard")
]  # D01 mild/extreme wraps lines (a separate gap)


def test_both_rows_exist():
    assert len(BOTH_LADDER) >= 3


@pytest.mark.parametrize("row", BOTH_LADDER, ids=lambda r: r["id"])
def test_both_rows_have_every_gold_speaker(row):
    """Every construction speaker is some parsed line's frame speaker (the people stage of scale/DIAG.md)."""
    p = rules_reader.parse(row["multi_label_prompt"], True, frames=True)
    got = {n for ln in p.lines for _, _, n in rules_reader.speech_names(ln)[:1]}
    assert set(row["gold_speakers"]) <= got, set(row["gold_speakers"]) - got


# ---------------------------------------- 4. pipeline's input is the earlier rules reader's (work-m5), byte for byte
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("part_m5", RUN / "work-m5" / "part.py")
M5 = sys.modules["part_m5"] = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M5)
UNCHANGED = list(
    {
        r["id"]: r
        for r in LABEL_BUILT + FRAME_BUILT + LABEL_LADDER + BOTH_LADDER + built("D02=hard,D13=hard", 9404, 30)
    }.values()
)


def test_cleft_rows_exist():
    assert sum(st["text"].startswith("It was ") for r in UNCHANGED for st in r["statements"]) >= 10


@pytest.mark.parametrize("row", UNCHANGED, ids=lambda r: r["id"])
@pytest.mark.parametrize("multi", [True, False])
def test_default_parse_is_m5(row, multi):
    """pipeline calls rules_reader.parse without `frames`: lines, claim and question as the earlier rules reader reads
    them."""
    prompt = row["multi_label_prompt" if multi else "binary_prompt"]
    a, b = rules_reader.parse(prompt, multi), M5.parse(prompt, multi)
    assert (a.lines, a.claim, a.question, a.multi) == (b.lines, b.claim, b.question, b.multi)


@pytest.mark.parametrize("row", UNCHANGED, ids=lambda r: r["id"])
def test_default_clean_is_m5(row):
    """Every statement, cleft, court frame, trailing tag and label form included, in every list and bold form."""
    for st in row["statements"]:
        t = st["text"]
        for raw in (t, f"- {t}", f"> {t}", f"Statement 1: {t}", f"**Fact 2.** {t}", f"3. Item #4) {t}"):
            assert rules_reader.clean(raw) == M5.clean(raw), raw


@pytest.mark.parametrize(
    "row",
    [r for r in UNCHANGED if any(st["text"].startswith("It was ") for st in r["statements"])][:20],
    ids=lambda r: r["id"],
)
def test_cleft_rules_path_differs_v3_path_not(row):
    """The rules path reads the cleft as its speaker's line; the default path leaves the cleft as the earlier rules
    reader does."""
    for st in row["statements"]:
        if st["text"].startswith("It was ") and st.get("speaker"):
            assert rules_reader.clean(st["text"]) == M5.clean(st["text"])
            assert rules_reader.clean(st["text"], frames=True).startswith(st["speaker"])
