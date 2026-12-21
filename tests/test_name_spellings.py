"""Two spellings that each testify in their own frame are two people ("Judge Nolan" / "Nolan", "Kaylin" /
"Kaylin Mallory", "Jaden" / "Jayden" written equally often). Rows come from the generated ladder sets by ID; no puzzle
text or gold is written here. Controls: generated rows whose merges (declared aliases, typing slips, a bare name that
only appears as a target) the fix must keep."""

import json
import re

import pytest
from paths import FIX

from monologos import (
    driver,  # noqa: E402
    people,
    pipeline,
)


@pytest.fixture(autouse=True)
def _apart(monkeypatch):
    monkeypatch.setattr(people, "SPEAKERS_APART", True)  # PART_SPEAKERS_APART=1


D05 = FIX / "runs/run2/d05"


def _rows(receipt):
    recs = json.loads((D05 / receipt).read_text())["records"]
    by_set: dict[str, set[str]] = {}
    for r in recs:
        by_set.setdefault(r["set"], set()).add(r["id"])
    out = []
    for s, ids in sorted(by_set.items()):
        rows = [json.loads(x) for x in (FIX / s).open() if x.strip()]
        found = [r for r in rows if r["id"] in ids]
        assert {r["id"] for r in found} == ids, s
        out += found
    return out


REGAINED = _rows("regained-d05.json")
CONTROLS = _rows("controls-d05.json") if (D05 / "controls-d05.json").exists() else []


def _answers(row):
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    multi, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True)
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    binary, _ = driver.answer(row["binary_prompt"], scorer, "LIT", False)
    return sorted(multi), binary


@pytest.mark.parametrize("row", REGAINED, ids=[r["id"] for r in REGAINED])
def test_d05_speaking_spellings_are_two_people(row):
    gold = row["gold"]["LIT"]
    assert _answers(row) == (sorted(gold["multi_label"]), gold["binary"])


def test_d05_switch_off_keeps_m5_merges(monkeypatch):
    """PART_SPEAKERS_APART unset: the people pass joins the speaking spellings as the earlier default did."""
    monkeypatch.setattr(people, "SPEAKERS_APART", False)
    row = next(r for r in REGAINED if _speaking_pairs(r)[0])
    pairs, _, ppl = _speaking_pairs(row)
    titled, bare = pairs[0] if pairs else (None, None)
    assert not pairs or ppl.by_form[titled] == ppl.by_form[bare]


@pytest.mark.parametrize("row", CONTROLS, ids=[r["id"] for r in CONTROLS])
def test_d05_controls_keep_their_merges(row):
    gold = row["gold"]["LIT"]
    assert _answers(row) == (sorted(gold["multi_label"]), gold["binary"])


def _speaking_pairs(row):
    """(titled form, bare form) pairs of one core that both testify, from the people pass."""
    p = pipeline.parse(row["multi_label_prompt"], True)
    ppl, *_ = pipeline.build_people(p, "rules", None, True)
    spoken = ppl.spoken
    return (
        [
            (a, b)
            for a in spoken
            for b in spoken
            if people.title_of(a) and not people.title_of(b) and people.core(a) == b
        ],
        p,
        ppl,
    )


def test_d05_two_rank_titles_stay_one_person():
    """A mechanical variant of a regained row: the bare speaker gets a second rank title ("Officer Nolan" beside
    "Judge Nolan"); the generators vary one person's rank titles, so the two stay one entity."""
    for row in REGAINED:
        pairs, p, ppl = _speaking_pairs(row)
        if not pairs:
            continue
        titled, bare = pairs[0]
        assert ppl.by_form[titled] != ppl.by_form[bare], row["id"]
        other = next(
            t
            for t in people.TITLE_WORDS
            if people.title_of(f"{t} {bare}") not in (None, "courtesy")
            and people.title_of(f"{t} {bare}") != people.title_of(titled)
        )
        lines = [re.sub(rf"^(\W*Witness\s+){re.escape(bare)}(?=\s)", rf"\g<1>{other} {bare}", ln) for ln in p.lines]
        assert lines != p.lines, row["id"]
        varied = people.People(lines, [])
        forms = [f for f in varied.spoken if people.core(f) == bare]
        assert len(forms) == 2 and len({varied.by_form[f] for f in forms}) == 1, (row["id"], forms)
        return
    pytest.fail("no regained row with a titled and a bare speaker")
