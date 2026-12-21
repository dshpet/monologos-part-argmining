"""PART_HEARSAY: hearsay through a reporter who is not a named witness. Under LIT a line attacks only when its speaker
asserts P of someone; "Witness A says that her roommate told her that B is P" reports the roommate's assertion, so A
does not attack B (such lines carry gold SINC, no attack). Off, the rules read the trailing clause "B is P" as A's
own (pipeline.rules_pair) and hearsay_guard leaves it, since the reporter is unnamed. A report the speaker endorses ("as her
roommate told her, B is P") and the speaker's own telling stay attacks."""

import re

import pytest

from monologos import pipeline  # noqa: E402

P = "a liar"
HEARSAY = [
    "Witness A says that her roommate told her that B is a liar",
    "Witness A says that a REL told them that B is a liar".replace("REL", "former colleague"),
    "A testified that an old friend told him that B is a liar",
    "A swore under oath that their own partner told them that B is a liar",
    "A told the court that a neighbour told her that B is a liar",
    "According to A, his own neighbour told him that B is a liar",
    "In A's words, a friend told them that B is a liar",
    "Witness A says she heard from a neighbour that B is a liar",
    "Witness A says that he heard that B is a liar",
    "Witness A says that, according to her roommate, B is a liar",
    "A's friend said that B is a liar",
    "Witness A says that C's friend told her that B is a liar",
    "Witness A says that the guard told the court that B is a liar",
]
OWN = [  # the speaker asserts P of B: an attack under LIT
    "Witness A says that, as her roommate told her, B is a liar",  # endorsed report
    "Witness A says that B is a liar",
    "According to A, B is a liar",
    "In A's words, B is a liar",
    "A told her that B is a liar",
    "A told the court that B is a liar",
    "Witness A says she told them that B is a liar",
    "Witness A says that her roommate B is a liar",  # possessive: own testimony
    "Witness A says that her roommate, B, is a liar",
    "The court heard from A that B is a liar",
    "A's testimony stated that B is a liar",
    "Witness A says that she and her colleague said that B is a liar",  # joint: A says it too
    "Witness A says that her roommate told her the car was red and that B is a liar",
]


def guard(text, on, monkeypatch):
    monkeypatch.setattr(pipeline, "HEARSAY_UNNAMED", on)
    pms = [(m.start(), m.end(), "p" + m.group().lower()) for m in re.finditer(r"(?<![\w'])[ABC](?!\w)", text)]
    pair = {("pa", "pb"): {x: float(x == "PRED") for x in pipeline.LABELS}}
    out = pipeline.hearsay_guard(text, pms, pair, "pa", {"PRED"}, 0.5)
    d = out[("pa", "pb")]
    return max(d, key=d.__getitem__)


@pytest.mark.parametrize("text", HEARSAY)
def test_on_takes_an_unnamed_reporters_claim_away(text, monkeypatch):
    assert guard(text, True, monkeypatch) == "OTHER"


@pytest.mark.parametrize("text", OWN)
def test_on_keeps_the_speakers_own_assertion(text, monkeypatch):
    assert guard(text, True, monkeypatch) == "PRED"


@pytest.mark.parametrize("text", HEARSAY[:11] + OWN)
def test_off_is_the_old_guard(text, monkeypatch):
    assert guard(text, False, monkeypatch) == "PRED"  # unnamed reporters were never caught


def test_named_reporter_is_the_old_guard_either_way(monkeypatch):
    text = "Witness A says that C told her that B is a liar"
    assert guard(text, False, monkeypatch) == guard(text, True, monkeypatch) == "OTHER"


def test_rules_first_still_reads_the_clause_off(monkeypatch):
    """The cause: rules_pair reads the trailing "B is P" of a hearsay line as the speaker's attack (PRED 1.0 over any
    scorer); the guard runs after it and is what takes it away."""
    text = "Witness A says that her roommate told her that B is a liar"
    pms = [(8, 9, "pa"), (47, 48, "pb")]
    assert text[8] == "A" and text[47] == "B"
    assert pipeline.rules_pair(text, pms, P) == (None, "pb")


def test_below_threshold_pairs_are_untouched(monkeypatch):
    monkeypatch.setattr(pipeline, "HEARSAY_UNNAMED", True)
    text = HEARSAY[0]
    pms = [(m.start(), m.end(), "p" + m.group().lower()) for m in re.finditer(r"(?<![\w'])[AB](?!\w)", text)]
    pair = {("pa", "pb"): {x: float(x == "OTHER") for x in pipeline.LABELS}}
    assert pipeline.hearsay_guard(text, pms, pair, "pa", {"PRED"}, 0.5) == pair


def test_switch_reads_the_environment():
    import os

    assert pipeline.HEARSAY_UNNAMED == (os.environ.get("PART_HEARSAY") == "1")


@pytest.mark.parametrize("text", HEARSAY)
def test_on_leaves_r1_policies_alone(text, monkeypatch):
    """Under R1 (and the other non-literal policies) the generators' gold keeps an unnamed reporter's line SINC."""
    monkeypatch.setattr(pipeline, "HEARSAY_UNNAMED", True)
    pms = [(m.start(), m.end(), "p" + m.group().lower()) for m in re.finditer(r"(?<![\w'])[ABC](?!\w)", text)]
    labs = pipeline.generator.RUN_POLICIES["R1"]
    pair = {("pa", "pb"): {x: float(x == "SINC") for x in pipeline.LABELS}}
    old = text.startswith("Witness A says that C's") or text.startswith("Witness A says that C told")
    assert (pipeline.hearsay_guard(text, pms, pair, "pa", labs, 0.5) == pair) or old
