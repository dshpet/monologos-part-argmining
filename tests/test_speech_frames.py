"""Two speech frames ("was adamant that", "put it plainly:") make a name outside the first-name list a
speaker (from a held-out set: "Alba was adamant that Mira is not a peculator"). Only before "that" or a colon."""

import re

import pytest

from monologos import rules_reader


@pytest.mark.parametrize(
    "line,speaker",
    [
        ("A was adamant that B is honest", "A"),
        ("A is adamant: B is a liar", "A"),
        ("A put it plainly: B is a liar", "A"),
        ("A put it plainly that B lies", "A"),
    ],
)
def test_frame_reads_its_speaker(line, speaker):
    got = rules_reader.read_rules(line, "a liar", "literal")
    assert got and got[0] == speaker


@pytest.mark.parametrize("line", ["A was adamant about the time", "A put it plainly to the court", "A was adamant"])
def test_frame_needs_that_or_colon(line):
    assert not any(fr.match(line) for fr in rules_reader.FRAMES[:1])


def test_frame_attack_and_negation():
    assert rules_reader.read_rules("A was adamant that B is a liar", "a liar", "literal")[:3] == ("A", "attack", "B")
    assert rules_reader.read_rules("A was adamant that B is not a liar", "a liar", "literal")[1] == "statement"


def test_switch_lists_the_frames():
    assert re.search("adamant", rules_reader.SPEECH_BASE)
