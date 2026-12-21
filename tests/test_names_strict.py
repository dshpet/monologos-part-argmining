"""Strict names of the submitted runs: PART_NO_FUZZY=1 keeps one-letter spellings of two speakers apart, the
one-off slip beside a more frequent host included; format noise (case, zero-width) still joins one name; cross-script
look-alikes stay apart as before. Off: the one-edit typo merge (_fuzzy) runs as before."""

import sys

import pytest

from monologos import (
    driver,  # noqa: E402
    people,  # noqa: E402
    pipeline,  # noqa: E402
)


class FirstSpeaks:
    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in ments))
        return ({n: float(n == names[0]) for n in names}, {}) if names else ({}, {})


def speakers(lines, nofuzzy, monkeypatch):
    monkeypatch.setattr(people, "NO_FUZZY", nofuzzy)
    prompt = (
        "The following is a reasoning puzzle. Now consider the following facts:\n\n"
        + "\n".join(lines)
        + "\n\nBelieve each witness, unless there is believable testimony that the witness is not reliable."
        "\nIs it true that the bus was red?"
    )
    return sorted(pipeline.read(prompt, FirstSpeaks(), "LIT", multi=True)[1]["speakers"])


SLIP = [
    "Jayden says that the bus was red.",
    "Jayden says that the sky was grey.",
    "Jaden says that the road was wet.",
    "Mia says that the car was blue.",
]
EQUAL = ["Jayden says that the bus was red.", "Jaden says that the road was wet.", "Mia says that the car was blue."]


@pytest.mark.parametrize("lines", [SLIP, EQUAL], ids=["one-off-slip-beside-host", "equal-counts"])
def test_off_merges_the_one_letter_spellings(lines, monkeypatch):
    assert speakers(lines, False, monkeypatch) == ["Jayden", "Mia"]


@pytest.mark.parametrize("lines", [SLIP, EQUAL], ids=["one-off-slip-beside-host", "equal-counts"])
def test_on_keeps_them_apart(lines, monkeypatch):
    assert speakers(lines, True, monkeypatch) == ["Jaden", "Jayden", "Mia"]


@pytest.mark.parametrize("second", ["JAYDEN", "Jay​den"], ids=["case", "zero-width"])
def test_on_format_noise_still_one_name(second, monkeypatch):
    lines = ["Jayden says that the bus was red.", f"{second} says that the road was wet."]
    assert speakers(lines, True, monkeypatch) == ["Jayden"]


def test_on_cross_script_lookalike_unchanged(monkeypatch):
    lines = ["Ivan says that the bus was red.", "Ivаn says that the road was wet."]
    assert speakers(lines, True, monkeypatch) == speakers(lines, False, monkeypatch)


@pytest.mark.parametrize(
    "quoted", ["'Jayden' says", "‘Jayden’ says", '"Jayden" says'], ids=["straight", "curly", "double"]
)
def test_on_quoted_name_is_the_same_name(quoted, monkeypatch):
    # a generated row: "'Maylin' argued" was read as a second person "Maylin'" under NOFUZZY
    lines = ["Jayden says that the bus was red.", f"{quoted} that the road was wet.", "Mia says that the car was blue."]
    assert speakers(lines, True, monkeypatch) == speakers(lines, False, monkeypatch)
    assert not any("'" in s or "’" in s for s in speakers(lines, True, monkeypatch))


def test_no_fuzzy_flag_is_the_env_switch(monkeypatch, tmp_path):
    # pipeline --no-fuzzy sets people.NO_FUZZY for the whole process and keeps fuzzy on for edge quotes
    monkeypatch.setattr(people, "NO_FUZZY", False)
    assert driver.cli_fuzzy(True) is True and people.NO_FUZZY is False
    assert driver.cli_fuzzy(False) is True and people.NO_FUZZY is True
    seen = []

    class Stop(Exception):
        pass

    def record(fuzzy):  # main hands the parsed flag to cli_fuzzy before any work
        seen.append(fuzzy)
        raise Stop

    with monkeypatch.context() as m, pytest.raises(Stop):
        m.setattr(driver, "cli_fuzzy", record)
        (tmp_path / "none.jsonl").write_text("")
        m.setattr(sys, "argv", ["pipeline", "passes", str(tmp_path / "none.jsonl"), "--no-fuzzy"])
        driver.main()
    assert seen == [False]
    lines = SLIP
    monkeypatch.setattr(people, "NO_FUZZY", False)
    driver.cli_fuzzy(False)
    prompt = (
        "The following is a reasoning puzzle. Now consider the following facts:\n\n"
        + "\n".join(lines)
        + "\n\nBelieve each witness, unless there is believable testimony that the witness is not reliable."
        "\nIs it true that the bus was red?"
    )
    assert sorted(pipeline.read(prompt, FirstSpeaks(), "LIT", multi=True)[1]["speakers"]) == ["Jaden", "Jayden", "Mia"]


# inputs from an independent review, with the strict name switches of the submitted runs on.


class NoAttacks:
    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in ments))
        return ({n: float(k == 0) for k, n in enumerate(names)}, {}) if names else ({}, {})


def believed(lines, monkeypatch, fuzzy=True):
    for k in ("ROSTER_APART", "TESTIFIERS_APART", "TESTIFIERS_APART_ALL", "SPEAKERS_APART", "NO_FUZZY", "ID_STRICT"):
        monkeypatch.setattr(people, k, True)
    prompt = (
        "The following is a reasoning puzzle. Now consider the following facts:\n\n"
        + "\n".join(lines)
        + "\n\nBelieve each witness, unless there is believable testimony that the witness is a liar."
        "\nWho are the witnesses that are believed?"
    )
    return sorted(pipeline.read(prompt, NoAttacks(), "LIT", multi=True, fuzzy=fuzzy)[0])


def test_declared_alias_protects_only_its_pair(monkeypatch):
    # "Judge Nolan is also known as Nole" joins Judge Nolan and Nole, not the separately speaking Nolan
    lines = [
        "Judge Nolan is also known as Nole.",
        "Witness Judge Nolan says that Nolan is a liar",
        "Witness Nolan says that the bus was red",
        "Witness Bob says that the road was wet",
    ]
    assert believed(lines, monkeypatch) == ["Bob", "Judge Nolan"]


@pytest.mark.parametrize("roster", [True, False], ids=["roster", "no-roster"])
def test_lookalike_spellings_are_one_person(roster, monkeypatch):
    # Cyrillic-А "Аlice" is a surface variant of Alice, listed or not
    lines = [
        "Witness Alice says that Bob is a liar",
        "Witness Аlice says that the bus was red",
        "Witness Bob says that the bus was red",
    ]
    if roster:
        lines = ["The witnesses are: Alice, Аlice, Bob."] + lines
    assert believed(lines, monkeypatch) == ["Alice"]


@pytest.mark.parametrize("fuzzy", [True, False])
def test_edge_quotes_join_whatever_the_fuzzy_flag(fuzzy, monkeypatch):
    # "'Maylin'" is Maylin, also when People runs with fuzzy=False
    lines = [
        "Witness 'Maylin' says that Bob is a liar",
        "Witness Maylin says that the bus was red",
        "Witness Bob says that the bus was red",
    ]
    assert believed(lines, monkeypatch, fuzzy) == ["Maylin"]


def test_spelling_coalesce_keeps_titled_people_that_share_a_bare_surname(monkeypatch):
    # under TITLES_APART "Insp. Larsen", "Br. Larsen" and "Prof. Larsen" each carry the bare
    # form "Larsen"; one shared string is no surface variant, so _coalesce_spellings must not join them
    for k in (
        "ROSTER_APART",
        "TESTIFIERS_APART",
        "TESTIFIERS_APART_ALL",
        "SPEAKERS_APART",
        "NO_FUZZY",
        "ID_STRICT",
        "TITLES_APART",
    ):
        monkeypatch.setattr(people, k, True)
    lines = ["Witness Insp. Larsen says that Cy lied", "Br. Larsen declared that Prof. Larsen is lying"]
    got = {e.canon for e in people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool()).ents}
    assert {"Insp. Larsen", "Br. Larsen", "Prof. Larsen"} <= got


def test_answer_names_lose_edge_quotes(monkeypatch):
    # floor nat-ctl-dev-control-gemma4-21: "'Noah' argued that ..." is Noah's only mention; the answer was "Noah'"
    lines = [
        "'Noah' argued that Bob is a liar",
        "Witness O'Brien says that the bus was red",
        "Witness Bob says that the road was wet",
    ]
    got = believed(lines, monkeypatch)
    assert "Noah" in got and not any(x.startswith(("'", "‘")) or x.endswith(("'", "’")) for x in got)
    assert "O'Brien" in got
