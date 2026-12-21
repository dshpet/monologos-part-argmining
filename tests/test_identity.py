"""Look-alike names (identity.py) and alias lines in other words (people.People._alias_line)."""

import pytest

from monologos import (
    identity,  # noqa: E402
    people,  # noqa: E402
    pipeline,  # noqa: E402
)


@pytest.mark.parametrize(
    "a, b, kind",
    [
        ("Káydénçé", "Kaydence", "fold"),
        ("Kinley", "Kinsley", "edit1_names"),  # two real names: usually two people in the generators' puzzles
        ("Max", "Maxton", "prefix_names"),
        ("Harl", "Harley", "prefix"),  # a truncation that is no name
        ("Ivan", "Emma Ivanov", "prefix_names"),  # a real first name inside a surname: another person
        ("Zadie", "Zadiefelicitymilliesofia", "prefix_names"),  # a real name at the head of a run-on roster
        ("Aud", "Audreyisaiahkyragrace", "prefix"),
        ("Bo", "Bob", None),
        ("Mara", "Victor", None),
    ],
)
def test_kind(a, b, kind):
    assert identity.kind(a, b) == kind


def test_decide_is_certain_when_every_reading_agrees():
    pairs = [{"keep": 0, "merge": 1, "kind": "edit1", "p": 0.8}]
    a, tr = identity.decide(pairs, lambda m: ["A"])
    assert a == ["A"] and tr["certain"] and tr["p_answer"] == 1.0


def test_decide_takes_the_likelier_answer():
    pairs = [{"keep": 0, "merge": 1, "kind": "edit1", "p": 0.3}]
    a, tr = identity.decide(pairs, lambda m: ["A"] if m else ["A", "B"])
    assert a == ["A", "B"] and not tr["certain"] and tr["p_answer"] == pytest.approx(0.7)


def test_contract_follows_chains():
    pairs = [{"keep": 0, "merge": 1}, {"keep": 1, "merge": 2}]
    assert identity.contract(frozenset({0, 1}), pairs) == {1: 0, 2: 0}


@pytest.mark.parametrize(
    "lines, canon, alias",
    [
        (
            [
                "Witness Harley says that the van was red",
                "The name Haro refers to Harley",
                "Saphira says Haro is a liar",
            ],
            "Harley",
            "Haro",
        ),
        (
            ["Witness Harley says that the van was red", "Harley goes by Haro.", "Saphira says Haro is a liar"],
            "Harley",
            "Haro",
        ),
        (["Witness Kai says the van was red", "Bo is another name for Kai.", "Witness Lu says Bo lied"], "Kai", "Bo"),
        (
            [
                "Witness Harley says that the van was red",
                "Harley goes by Haro among friends.",
                "Saphira says Haro is a liar",
            ],
            "Harley",
            "Haro",
        ),
    ],
)
def test_alias_lines_in_other_words(lines, canon, alias):
    ppl = people.People(lines, [], fuzzy=True, pool=pipeline.pool())
    ents = {e.canon or e.forms[0]: e.forms for e in ppl.ents}
    assert alias in ents[canon] and 1 in ppl.nick_lines


@pytest.mark.parametrize(
    "line",
    [
        "Mira called Tom a liar",
        "Mira called Tom insincere, saying they only care about themselves",
        "Mira called Tom hypocritical",
    ],
)
def test_an_accusation_with_called_is_no_alias_line(line):
    ppl = people.People(["Witness Mira says that the van was red", line], [], fuzzy=True, pool=pipeline.pool())
    assert not ppl.nick_lines and len(ppl.ents) == 2


def _pairs(lines, speakers=()):
    ppl = people.People(lines, [], fuzzy=True, pool=pipeline.pool())
    spk = {ppl.find(n) for n in speakers} - {None}
    return ppl, identity.candidates(ppl, lines, spk)


def test_a_testifying_accent_twin_stays_a_second_person():
    # accent and case twins are candidates; a rarer form that testifies itself is another person
    lines = ["Witness José says that the van was red", "Witness Jose says that José lied"]
    _, pairs = _pairs(lines, ["José", "Jose"])
    fold = [c for c in pairs if c["kind"] == "fold"]
    if people.ID_STRICT:  # accents are not format noise: no accent fold is proposed
        assert not any(c["p"] >= 0.5 for c in fold)
        return
    assert fold and all(c["p"] < 0.5 for c in fold)


@pytest.mark.parametrize(
    "lines",
    [
        ["Witness José says that the van was red", "Witness Mila says that Jose lied", "Witness Bo says José lied"],
        ["Witness Zoë says that the van was red", "Witness Mila says that ZOË is a liar", "Witness Bo says Zoë lied"],
    ],
)
def test_a_mention_only_accent_or_case_twin_is_one_person(lines):
    ppl, pairs = _pairs(lines, ["José", "Zoë", "Mila", "Bo"])
    if len(ppl.ents) == 3:  # the people pass already reads them as one
        return
    fold = [c for c in pairs if c["kind"] == "fold"]
    if people.ID_STRICT and "José" in lines[0]:  # an accent twin stays apart under IDSTRICT; a case twin still joins
        assert not any(c["p"] >= 0.5 for c in fold)
        return
    assert fold and fold[0]["p"] >= 0.5
