"""Parser fixes for rosters, line breaks, sentence splits and bare particles or titles (one minimal case per fix, from
failing lines of fresh L2/L3 ladder sets). Run from the repository root."""

import re

import pytest

from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are lying. Now consider the\nfollowing facts:\n\n"
)
Q = '\nFinal question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be believed".'


class Lie:
    """The first name of the rewritten line speaks; it accuses every later name followed by "is (also) lying"."""

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in sorted(ments)))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        pair = {}
        for s in names:
            for t in names:
                if s != t:
                    att = re.search(rf"{re.escape(t)} (?:is|are) (?:also )?lying", line) is not None and s == names[0]
                    pair[(s, t)] = {x: float(x == ("PRED" if att else "NONE")) for x in pipeline.LABELS}
        return spk, pair


def attacks(facts: str) -> list[list[str]]:
    _, g = pipeline.read(HEAD + facts + Q, Lie(), "R1", multi=True)
    return g["attacks"]


@pytest.mark.parametrize(
    "line",
    [
        "Both Taylor, Frank and D'Grace were declared to be lying by Lachlan.",
        "'Ada, Bea and Cyd are not telling the truth,' Roman declared.",
        "Ada, Bea and Cyd were said to be lying by Dee.",
    ],
)
def test_testimony_listing_names_is_not_a_roster(line):
    assert pipeline.roster_names(line) is None


@pytest.mark.parametrize(
    "line,names",
    [
        ("The witnesses are Ada, Bea and Cyd.", ["Ada", "Bea", "Cyd"]),
        ("Ada, Bea and Cyd will testify.", ["Ada", "Bea", "Cyd"]),
        ("Here are the individuals Ada, Bea, van Cyd and Dan.", ["Ada", "Bea", "van Cyd", "Dan"]),
        ("We have called Ada, Bea and Ivy to the stand.", ["Ada", "Bea", "Ivy"]),
    ],
)
def test_roster_wordings(line, names):
    assert pipeline.roster_names(line) == names


def test_quoted_rhetorical_question_is_testimony():  # a generated puzzle lost 12 of 36 statements
    text = (
        "Rule: trust a witness unless someone says they are lying.\n\nTestimony:\n"
        "Amy says that Bob is lying\n"
        "Anna questioned, 'How could Emory possibly know what they're reporting?'\n"
        "Cy says that Dee is lying\n\nList every witness whose testimony stands.\n"
    )
    p = rules_reader.parse(text)
    assert p.multi
    assert "Cy says that Dee is lying" in p.lines and len(p.lines) == 3


@pytest.mark.parametrize(
    "raw,lines",
    [
        ('Journey said,\n"Stella is only testifying because they were paid."', 1),
        ("Kassidy stated,\n'Melina has poor eyesight.'", 1),
        ("Later he pointed out\nthat Jaxson's claims are suspicious.", 1),
        ('"Bo lied," Ms. Arabella pointed out\n"Cy lied," Dee said', 2),
        ("Ms. Arabella pointed out\nDee affirmed that it was cloudy", 2),
    ],
)
def test_line_broken_after_a_speech_verb(raw, lines):
    assert len([x for x in pipeline.prepare(raw).split("\n") if x]) == lines


@pytest.mark.parametrize(
    "line,n",
    [  # a lower-case particle initial; a written-out title ends a sentence
        ("Under questioning, v. Colette revealed that Zaria Carson is a liar", 1),
        ("The testimony provided by Frank was rejected by Judge. Jaxon recounted that Drew is fabricated", 2),
        ("Dr. Hale says that Bo is lying", 1),
    ],
)
def test_sentence_split_at_dots(line, n):
    assert len(rules_reader.split_testimony(line)) == n


def test_judge_dot_is_no_name_run():
    assert [t for _, _, t in people.runs("It was rejected by Judge. Jaxon recounted it")] == [
        "Jaxon"
    ]  # not "Judge. Jaxon"


def mentions(lines: list[str], k: int) -> list[str]:
    ppl = people.People(lines, [])
    return [ppl.name(e) for _, _, e in ppl.mentions(lines[k])]


def test_bare_particle_is_the_person():  # ladder.levels aliases "van Amber" as "van"/"Van"
    lines = [
        "As stated by van Amber during the trial, Annabelle is untrustworthy",
        'Agent Lavinia remarked, "van was not there to witness the event."',
        "Van stated that Cora is lying",
        "Ember confirmed that van's account is false",
        "The van was parked outside",
    ]
    assert "van Amber" in mentions(lines, 1)
    assert mentions(lines, 2)[0] == "van Amber"
    assert "van Amber" in mentions(lines, 3)
    assert mentions(lines, 4) == []
    assert ["van Amber", "Bob"] in attacks("Ada says that van Amber is lying\nvan says that Bob is lying\n")


def test_bare_title_is_the_person():  # "Major Liam" ... "was stated by Major"
    lines = ["Major Liam says that Bo is lying", "That Kallie is lying was stated by Major"]
    assert "Major Liam" in mentions(lines, 1)


def test_bare_word_shared_or_listed_stays_apart():  # two "van" people, or a person named "Judge"
    lines = ["van Amy says that Bo is lying", "van Cy says that Dee is lying", "van says that Eve is lying"]
    assert "van Amy" not in mentions(lines, 2) and "van Cy" not in mentions(lines, 2)
    ppl = people.People(
        ["Judge Clover says that Bo is lying", "Judge says that Eve is lying"], [["Judge", "Ada", "Bo"]]
    )
    assert [ppl.name(e) for _, _, e in ppl.mentions("Judge says that Eve is lying")][0] == "Judge"


def test_two_known_first_names_one_edit_apart_stay_two_people():  # a generated puzzle merged Amari into Amara
    from monologos import people

    ppl = people.People(
        [
            "Witness Amari declared that Witness Kaiya deliberately deceives.",
            "Amara says that Kaiya is lying.",
            "Amara also says that Sloane lies.",
        ],
        [],
        frozenset(),
        fuzzy=True,
        pool=["Amari"],
    )
    canon = {e.canon for e in ppl.ents}
    assert {"Amari", "Amara"} <= canon
