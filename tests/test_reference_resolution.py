"""Reference resolution fixes (one minimal case per fix, from failing lines of fresh L2/L3 ladder sets)."""

import re

import pytest
from paths import ROOT  # noqa: E402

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


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)


class Lie:
    """The first name of the rewritten line speaks; it accuses every later name followed by "is (also) lying"."""

    def score(self, P, line, ments, ctx=None):
        order = sorted(ments)
        names = list(dict.fromkeys(n for _, _, n in order))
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


def speakers(facts: str) -> dict[str, str]:
    _, g = pipeline.read(HEAD + facts + Q, Lie(), "R1", multi=True)
    return {s["line"]: s["speaker"] for s in g["sentences"]}


def test_colon_frame_reference():  # glm47-L2: "They: Price is lying when he says ..."
    assert people.REF.match("They: Price is lying")
    assert people.REF.match("He: Judge Sato is lying")
    assert ["Amy", "Bob"] in attacks("Amy says that the car was red\nThey: Bob is lying about the car\n")


def test_line_without_names_keeps_the_chain():  # L3 filler lines ("The bus was empty") between name and pronoun
    got = attacks("Amy says that the car was red\nThe bus was empty\nShe says that Bob is lying\n")
    assert ["Amy", "Bob"] in got


def test_latter_skips_a_line_without_names():
    sp = speakers("Amy says that Bob is lying\nThe bus was red\nThe latter says that the car was red\n")
    assert sp["The latter says that the car was red"] == "Bob"


@pytest.mark.parametrize("adverb", ["also", "alsso", "aslo", "alo", "ALLSO"])
def test_also_with_typo_goes_two_back(adverb):  # "She alsso sys that Lillian is fabricated"
    got = attacks(f"Amy says that Cy is lying\nBob says that Dee is lying\nShe {adverb} says that Eve is lying\n")
    assert ["Amy", "Eve"] in got and ["Bob", "Eve"] not in got


@pytest.mark.parametrize("turn", ["turn", "tuurn", "tunr"])
def test_in_turn_with_typo_takes_the_accused(turn):  # "He in tuurn sаys that Rhett is perjurer"
    got = attacks(f"Amy says that Bob is lying\nHe in {turn} says that Cy is lying\n")
    assert ["Bob", "Cy"] in got and ["Amy", "Cy"] not in got


@pytest.mark.parametrize("verb", ["were heard next", "wee heard next"])
def test_intro_with_typo(verb):  # "Henry Madison and Annabelle wee heard next"
    got = attacks(f"Amy and Bob {verb}\nThe latter said that Cy is lying\nThe former said that Dee is lying\n")
    assert ["Bob", "Cy"] in got and ["Amy", "Dee"] in got


def test_intro_counts_only_lines_with_names():
    got = attacks(
        "Amy and Bob were heard next\nThe bus was red\nThe car was blue\nThe sky was grey\n"
        "The latter said that Cy is lying\n"
    )
    assert ["Bob", "Cy"] in got


@pytest.mark.parametrize("both", ["both", "botth", "btoh", "bth"])
def test_plural_with_typo(both):  # "They botth also say that Alice is unreliable"
    got = attacks(f"Amy says that Cy is lying\nBob says that Dee is lying\nThey {both} also say that Eve is lying\n")
    assert ["Amy", "Eve"] in got and ["Bob", "Eve"] in got


def test_adds_names_the_earlier_accuser(monkeypatch):  # "She is also not reliable, he adds."
    seen, rw, ph = {}, people.rewrite, people.placeholders
    monkeypatch.setattr(
        people, "placeholders", lambda ppl, *a, **k: (seen.__setitem__("ppl", ppl), ph(ppl, *a, **k))[1]
    )
    monkeypatch.setattr(people, "rewrite", lambda ln, sp, p: (seen.__setitem__(ln, sp), rw(ln, sp, p))[1])
    attacks("Amy says that Bob is lying\nHe in turn says that Cy is lying\nHe is also lying, she adds\n")
    ln = "He is also lying, she adds"
    refs = {ln[a:b]: seen["ppl"].name(e) for a, b, e in seen[ln]}
    assert refs == {"He": "Bob", "she": "Amy"}


def test_title_that_is_a_first_name():  # "Major Lorelei": ladder.levels reads Major as a man's first name
    assert people.title_name_gender("Major Lorelei") == "he"
    assert people.title_name_gender("Dr. Lorelei") is None
    got = attacks("Dawn says that Cy is lying\nMajor Lorelei says that Dee is lying\nShe also says that Eve is lying\n")
    assert ["Dawn", "Eve"] in got


@pytest.mark.parametrize(
    "line,parts",
    [
        (
            "It was Evelyn who insisted that the bus door opened he rejects the idea that Dominic is a reliable witness",
            2,
        ),
        ("THE REPORT INDICATED HARLEY CHARLIE SAW THE BUS LEFT THE STATION he denies that Octavia is honest", 2),
        ("The report indicated Ember saw the dog chased the ball the same witness denies tat Micah is honest", 2),
        ("Bob said that he denies that Tom is honest", 1),
        ("Bob claims the man he accused of lying is Tom", 1),
        ("THE WITNESS BOB SAYS HE DENIES THAT TOM LIED", 1),
    ],
)
def test_run_on_split(line, parts):  # a garbled sentence end ("... opened he rejects the idea that ...")
    assert len(rules_reader.split_testimony(line)) == parts


def test_semicolon_reference_split():  # "Soraya Theo is unbelievable; The latter says that the bus arrived late"
    got = rules_reader.split_testimony(
        "According to Ace's statement, Soraya Theo is unbelievable; The latter says that the bus arrived late"
    )
    assert got[1] == "The latter says that the bus arrived late"


def test_quoted_list_is_not_a_roster():  # mistral32-L2: the line was dropped as a roster
    assert (
        pipeline.roster_names("They pointed out, 'You cannot rely on Al-Alistair, Sergeant Maylin, Frank or Tilly.'")
        is None
    )
    assert pipeline.roster_names("The witnesses are Al-Alistair, Sergeant Maylin, Frank and Tilly.") is not None


def test_unfuzz_and_also():
    assert pipeline.unfuzz("Amy and Bob wee heard next") == "Amy and Bob were heard next"
    assert pipeline.unfuzz("Willow was questiond right after Josiah") == "Willow was questioned right after Josiah"
    assert pipeline.also("She alos says") and not pipeline.also("She alleges that")
    assert pipeline.in_turn("He in tunr says") and not pipeline.in_turn("He said in court")
