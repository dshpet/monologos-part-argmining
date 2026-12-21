"""Parser fixes that test_question and test_noise_repair leave out: "The witness Collins said" names
its speaker (people.REF), and "everyone else here is P" attacks every other testifier (pipeline.ALL_OTHERS)."""

import pytest
from paths import (
    FIX,  # noqa: E402
)

from monologos import (
    driver,  # noqa: E402
    people,  # noqa: E402
    pipeline,  # noqa: E402
)

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are not truthful. Now consider the\nfollowing facts:\n\n"
)
Q = '\nFinal question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be believed".'


@pytest.mark.parametrize(
    "line",
    [
        "He says that Bo lies.",
        "SHE IN TURN SAYS that Bo lies.",
        "The same witness adds that Bo lies.",
        "The witness also says that Bo lies.",
        "This witness claims that Bo lies.",
        "The latter says that Bo lies.",
    ],
)
def test_ref_matches_references(line):
    assert people.REF.match(line)


@pytest.mark.parametrize(
    "line",
    [
        "The witness Collins reported that Bo lies.",
        "The witness Mary Ann Lee says that Bo lies.",
        "This witness Dr. Kamara stated that Bo lies.",
        "Then Amy says that Bo lies.",
    ],
)
def test_ref_skips_a_named_witness(line):
    assert not people.REF.match(line)


@pytest.mark.parametrize(
    "text",
    [
        "everyone else here is a liar",
        "all the other witnesses are lying",
        "the rest of them are untrustworthy",
        "every other witness is dishonest",
        "Everybody else in this case was lying",
    ],
)
def test_all_others_pattern(text):
    assert pipeline.ALL_OTHERS.search("Amy says that " + text)


def test_all_others_needs_a_quantifier():
    assert not pipeline.ALL_OTHERS.search("Amy says that Bo is a liar")
    assert not pipeline.ALL_OTHERS.search("Amy says that everyone agreed the car was red")


class Keyword:
    """The first name of a line speaks it; "liar"/"lying" makes it attack every other name of the line."""

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in ments))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        bad = any(w in line.lower() for w in ("liar", "lying"))
        pair = {(names[0], t): {x: float(x == ("SINC" if bad else "NONE")) for x in pipeline.LABELS} for t in names[1:]}
        return spk, pair


def answer(facts: str) -> list[str]:
    pred, _ = pipeline.read(HEAD + facts + Q, Keyword(), "R1", multi=True)
    return sorted(pred)


def test_everyone_else_attacks_every_other_testifier():
    facts = (
        "Witness Amy says that the car was red\nWitness Bo says that the car was blue\n"
        "Witness Cy says that the car was green\nWitness Dee says that everyone else here is a liar\n"
    )
    assert answer(facts) == ["Dee"]


class Mole(Keyword):
    """The first name of a line speaks it; "is a mole" or "liar" makes it attack every other name of the line."""

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in ments))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        bad = " is a mole" in line or "liar" in line
        lab = "PRED" if bad else "NONE"
        return spk, {(names[0], t): {x: float(x == lab) for x in pipeline.LABELS} for t in names[1:]}


def test_rule_after_the_testimony():
    text = (
        "The following is a reasoning puzzle.\nConsider the following facts:\n\nWitness Amy says that Bo is a mole\n"
        "Witness Bo says that the car was red\nWitness Cy says that the car was blue\n\n"
        "Rule: witnesses should be believed unless there is believable testimony that they are a mole.\n" + Q
    )
    p = pipeline.parse(text, True)
    assert p.attack == "a mole" and len(p.lines) == 3
    assert sorted(pipeline.read(text, Mole(), "R1", multi=True)[0]) == ["Amy", "Cy"]


@pytest.mark.parametrize("name", ["H. F. Olwen", "Agent 47"])
def test_initials_and_numbered_names(name):
    facts = f"Witness {name} says that Bo is a liar\nWitness Bo says that the car was red\n"
    assert pipeline.read(HEAD + facts + Q, Mole(), "R1", multi=True)[0] == [name]


def test_suffix_inside_a_sentence():
    facts = "Witness Mallory Sr. says that Bo is a liar\nWitness Bo says that the car was red\n"
    assert pipeline.read(HEAD + facts + Q, Mole(), "R1", multi=True)[0] == ["Mallory Sr."]


def test_record_noun_heading_a_line_is_no_name():
    facts = (
        "Deposition, Isaiah stated that the suspect knew the schedule\nWitness Bo says that Isaiah is a liar\n"
        "Witness Cy says that Bo is a liar\n"
    )
    assert sorted(pipeline.read(HEAD + facts + Q, Mole(), "R1", multi=True)[0]) == ["Cy", "Isaiah"]
    facts = "Witness Hearing says that Bo is a liar\nWitness Bo says that the car was red\n"  # framed as a speaker
    assert pipeline.read(HEAD + facts + Q, Mole(), "R1", multi=True)[0] == ["Hearing"]


@pytest.mark.parametrize("both", ["both", "boht", "bth", "BOTH", ""])
def test_joint_subject_with_a_typo_of_both(both):
    qb = '\nFinal question: is it true that the safe was empty?\nEnd your answer with: "Answer: yes or no".'
    facts = f"Witness Kai says that Juliet is a liar\nJuliet and Makai {both} say that the safe was empty\n".replace(
        "  ", " "
    )
    assert pipeline.read(HEAD + facts + qb, Mole(), "R1", multi=False)[1]["claimers"] == ["Juliet", "Makai"]


def test_lowercase_mention_of_a_known_name():  # fixed by people.lower_slot
    import json

    row = next(json.loads(x) for x in (FIX / "regress.jsonl").open() if '"g3-phi4-L4-30-14"' in x)
    orc = pipeline.Oracle()
    orc.use(row)
    _, g = driver.answer(row["multi_label_prompt"], orc, "R1", True, 120)
    assert ["Anthony", "Joseph"] in g["attacks"]


TRANSFER = """Witness credibility puzzle. A witness is trusted unless a trusted witness explicitly claims they are lying.

Witnesses: Ulrich, Rowena, Evangeline.

Statements:
1. Ulrich testified that the gate code was changed last spring.
2. According to Rowena, Evangeline is lying.

The claim in question is: the gate code was changed last spring.
Can this claim be believed? Answer yes or no."""


def test_labelled_claim_line_b64():
    from monologos import rules_reader

    p = rules_reader.parse(TRANSFER, multi=False)
    assert p.claim == "the gate code was changed last spring"
    assert not any("claim in question" in ln.lower() for ln in p.lines)


def test_question_claim_unchanged_by_labelled_line_rule():
    from monologos import rules_reader

    p = rules_reader.parse(
        "Rules.\n\nWitness Ann says that the door was open\n\nFinal question: can we believe that "
        'the door was open?\nEnd your answer with: "Answer: yes or no".',
        multi=False,
    )
    assert p.claim == "the door was open"
