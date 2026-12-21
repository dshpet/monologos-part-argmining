"""Parser fixes: the sentence split after a closing quote, rules first for the rule's own attack word,
and the speaker frames of guess_speaker (a tag after a quote, a name that opens the line, "according to", the agent of
a passive). One minimal case per fix. Run from the repository root."""

import re

import pytest

from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are {P}. Now consider the\nfollowing facts:\n\n"
)
MULTI = "\nFinal question: which witnesses can be believed?\n"


class Contra:
    """A tagger that reads every pair as CONTRA (no attack under R1) and the first name as the speaker."""

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in sorted(ments)))
        return (
            {n: float(k == 0) for k, n in enumerate(names)},
            {(s, t): {x: float(x == "CONTRA") for x in pipeline.LABELS} for s in names for t in names if s != t},
        )


def speaker(line: str) -> str:
    ppl = people.People([line], [], frozenset())
    return ppl.name(pipeline.guess_speaker(line, ppl.mentions(line), ppl, frozenset()))


@pytest.mark.parametrize(
    "line, want",
    [
        (
            'Witness Layla stated: "We cannot trust Elira." Witness Layna says that Indigo is untruthful.',
            ['Witness Layla stated: "We cannot trust Elira."', "Witness Layna says that Indigo is untruthful"],
        ),
        (
            "Witness Melina declared: 'Alayna is a liar, and so is Mei.' Witness Melina says that Zane is lying.",
            ["Witness Melina declared: 'Alayna is a liar, and so is Mei.'", "Witness Melina says that Zane is lying"],
        ),
        (
            '"Bo is lying." Mia added. Bo says that Cy is a liar.',
            ['"Bo is lying." Mia added', "Bo says that Cy is a liar"],
        ),
    ],
)
def test_b56_sentence_split_after_a_closing_quote(line, want):
    assert rules_reader.split_testimony(rules_reader.clean(line)) == want


def test_b57_rules_first_for_the_rules_own_word():
    facts = (
        "Witness Kyla says that the defendant tampered with the lock\nWitness Starla says that Kyla is a double "
        "agent\nWitness Leila says that Starla is not a double agent\nWitness Merrin says that Leila is a spy\n"
    )
    prompt = HEAD.format(P="a double agent") + facts + MULTI
    ans, g = pipeline.read(prompt, Contra(), "R1", multi=True)
    assert g["attacks"] == [["Starla", "Kyla"]]  # "not a double agent" and another word stay with the tagger
    assert sorted(ans) == ["Leila", "Merrin", "Starla"]
    assert sorted(pipeline.read(prompt, Contra(), "R1", multi=True, rules_first=False)[0]) == [
        "Kyla",
        "Leila",
        "Merrin",
        "Starla",
    ]


def test_b57_rules_first_speaker_from_the_frame():
    assert pipeline.rules_pair("Witness Ann says that Bo is lying", [(8, 11, "Ann"), (22, 24, "Bo")], "lying") == (
        "Ann",
        "Bo",
    )
    assert pipeline.rules_pair("Ann says that Bo is honest", [(0, 3, "Ann"), (14, 16, "Bo")], "lying") is None
    assert (
        pipeline.rules_pair(
            "Ann says that Bo and Cy are lying", [(0, 3, "Ann"), (14, 16, "Bo"), (21, 23, "Cy")], "lying"
        )
        is None
    )


@pytest.mark.parametrize(
    "line, want",
    [
        ("Under questioning, Ann revealed that Bo is a double agent", (None, "Bo")),
        ("She also says that Bo is a double agent", (None, "Bo")),
        ("Nobody says that Bo is a double agent", None),
        ("Ann denies that Bo is a double agent", None),
        ("Ann says the guard said that Bo is a double agent", None),
        ("Ann asked whether Bo is a double agent", None),
        ("Ann says that Bo is a double agent and a thief", None),
    ],
)
def test_b57_rules_first_reads_a_that_clause_in_another_frame(line, want):
    pms = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\b(?:Ann|Bo)\b", line)]
    assert pipeline.rules_pair(line, pms, "a double agent") == want


@pytest.mark.parametrize(
    "line, who",
    [
        ('"Aaron is lying," said Xanthe', "Xanthe"),
        ('"Bo lied." Mia added', "Mia"),
        ("'I believe Penelope and Adrian are lying,' stated Braelyn firmly", "Braelyn"),
    ],
)
def test_b58_speaker_after_a_quote(line, who):
    assert speaker(line) == who


@pytest.mark.parametrize(
    "line, who",
    [
        ("The testimony provided by Alice was rejected by Kelsey", "Kelsey"),
        ("The opposite of what was said by Alexander was asserted by Andrew", "Andrew"),
        ("A discrepancy in what Anthony said was identified by Zana", "Zana"),
        ("That Delilah holds a vested interest in the outcome was maintained by Victoria", "Victoria"),
        ("The statement that Jolene's words are unreliable was attributed to Remi", "Remi"),
        ("In her statement, Ann said the vase was broken by Bo", "Ann"),
        ("A lack of visibility was attributed to Charlie by Zada", "Zada"),
        ("It was noted by witness Faye that conflicting information had been provided by Rhiannon", "Faye"),
        ("'Amari and Jordan are lying,' was what Micah said under oath", "Micah"),
    ],
)
def test_b59_agent_of_a_passive(line, who):
    assert speaker(line) == who


@pytest.mark.parametrize(
    "line, who",
    [
        ("Witness Kaydence contested the validity of the information offered by Aaron", "Kaydence"),
        ("A cup of coffee was consumed by Aracely before the hearing, according to Tenley", "Tenley"),
        ("Based on Jaylani's account, Azura is untrustworthy", "Jaylani"),
        ("Evidence indicates that Avani said Kendra is honest", "Avani"),
    ],
)
def test_b60_opening_name_and_according_to(line, who):
    assert speaker(line) == who
