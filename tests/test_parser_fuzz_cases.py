"""Minimal failing inputs from the Fandango fuzz of the parsers, fixed: a stopword used as
a framed name ("Witness Per"), a lower-case particle inside a name ("Anna van Dijk"), a title in a question about a
witness ("can Mrs. Lee be believed?"), and a claim that is only denied or reported ("says that the defendant denied
that C")."""

import pytest

from monologos import (
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)

H = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are {P}. Now consider the\nfollowing facts:\n\n"
)
QM = '\nFinal question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be believed".'


class Gold:
    """The first name of a line speaks it; it attacks a name followed by "is <rule word>"."""

    def __init__(self, P):
        self.P = P

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in ments))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        pair = {}
        for t in names[1:]:
            att = f"{t} is {self.P}" in line
            pair[(names[0], t)] = {x: float(x == ("PRED" if att else "NONE")) for x in pipeline.LABELS}
        return spk, pair


CASES = [
    (
        "A stopword name",
        H.format(P="unreliable")
        + "Witness Bo says that Per is unreliable\nWitness Per says that Bo is unreliable\n"
        + QM,
        True,
        "unreliable",
        [],
    ),
    (
        "B particle name",
        H.format(P="a mole")
        + "Witness Anna van Dijk says that Elif is a mole\nWitness Elif says that the car was red\n"
        + QM,
        True,
        "a mole",
        ["Anna van Dijk"],
    ),
    (
        "C title in question",
        H.format(P="lying")
        + 'Witness Mrs. Lee says that the car was red\nWitness Ann says that the car was blue\nFinal question: can Mrs. Lee be believed?\nEnd your answer with: "Answer: yes or no".',
        False,
        "lying",
        "yes",
    ),
    (
        "D denial not a claim",
        H.format(P="lying")
        + 'Witness Gideon says that the defendant denied that the car was red\nWitness Ann says that Gideon is lying\nWitness Bea says that Ann is lying\nWitness Cy says that the car was blue\nFinal question: can we believe that the car was red?\nEnd your answer with: "Answer: yes or no".',
        False,
        "lying",
        "no",
    ),
    (
        "D control: plain claim",
        H.format(P="lying")
        + 'Witness Gideon says that the car was red\nWitness Cy says that the car was blue\nFinal question: can we believe that the car was red?\nEnd your answer with: "Answer: yes or no".',
        False,
        "lying",
        "yes",
    ),
]


@pytest.mark.parametrize("name,prompt,multi,P,gold", CASES, ids=[c[0] for c in CASES])
def test_v3(name, prompt, multi, P, gold):
    got, _ = pipeline.read(prompt, Gold(P), "R1", multi=multi)
    assert (sorted(got) if multi else got) == gold


@pytest.mark.parametrize("name,prompt,multi,P,gold", CASES, ids=[c[0] for c in CASES])
def test_part_rules(name, prompt, multi, P, gold):
    got = rules_reader.answer(prompt, mode="rules")
    got = got[0] if isinstance(got, tuple) else got
    assert (sorted(got) if multi else got) == gold


@pytest.mark.parametrize(
    "prefix,emb",
    [
        ("when questioned by the detective amity said that", False),  # a frame before the speech verb commits
        ("witness amy says that", False),
        ("it was a who maintained that", False),
        ("amy who testified first says that", False),
        ("according to amy", False),
        ("amy is certain that", False),
        ("amy confirms the guard's statement that", False),
        ("amy says that as the guard confirmed", False),  # endorsement
        ("amy agrees that", False),
        ("amy never doubted that", False),
        ("amy would not deny that", False),  # double negation
        ("amy denies that", True),
        ("amy disputes that", True),
        ("amy rejects the claim that", True),
        ("amy says it is not true that", True),
        ("amy says that it is false that", True),
        ("gideon says that the defendant denied that", True),  # another's denial, reported
        ("amy says that the guard said that", True),
        ("amy says the guard said that", True),  # hearsay
        ("amy heard from the guard that", True),
    ],
)
def test_embedded(prefix, emb):
    assert rules_reader.embedded(prefix) == emb


def test_framed_stopwords():
    rows = ["Witness Per says that Bo lies", "Next, Bo says that Per lies", "He says that Bo lies", "They said that C"]
    assert rules_reader.framed_stopwords(rows) == {"Per"}


CLAIM = "the camera footage is authentic"


@pytest.mark.parametrize(
    "line,commits",
    [
        (
            "Elowen denies that Leani is honest under questioning, Calliope reveled that the camera footage is authentic",
            True,
        ),
        (
            "HE DISPUTES THAT EMILIA WYNTER CAN BE TRUSTED. [225] The report indicated S. Aniyah saw the camera footage is authentic",
            True,
        ),  # the claim's own clause decides, not an earlier one in the same line
        ("LIAR PATEL SAYS THAT IT IS FALSE THAT THE CAMERA FOOTAGE IS AUTHENTIC [9] Jack Wang was questioned", False),
        ("Amy says that, as the guard confirmed, the camera footage is authentic", True),
        ("When questioned by the detective, Amy said that the camera footage is authentic", True),
        ("Gideon says that the defendant denied that the camera footage is authentic", False),
        ("Amy says the guard said that the camera footage is authentic", False),
        ("Amy never doubted that the camera footage is authentic", True),
        ("Witness Amy says that the camera footage is authentic", True),
        ("According to Amy, camera footage is authentic", True),
        ("Amy says that it is not true that the camera footage is authentic", False),
        ("Amy denies that the camera footage is authentic", False),
        ("Amy says the car was red", False),
    ],
)
def test_commits_to(line, commits):
    assert rules_reader.commits_to(line, CLAIM) == commits


@pytest.mark.parametrize(
    "q,claim",
    [
        ("Can statement the witness was bribed be believed?", "the witness was bribed"),
        ("Should one believe statement the statement was misunderstood?", "the statement was misunderstood"),
        ("Can we believe that the statement was recorded?", "the statement was recorded"),
    ],
)
def test_claim_drops_the_naming_noun(q, claim):
    facts = "Witness Amy says that " + claim + "\nWitness Bo says that the car was blue\n"
    p = rules_reader.parse(H.format(P="lying") + facts + "\nFinal question: " + q + "\n", False)
    assert rules_reader.norm(p.claim) == rules_reader.norm(claim)
