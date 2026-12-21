"""Question handling of rules_reader.parse and pipeline.read: a question before the testimony, and a binary question about a named
witness."""

import pytest

from monologos import rules_reader  # noqa: E402

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are not truthful. Now consider the\nfollowing facts:\n\n"
)
FACTS = (
    "Witness Amy says that the car was red\nWitness Bo says that Amy is not truthful\n"
    "Witness Cy says that Bo is not truthful\n"
)


@pytest.mark.parametrize(
    "q,multi",
    [
        ('Final question: can we believe that the car was red?\nEnd your answer with: "Answer: yes or no".', False),
        (
            'Final question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be '
            "believed\".\nE.g. Answer: ['Alice', 'Bob']",
            True,
        ),
    ],
)
def test_question_before_testimony_reads_the_same_lines(q, multi):
    after = rules_reader.parse(HEAD + FACTS + "\n" + q, multi)
    before = rules_reader.parse(HEAD + q + "\n\n" + FACTS, multi)
    assert before.lines == after.lines and len(after.lines) == 3
    assert before.claim == after.claim
    assert before.multi == after.multi == multi


@pytest.mark.parametrize(
    "q,name",
    [
        ("Can Marlee be believed?", "Marlee"),
        ("can the witness Marlee be trusted?", "Marlee"),
        ("Is Kamara a believable witness?", "Kamara"),
        ("Is Dr. Kamara Lee a credible source?", "Dr. Kamara Lee"),
        ("Should we believe Ann?", "Ann"),
        ("Is Ann reliable?", "Ann"),
    ],
)
def test_about_name(q, name):
    assert rules_reader.about_name(q) == name


@pytest.mark.parametrize(
    "q",
    [
        "Can we believe that the car was red?",
        "Is the claim that the car was red credible?",
        "Can statement the flight departed on time be accepted as true?",
        "Which witnesses can be believed?",
        "Is it true that the car was red?",
    ],
)
def test_not_about_a_witness(q):
    assert rules_reader.about_name(q) is None


def test_claim_question_unchanged_by_about_pattern():
    p = rules_reader.parse(HEAD + FACTS + "\nFinal question: can we believe that the car was red?\n", False)
    assert p.claim == "the car was red"
