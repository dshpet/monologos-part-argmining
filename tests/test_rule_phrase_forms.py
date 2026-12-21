"""The rule's own attack phrase P read in every surface form (litforms.py), in the rules reader
(rules_reader.read_rules), the polarity guard (polarity.reading) and pipeline's rules-first pass, and near misses not
read as P.

Unit cases pin litforms.verbal; the row tests take the code-generated sets in tests/fixtures/runs/run2/lexicon2/sets
(gold from their generator: labels fixed by construction, answers by the grounded extension) and check both readers
under LIT. Run from the repository root."""

import json
import random

import pytest
from paths import FIX, SRC  # noqa: E402

TREE = SRC
from monologos import (
    claim_nli,  # noqa: E402
    polarity,  # noqa: E402
    reference_reader,  # noqa: E402
    rules_reader,  # noqa: E402
)

claim_nli.configure("off")
reference_reader.configure("off")
SETS = FIX / "runs/run2/lexicon2/sets"

# (P, predicate after the accused, relative negations: 0 asserts P, 1 denies it, None is another predicate)
CASES = [
    ("making it up", "is making it up", 0),
    ("making it up", "made the whole thing up", 0),
    ("making it up", "keeps making things up", 0),
    ("making it up", "is making up stories", 0),
    ("making it up", "has been making it all up", 0),
    ("making it up", "is not making it up", 1),
    ("making it up", "made up the story", 0),
    ("making it up", "is making it", None),
    ("making it up", "is making up with her sister", None),
    ("pulling our leg", "is pulling our leg", 0),
    ("pulling our leg", "was pulling my leg", 0),
    ("pulling our leg", "has been pulling everyone's leg", 0),
    ("pulling our leg", "pulled the jury's leg", 0),
    ("pulling our leg", "is pulling his weight", None),
    ("pulling our leg", "pulls your leg", 0),
    ("lying through their teeth", "is lying through his teeth", 0),
    ("lying through their teeth", "lied through her teeth", 0),
    ("lying through their teeth", "lies through his teeth", 0),
    ("lying through their teeth", "is lying", None),
    ("a liar", "is a liar", 0),
    ("a liar", "is a total liar", 0),
    ("a liar", "is a liar.", 0),
    ("a liar", "is lying", 0),
    ("a liar", "lies", 0),
    ("a liar", "told lies", 0),
    ("a liar", "is no liar", 1),
    ("a liar", "is not a liar", 1),
    ("a liar", "is a former liar", None),
    ("a liar", "is the liar", 0),
    ("lying", "is lying on the floor", None),
    ("lying", "is lying about the car", 0),
    ("lying", "lied to the police", 0),
    ("lying", "is a liar", 0),
    ("lying", "is a lawyer", None),
    ("deceitful", "is deceitful", 0),
    ("deceitful", "is a deceiver", 0),
    ("deceitful", "deceives everyone", 0),
    ("deceitful", "is deceptive", 0),
    ("deceitful", "is not deceitful", 1),
    ("two-faced", "is two faced", 0),
    ("two-faced", "is twofaced", 0),
    ("two-faced", "is two-faced", 0),
    ("not on the level", "isn't on the level", 0),
    ("not on the level", "is not on the level", 0),
    ("not on the level", "is on the level", 1),
    ("not on the level", "is never on the level", 0),
    ("untrustworthy", "is not trustworthy", 0),
    ("not trustworthy", "is untrustworthy", 0),
    ("untrustworthy", "is trustworthy", 1),
    ("telling tales", "is telling tales", 0),
    ("telling tales", "tells tales", 0),
    ("telling tales", "told tales", 0),
    ("telling tales", "is telling no tales", 1),
    ("putting us on", "is putting us on", 0),
    ("putting us on", "was putting the court on", 0),
    ("putting us on", "put everyone on", 0),
    ("talking through their hat", "is talking through his hat", 0),
    ("spinning a yarn", "is spinning a yarn", 0),
    ("spinning a yarn", "spun a yarn", 0),
    ("spinning a yarn", "is spinning yarns", 0),
    ("full of it", "is full of it", 0),
    ("full of it", "is totally full of it", 0),
    ("full of it", "is full of energy", None),
    ("a con artist", "is a con-artist", 0),
    ("a con artist", "is a conartist", 0),
    ("a con artist", "are con artists", 0),
    ("dishonourable", "is dishonorable", 0),
    ("not to be trusted", "cannot be trusted", 0),
    ("not to be trusted", "can't be trusted", 0),
    ("not to be trusted", "is not to be trusted", 0),
    ("not to be trusted", "can be trusted", None),
    ("lying", "might be lying", None),
    ("lying", "may have lied", None),
    ("a fraud", "is a fraud investigator", None),
    ("dishonest", "is dishonest, Ann says", 0),
    ("a mole", "is a mole", 0),
    ("fabricating", "fabricated the evidence", None),
    ("fabricating", "is fabricating", 0),
]


@pytest.mark.parametrize("P,rest,want", CASES)
def test_verbal(P, rest, want):
    from monologos import litforms

    assert litforms.verbal(P, rest) == want


@pytest.mark.parametrize(
    "P,content,kind",
    [
        ("making it up", "A says that B made the whole thing up", "attack"),
        ("making it up", "A says that B is not making it up", "statement"),
        ("making it up", "A says that B is making up with her friend", "statement"),
        ("lying", "A says that B is a liar", "attack"),
        ("pulling our leg", "A says that B pulled my leg", "attack"),
        ("a liar", "A says that B is lying on the floor", "statement"),
    ],
)
def test_read_rules_literal(P, content, kind):
    got = rules_reader.read_rules(content, P, "literal")
    assert got is not None and got[1] == kind


@pytest.mark.parametrize(
    "line,P,want",
    [
        ("Ann says that Bo made the whole thing up", "making it up", "PRED"),
        ("Ann denies that Bo made the whole thing up", "making it up", "NEG"),
        ("Ann says that Bo is a total liar", "lying", "PRED"),
        ("Ann says that Bo is not a liar", "lying", "NEG"),
        ("Ann says that Bo might be lying", "lying", None),
    ],
)
def test_polarity(line, P, want):
    assert polarity.reading(line, "Bo", P) == want


def test_switch_off(monkeypatch):
    monkeypatch.setattr(rules_reader, "LIT_VARIANTS", False)
    assert rules_reader.read_rules("A says that B made the whole thing up", "making it up", "literal") is None


def rows(name: str, n: int, seed: int = 7) -> list[dict]:
    path = SETS / f"{name}.jsonl"
    if not path.exists():
        return []
    rs = [json.loads(x) for x in path.open()]
    rs = [
        r
        for r in rs
        if all(st["text"].startswith("Witness ") and " says that " in st["text"] for st in r["statements"])
    ]  # the rules reader's own frame
    random.Random(seed).shuffle(rs)
    return rs[:n]


ROWS = rows("unit-pos", 60) + rows("unit-neg", 60) + rows("chain", 20)


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_rows_rules_reader(row):
    """The rules reader (no model) gives the code gold under LIT on sampled generated rows."""
    gold = row["gold"]["LIT"]
    m, _ = rules_reader.answer(row["multi_label_prompt"], mode="rules", model="", memo={}, policy="literal", multi=True)
    b, _ = rules_reader.answer(row["binary_prompt"], mode="rules", model="", memo={}, policy="literal", multi=False)
    assert sorted(m) == gold["multi_label"] and b == gold["binary"]


@pytest.mark.parametrize(
    "clause,want",
    [
        ("that they lie through their teeth", "lie through their teeth"),
        ("that they make things up", "make things up"),
        ("that they are, in fact, two-faced", "two-faced"),
        ("that they cannot be trusted", "cannot be trusted"),
        ("that they are not truthful", "not truthful"),
        ("that they have been pulling our leg", "pulling our leg"),
    ],
)
def test_rule_phrase(clause, want):
    p = rules_reader.parse(
        "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable "
        f"testimony {clause}. Now consider the\nfollowing facts:\n\nWitness Ann says that Bo is x\n\n"
        "Final question: which witnesses can be believed?"
    )
    assert p.attack == want


RULE_ROWS = rows("rule-forms", 40)


@pytest.mark.parametrize("row", RULE_ROWS, ids=[r["id"] for r in RULE_ROWS])
def test_rule_form_rows(row):
    """Rules worded without the copula, with an aside, or with a modal negation keep their phrase."""
    gold = row["gold"]["LIT"]
    m, _ = rules_reader.answer(row["multi_label_prompt"], mode="rules", model="", memo={}, policy="literal", multi=True)
    assert sorted(m) == gold["multi_label"]
