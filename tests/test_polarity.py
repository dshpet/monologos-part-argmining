"""Polarity guard: denials and negated attack words are no attacks, a negated virtue is one, and lines the
guard cannot read with confidence are left to the scorer."""

import pytest
from paths import ROOT  # noqa: E402

from monologos import (
    pipeline,  # noqa: E402
    polarity,  # noqa: E402
)


@pytest.fixture(autouse=True)
def _repo_root(monkeypatch):
    monkeypatch.chdir(ROOT)


@pytest.mark.parametrize(
    "line, target, word, want",
    [
        ("Witness Bram says that Ada is lying", "Ada", "lying", "PRED"),
        ("Witness Cleo says that Bram is not lying", "Bram", "lying", "NEG"),
        ("Witness Dov denies that Bram is dishonest", "Bram", "dishonest", "NEG"),
        ("Witness Esme says that it is false that Bram is a mole", "Bram", "a mole", "NEG"),
        ("Witness Cleo says that Bram is reliable", "Bram", "not reliable", "SUPPORT"),
        ("Witness Cleo says that Bram is not reliable", "Bram", "not reliable", "PRED"),
        ("Witness Cleo says that Bram is unreliable", "Bram", "not reliable", "PRED"),
        ("Witness Cleo says that Bram is not unbelievable", "Bram", "unbelievable", "NEG"),
        ("Witness Dov denies that Bram is honest", "Bram", "lying", "CRED"),
        ("Witness Dov says that it is false that Bram is truthful", "Bram", "a mole", "CRED"),
        ("Witness Dov says that Bram is a liar", "Bram", "a mole", "WORD"),
        ("Witness Dov says that Bram is a bluffer", "Bram", "a bluffer", "PRED"),
        ("Witness Dov says that Bram is not a bluffer", "Bram", "a bluffer", "NEG"),
        ('Witness Ruby declared: "Bram isn\'t lying."', "Bram", "lying", "NEG"),
        ('"Bram is not a liar," Ruby said.', "Bram", "lying", "NEG"),
        ("Witness Dov denies that Bram and Cleo are lying", "Bram", "lying", "NEG"),
        ("Witness Dov denies that Bram and Cleo are lying", "Cleo", "lying", "NEG"),
        ("Unnder oath, Jenna confirmed that Cassius is twisting the truth", "Cassius", "twisting the truth", "PRED"),
    ],
)
def test_reading(line, target, word, want):
    assert polarity.reading(line, target, word) == want


@pytest.mark.parametrize(
    "line, target, word",
    [
        ("Nobody says that Bram is lying", "Bram", "lying"),
        ("Witness Dov says that Bram may be lying", "Bram", "lying"),
        ("Witness Dov says that Bram is lying about the car", "Bram", "lying"),
        ("Witness Dov says that Bram arrived late", "Bram", "lying"),
        ("Witness Dov says that neither Bram nor Cleo is lying", "Cleo", "lying"),
        ("She denise that Jovie is honest", "Jovie", "a fraud"),  # a misspelt denial: left to the scorer
        ("Witness Dov says that Bram is lying", "Dov", "lying"),
    ],
)
def test_unsure_lines_are_left_to_the_scorer(line, target, word):
    assert polarity.reading(line, target, word) is None


class Contra:
    """A scorer that reads the first name as the speaker and every pair as CONTRA (the failure the guard repairs)."""

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in sorted(ments)))
        return (
            {n: float(k == 0) for k, n in enumerate(names)},
            {(s, t): {x: float(x == "CONTRA") for x in pipeline.LABELS} for s in names for t in names if s != t},
        )


PUZZLE = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are dishonest. Now consider the\nfollowing facts:\n\nWitness Ada says that the door was locked\n"
    "Witness Dov denies that Ada is dishonest\n\nFinal question: which witnesses can be believed?\n"
)


@pytest.mark.parametrize("guard, want", [(True, ["Ada", "Dov"]), (False, ["Dov"])])
def test_guard_keeps_a_denial_from_attacking_under_contra_policies(guard, want):
    ans, _ = pipeline.read(PUZZLE, Contra(), "R1+CONTRA+WEAK", multi=True, guard=guard)
    assert sorted(ans) == want
