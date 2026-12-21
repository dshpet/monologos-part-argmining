"""Claim-paraphrase fallback (claim_nli.py, pipeline): the entailment judge names the claimer only when no line states the
claim word for word; a verbatim claim inside a denial, question or hearsay blocks it. The judge is stubbed here; its
quality was measured separately, on a challenge set of claims."""

import re

import pytest

from monologos import (
    claim_nli,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are lying. Now consider the\nfollowing facts:\n\n"
)
BQ = '\nFinal question: can we believe that the gate code was changed last spring?\nEnd your answer with: "Answer: yes or no".'


class Lie:
    """The first name of the rewritten line speaks; it accuses every later name followed by "is lying"."""

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in sorted(ments)))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        pair = {}
        for s in names:
            for t in names:
                if s != t:
                    att = re.search(rf"{re.escape(t)} is lying", line) is not None and s == names[0]
                    pair[(s, t)] = {x: float(x == ("PRED" if att else "NONE")) for x in pipeline.LABELS}
        return spk, pair


class Stub(claim_nli.Judge):
    """Entailment 0.95 when the line mentions the gate's access code being updated, else 0.05."""

    def __init__(self):
        super().__init__("stub", "cpu")
        self.calls = 0

    def entail(self, pairs):
        self.calls += 1
        return [0.95 if "access code" in a and "updated" in a else 0.05 for a, _ in pairs]


def binary(facts: str) -> tuple[str, dict]:
    return pipeline.read(HEAD + facts + BQ, Lie(), "R1", multi=False)


PARA = (
    "Witness Ann says that the access code for the gate was updated in the spring.\n"
    "Witness Bo says that the rain started around noon.\n"
)


def test_without_a_judge_a_reworded_claim_has_no_claimer():
    ans, g = binary(PARA)
    assert ans == "no" and g["claimers"] == []


def test_the_judge_names_the_claimer_of_a_reworded_claim():
    claim_nli.JUDGE = Stub()
    ans, g = binary(PARA)
    assert ans == "yes" and g["claimers"] == ["Ann"] and g["claim_fallback"]["p"] == 0.95


def test_an_attacked_paraphrase_claimer_still_answers_no():
    claim_nli.JUDGE = Stub()
    ans, g = binary(PARA + "Witness Cy says that Ann is lying.\n")
    assert ans == "no" and g["claimers"] == ["Ann"]


NONCOMMIT = [
    "Witness Ann denies that the gate code was changed last spring.",
    "Witness Ann asked whether the gate code was changed last spring.",
    "Witness Ann heard the guard say that the gate code was changed last spring.",
]


@pytest.mark.parametrize("line", NONCOMMIT)
def test_a_verbatim_claim_in_a_non_committing_frame_is_never_a_candidate(line):
    class Yes(Stub):
        def entail(self, pairs):
            return [0.99 for _ in pairs]  # a judge that would accept anything

    claim_nli.JUDGE = Yes()
    ans, g = binary(line + "\nWitness Bo says that the rain started around noon.\n")
    assert rules_reader.mentions_claim([line], "the gate code was changed last spring")
    assert g.get("claim_fallback", {}).get("line", "").startswith("Witness Bo") or "claim_fallback" not in g
    assert "Ann" not in g["claimers"]


@pytest.mark.parametrize("line", NONCOMMIT)
def test_another_witness_paraphrase_counts_beside_a_non_committing_verbatim_line(line):
    claim_nli.JUDGE = Stub()
    ans, g = binary(line + "\nWitness Bo says that the access code for the gate was updated in the spring.\n")
    assert ans == "yes" and g["claimers"] == ["Bo"]


def test_a_verbatim_claimer_never_calls_the_judge():
    claim_nli.JUDGE = stub = Stub()
    ans, g = binary("Witness Ann says that the gate code was changed last spring.\n")
    assert ans == "yes" and stub.calls == 0


def test_no_line_above_the_threshold_leaves_no_claimer():
    claim_nli.JUDGE = Stub()
    ans, g = binary("Witness Ann says that the rain started around noon.\n")
    assert ans == "no" and g["claimers"] == [] and "claim_fallback" not in g


@pytest.mark.parametrize(
    "line, speaker, ok",
    [
        ("Ann says that the code was updated.", "Ann", True),
        ("Ann says that the code was updated or the lock was broken.", "Ann", False),  # a disjunction
        ("Ann asked whether the code was updated.", "Ann", False),
        ("Ann claimed that the will probably is authentic.", "Ann", False),  # a hedge (docs/claim-commitment.md, K6)
        ("Ann said the shipment was apparently damaged.", "Ann", False),
        ("Ann said the meeting was held in May.", "Ann", True),  # the month, no hedge
        ("x" * 400, "Ann", False),  # a whole layout read as one line
        (
            "Quincyleonardojosiemaverickloganvesper says the code was updated",
            "Quincyleonardojosiemaverickloganvesper",
            False,
        ),  # a run-on roster
    ],
)
def test_usable_lines(line, speaker, ok):
    assert claim_nli.usable(line, speaker) is ok


def test_off_disables_the_judge():
    claim_nli.configure("off")
    assert claim_nli.JUDGE is None


C = "the gate code was changed last spring"


@pytest.mark.parametrize(
    "line",
    [  # literal claims that do not commit their speaker (docs/claim-commitment.md)
        "Ann asked whether the gate code was changed last spring.",  # K10 question
        "Ann wondered if the gate code was changed last spring.",
        "Ann wants to know whether the gate code was changed last spring.",
        "Ann raised the question of whether the gate code was changed last spring.",
        "Ann says that if the gate code was changed last spring, the alarm would have rung.",  # K11 conditional
        "Ann says it would explain everything if the gate code was changed last spring.",
        "Ann says that the gate code was changed last spring or the lock was broken.",  # disjunction
        "Ann says that either the gate code was changed last spring or the guard lied.",
        "Ann says that the gate code was changed last spring unless the guard lied.",
        "Ann said that the gate code was changed last spring, then withdrew it.",  # K12 retraction
        "Ann said that the gate code was changed last spring but later corrected that.",
        "Ann initially claimed that the gate code was changed last spring before retracting the statement.",
        "Ann read in the file that the gate code was changed last spring.",  # K15 a document's report
        "Ann says the record states that the gate code was changed last spring.",
        "Ann says it is on record that the gate code was changed last spring.",
    ],
)
def test_literal_claims_in_non_committing_frames(line):
    assert not rules_reader.commits_to(line, C)


@pytest.mark.parametrize(
    "line",
    [  # still commitments
        "Ann says that the gate code was changed last spring.",
        "Ann testified that the gate code was changed last spring, and the guard agreed.",
        "Ann is certain that the gate code was changed last spring.",
        "Ann never doubted that the gate code was changed last spring.",
        "When asked by the detective, Ann said that the gate code was changed last spring.",
        "Ann says that the gate code was changed last spring or thereabouts.",
        "Ann says that the gate code was changed last spring, and if so the alarm was off.",
        "Ann stated on record that the gate code was changed last spring.",  # a formal assertion, no document
    ],
)
def test_committing_frames_stay_commitments(line):
    assert rules_reader.commits_to(line, C)


def test_model_loading_pauses_the_puzzle_timer(monkeypatch):
    # driver.answer's budget is a SIGALRM timer; loading the model must not count against one puzzle's budget, or under
    # load the load is interrupted and every later puzzle retries it
    import signal

    seen = {}
    j = claim_nli.Judge("stub", "cpu")

    def fake_load():
        seen["during"] = signal.getitimer(signal.ITIMER_REAL)[0]
        j._net = object()

    monkeypatch.setattr(j, "_load", fake_load)
    monkeypatch.setattr(j, "_score", lambda pairs: [0.5 for _ in pairs], raising=False)
    old = signal.signal(signal.SIGALRM, lambda *_: None)
    signal.setitimer(signal.ITIMER_REAL, 30)
    try:
        j.entail([("a", "b")])
        after = signal.getitimer(signal.ITIMER_REAL)[0]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert seen["during"] == 0 and 0 < after <= 30
