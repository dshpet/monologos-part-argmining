"""Uncertain attacks in pipeline (band): readings of independent attacks, the most probable answer, and no change when every
attack probability is certain."""

import json

import pytest
from paths import FIX  # noqa: E402

from monologos import (
    pipeline,  # noqa: E402
)


def test_exact_readings_sum_to_one_and_carry_products():
    unc = {(1, 2): 0.6, (3, 4): 0.25}
    rs = pipeline.edge_readings(unc)
    assert len(rs) == 4 and abs(sum(p for _, p in rs) - 1) < 1e-12
    assert dict((frozenset(s), round(p, 6)) for s, p in rs)[frozenset({(1, 2), (3, 4)})] == 0.15


def test_sampled_readings_are_reproducible():
    unc = {(i, i + 1): 0.3 for i in range(pipeline.EXACT_MAX + 2)}
    a, b = pipeline.edge_readings(unc), pipeline.edge_readings(dict(unc))
    assert len(a) == pipeline.SAMPLES and a == b


class Stub:
    """Speaker = the first name of a line; every other name is attacked with the probability given for the line."""

    gold_labels = False

    def __init__(self, p: dict[str, float]):
        self.p = p

    def score(self, P, line, ments, ctx):
        names = list(dict.fromkeys(n for _, _, n in ments))
        if not names:
            return {}, {}
        pa = next((v for k, v in self.p.items() if k in ctx["orig"]), 0.0)
        dist = {lab: 0.0 for lab in pipeline.LABELS} | {"SINC": pa, "OTHER": 1 - pa}
        return {n: float(n == names[0]) for n in names}, {(names[0], t): dist for t in names[1:]}


PROMPT = (
    "Witnesses should always be believed unless there is believable testimony that they are liars.\n"
    "Witness Ann says that Cid lied about the car.\n"
    "Witness Bea says that Cid lied about the time.\n"
    "Witness Dov says that Cid lied about the place.\n"
    "Witness Cid says that the car was red.\n"
    "Which witnesses can be believed?"
)


def answer(p: dict[str, float], band):
    ans, g = pipeline.read(PROMPT, Stub(p), "R1", multi=True, rules_first=False, guard=False, band=band)
    return sorted(ans), g


def test_weak_attacks_together_change_the_most_probable_answer():
    weak = {"Ann says": 0.45, "Bea says": 0.45, "Dov says": 0.45}
    thr, _ = answer(weak, None)
    prob, g = answer(weak, (0.2, 0.8))
    assert "Cid" in thr  # no single attack passes 0.5
    assert "Cid" not in prob and g["prob"]["changed"]  # P(Cid believed) = 0.55^3 = 0.17
    assert g["prob"]["p_answer"] == pytest.approx(1 - 0.55**3, abs=1e-3)


def test_certain_probabilities_leave_the_answer_unchanged():
    sure = {"Ann says": 0.95, "Bea says": 0.02, "Dov says": 0.9}
    assert answer(sure, None)[0] == answer(sure, (0.2, 0.8))[0]
    assert "prob" not in answer(sure, (0.2, 0.8))[1]


def test_gold_labels_regressions_unchanged_with_a_band():
    rows = [json.loads(x) for x in (FIX / "regress.jsonl").open()][:40]
    orc = pipeline.Oracle()
    for r in rows:
        orc.use(r)
        for multi, key in ((True, "multi_label_prompt"), (False, "binary_prompt")):
            assert (
                pipeline.read(r[key], orc, "R1", multi=multi)[0]
                == pipeline.read(r[key], orc, "R1", multi=multi, band=(0.2, 0.8))[0]
            )


ADDS_PROMPT = (
    "Witnesses should always be believed unless there is believable testimony that they are liars.\n"
    "Witness Ann says that Cid lied about the car.\n"
    "Cid lied about the time too, she adds.\n"
    "Witness Cid says that the car was red.\n"
    "Which witnesses can be believed?"
)


@pytest.mark.parametrize("band", [None, (0.2, 0.8)])
def test_adds_lines_leave_the_band_bookkeeping_intact(band):
    """The band dictionary once shared its name with the ADDS reference candidates ("..., she adds"), so read() raised
    AttributeError on such lines and driver.answer returned an empty answer."""
    ans, _ = pipeline.read(
        ADDS_PROMPT, Stub({"Ann says": 0.9}), "R1", multi=True, rules_first=False, guard=False, band=band
    )
    assert ans == ["Ann"]  # Ann's attack defeats Cid; the stub reads no attack on the ADDS line
