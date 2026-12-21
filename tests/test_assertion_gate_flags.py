"""The LIV switch (PART_LIV, an assertion-scope gate on top of LIT): which pairs it keeps or promotes, its effect on a
live read, and the LIV policy registered only when it is on. All linguistic material comes from ladder data."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from paths import FIX, SRC  # noqa: E402

from monologos import pipeline  # noqa: E402

RUN = FIX / "runs/run2"  # fixtures taken from the submitted system's development sets
DATA = RUN / "ladder/sets/wild/w-nested.jsonl"
ROWS = [json.loads(line) for line in DATA.open()]
PRED = next(s["label"] for s in ROWS[0]["statements"] if s["rel"] == "attack")
OTHER = next(s["label"] for s in ROWS[0]["statements"] if s["rel"] == "neutral")


def helper_input(rel):
    row = ROWS[0]
    statement = next(s for s in row["statements"] if s["rel"] == rel)
    speaker, target = statement["speaker"], statement["targets"][0]
    entities = {n: SimpleNamespace(canon=n, forms=[n]) for n in row["gold_speakers"]}
    return row, statement, speaker, target, entities


@pytest.mark.parametrize("mass", [0.0, 0.2, 0.9])
def test_nonassertion_keeps_pair(mass):
    row, statement, speaker, target, entities = helper_input("hearsay")
    pair = {(speaker, target): {PRED: mass, OTHER: 1.0 - mass}}
    out = pipeline.liv_read_pair(
        statement["text"],
        row["multi_label_prompt"],
        pipeline.parse(row["multi_label_prompt"], True),
        pair,
        speaker,
        SimpleNamespace(ents=list(entities.values())),
        entities,
        0.5,
    )
    assert out == pair


def test_main_assertion_promotes_only_positive_pred_score():
    row, statement, speaker, target, entities = helper_input("attack")
    for mass in (0.0, 0.0004, 0.0006, 0.2):
        pair = {(speaker, target): {PRED: mass, OTHER: 1.0 - mass}}
        out = pipeline.liv_read_pair(
            statement["text"],
            row["multi_label_prompt"],
            pipeline.parse(row["multi_label_prompt"], True),
            pair,
            speaker,
            SimpleNamespace(ents=list(entities.values())),
            entities,
            0.5,
        )
        assert out[(speaker, target)][PRED] == (1.0 if round(mass, 3) > 0 else mass)


class DataScorer:
    gold_labels = False

    def __init__(self, row, mass=0.2):
        self.row, self.mass = row, mass

    def score(self, phrase, line, mentions, ctx):
        names = list(dict.fromkeys(n for _, _, n in mentions))
        if not names:
            return {}, {}
        statement = next(
            (s for s in self.row["statements"] if s["text"].rstrip(".") == ctx["orig"].rstrip(".")),
            None,
        )
        speaker = next(
            (n for n in names if statement and ctx["ents"][n].canon == statement["speaker"]),
            names[0],
        )
        return (
            {n: float(n == speaker) for n in names},
            {(speaker, n): {PRED: self.mass, OTHER: 1.0 - self.mass} for n in names if n != speaker},
        )


@pytest.mark.parametrize("gold_labels", [False, True])
def test_flag_reaches_live_lit_and_changes_trace(monkeypatch, gold_labels):
    row = ROWS[0]
    scorer = DataScorer(row)
    scorer.gold_labels = gold_labels
    args = (row["multi_label_prompt"], scorer, "LIT")
    options = {"multi": True, "rules_first": False, "guard": False}
    monkeypatch.delenv("PART_LIV", raising=False)
    baseline = pipeline.read(*args, **options)
    monkeypatch.setenv("PART_LIV", "1")
    live = pipeline.read(*args, **options)
    assert baseline[1]["attacks"] == []
    assert live[1]["attacks"]
    assert live[0] != baseline[0]


@pytest.mark.parametrize("enabled", [False, True])
def test_policy_registration_is_opt_in_against_base(monkeypatch, enabled):
    monkeypatch.delenv("PART_LIV", raising=False)
    old_source = (RUN / "v/base-gen2-code-run2b.py").read_text()
    old = {"__name__": "_liv_base_gen2", "__file__": str(SRC / "generator.py")}
    exec(compile(old_source, old["__file__"], "exec"), old)
    if enabled:
        monkeypatch.setenv("PART_LIV", "1")
    candidate_source = (SRC / "generator.py").read_text()
    candidate = {"__name__": "_liv_candidate_gen2", "__file__": str(SRC / "generator.py")}
    exec(compile(candidate_source, candidate["__file__"], "exec"), candidate)
    policies = dict(candidate["RUN_POLICIES"])
    if enabled:
        assert policies.pop("LIV") == policies["LIT"]
    assert policies == old["RUN_POLICIES"]
    assert candidate["POLICIES"] == old["POLICIES"]
