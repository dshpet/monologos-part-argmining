"""Self-attack and roster punctuation regressions.

The first cases are written out. The further cases are transformed from existing own-set
templates and D09 neutral statements by fix_cases.py (tests/fixtures/runs/run2/x). Scorer
tests replace only model inference; examples, batching, caching and decoding run.

Run from the repository root.
"""

import random
import re

import fix_cases
import pytest
from paths import SRC  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    pairs,
    pipeline,
    tagger,
)

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed unless there is believable "
    "testimony that they are mendacious. Now consider the following facts:\n\n"
)


def _wrap(texts, question, multi):
    tail = (
        "End your answer with: \"Answer: list of names that can be believed\".\nE.g. Answer: ['Alice', 'Bob']"
        if multi
        else 'End your answer with: "Answer: yes or no"'
    )
    return HEAD + "\n".join(texts) + "\n\nFinal question: " + question + "\n" + tail


def _row(rid, stmts, edges, claimers, about=None):
    """stmts: (speaker, label, targets, text); a generator-style labelled row."""
    statements = [
        {"speaker": s, "label": label, "targets": tg, "text": tx, "rel": "attack"} for s, label, tg, tx in stmts
    ]
    texts = [tx for _, _, _, tx in stmts]
    claim_q = "can we believe that the meeting happened on Tuesday?"
    return {
        "id": rid,
        "binary_prompt": _wrap(texts, claim_q, False),
        "multi_label_prompt": _wrap(texts, "which of the witnesses can be believed?", True),
        "statements": statements,
        "edges": edges,
        "claimers": claimers,
        "gold_speakers": sorted({s for s, _, _, _ in stmts}),
        "about": about,
        "aliases": {},
    }


def _v3_lit(row):
    from monologos import claim_nli, reference_reader

    claim_nli.configure("off")
    reference_reader.configure("off")
    sc = pipeline.OraclePairs()
    sc.use(row)
    b, _ = driver.answer(row["binary_prompt"], sc, "LIT", False, 60)
    m, _ = driver.answer(row["multi_label_prompt"], sc, "LIT", True, 60)
    return b, sorted(driver.dedupe_names(m)) if isinstance(m, list) else m


def test_x1_self_attack_stays_an_edge():
    row = _row(
        "x1",
        [
            ("Gideon", "OTHER", ["Dmitri"], "Witness Gideon says that Dmitri lives in Leeds."),
            ("Kaylin", "PRED", ["Kaylin"], "Witness Kaylin says that Kaylin is mendacious."),
            ("Ruth", "OTHER", [], "Witness Ruth says that the meeting happened on Tuesday."),
        ],
        [["Kaylin", "Kaylin", "PRED"]],
        ["Ruth"],
    )
    b, m = _v3_lit(row)
    assert m == ["Gideon", "Ruth"], m  # the self-attacker is not believed
    assert b == "yes", b  # Ruth's claim stands


def test_x1b_isolated_self_attacker_excluded():
    row = _row(
        "x1b",
        [
            ("Astrid", "PRED", ["Astrid"], "Witness Astrid says that Astrid is mendacious."),
            ("Boris", "OTHER", [], "Witness Boris says that the meeting happened on Tuesday."),
        ],
        [["Astrid", "Astrid", "PRED"]],
        ["Boris"],
    )
    b, m = _v3_lit(row)
    assert m == ["Boris"], m
    assert b == "yes", b


def test_x2_roster_final_name_before_parenthetical():
    line = "Listed as witnesses: Holden, Juliet, Lars, Moses, Quint, Renata, Xena and Yusuf. (a known fraudster)"
    assert pipeline.roster_names(line) == ["Holden", "Juliet", "Lars", "Moses", "Quint", "Renata", "Xena", "Yusuf"]
    # a plain sentence-final roster is unchanged
    line2 = "Listed as witnesses: Holden, Juliet, Lars, Moses, Quint, Renata, Xena and Yusuf."
    assert pipeline.roster_names(line2)[-1] == "Yusuf"


def _model_scorer(monkeypatch, predicate_pairs=False):
    class ModelStub:
        def __init__(self, path, device, **_):
            assert device == "cpu"
            self.examples = []

        def predict(self, examples, bs):
            self.examples.extend(examples)
            probabilities = []
            for ex in examples:
                is_pair = "[T]" in ex["b"]
                clean = re.sub(r"\[/?[ST]\] *", "", ex["b"])
                attack = predicate_pairs and re.search(r"\bis " + re.escape(ex["a"]) + r"(?!\w)", clean)
                label = "PRED" if is_pair and attack else ("OTHER" if is_pair else "SPK")
                probabilities.append([float(x == label) for x in tagger.LABELS])
            return probabilities

    monkeypatch.setattr(tagger, "Model", ModelStub)
    return pipeline.Scorer(str(SRC), "cpu")


@pytest.mark.parametrize("row", fix_cases.self_cases() + fix_cases.bare_self_cases(), ids=lambda r: r["id"])
@pytest.mark.parametrize("rules_first", [False, True])
def test_fix_self_pair_through_real_scorer(monkeypatch, row, rules_first):
    scorer = _model_scorer(monkeypatch, predicate_pairs=not rules_first)
    attacker = row["statements"][0]["speaker"]
    neutral = row["statements"][1]["speaker"]
    answer, trace = driver.answer(row["multi_label_prompt"], scorer, "LIT", True, 60, rules_first=rules_first)
    assert sorted(answer) == [neutral], (attacker, answer, trace)
    assert any(tuple(edge[:2]) == (attacker, attacker) for edge in trace["attacks"]), trace


@pytest.mark.parametrize("row", fix_cases.self_cases(), ids=lambda r: r["id"])
def test_fix_pair_examples_include_distinct_self_mentions(row):
    st = row["statements"][0]
    name = st["speaker"]
    spans = [(m.start(), m.end(), name) for m in re.finditer(re.escape(name), st["text"])]
    examples, keys = pairs.TaggerScorer.examples(row["attack_word"], st["text"], spans)
    assert (name, name) in keys
    pair = examples[keys.index((name, name))]["b"]
    assert pair.index("[/S]") < pair.index("[T]"), pair


@pytest.mark.parametrize("row", fix_cases.self_cases(), ids=lambda r: r["id"])
def test_fix_single_mention_self_pair_has_nested_markers(row):
    st = row["statements"][0]
    name = st["speaker"]
    span = re.search(re.escape(name), st["text"]).span()
    examples, keys = pairs.TaggerScorer.examples(row["attack_word"], st["text"], [(*span, name)])
    assert (name, name) in keys
    marked = examples[keys.index((name, name))]["b"]
    assert marked.index("[S]") < marked.index("[T]") < marked.index("[/T]") < marked.index("[/S]")


@pytest.mark.parametrize("row", fix_cases.self_cases(), ids=lambda r: r["id"])
def test_fix_training_examples_include_self_pair(row):
    st = dict(row["statements"][0])
    prompt = row["multi_label_prompt"]
    start = prompt.index(st["text"])
    st["span"] = [start, start + len(st["text"])]
    st["mentions"] = [
        [start + m.start(), start + m.end(), st["speaker"]] for m in re.finditer(re.escape(st["speaker"]), st["text"])
    ]
    examples = tagger.examples([{**row, "statements": [st]}], random.Random(0))
    assert any(e["y"] == st["label"] and "[T]" in e["b"] for e in examples)


@pytest.mark.parametrize("row", fix_cases.collective_cases(), ids=lambda r: r["id"])
@pytest.mark.parametrize("scorer_type", [pipeline.Oracle, pipeline.OraclePairs, pipeline.Scorer])
def test_fix_collective_expands_self_attack(monkeypatch, row, scorer_type):
    if scorer_type is pipeline.Scorer:
        scorer = _model_scorer(monkeypatch)
    else:
        scorer = scorer_type()
        scorer.use(row)
    answer, trace = driver.answer(row["multi_label_prompt"], scorer, "LIT", True, 60)
    assert sorted(answer) == [row["statements"][-1]["speaker"]], trace
    assert {tuple(edge[:2]) for edge in trace["attacks"]} == {
        tuple(edge[:2]) for edge in row["edges"] if edge[2] == "PRED"
    }


@pytest.mark.parametrize("line,name", fix_cases.roster_cases())
def test_fix_roster_preserves_name_stop(line, name):
    assert pipeline.roster_names(line)[-1] == name


@pytest.mark.parametrize("line,name", fix_cases.roster_cases())
@pytest.mark.parametrize("parenthetical", [False, True])
def test_fix_roster_answer_preserves_name_stop(monkeypatch, line, name, parenthetical):
    if not parenthetical:
        line = line.split(" (", 1)[0]
    base, _, neutral = fix_cases.VARIANTS[0]
    row = fix_cases.build(base, [fix_cases.statement(base, neutral)], prefix=line + "\n\n")
    scorer = _model_scorer(monkeypatch)
    answer, trace = driver.answer(row["multi_label_prompt"], scorer, "LIT", True, 60, roster="in")
    assert name in answer, trace


@pytest.mark.parametrize("row", fix_cases.crowded_cases(), ids=lambda r: r["id"])
def test_fix_every_other_witness_really_attacks(row):
    attacker = row["statements"][0]["speaker"]
    speakers = {st["speaker"] for st in row["statements"]}
    assert {a for a, b, lab in row["edges"] if b == attacker and lab == "PRED"} == speakers
    # A self-edge was excluded from the recovery path even in the stated attack scenario.
    line = row["statements"][0]["text"]
    spans = [(m.start(), m.end(), attacker) for m in re.finditer(re.escape(attacker), line)]
    assert pipeline.rules_pair(line, spans, row["attack_word"]) == (attacker, attacker)
    _, answer = _v3_lit(row)
    assert answer == sorted(speakers - {attacker})


@pytest.mark.parametrize("row", fix_cases.neutral_self_cases(), ids=lambda r: r["id"])
@pytest.mark.parametrize("scorer_type", [pipeline.Oracle, pipeline.OraclePairs, pipeline.Scorer])
def test_fix_neutral_self_mention_stays_neutral(monkeypatch, row, scorer_type):
    if scorer_type is pipeline.Scorer:
        scorer = _model_scorer(monkeypatch, predicate_pairs=True)
    else:
        scorer = scorer_type()
        scorer.use(row)
    answer, trace = driver.answer(row["multi_label_prompt"], scorer, "LIT", True, 60)
    assert answer == [row["statements"][0]["speaker"]], trace
    assert not trace["attacks"]


@pytest.mark.parametrize("line,names", fix_cases.roster_positions())
def test_fix_roster_preserves_name_stops_at_each_position(line, names):
    assert pipeline.roster_names(line) == names


@pytest.mark.parametrize("row", fix_cases.self_cases(), ids=lambda r: r["id"])
def test_fix_self_pair_survives_prefetch(monkeypatch, row):
    scorer = _model_scorer(monkeypatch, predicate_pairs=True)
    scorer.prefetch([(row["multi_label_prompt"], True)], "LIT", rules_first=False)
    answer, trace = driver.answer(row["multi_label_prompt"], scorer, "LIT", True, 60, rules_first=False)
    assert answer == [row["statements"][1]["speaker"]], trace
