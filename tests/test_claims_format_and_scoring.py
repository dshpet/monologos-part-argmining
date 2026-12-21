"""The claim of the binary question kept whole (PART_FULL_CLAIM), gold derived for LITU and LITF, the answer format
check (driver.check_format) and scoring of missing or malformed predictions (evaluate.item_scores). All linguistic
fixtures are extracted from existing data."""

import copy
import json
import re

import paths
import pytest

from monologos import (
    driver,  # noqa: E402
    evaluate,
    generator,
    pipeline,
    rules_reader,
)

A = paths.FIX / "runs/run2/a"
FIX = json.loads((A / "fixtures.json").read_text())


FULL_CLAIM_TESTS = {  # the claim-preservation tests run with PART_FULL_CLAIM=1
    "test_explicit_proposition_is_preserved",
    "test_all_overwritten_explicit_propositions",
    "test_whole_predicate_class",
    "test_claim_noun_can_be_the_proposition_subject",
    "test_question_wrappers_keep_complete_claim",
    "test_explicit_wrappers_do_not_depend_on_testimony_overlap",
    "test_absent_claim_does_not_gain_a_claimer",
}


@pytest.fixture(autouse=True)
def _claim_mode(request, monkeypatch):
    if request.node.originalname in FULL_CLAIM_TESTS:
        monkeypatch.setenv("PART_FULL_CLAIM", "1")


def explicit(row):
    p = rules_reader.parse(row["binary_prompt"], False)
    return re.search(
        r"(?:believe|believed|accept|accepted|trust|trusted|conclude|concluded|true|the case|established|credit)"
        r"\s+that\s+(.+?)\s*\??$",
        p.question,
        re.I,
    ).group(1)


def test_explicit_proposition_is_preserved():
    row = FIX["claim"]
    assert rules_reader.norm(rules_reader.parse(row["binary_prompt"], False).claim) == rules_reader.norm(explicit(row))


EXPLICIT_CLASS = [json.loads(line) for line in (A / "claim-regressions.jsonl").open()]


@pytest.mark.parametrize("row", EXPLICIT_CLASS, ids=[str(i) for i in range(len(EXPLICIT_CLASS))])
def test_all_overwritten_explicit_propositions(row):
    got = rules_reader.parse(row["binary_prompt"], False).claim
    assert rules_reader.norm(got or "") == rules_reader.norm(row.get("claim") or explicit(row))


CLAIM_CLASS = [json.loads(line) for line in (A / "claim-class-before.jsonl").open()]


@pytest.mark.parametrize("case", CLAIM_CLASS, ids=[str(i) for i in range(len(CLAIM_CLASS))])
def test_whole_predicate_class(case):
    row = case["row"]
    got = rules_reader.parse(row["binary_prompt"], False).claim
    assert rules_reader.norm(got or "") == rules_reader.norm(case["expected"])


NEW_CLAIMS = [json.loads(line) for line in (A / "claim-new-regressions.jsonl").open()]


@pytest.mark.parametrize("row", NEW_CLAIMS, ids=[str(i) for i in range(len(NEW_CLAIMS))])
def test_claim_noun_can_be_the_proposition_subject(row):
    got = rules_reader.parse(row["binary_prompt"], False).claim
    assert rules_reader.norm(got or "") == rules_reader.norm(row["claim"])


GATE_CLAIMS = [
    r
    for line in (A / "claim-gate-losses.jsonl").open()
    for r in [json.loads(line)]
    if "runs/taggers2/r5/eval/" in r["source"] or "runs/run2/ladder/sets/" in r["source"]
]


@pytest.mark.parametrize("case", GATE_CLAIMS, ids=[str(i) for i in range(len(GATE_CLAIMS))])
def test_question_wrappers_keep_complete_claim(case):
    got = rules_reader.parse(case["row"]["binary_prompt"], False).claim
    assert rules_reader.norm(got or "") == rules_reader.norm(case["row"]["claim"])


EXTRA_WRAPPERS = [json.loads(line) for line in (A / "claim-wrapper-extra.jsonl").open()]


@pytest.mark.parametrize("case", EXTRA_WRAPPERS, ids=[str(i) for i in range(len(EXTRA_WRAPPERS))])
def test_explicit_wrappers_do_not_depend_on_testimony_overlap(case):
    row = case["row"]
    question = rules_reader.parse(row["binary_prompt"], False).question
    assert rules_reader.norm(rules_reader.question_claim(question) or "") == rules_reader.norm(row["claim"])


NEGATIVE_CLAIMS = [
    x["row"]
    for x in CLAIM_CLASS
    if "/ladder/sets/" in x["source"]
    and not x["row"].get("claimers")
    and not x["row"].get("about")
    and len(x["row"].get("witnesses") or []) <= 20
]


@pytest.mark.parametrize("row", NEGATIVE_CLAIMS, ids=[str(i) for i in range(len(NEGATIVE_CLAIMS))])
def test_absent_claim_does_not_gain_a_claimer(row):
    scorer = pipeline.Oracle()
    scorer.use(row)
    got, _ = pipeline.read(row["binary_prompt"], scorer, "LIT", multi=False, identity_on=False)
    assert got == row["gold"]["LIT"]["binary"]


def promotion_row():
    src = FIX["promotion"]
    st = copy.deepcopy(src["statement"])
    a, b = st["speaker"], st["targets"][0]
    row = {k: copy.deepcopy(src["row"][k]) for k in ("id", "binary_prompt", "multi_label_prompt")}
    row.update(
        edges=[[a, b, st["label"]]],
        statements=[st],
        gold_speakers=[a, b],
        claimers=copy.deepcopy(src["row"]["claimers"]),
    )
    bel = rules_reader.grounded({a, b}, {(a, b)})
    row["gold"] = {"R1": {"binary": "yes" if bel & set(row["claimers"]) else "no", "multi_label": sorted(bel)}}
    return row


@pytest.mark.parametrize("policy", ["LITU", "LITF"])
def test_derived_gold_matches_runtime_promotion(policy):
    row = promotion_row()
    assert generator.derived_gold(row, policy) == row["gold"]["R1"]


@pytest.mark.parametrize("policy", ["LITU", "LITF"])
def test_derived_gold_uses_cleaned_source_line(policy):
    row = promotion_row()
    st = row["statements"][0]
    P = rules_reader.parse(row["multi_label_prompt"], True).attack
    old = st["text"]
    st["text"] = re.sub(re.escape(P), lambda m: "**" + m.group(0) + "**", old, flags=re.I)
    assert st["text"] != old
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, st["text"])
    assert generator.derived_gold(row, policy) == row["gold"]["R1"]


def test_gold_derivation_preserves_parser_state(monkeypatch):
    initial = {FIX["casefold"]["name"]}
    monkeypatch.setattr(rules_reader, "FRAMED", initial.copy())
    generator.derived_gold(promotion_row(), "LITU")
    assert rules_reader.FRAMED == initial


POLICY_CASES = [json.loads(line) for line in (A / "policy-recheck-fixtures.jsonl").open()]


@pytest.mark.parametrize("case", POLICY_CASES, ids=[str(i) for i in range(len(POLICY_CASES))])
def test_runtime_layout_and_phrase_preparation(case):
    assert generator.derived_gold(case["row"], case["policy"]) == case["reference"]


def test_line_wide_promotion_is_designed_behavior():
    row = promotion_row()
    st = row["statements"][0]
    P = rules_reader.parse(row["multi_label_prompt"], True).attack
    pair = {
        tuple(row["edges"][0][:2]): {x: float(x == st["label"]) for x in pipeline.LABELS},
        tuple(reversed(row["edges"][0][:2])): {x: float(x == st["label"]) for x in pipeline.LABELS},
    }
    got = pipeline.lit_rule_word(st["text"], P, pair)
    assert all(d[next(iter(generator.RUN_POLICIES["LIT"]))] == 1.0 for d in got.values())


def casefold_inputs():
    f = FIX["casefold"]
    n, row = f["name"], f["row"]
    assert n.lower() != n.casefold()
    rows = [{"id": row["id"], "multi_label_prompt": n}]
    pred = {"id": row["id"], "binary": row["binary"], "multi_label": [n.casefold()]}
    return rows, pred, n


def test_format_accepts_case_equivalence():
    rows, pred, _ = casefold_inputs()
    assert driver.check_format(rows, [pred]) == []


def test_format_rejects_casefold_duplicates():
    rows, pred, n = casefold_inputs()
    rows[0]["multi_label_prompt"] += "\n" + n.casefold()
    pred["multi_label"].append(n)
    assert any("duplicate names" in b for b in driver.check_format(rows, [pred]))


def empty_row():
    row = copy.deepcopy(FIX["labelled"])
    for k in ("edges", "gold", "claimers"):
        row.pop(k, None)
    row["multi_label"] = []
    return row


def test_missing_prediction_gets_no_exact_credit():
    item = evaluate.item_scores([empty_row()], [], "R1")[0]
    assert not item["exact"] and not item["strict"]


def test_missing_label_field_gets_no_exact_credit():
    row = empty_row()
    item = evaluate.item_scores([row], [{"id": row["id"], "binary": row["binary"]}], "R1")[0]
    assert not item["exact"] and not item["strict"]


def test_duplicate_prediction_ids_are_rejected():
    row = empty_row()
    p = {"id": row["id"], "binary": row["binary"], "multi_label": []}
    with pytest.raises(ValueError, match="duplicate"):
        evaluate.item_scores([row], [p, p], "R1")


def test_genuine_empty_prediction_keeps_exact_credit():
    row = empty_row()
    pred = {"id": row["id"], "binary": row["binary"], "multi_label": []}
    item = evaluate.item_scores([row], [pred], "R1")[0]
    assert item["exact"] and item["strict"]


@pytest.mark.parametrize("pm", [None, 0, {}, [None], [0]])
def test_malformed_label_field_gets_no_exact_credit(pm):
    row = empty_row()
    pred = {"id": row["id"], "binary": row["binary"], "multi_label": pm}
    item = evaluate.item_scores([row], [pred], "R1")[0]
    assert not item["exact"] and not item["strict"]
