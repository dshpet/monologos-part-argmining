"""Candidate comparisons use ranked metrics and resample whole graph clusters."""

import json
import sys

import pytest

from monologos import evaluate  # noqa: E402


def rows_and_preds():
    rows = [
        {
            "id": str(i),
            "binary": "no" if i == 4 else "yes",
            "multi_label": ["Ann"],
            "edges": [["Ann", "Bo", "PRED"]] * (i < 4),
            "claimers": ["Ann"],
            "gold_speakers": ["Ann", "Bo"],
        }
        for i in range(5)
    ]
    a = [{"id": r["id"], "binary": "yes", "multi_label": ["Ann"]} for r in rows]
    b = [{"id": r["id"], "binary": "no" if i in (0, 4) else "yes", "multi_label": ["Ann"]} for i, r in enumerate(rows)]
    return rows, a, b


def test_compare_uses_macro_f1_when_accuracy_is_tied():
    rows, a, b = rows_and_preds()
    result = evaluate.compare(rows, a, b, "R1", n=300)
    assert set(result) == {"binary_f1", "multi_strict"}
    # Both systems have 4/5 correct; B recovers the minority class.
    assert result["binary_f1"]["a"] == pytest.approx(4 / 9)
    assert result["binary_f1"]["b"] == pytest.approx((6 / 7 + 2 / 3) / 2)
    assert result["binary_f1"]["delta"] > 0.3
    assert result["binary_f1"]["clusters"] == 2
    assert result["binary_f1"]["items"] == 5


@pytest.mark.parametrize("gold,predicted", [("Ann", "ann"), ("Ann", "ANN"), ("Straße", "STRASSE")])
def test_compare_strict_match_ignores_capitalization(gold, predicted):
    rows, a, b = rows_and_preds()
    for row, left, right in zip(rows, a, b, strict=True):
        row["multi_label"] = left["multi_label"] = [gold]
        right["multi_label"] = [predicted]
    items = evaluate.item_scores(rows, b, "R1")
    assert evaluate.metrics(items)["multi_exact"] == 1
    result = evaluate.compare(rows, a, b, "R1", n=300)["multi_strict"]
    assert result["a"] == result["b"] == 1
    assert (result["delta"], result["lo"], result["hi"]) == (0, 0, 0)


@pytest.mark.parametrize("names", [["Ann", "Ann"], ["Ann", "ANN"]])
def test_compare_strict_match_rejects_duplicate_names_ignoring_case(names):
    rows, a, b = rows_and_preds()
    for pred in b:
        pred["multi_label"] = names
    result = evaluate.compare(rows, a, b, "R1", n=300)["multi_strict"]
    assert result["a"] == 1
    assert result["b"] == 0
    assert (result["delta"], result["lo"], result["hi"]) == (-1, -1, -1)


def test_graph_rewordings_move_together_in_bootstrap():
    rows, a, b = rows_and_preds()
    for i, pred in enumerate(b):
        pred["multi_label"] = ["Ann"] if i == 4 else []
    result = evaluate.compare(rows, a, b, "R1", n=300)["multi_strict"]
    # Four variants of one graph all fail together. An item bootstrap cannot reach zero loss.
    assert result["delta"] == pytest.approx(-0.8)
    assert (result["lo"], result["hi"]) == (-1, 0)
    assert evaluate.compare(rows, a, b, "R1", n=300) == evaluate.compare(rows, a, b, "R1", n=300)


def test_compare_cluster_identity_ignores_names():
    rows, a, b = rows_and_preds()
    rows[1] |= {"edges": [["Cy", "Dee", "PRED"]], "claimers": ["Cy"], "gold_speakers": ["Cy", "Dee"]}
    assert evaluate.compare(rows, a, b, "R1", n=300)["multi_strict"]["clusters"] == 2


def test_compare_run_policy_skips_untrusted_gold_in_both_arms():
    rows = [
        {
            "id": str(i),
            "edges": [["Bo", "Ann", "WEAK"]],
            "claimers": ["Ann"],
            "gold_speakers": ["Ann", "Bo"],
            "gold": {"R1": {"binary": "yes", "multi_label": ["Ann", "Bo"]}},
        }
        for i in range(2)
    ]
    rows[1]["gold"]["R1"]["binary"] = "no"  # this convention cannot be reproduced from its edges
    a = [{"id": r["id"], "binary": "yes", "multi_label": ["Ann", "Bo"]} for r in rows]
    b = [{"id": r["id"], "binary": "no", "multi_label": ["Bo"]} for r in rows]
    result = evaluate.compare(rows, a, b, "R1+CONTRA+WEAK", n=300)
    assert result["multi_strict"]["delta"] == 1
    assert result["multi_strict"]["items"] == 1
    assert result["multi_strict"]["skipped"] == 1
    assert evaluate.item_scores(rows, b, "R1+CONTRA+WEAK")[0]["gb"] == "no"


def test_compare_refuses_a_policy_with_no_trusted_rows():
    rows, a, b = rows_and_preds()
    for row in rows:
        row["gold"] = {"R1": {"binary": "invalid", "multi_label": []}}
    with pytest.raises(ValueError, match="trusted"):
        evaluate.compare(rows, a, b, "R1+CONTRA+WEAK", n=300)


def test_roster_in_uses_alt_multi_gold_without_changing_binary():
    rows, a, b = rows_and_preds()
    rows[0]["gold_alt_roster"] = {"R1": ["Ann", "Silent"]}
    b[0]["multi_label"] = ["Ann", "Silent"]
    original = evaluate.item_scores(rows, b, "R1")
    alternate = evaluate.item_scores(rows, b, "R1", roster="in")
    assert not original[0]["strict"] and alternate[0]["strict"]
    assert [i["gb"] for i in original] == [i["gb"] for i in alternate]
    # Rows without alternate gold retain their ordinary gold.
    assert all(i["strict"] for i in alternate)
    out = evaluate.compare(rows, a, b, "R1", n=300, roster="in")
    assert out["multi_strict"]["delta"] == pytest.approx(0.2)
    assert out["multi_strict"]["roster"] == "in"


def test_roster_in_skips_unavailable_run_policy_alt_gold():
    rows, a, b = rows_and_preds()
    rows[0]["gold_alt_roster"] = {"R1": ["Ann", "Silent"]}
    out = evaluate.compare(rows, a, b, "R1+CONTRA+WEAK", n=300, roster="in")
    assert out["multi_strict"]["items"] == 4
    assert out["multi_strict"]["skipped"] == 1


@pytest.mark.parametrize(
    "problem", ["empty", "duplicate_rows", "duplicate_preds", "missing_pred", "extra_pred", "no_graph"]
)
def test_compare_refuses_invalid_pairing_or_absent_graph_metadata(problem):
    rows, a, b = rows_and_preds()
    if problem == "empty":
        rows, a, b = [], [], []
    elif problem == "duplicate_rows":
        rows.append(rows[0])
    elif problem == "duplicate_preds":
        b.append(b[0])
    elif problem == "missing_pred":
        b.pop()
    elif problem == "extra_pred":
        b.append({"id": "extra", "binary": "yes", "multi_label": []})
    else:
        for row in rows:
            for key in ("edges", "claimers", "gold_speakers"):
                row.pop(key)
    with pytest.raises(ValueError):
        evaluate.compare(rows, a, b, "R1", n=300)


@pytest.mark.parametrize("policy", ["R1", "R1+CONTRA+WEAK"])
def test_compare_cli_reports_clustered_metrics(tmp_path, monkeypatch, capsys, policy):
    rows, a, b = rows_and_preds()
    paths = [tmp_path / name for name in ("set.jsonl", "a.jsonl", "b.jsonl")]
    for path, records in zip(paths, (rows, a, b), strict=True):
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    monkeypatch.setattr(sys, "argv", ["evalh.py", "compare", *map(str, paths), "--policy", policy, "--roster", "in"])
    evaluate.main()
    out = json.loads(capsys.readouterr().out)
    assert out["binary_f1"]["clusters"] == 2
    assert out["multi_strict"]["items"] == 5


def test_agree_counts_equal_answers_and_rejects_other_items():
    a = [{"id": "1", "binary": "yes", "multi_label": ["Ann", "Bo"]}, {"id": "2", "binary": "no", "multi_label": []}]
    b = [{"id": "2", "binary": "yes", "multi_label": []}, {"id": "1", "binary": "yes", "multi_label": ["bo", "ANN"]}]
    assert evaluate.agree(a, b) == {"items": 2, "binary_same": 0.5, "multi_same": 1.0, "differ": ["2"]}
    with pytest.raises(ValueError, match="different items"):
        evaluate.agree(a, b[:1])


@pytest.mark.parametrize("g", [None, {"R1": {"binary": "no"}}, {"R1": "no"}])
def test_malformed_gold_is_named(tmp_path, g):
    f = tmp_path / "gold.jsonl"
    f.write_text(json.dumps({"id": "x", "gold": g}) + "\n")
    with pytest.raises(ValueError, match="gold maps each policy"):
        evaluate.gold_set(f)


def test_a_policy_without_gold_is_named():
    with pytest.raises(ValueError, match="no gold answers under policy R2"):
        evaluate.gold({"id": "x", "gold": {"R1": {"binary": "no", "multi_label": []}}}, "R2")
