"""Checks that stop a run or a tool early instead of letting it give a wrong result: the released trainer's pool and
schedule checks, the scorer's policy and answer checks, the driver's output names, quotation removal and the site
builder's set names."""

import hashlib
import json
import os
import subprocess
import sys

import pytest
from paths import ROOT

from monologos import evaluate, train


def _row(y="PRED", focus=False, **kw):
    return {"a": "a liar", "b": "Witness [S] Ann [/S] says [T] Bo [/T] is a liar.", "y": y, "focus": focus, **kw}


def test_pool_needs_focus_and_general_rows():
    with pytest.raises(ValueError, match="both focus and general"):
        train.validate_rows([_row(focus=False), _row(focus=False)])
    train.validate_rows([_row(focus=True), _row(focus=False)])


@pytest.mark.parametrize(
    "bad",
    [_row(y="LIE"), _row(focus="yes"), _row(b="  "), _row(yd=[1.0]), _row(yd=[0.5] * 14)],
    ids=["label", "focus", "text", "yd-length", "yd-sum"],
)
def test_pool_rejects_malformed_rows(bad):
    with pytest.raises(ValueError):
        train.validate_rows([_row(focus=True), bad])


def test_schedules_are_seeded_and_cover_the_pool():
    rows = [_row(focus=i % 2 == 0) for i in range(10)]
    assert train.epoch_draws(rows, 50, 2, 7, 0) == train.epoch_draws(rows, 50, 2, 7, 0)
    assert train.epoch_draws(rows, 50, 2, 7, 0) != train.epoch_draws(rows, 50, 2, 7, 1)
    perm = train.epoch_permutation(rows, 25, 7, 0)
    assert sorted(perm[:10]) == list(range(10)) and sorted(perm[10:20]) == list(range(10)) and len(perm) == 25


def test_batches_stay_inside_their_epoch():
    order = list(range(10))
    assert [train.batch_indices(order, s, 4) for s in range(4)] == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9], [0, 1, 2, 3]]


def test_identity_mismatch_names_the_fields():
    with pytest.raises(ValueError, match=r"\['data_sha256'\]"):
        train.verify_identity({"data_sha256": "a", "seed": 7}, {"data_sha256": "b", "seed": 7})


def test_scoring_rejects_an_unknown_policy():
    rows = [{"id": "x", "binary": "no", "multi_label": []}]
    with pytest.raises(ValueError, match="unknown policy"):
        evaluate.item_scores(rows, [], "LTI")


def test_agreement_needs_answers_on_both_sides():
    with pytest.raises(ValueError, match="binary must be yes or no"):
        evaluate.agree([{"id": "x"}], [{"id": "x"}])
    ok = {"id": "x", "binary": "no", "multi_label": ["Ann"]}
    assert evaluate.agree([ok], [{**ok, "multi_label": ["ann"]}])["multi_same"] == 1.0


def test_scoring_refuses_predictions_in_another_form(tmp_path, monkeypatch, capsys):
    gold = tmp_path / "gold.jsonl"
    gold.write_text('{"id": "x", "binary": "no", "multi_label": ["Ann"]}\n')
    pred = tmp_path / "pred.jsonl"
    pred.write_text('{"id": "x", "answer": "no", "names": ["Ann"]}\n')
    monkeypatch.setattr(sys, "argv", ["evaluate", "score", str(gold), str(pred), "--policy", "LIT"])
    with pytest.raises(SystemExit):
        evaluate.main()
    assert "monologos predict" in capsys.readouterr().err


def _driver(tmp_path, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("PART_")}
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT / "src"), env.get("PYTHONPATH")]))
    return subprocess.run(
        [sys.executable, "-m", "monologos.driver", *args], cwd=tmp_path, capture_output=True, text=True, env=env
    )


def test_an_input_named_like_a_report_is_refused(tmp_path):
    data = tmp_path / "run.trace.jsonl.gate.json"
    data.write_text('{"id": "x", "binary_prompt": "p", "multi_label_prompt": "p"}\n')
    r = _driver(tmp_path, "eval", str(data), "--out", "run.jsonl", "--trace", "run.trace.jsonl")
    assert r.returncode != 0 and "is the name of a report this run writes" in r.stderr
    assert data.read_text().startswith('{"id": "x"')


def test_eval_without_gold_stops_before_the_run(tmp_path):
    data = tmp_path / "test.jsonl"
    data.write_text('{"id": "x", "binary_prompt": "p", "multi_label_prompt": "p"}\n')
    r = _driver(tmp_path, "eval", str(data))
    assert r.returncode != 0 and "eval needs gold answers" in r.stderr


def test_drop_quotations_reports_what_it_cannot_drop(tmp_path):
    s = "a quoted line"
    listed = tmp_path / "list.tsv"
    listed.write_text("sha256\tsource\tfile\twhere\n" + hashlib.sha256(s.encode()).hexdigest() + "\tx\tf\t/\n")
    f = tmp_path / "w.json"
    f.write_text(json.dumps({"L": [s, "kept"], "field": s}))
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/drop_quotations.py"), "--list", str(listed), str(f)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1 and "remove them by hand" in r.stdout
    assert json.loads(f.read_text()) == {"L": ["kept"], "field": s}


def test_the_time_limit_is_not_swallowed_by_the_noun_check(monkeypatch):
    """The per-prompt limit is a SIGALRM that raises TimeoutError wherever the read is: a fallback inside the reader
    must let it through, or the read runs on past its limit."""
    from monologos import speech_patterns

    def slow(_):
        raise TimeoutError("over 0.01 s")

    monkeypatch.setattr(speech_patterns, "_NLP", slow)
    monkeypatch.setattr(speech_patterns, "_NP_HEAD", {})
    with pytest.raises(TimeoutError):
        speech_patterns._np_head("lantern")


def test_drop_quotations_refuses_a_list_without_digests(tmp_path):
    f = tmp_path / "w.json"
    f.write_text(json.dumps({"L": ["a line"]}))
    wrong = tmp_path / "list.jsonl"
    wrong.write_text('{"id": "x"}\n')
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts/drop_quotations.py"), "--list", str(wrong), str(f)],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 1 and "sha256" in r.stderr
    assert json.loads(f.read_text()) == {"L": ["a line"]}


def test_no_tracked_file_names_the_development_project():
    """Public files point to public sources only."""
    try:
        files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    except OSError, subprocess.CalledProcessError:
        pytest.skip("not a git checkout")
    marks = (
        "automated" + "_philosopher",
        "work/" + "argmining-part",
        "library/" + "judging-assets",
    )  # split: no self-match
    named = []
    for f in files:
        try:
            text = (ROOT / f).read_text(encoding="utf-8")
        except UnicodeDecodeError, FileNotFoundError, IsADirectoryError:
            continue
        if any(m in text for m in marks):
            named.append(f)
    assert not named, named
