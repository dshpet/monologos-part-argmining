# SPDX-License-Identifier: Apache-2.0
"""Tests of the post-mortem scripts: no private path or private-material reference in any file, and the scoring and
solving functions on toy inputs.

    python -m pytest -q test_postmortem.py"""

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import margins  # noqa: E402
import paths  # noqa: E402
import solve  # noqa: E402
import strict  # noqa: E402
from score import scores  # noqa: E402

# assembled from parts so that this file does not match itself
FORBIDDEN = ["/ho" + "me/", "dev_" + "projects", "sea" + "led", "interaction" + "-record"]
SKIP_DIRS = {"data", "out", "work", "__pycache__", ".pytest_cache", ".ruff_cache"}


def released_files():
    for p in sorted(HERE.rglob("*")):
        if p.is_file() and not SKIP_DIRS & set(p.relative_to(HERE).parts):
            yield p


def test_no_private_references():
    files = list(released_files())
    assert len(files) >= 20
    hits = [
        (p.name, w) for p in files for w in FORBIDDEN if w in p.read_text(encoding="utf-8", errors="replace").casefold()
    ]
    assert hits == []


def test_every_file_has_licence_header():
    for p in released_files():
        head = p.read_text(encoding="utf-8").splitlines()[:3]
        assert any("SPDX-License-Identifier: Apache-2.0" in line for line in head), p.name


# score.scores: binary macro-F1, binary accuracy, multi exact, multi mean F1


def test_scores_toy():
    key = {
        "a": {"binary": "yes", "multi_label": ["X", "Y"]},
        "b": {"binary": "no", "multi_label": []},
        "c": {"binary": "yes", "multi_label": ["Z"]},
        "d": {"binary": "no", "multi_label": ["X"]},
    }
    pred = {
        "a": {"binary": "yes", "multi_label": ["Y", "X"]},  # exact (order free)
        "b": {"binary": "no", "multi_label": []},  # exact, both empty: F1 1
        "c": {"binary": "no", "multi_label": ["Z", "W"]},  # F1 2/3
        # d missing: binary "MISSING", multi empty, F1 0
    }
    f1, acc, ex, mf = scores(pred, key, ["a", "b", "c", "d"])
    assert acc == pytest.approx(2 / 4)
    assert ex == pytest.approx(2 / 4)
    assert mf == pytest.approx((1 + 1 + 2 / 3 + 0) / 4)
    # yes: tp 1, fp 0, fn 1 -> 2/3; no: tp 1, fp 1 (c), fn 1 (d) -> 1/2
    assert f1 == pytest.approx((2 / 3 + 1 / 2) / 2)


def test_scores_perfect():
    key = {i: {"binary": b, "multi_label": m} for i, b, m in (("1", "yes", ["A"]), ("2", "no", ["B", "C"]))}
    assert scores(key, key, ["1", "2"]) == pytest.approx((1.0, 1.0, 1.0, 1.0))


def test_scores_missing_answer_is_wrong_even_for_empty_gold():
    key = {"x": {"binary": "yes", "multi_label": ["Al"]}, "y": {"binary": "no", "multi_label": []}}
    _, _, ex, mf = scores({"x": key["x"]}, key, ["x", "y"])
    assert (ex, mf) == pytest.approx((0.5, 0.5))


# margins.f1 (the bootstrap's weighted macro-F1)


def test_margins_f1_matches_sklearn():
    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.random(50) < 0.4
        p = rng.random(50) < 0.5
        ref = f1_score(y, p, labels=[True, False], average="macro")
        assert margins.f1(y, p) == pytest.approx(ref)


def test_margins_f1_weights_equal_repetition():
    rng = np.random.default_rng(1)
    y = rng.random(30) < 0.5
    p = rng.random(30) < 0.5
    w = rng.integers(0, 4, 30)
    rep = np.repeat(np.arange(30), w)
    assert margins.f1(y, p, w.astype(float)) == pytest.approx(margins.f1(y[rep], p[rep]))


def test_margins_arrays():
    K = {"t-1": {"binary": "yes", "multi_label": ["A", "B"]}, "t-2": {"binary": "no", "multi_label": []}}
    P = {"t-1": {"binary": "yes", "multi_label": ["B", "A"]}}
    p, ex = margins.arrays(P, K, ["t-1", "t-2"])
    assert p.tolist() == [True, False]
    assert ex.tolist() == [True, False]  # a missing answer is wrong, even where the gold list is empty


# the independent reader (solve.py) and the strict reader (strict.py)

PROMPT = (
    "The following is a reasoning puzzle. Witnesses should always be believed\n"
    "unless there is believable testimony that they are unreliable. Now consider the\n"
    "following facts:\n\n"
    "Witness Ann says that Bob is unreliable\n"
    "Witness Bob says that Cy is unreliable\n"
    "Witness Cy says that the sky is green\n"
    "Witness Dee says that Ann is a liar\n"
    '"the sky is green", says witness Bob\n'
    "Witness Ann says they trust Dee\n\n"
    "Final question: {q}\nEnd your answer with the answer."
)


def test_solve_grounded_chain_and_cycle():
    assert solve.grounded_extension({"b": {"a"}, "c": {"b"}}, {"a", "b", "c"}) == {"a", "c"}
    assert solve.grounded_extension({"a": {"b"}, "b": {"a"}}, {"a", "b", "c"}) == {"c"}


def test_solve_toy_prompt_literal_and_any():
    binary = PROMPT.format(q="can we believe that the sky is green?")
    multi = PROMPT.format(q="which witnesses can be believed?")
    own, st, q = solve.parse_prompt(binary)
    assert q == "can we believe that the sky is green?"
    assert own == {"unreliable"}
    assert len(st) == 6
    item = {"id": "x", "binary_prompt": binary, "multi_label_prompt": multi}
    # literal: Ann -> Bob -> Cy; "a liar" is no attack; Cy is believed, so the claim is believed
    assert solve.solve_item(item, "own", set()) == {"id": "x", "binary": "yes", "multi_label": ["Ann", "Cy", "Dee"]}
    # any phrase with "a liar" active: Dee -> Ann, so Bob is believed, Cy is not, and Bob also says the claim
    got = solve.solve_item(item, "any", {"unreliable", "a liar"})
    assert got == {"id": "x", "binary": "yes", "multi_label": ["Bob", "Dee"]}


def test_strict_reader_agrees_on_toy_prompt():
    binary = PROMPT.format(q="can we believe that the sky is green?")
    assert strict.header_phrases(binary) == ["unreliable"]
    assert strict.solve(binary, {"unreliable"})["multi_label"] == ["Ann", "Cy", "Dee"]
    assert strict.solve(binary, {"unreliable", "a liar"})["multi_label"] == ["Bob", "Dee"]


def test_strict_and_solve_grounded_agree_on_random_graphs():
    rnd = random.Random(7)
    for _ in range(200):
        nodes = {f"n{k}" for k in range(rnd.randint(1, 8))}
        edges = [(a, b) for a in nodes for b in nodes if rnd.random() < 0.2]
        att = {}
        for a, b in edges:
            att.setdefault(b, set()).add(a)
        assert strict.grounded(set(nodes), edges) == solve.grounded_extension(att, nodes)


# data layout helpers


def test_load_key_merges_gold_files(tmp_path, monkeypatch):
    for k in (1, 2):
        rows = [{"id": f"part-test{k}-0001", "binary": "yes", "multi_label": ["A"]}]
        (tmp_path / f"part_test_set_{k}_1k.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "other.jsonl").write_text('{"id": "ignored"}\n')
    monkeypatch.setattr(paths, "GOLD", tmp_path)
    assert sorted(paths.load_key()) == ["part-test1-0001", "part-test2-0001"]


def test_classify_cli_on_toy_residual(tmp_path):
    rows = [
        {"id": "part-test3-0001", "block": 0, "multi": {"stage": "names", "joined_lines": 2, "missing_why": {}}},
        {
            "id": "part-test3-0002",
            "block": 0,
            "multi": {"stage": "names", "missing_why": {"You": "function-word name", "Sadi": "not detected as a name"}},
            "binary": {"stage": "edges"},
        },
    ]
    f = tmp_path / "res.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = subprocess.run(
        [sys.executable, str(HERE / "classify.py"), str(f)], capture_output=True, text=True, check=True
    )
    assert "multi: 2 wrong items" in out.stdout
    assert "lines joined: 1 (1)" in out.stdout
    assert "function-word name lost: 1 (0)" in out.stdout
    assert "binary: 1 wrong items" in out.stdout
    assert "edges only: 1 (1)" in out.stdout


def test_amplification_counts_missing_and_added_names():
    from amplification import differences

    key = {k: {"multi_label": v} for k, v in (("a", ["X", "Y"]), ("b", ["X"]), ("c", ["Z"]), ("d", []))}
    pred = {"a": {"multi_label": ["Y", "W", "V"]}, "b": {"multi_label": ["X"]}, "c": {"binary": "yes"}}
    # c has no list: every name missing; d is not in the file (another set): not counted
    assert differences(pred, key) == [(1, 2), (1, 0)]


def test_frameshare_reads_testimony_lines_only():
    from frameshare import testimony

    facts = ["Witness Al says that Bo is a liar", '"Bo is a liar", says witness Cy']
    prompt = "Intro line\nunless there is x. Now consider the\nfollowing facts:\n\n" + "\n".join(facts)
    assert testimony(prompt + "\n\nFinal question: which?\nEnd your answer with: x") == facts
    assert testimony("## Case\n" + facts[0] + "\nWhich witnesses can be believed?") == facts[:1]
