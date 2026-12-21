"""Parser fixes (one minimal case per fix) and the oracle-pairs scorer. Run from the repository root."""

import json
import re
import sys

import pytest

from monologos import (
    driver,  # noqa: E402
    people,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are lying. Now consider the\nfollowing facts:\n\n"
)
MULTI = "\nFinal question: which witnesses can be believed?\n"


class Lie:
    """The first name of the rewritten line speaks; it accuses every later name followed by "is lying"."""

    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in sorted(ments)))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        pair = {
            (s, t): {
                x: float(
                    x == ("SINC" if s == names[0] and re.search(rf"{re.escape(t)} is lying", line, re.I) else "NONE")
                )
                for x in pipeline.LABELS
            }
            for s in names
            for t in names
            if s != t
        }
        return spk, pair


def binary(facts: str, question: str) -> str:
    return driver.answer(HEAD + facts + "\nFinal question: " + question + "\n", Lie(), "R1", False)[0]


def multi(facts: str) -> tuple[list, dict]:
    return driver.answer(HEAD + facts + MULTI, Lie(), "R1", True)


def test_b43_witness_named_in_the_claim_stays_a_person():
    facts = "Witness Ann says that Bo is lying\nWitness Bo says that Ann was at home\n"
    assert binary(facts, "can we believe that Ann was at home?") == "no"
    p = rules_reader.parse(HEAD + facts + "\nFinal question: can we believe that Ann was at home?\n", False)
    assert "Ann" not in rules_reader.claim_keep(p.claim, p.lines)
    assert rules_reader.claim_keep("the trip to Paris was fun", ["Witness Bo says that the trip to Paris was fun"]) == {
        "Paris"
    }


def test_b44_verb_before_a_list_of_three_is_no_roster():
    assert pipeline.roster_names("Witness Ann doubts Bo, Cy and Dee.") is None
    assert pipeline.roster_names("The witnesses are Ann, Bo and Cy.") == ["Ann", "Bo", "Cy"]
    ans, _ = multi(
        "Witness Ann doubts Bo, Cy and Dee.\nWitness Bo says that the safe was empty\n"
        "Witness Cy says that the door was open\nWitness Dee says that the car was red\n"
    )
    assert ans == ["Ann", "Bo", "Cy", "Dee"]


@pytest.mark.parametrize(
    "line",
    [
        "Both Ann and Bo say that the safe was empty.",
        "Both Ann and Bo agree that the safe was empty.",
        "Ann and Bo both say that the safe was empty.",
    ],
)
def test_b45_leading_both_joint_subject(line):
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert [ppl.name(e) for e in pipeline.joint_subject(line, ppl.mentions(line))] == ["Ann", "Bo"]


def test_b46_claim_question_without_that():
    assert rules_reader.about_name("can we believe Ann was at home?") is None
    assert rules_reader.about_name("Can we believe Ann?") == "Ann"
    assert rules_reader.about_name("Can Ann's testimony be believed?") == "Ann's testimony"
    facts = (
        "Witness Cy says that Ann is lying\nWitness Ann says that she was at home\n"
        "Witness Bo says that Ann was at home\n"
    )
    assert binary(facts, "can we believe Ann was at home?") == "yes"


def test_b47_all_caps_short_and_long_names():
    ans, _ = multi(
        "WITNESS JO SAYS THAT ANN IS LYING\nWITNESS ANN SAYS THAT THE SAFE WAS EMPTY\n"
        "WITNESS MAE LEE SAYS THAT JO IS LYING\n"
    )
    assert ans == ["Ann", "Mae Lee"]
    ans, g = multi(
        "WITNESS ANNA-LISE SAYS THAT BO IS LYING\nWITNESS MACKENZIE O'NEIL SAYS THAT THE SAFE WAS EMPTY\n"
        "WITNESS DeSHAWN SAYS THAT ANNA-LISE IS LYING\n"
    )
    assert ans == ["DeSHAWN", "Mackenzie O'Neil"]
    assert "Anna-Lise" in [e["canon"] for e in g["entities"]]
    lines = ["PROFESSOR STORMY SAYS THAT BO IS LYING", "IN PROFESSOR STORMY'S ACCOUNT, BO IS LYING"]
    assert people.slot_names(lines) == {"Stormy"}  # a possessive is no part of the name


def test_b47_answer_in_the_prompts_mixed_case_form():
    facts = (
        "The witnesses are Josiah, Quincy and Mackenzie O'Neil.\nWITNESS JOSIAH SAYS THAT QUINCY IS LYING\n"
        "WITNESS QUINCY SAYS THAT THE SAFE WAS EMPTY\nWITNESS MACKENZIE O'NEIL SAYS THAT JOSIAH IS LYING\n"
    )
    ans, _ = multi(facts)
    assert ans == ["Mackenzie O'Neil", "Quincy"]


def test_oracle_pairs_takes_the_parsers_speaker():
    prompt = HEAD + "Witness Dee says that the safe was empty\nAnn heard Bo say that Cy is lying\n" + MULTI
    row = {
        "multi_label_prompt": prompt,
        "edges": [["Bo", "Cy", "SINC"]],
        "statements": [
            {"text": "Witness Dee says that the safe was empty", "speaker": "Dee", "label": "OTHER", "targets": []},
            {"text": "Ann heard Bo say that Cy is lying", "speaker": "Bo", "label": "SINC", "targets": ["Cy"]},
        ],
    }
    gold, pairs = pipeline.Oracle(), pipeline.OraclePairs()
    gold.use(row)
    pairs.use(row)
    _, g = pipeline.read(prompt, gold, "R1", multi=True)
    _, h = pipeline.read(prompt, pairs, "R1", multi=True)
    assert g["sentences"][1]["speaker"] == "Bo" and ["Bo", "Cy"] in g["attacks"]
    assert h["sentences"][1]["speaker"] == "Ann" and ["Ann", "Cy"] in h["attacks"]


def test_check_format_of_a_submission_file():
    rows = [
        {"id": "a", "multi_label_prompt": "Witness Ann says ...\nWITNESS MACKENZIE O'NEIL SAYS ..."},
        {"id": "b", "multi_label_prompt": "Witness Bo says ..."},
    ]
    good = [
        {"id": "a", "binary": "yes", "multi_label": ["Ann", "Mackenzie O'Neil"]},
        {"id": "b", "binary": "no", "multi_label": []},
    ]
    assert driver.check_format(rows, good) == []
    assert driver.check_format(rows, good[:1])  # an item missing
    assert driver.check_format(rows, [good[0], dict(good[0])])  # a duplicate id
    assert driver.check_format(rows, [good[0], {"id": "b", "binary": "No", "multi_label": []}])
    assert driver.check_format(rows, [good[0], {"id": "b", "binary": "no", "multi_label": "Bo"}])
    assert driver.check_format(rows, [good[0], {"id": "b", "binary": "no", "multi_label": ["Cy"]}]) == [
        "b: 'Cy' not in the prompt"
    ]


def test_check_format_reads_names_as_normalised():
    rows = [{"id": "a", "multi_label_prompt": "Witness Аnna says that Bo is lying"}]  # a Cyrillic A
    assert driver.check_format(rows, [{"id": "a", "binary": "no", "multi_label": ["Anna"]}]) == []


def test_refusals_count_fallbacks_and_unseen_names():
    rows = [{"id": str(k), "multi_label_prompt": "Witness Ann says ..."} for k in range(100)]
    preds = [{"id": str(k), "binary": "no", "multi_label": ["Ann"]} for k in range(100)]
    trace = [{"binary": {}, "multi": {}} for _ in range(100)]
    assert driver.refusals(rows, preds, trace) == ([], [])
    trace[:3] = [{"binary": {"fallback": "KeyError: 'r3'"}, "multi": {}}] * 3
    assert driver.refusals(rows, preds, trace)[0] == ["3 of 100 items with a fallback answer (over 2%)"]
    assert driver.refusals(rows, preds, trace, max_fallback=None) == ([], [])
    preds[0] = {"id": "0", "binary": "no", "multi_label": ["Cy"]}
    assert driver.refusals(rows, preds, trace, True, None) == ([], ["0: 'Cy' not in the prompt"])


def test_predict_refuses_unknown_policies_and_goes_on_after_a_refused_run(tmp_path, monkeypatch):
    test = tmp_path / "t.jsonl"
    facts = HEAD + "Witness Ann says that Bo is lying\nWitness Bo says that the safe was empty\n"
    test.write_text(
        json.dumps(
            {
                "id": "a",
                "binary_prompt": facts + "\nFinal question: can we believe that the safe was empty?\n",
                "multi_label_prompt": facts + MULTI,
            }
        )
        + "\n"
    )
    monkeypatch.setattr(sys, "argv", ["v3.py", "predict", str(test), "--scorer", "tagger:none", "--policy", "R1,r3"])
    with pytest.raises(SystemExit, match="unknown policy"):
        driver.main()

    class Fake:
        def __init__(self, *a):
            self.t = type("T", (), {"memo": {}, "save": lambda self: None, "prefetch": lambda self, c: None})()

        def prefetch(self, *a, **k):
            pass

        def score(self, P, line, ments, ctx):
            raise RuntimeError("scorer down")

    monkeypatch.setattr(pipeline, "Scorer", Fake)
    outs = [tmp_path / "r1.jsonl", tmp_path / "r2.jsonl"]
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "v3.py",
            "predict",
            str(test),
            "--scorer",
            "tagger:none",
            "--policy",
            "R1,R2",
            "--out",
            ",".join(map(str, outs)),
        ],
    )
    with pytest.raises(SystemExit, match="refused runs: R1, R2"):
        driver.main()  # every item falls back: both runs refused, the second one still ran
    assert all(o.with_suffix(".rejected.jsonl").exists() and not o.exists() for o in outs)


def test_cores_follow_the_fuzzy_remap():
    lines = [
        "Witness Jonathna says that Bo is lying",
        "Witness Jonathan says that Cy is lying",
        "Witness Bo says that the safe was empty",
        "Witness Jonathan says that Cy is lying",
        "Witness Cy says that Bo is lying",
        "Witness Jonathan says that Bo is lying",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    typo = "Jonathna" if people.NO_FUZZY else "Jonathan"  # strict names: no typo merge
    assert {n: ppl.name(ppl.find(n)) for n in ("bo", "cy", "jonathna")} == {"bo": "Bo", "cy": "Cy", "jonathna": typo}


@pytest.mark.parametrize(
    "line,commits",
    [
        ("Witness Ann says she has no doubt that the safe was empty", True),
        ("Witness Ann says she doubts that the safe was empty", False),
        ("Witness Ann says no one doubts that the safe was empty", True),
    ],
)
def test_no_doubt_commits(line, commits):
    assert rules_reader.commits_to(line, "the safe was empty") is commits


@pytest.mark.parametrize("verb", ["say", "state", "claim", "tell the court", "testify"])
def test_plural_present_joint_verbs(verb):
    line = f"Ann and Bo {verb} that the safe was empty."
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert [ppl.name(e) for e in pipeline.joint_subject(line, ppl.mentions(line))] == ["Ann", "Bo"]


def test_accusation_with_a_verb_before_the_list_is_no_roster():
    assert pipeline.roster_names("Witness Bo called Anna, Cy and Dee liars.") is None


def test_v1_answers_a_question_about_a_believable_witness():
    facts = "Witness Ann says that Kamara is lying\nWitness Kamara says that the safe was empty\n"
    a, _ = rules_reader.answer(
        HEAD + facts + "\nFinal question: Is Kamara a believable witness?\n", mode="rules", multi=False
    )
    assert a == "no"


def test_cache_key_has_device_and_precision(tmp_path):
    from monologos import pairs

    assert pairs.cache_path(tmp_path, "m", "cpu") != pairs.cache_path(tmp_path, "m", "cuda")
    assert pairs.cache_path(tmp_path, "m", "cuda:0") == pairs.cache_path(tmp_path, "m", "cuda")


def test_edge_errors_skip_a_fallback_item():
    from monologos import evaluate

    rows = [{"id": "a", "edges": [["Ann", "Bo", "SINC"]]}]
    trace = [{"id": "a", "binary": {"fallback": "TimeoutError"}, "multi": {"fallback": "TimeoutError"}}]
    evaluate.edge_errors(rows, trace, "R1")  # no KeyError on the missing attacks


def test_edge_errors_read_a_routed_items_graph():
    from monologos import evaluate

    rows = [{"id": "a", "edges": [["Ann", "Bo", "PRED"]]}]
    trace = [{"id": "a", "multi": {"graph": {"attacks": [["Ann", "Bo"]]}}}]  # the exact router nests its graph
    assert evaluate.edge_errors(rows, trace, "R1")["found"] == {"PRED": 1}


def test_one_graph_is_one_cluster_whatever_its_set():
    from monologos import stats

    row = {"edges": [["Ann", "Bo", "PRED"]], "claimers": ["Bo"]}
    assert stats.graph_cluster(row) == stats.graph_cluster(row | {"gen4": {"set": "exhaustive", "class": "dag2:01"}})
