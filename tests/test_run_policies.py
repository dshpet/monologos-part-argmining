"""Run policies (generator.RUN_POLICIES): the policy R1+CONTRA+WEAK, gold derived from a row's edges
(generator.derived_gold), and its use in scoring (evaluate.gold, evaluate.item_scores)."""

import copy
import json
from typing import Any

from paths import FIX  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    evaluate,  # noqa: E402
    generator,  # noqa: E402
)

PAIRS = [json.loads(x) for x in (FIX / "claims" / "context_pairs.jsonl").open()]


def row(edges: list[list[str]], claimers: list[str], speakers: list[str]) -> dict:
    r: dict[str, Any] = {
        "id": "t",
        "edges": edges,
        "claimers": claimers,
        "gold_speakers": speakers,
        "binary": "?",
        "multi_label": [],
    }
    r["gold"] = {p: generator.derived_gold({**r, "gold": {}}, p) for p in generator.POLICIES}
    return r


def test_run_policies_extend_policies():
    assert set(generator.POLICIES) < set(generator.RUN_POLICIES)
    assert generator.RUN_POLICIES["R1+CONTRA+WEAK"] == generator.POLICIES["R1"] | {"CONTRA", "WEAK"}
    for p, labs in generator.POLICIES.items():
        assert generator.RUN_POLICIES[p] == labs


def test_weak_and_contra_attack_only_in_the_middle_run():
    # Ann claims; Bo says Ann's account is uncorroborated (WEAK); Cy says Ann's statement is false (CONTRA)
    for lab in ("WEAK", "CONTRA"):
        r = row([["Bo", "Ann", lab]], ["Ann"], ["Ann", "Bo"])
        mid = generator.derived_gold(r, "R1+CONTRA+WEAK")
        assert mid == {"binary": "no", "multi_label": ["Bo"]}
        assert r["gold"]["R1"] == {"binary": "yes", "multi_label": ["Ann", "Bo"]}
    r = row([["Bo", "Ann", "CONTRA"]], ["Ann"], ["Ann", "Bo"])
    assert r["gold"]["R3"]["binary"] == "no"  # R3 counts CONTRA, not WEAK


def test_derived_gold_reproduces_the_stored_gold_of_the_context_pairs():
    for r in PAIRS:
        for p in generator.POLICIES:
            g = generator.derived_gold(r, p)
            if g is not None:
                assert g == {"binary": r["gold"][p]["binary"], "multi_label": sorted(r["gold"][p]["multi_label"])}
    assert sum(generator.derived_gold(r, "R1+CONTRA+WEAK") is not None for r in PAIRS) >= len(PAIRS) * 0.9


def test_untrusted_when_the_edges_do_not_reproduce_the_stored_gold():
    r = row([["Bo", "Ann", "PRED"]], ["Ann"], ["Ann", "Bo"])
    bad = copy.deepcopy(r)
    bad["gold"]["R1"] = {"binary": "yes", "multi_label": ["Ann", "Bo"]}  # a convention beyond the edges
    assert generator.derived_gold(r, "R1+CONTRA+WEAK") is not None
    assert generator.derived_gold(bad, "R1+CONTRA+WEAK") is None
    assert evaluate.gold(bad, "R1+CONTRA+WEAK") is None
    assert evaluate.item_scores([bad], [{"id": "t", "binary": "no", "multi_label": ["Bo"]}], "R1+CONTRA+WEAK") == []


def test_stored_policies_unchanged_in_scoring():
    r = row([["Bo", "Ann", "WEAK"]], ["Ann"], ["Ann", "Bo"])
    assert evaluate.gold(r, "R1") == ("yes", ["Ann", "Bo"])
    assert evaluate.gold(r, "R1+CONTRA+WEAK") == ("no", ["Bo"])
    organiser = {"id": "o", "binary": "yes", "multi_label": ["Ann"]}  # no edges: top-level answers
    assert evaluate.gold(organiser, "R1+CONTRA+WEAK") == ("yes", ["Ann"])


def test_format_check_rejects_duplicate_names_and_predict_dedupes():

    rows = [{"id": "a", "multi_label_prompt": "Witness Ann says hello. Witness Bo says Ann is lying."}]
    dup = [{"id": "a", "binary": "yes", "multi_label": ["Ann", "ann"]}]
    assert any("duplicate names" in x for x in driver.check_format(rows, dup))
    assert driver.check_format(rows, [{"id": "a", "binary": "yes", "multi_label": ["Ann", "Bo"]}]) == []
    assert driver.dedupe_names(["Ann", "bo", "ANN", "Cy", "Bo"]) == ["Ann", "bo", "Cy"]


def test_roster_in_answers_listed_silent_witnesses_when_believed():
    from test_parser_merged_cases import HEAD, Keyword, Q

    from monologos import pipeline

    facts = (
        "The witnesses are Ann, Bo, Cy and Dee.\nWitness Ann says that the van was white.\n"
        "Witness Bo says that Cy is lying.\n"
    )  # Dee never speaks and nobody accuses her; Cy is accused by Bo
    out = pipeline.read(HEAD + facts + Q, Keyword(), "R1", multi=True)[0]
    inn = pipeline.read(HEAD + facts + Q, Keyword(), "R1", multi=True, roster="in")[0]
    assert sorted(out) == ["Ann", "Bo"]
    assert sorted(inn) == ["Ann", "Bo", "Dee"]


def test_prefetch_takes_an_items_witnesses():
    from test_parser_merged_cases import HEAD, Q

    from monologos import pipeline

    class T:
        memo: dict = {}

        def prefetch(self, calls):
            self.calls = calls

    s = pipeline.Scorer.__new__(pipeline.Scorer)
    s.t = T()
    facts = "Witness Ann says that the van was white.\nWitness Bo says that Ann is lying.\n"
    s.prefetch([(HEAD + facts + Q, True), (HEAD + facts + Q, True, ["Ann", "Bo", "Dee"])], "R1")
    assert s.t.calls  # both forms read without error and record lines to score


def test_rowcheck_hole_spares_natural_none_of():
    from monologos.ladder import rowcheck

    assert rowcheck.HOLE.search("Witness None says that Bo is lying")
    assert rowcheck.HOLE.search("Ann says that None is lying")
    assert not rowcheck.HOLE.search("None of the witnesses have said Paisley is prone to exaggeration.")
    assert rowcheck.HOLE.search("Witness {A} says")


def test_rowcheck_recognises_untemplated_model_wording():
    from monologos.ladder import rowcheck

    assert rowcheck.from_model("She argued that Circlejerk was a snake in the grass, deeply steeped in dishonesty.")
    assert not rowcheck.from_model("Ann says that Bo is two-faced")
