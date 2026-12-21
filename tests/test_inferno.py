"""Ladder level L7 (inferno): the broken inputs are reproducible, realise every case of covering.INFERNO, and a sample
of them goes through pipeline.read with the stand-in scorer without an exception and with a well-formed answer."""

from __future__ import annotations

import pytest
from paths import TRAIN

from monologos import pipeline
from monologos.ladder import covering, inferno

pytestmark = pytest.mark.skipif(
    not inferno.WORDING.exists() or not TRAIN.exists(), reason="wording or training data not on disk"
)

SAMPLE = [  # fast cases (no 10 MB line, 10,000-link chain or 50,000 witnesses)
    "no_question",
    "two_questions",
    "empty_testimony",
    "empty_prompt",
    "whitespace_only",
    "unicode_garbage",
    "rule_contradicts_itself",
    "truncated_1",
    "nul_bytes",
    "lone_surrogates",
    "mojibake",
    "regex_names",
    "witness_named_witness",
    "broken_markdown_table",
    "quotes_100_deep",
]


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return inferno.make(66)


def test_make_is_deterministic_for_a_seed(rows):
    assert inferno.make(66) == rows


def test_rows_have_no_gold_and_unique_ids_but_the_duplicate(rows):
    assert all(r["gold"] is None and r["expect"] == "no_crash" for r in rows)
    ids = [r["id"] for r in rows if r["case"] != "duplicate_id"]
    assert len(ids) == len(set(ids))
    dup = next(r for r in rows if r["case"] == "duplicate_id")
    assert dup["id"] in ids


def test_every_covering_case_is_realised(rows):
    cases = {r["case"] for r in rows}
    assert set(inferno.COVERS) == {(g, c) for g, cs in covering.INFERNO.items() for c in cs}
    assert all(set(v) <= cases for v in inferno.COVERS.values())
    assert set(SAMPLE) <= cases


@pytest.mark.parametrize("case", SAMPLE)
def test_pipeline_reads_broken_input(rows, case):
    r = next(x for x in rows if x["case"] == case)
    sc = inferno.StandIn(None)
    for field in ("binary_prompt", "multi_label_prompt"):
        out = pipeline.read(r[field], sc, inferno.POLICY, multi=field == "multi_label_prompt")[0]
        assert inferno.malformed(out, field, r[field]) is None
