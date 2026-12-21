"""Hard-zero oracle pairs remain unchanged, including contradictory source labels."""

import json

import pytest
from paths import FIX

from monologos import claim_nli, pipeline, reference_reader

SOURCE = FIX / "runs/taggers2/r5/eval/r5-nemotron-L4.jsonl"
IDS = {"g3-nemotron-L4-54330-176", "g3-nemotron-L4-54330-215"}
ROWS = [r for r in map(json.loads, SOURCE.open()) if r["id"] in IDS]


@pytest.mark.parametrize("row", ROWS, ids=lambda r: r["id"])
@pytest.mark.parametrize("variant", range(3))
def test_zero_pairs_keep_native_oracle_answer(row, variant, monkeypatch):
    claim_nli.configure("off")
    reference_reader.configure("off")
    prompt = row["multi_label_prompt"]
    if variant == 1:
        prompt = prompt.replace(" ", "  ")
    elif variant == 2:
        prompt = prompt.replace("\n", "\n\n")
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    monkeypatch.setenv("PART_LIV", "0")
    base, _ = pipeline.read(prompt, scorer, "LIT", multi=True)
    monkeypatch.setenv("PART_LIV", "1")
    live, _ = pipeline.read(prompt, scorer, "LIT", multi=True)
    assert live == base
