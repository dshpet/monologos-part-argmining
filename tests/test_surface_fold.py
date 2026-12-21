"""The surface fold (normalize.fold) before pipeline reads a prompt. Properties:
- identity: a prompt without noise folds to itself (all 3,000 organiser train rows, both prompts);
- unglue is conservative: a token that reads as a whole name stays whole, and glued speech frames are still split;
- the prompts of a regression set of the parser's development (floor set) need no unglue.

Run from the repository root.
"""

from __future__ import annotations

import json

import pytest
from paths import FIX, TRAIN  # noqa: E402

from monologos import normalize  # noqa: E402


def flat(s: str) -> str:
    return " ".join(s.split())


def test_identity_on_train():
    for line in TRAIN.open():
        r = json.loads(line)
        for k in ("binary_prompt", "multi_label_prompt"):
            assert normalize.fold(r[k]) == r[k], r["id"]


# Unglue is conservative: a token that reads as a whole name anywhere stays whole (an earlier version cut Ealasaid,
# Glynis and Barris at a speech verb or a copula); glued speech frames are still split.


@pytest.mark.parametrize(
    "text",
    [
        "Witness Ealasaid says that Juliana is lying\nWitness Rebekkah says that Ealasaid is lying",
        "Witness Glynis says that Trey is not credible\nWitness Glyn says that Bo lies\nWitness Brooks says that Glynis is not credible",
        "Witness Barr says that Caesar is a fraud\nWitness Riley says that Barris lies",
        "Witness Barr says that Caesar is a fraud\nWitness Barris says that Barr is a fraud",
        "Witness Isadora says that Saidah is lying\nWitness Isaac says that Isadora is lying\nWitness Saidah says that Isaac is lying",
        "Witnesses: Ealasaid, Glynis, Barris\nWitness Ealasaid says that Glynis is lying",
    ],
)
def test_whole_names_are_never_cut(text):
    assert normalize.fold(text) == text


@pytest.mark.parametrize(
    "text, want",
    [
        (
            "Witness Amayahsays that Bo is lying\nWitness Bo says that Amayah is lying",
            "Witness Amayah says that Bo is lying\nWitness Bo says that Amayah is lying",
        ),
        (
            "Witness Tomsaid that Bo is lying\nWitness Bo saysthat Tom is lying",
            "Witness Tom said that Bo is lying\nWitness Bo says that Tom is lying",
        ),
        (
            "Witness Bo says that Tessais lying\nWitness Tessa says that Bo is lying",
            "Witness Bo says that Tessa is lying\nWitness Tessa says that Bo is lying",
        ),
    ],
)
def test_glued_frames_still_split(text, want):
    assert normalize.fold(text) == want


def test_floor_prompts_need_no_unglue(monkeypatch):
    p = FIX / "runs/parser/pf29h/floor-set-fixed.jsonl"
    if not p.exists():
        pytest.skip("floor set absent")
    seen = []
    orig = normalize._unglue
    monkeypatch.setattr(normalize, "_unglue", lambda t, n: (r := orig(t, n), seen.append(r != t))[0])
    for r in map(json.loads, p.open()):
        for k in ("multi_label_prompt", "binary_prompt"):
            if r.get(k):
                normalize.fold(r[k])
    assert not any(seen)
