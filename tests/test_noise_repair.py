"""pipeline.prepare repairs of noisy frames must not change clean text: identity on every training prompt; lower-case typos of
speech verbs before "that" fixed; names, dictionary words and ambiguous typos kept; a name broken from its verb rejoined.
Run from the repository root."""

import json

import pytest
from paths import TRAIN  # noqa: E402

from monologos import pipeline  # noqa: E402


def test_verbs_unchanged_on_training_prompts():
    if not TRAIN.exists():
        pytest.skip("training data not on disk")
    for line in TRAIN.open():
        r = json.loads(line)
        for p in (r["binary_prompt"], r["multi_label_prompt"]):
            assert pipeline.VERB_TYPO.sub(pipeline.fix_verb, p) == p


@pytest.mark.parametrize(
    "bad,good",
    [
        ("Witness Lucas syas that Ann lies", "Witness Lucas says that Ann lies"),
        ("Bo staetd that Ann lies", "Bo stated that Ann lies"),
        ("Bo testifed that Ann lies", "Bo testified that Ann lies"),
    ],
)
def test_verb_typos_fixed(bad, good):
    assert pipeline.prepare(bad) == good


@pytest.mark.parametrize(
    "text",
    [
        "It was stated by Saia that Sebastian lies",  # a name one edit from "said"
        "Witness Ann sad that Bo lies",  # a dictionary word
        "Bo knows that Cy lies",
        "Bo hopes that Cy lies",
        "So that is it",
        "WITNESS ANN SAS THAT BO LIES",  # upper case: could be a name
    ],
)
def test_kept(text):
    assert pipeline.prepare(text) == text


def test_broken_name_frame_rejoined():
    assert (
        pipeline.prepare("Witness Summer\nsays that Farrah is a trickster")
        == "Witness Summer says that Farrah is a trickster"
    )
    assert pipeline.prepare("Witness Summer says that Bo lies\nsaid Cy, who was there") != ""


def test_verb_typo_across_a_broken_line():
    assert "Nia testified that Kallie" in pipeline.prepare(
        "Nia testfiied\nthat Kallie's statements should not be relied upon"
    )
