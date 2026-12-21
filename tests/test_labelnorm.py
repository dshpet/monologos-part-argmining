"""The phrase-level label normaliser (labelnorm.py): its table on single templates, list moves, and the wording lists
after it. Run from the repository root."""

import json
import re

import pytest
from paths import DATA_DIR  # noqa: E402

from monologos import (
    generator,  # noqa: E402
    labelnorm,  # noqa: E402
)

WORDING = sorted((DATA_DIR / "wording").glob("*.judged.json"))


@pytest.mark.parametrize(
    "template,label,want,unc",
    [
        # content falsity of the testimony: CONTRA, also when a list called it CRED
        ("{A} alleged that {B}'s account is false.", "CRED", "CONTRA", False),
        ("{A} claimed that {B}'s account of the events was incorrect.", "CONTRA", "CONTRA", False),
        ("{A} maintained that the claims made by {B} were untrue.", "CONTRA", "CONTRA", False),
        ("{A} insisted that what {B} stated is entirely wrong.", "CONTRA", "CONTRA", False),
        ("{A} told the jury that {B} is totally incorrect about the driver's identity.", "CONTRA", "CONTRA", False),
        # deliberate falsehood: SINC, also when a list called it CONTRA or CRED
        (
            "Witness {A} declared that Witness {B}'s description of the vehicle involved is a misrepresentation of the "
            "facts.",
            "CONTRA",
            "SINC",
            False,
        ),
        ("Witness {A} stated that {B} lied about the sequence of events.", "CONTRA", "SINC", False),
        ("{A} said {B} is always making things up, so you can't trust what they say.", "CRED", "SINC", False),
        ("{A} stated that {B} is misrepresenting the facts.", "SINC", "SINC", False),
        # explicit distrust: CRED, from COMP; incredulity is no distrust
        ("{A} said that {B} cannot be trusted, since {B} was not even there.", "COMP", "CRED", False),
        (
            "{A} declared, 'I can't believe {B} would report such details; they were not even present.'",
            "COMP",
            "COMP",
            False,
        ),
        # a physical "lying", a bias with a falsity word, an inconsistency: unchanged
        ("{A} said that {B} was lying down in the back seat and saw nothing.", "COMP", "COMP", False),
        ("Witness {A} testified that {B} was paid a substantial sum to fabricate the report.", "BIAS", "BIAS", False),
        ("{A} said that {B} changed the story and the first account was false.", "INCONS", "INCONS", False),
        # the rhetorical conditional keeps its label and is uncertain; the asserted version is not
        (
            "{A} noted, 'If {B} wasn't actually there at the scene, how could they report what they say they saw?'",
            "COMP",
            "COMP",
            True,
        ),
        (
            "Witness {A} said that {B} wasn't even there that day, so how could they know what happened?",
            "COMP",
            "COMP",
            False,
        ),
        # a person called false is dropped; safe lists keep their label
        ("From {A} came the declaration that {B} and {D} were false.", "SINC", None, False),
        ("{A} said that {B} is false.", "CRED", None, False),
        ("{A} declared that the claim of {B} lying is incorrect.", "NEG", "NEG", False),
    ],
)
def test_decide(template, label, want, unc):
    got, _, u = labelnorm.decide(template, label)
    assert (got, u) == (want, unc)


def test_normalise_moves_drops_and_flags():
    w = {
        "CRED": ["{A} alleged that {B}'s account is false.", "{A} said {B} cannot be trusted."],
        "CONTRA": ["Witness {A} stated that {B} lied about it."],
        "SINC2": [
            "It was indicated by {A} that the statements from {B} and {D} are false.",
            "{A} said that {B} and {D} are lying.",
        ],
        "CRED~": ["{A} testified that {B}'s account was fabricated."],
        "COMP": ["{A} asked, 'How could {B} know what happened if they weren't there?'"],
        "OTHER": ['{A} said that {B}\\"s dog is brown.', 'A said \\"hello\\" to {B}.'],
        "RULES": ["Believe a witness unless they are {P}."],
        "_model": ["m"],
    }
    n = labelnorm.normalise(w)
    assert n["CRED"] == ["{A} said {B} cannot be trusted."]
    assert n["CONTRA"] == ["{A} alleged that {B}'s account is false."]
    assert n["SINC"] == ["Witness {A} stated that {B} lied about it."]
    assert n["SINC2"] == ["{A} said that {B} and {D} are lying."]  # no CONTRA2 list: the falsity sentence is dropped
    assert n["SINC~"] == ["{A} testified that {B}'s account was fabricated."] and n["CRED~"] == []
    assert n["_uncertain"] == w["COMP"] and n["COMP"] == w["COMP"]
    assert n["OTHER"] == ["{A} said that {B}'s dog is brown.", 'A said "hello" to {B}.']
    assert n["RULES"] == w["RULES"] and n["_model"] == ["m"]
    assert {(d["from"], d["to"]) for d in n["_labelnorm"]} == {
        ("CRED", "CONTRA"),
        ("CONTRA", "SINC"),
        ("SINC2", None),
        ("CRED~", "SINC~"),
    }
    again = labelnorm.normalise(n)  # idempotent
    assert all(again[k] == n[k] for k in n if not k.startswith("_"))
    dropped = labelnorm.normalise(w, drop_uncertain=True)
    assert dropped["COMP"] == [] and dropped["_uncertain"] == []


def test_labels_are_gen2_labels():
    assert set(labelnorm.ATTACK) == set(generator.ATTACK_LABELS) - {"PRED", "WORD"}
    assert set(labelnorm.SAFE) == set(generator.SAFE_LABELS)
    assert all(lab in labelnorm.ATTACK for _, lab, _, _ in labelnorm.RULES)


@pytest.mark.skipif(not WORDING, reason="wording lists not on disk")
@pytest.mark.parametrize("path", WORDING, ids=lambda p: p.name)
def test_one_label_per_phrase_in_the_wording(path):
    """After normalisation a phrase of the table stands under its canonical label in every family's attack lists:
    misrepresent* only under SINC, "<B>'s account/statement ... is false" only under CONTRA, no person called false,
    no escaped quote anywhere."""
    n = labelnorm.normalise(json.loads(path.read_text()))
    for key, items in n.items():
        if key.startswith("_") or not isinstance(items, list):
            continue
        base, _ = labelnorm.split_key(key)
        for t in items:
            assert '\\"' not in t and "\\'" not in t, (key, t)
            assert labelnorm.DROP[0][1].search(t) is None, (key, t)
            if base in ("CRED", "CONTRA", "COMP"):
                assert not re.search(r"misrepresent", t, re.I), (key, t)
            if base in ("SINC", "CRED") and labelnorm.RULES[2][3].search(t):
                assert any(rx.search(t) for _, lab, _, rx in labelnorm.RULES[:2]), (key, t)
