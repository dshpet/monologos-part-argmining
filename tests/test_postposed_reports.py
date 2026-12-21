"""PART_POSTPOSED_ANY: a postposed report around any predicate ("Cora diddled, according to Nora", "Cora lies, Nora
alleged") reads as the reporter's attack on the subject when the clause states P (pipeline.rules_pair)."""

import pytest

from monologos import pipeline


def spans(text, *names):
    return [(text.index(n), text.index(n) + len(n), n) for n in names]


@pytest.mark.parametrize(
    "text,P",
    [
        ("Cora diddled, according to Nora", "diddling"),
        ("Cora diddled, Nora alleged", "diddling"),
        ("Cora is begabbing, according to Witness Nora", "begab"),
        ("Cora lies, Nora said.", "lie"),
    ],
)
def test_postposed_report_attacks(text, P):
    assert pipeline.rules_pair(text, spans(text, "Cora", "Nora"), P) == ("Nora", "Cora")


@pytest.mark.parametrize(
    "text,P",
    [
        ("Cora never diddled, according to Nora", "diddling"),
        ("Cora will be diddling, according to Nora", "diddling"),
        ("Cora is honest, according to Nora", "diddling"),
        ("Cora diddled, Nora denied", "diddling"),
    ],
)
def test_postposed_report_without_asserted_P_is_no_attack(text, P):
    assert pipeline.rules_pair(text, spans(text, "Cora", "Nora"), P) is None


def test_switch_off(monkeypatch):
    monkeypatch.setattr(pipeline, "POSTPOSED_ANY", False)
    t = "Cora diddled, according to Nora"
    assert pipeline.rules_pair(t, spans(t, "Cora", "Nora"), "diddling") is None
