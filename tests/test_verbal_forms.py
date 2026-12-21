"""Verbal rules under LIT: the rule's own verb phrase P counts in its verbal forms (progressive, perfect,
past, third person; regular spelling rules), bound to the clause of its own target. It does not count for "will be P",
"used to P", a negation, a hedge, a synonym, another sense ("lying on the floor") or another person's clause."""

import pytest

from monologos import litforms, rules_reader

ATTACK = [
    ("lie", "B is lying"),
    ("lie", "B has been lying"),
    ("lie", "B lies"),
    ("lie", "B lied"),
    ("begab", "B is really begabbing"),
    ("begab", "B has begabbed"),
    ("caffle", "B remains caffling"),
    ("caffle", "B was caffling"),
    ("cully", "B is cullying"),
    ("cully", "B cullies"),
    ("goatse", "B remains goatsing"),
    ("chisel", "B has been chiselling"),
    ("four-flush", "B is fourflushing"),
    ("snake-oil", "B is snakeoiling"),
    ("overtel", "B was overtelling"),
    ("hyperexaggerate", "B is obviously hyperexaggerating"),
    ("ball-bust", "B is obviously ball-busting"),
    ("rickroll", "B is rickrolling"),
    ("guff", "B has been guffing"),
]
NO_ATTACK = [
    ("lie", "B will be lying"),
    ("lie", "B used to lie"),
    ("lie", "B never lies"),
    ("lie", "B is not lying"),
    ("lie", "B is lying on the floor"),
    ("lie", "B is dishonest"),
    ("lie", "B might be lying"),
    ("begab", "B will be begabbing"),
    ("begab", "B used to begab"),
    ("begab", "B is not begabbing"),
    ("caffle", "B is babbling"),
    ("lie", "B never lies, but C is dishonest"),
]


@pytest.mark.parametrize("P,clause", ATTACK)
def test_verbal_form_of_rule_verb_attacks_its_target(P, clause):
    got = rules_reader.read_rules("A says that " + clause, P, "literal")
    assert got and got[:3] == ("A", "attack", "B")


@pytest.mark.parametrize("P,clause", NO_ATTACK)
def test_non_asserted_or_other_verb_is_no_attack(P, clause):
    got = rules_reader.read_rules("A says that " + clause, P, "literal")
    assert not (got and got[1] == "attack")


def test_two_clauses_never_promote_the_other_target():
    for clause in ("B lies and C is dishonest", "B never lies, but C is dishonest"):
        got = rules_reader.read_rules("A says that " + clause, "lie", "literal")
        assert not (got and got[1] == "attack" and got[2] == "C")


def test_forms_come_from_the_rule_word_never_rewrite_it():  # a rule-word gerund such as "liesing" is never made
    assert "lying" in litforms.regular_forms("lie") and "liesing" not in litforms.regular_forms("lie")
    assert rules_reader.read_rules("A says that B is panicking", "panic", "literal")[:3] == ("A", "attack", "B")
    assert litforms.regular_forms("ab") == frozenset()


def test_switch_off_keeps_the_table_only(monkeypatch):
    monkeypatch.setattr(litforms, "VERB_FORMS", False)
    got = rules_reader.read_rules("A says that B is begabbing", "begab", "literal")
    assert not (got and got[1] == "attack")
