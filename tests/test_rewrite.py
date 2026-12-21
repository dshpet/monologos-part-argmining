"""rewrite.py: one minimal case per transform; speaker, targets and label kept; unsure parses give no variant."""

import re

import pytest
import rewrite as R  # noqa: E402


def one(t: str, kind: str, label: str = "SINC") -> str | None:
    vs = [v for v in R.variants(t, label, kinds=[kind]) if v["transform"] == kind]
    assert len(vs) <= 1
    if vs:
        assert vs[0]["label"] == label and vs[0]["source"] == t
        return vs[0]["template"]
    return None


@pytest.mark.parametrize(
    "kind,src,want",
    [
        ("cleft", "{A} said that {B} lied.", "It was {A} who said that {B} lied."),
        ("cleft", "{A} does not trust {B}.", "It is {A} who does not trust {B}."),
        ("front", "{A} insisted that {B} lied.", "That {B} lied, {A} insisted."),
        ("passive", "{A} does not trust {B}.", "{B} is not trusted by {A}."),
        ("passive", "{A} doubted {B}'s account.", "{B}'s account was doubted by {A}."),
        ("passive", "{A} has never trusted {B}.", "{B} has never been trusted by {A}."),
        ("passive", "{A} claimed that {B} lied.", "It was claimed by {A} that {B} lied."),
        ("active", "{B} was accused by {A} of lying.", "{A} accused {B} of lying."),
        (
            "active",
            "It was stated by {A} that {B}'s testimony should not be trusted.",
            "{A} stated that {B}'s testimony should not be trusted.",
        ),
        ("active", "It was not claimed by {A} that {B} lied.", "{A} did not claim that {B} lied."),
        ("nominal", "{A} claimed that {B} lied.", "{A}'s claim was that {B} lied."),
        ("direct", "{A} said that {B} lied.", '{A} said: "{B} lied."'),
        ("reported", '{A} said: "{B} made the whole thing up."', "{A} said that {B} made the whole thing up."),
        ("according", "According to {A}, {B} is insincere.", "{A} said that {B} is insincere."),
        ("according", "{A} said that {B} lied.", "According to {A}, {B} lied."),
        (
            "split",
            "{A} insisted that {B} lied and that {B} was paid.",
            "{A} insisted that {B} lied. {A} also insisted that {B} was paid.",
        ),
        (
            "split",
            "{A} said that {B} cannot be trusted because {B} was paid.",
            "{A} said that {B} cannot be trusted. {A} explained that {B} was paid.",
        ),
    ],
)
def test_transform(kind, src, want):
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    assert one(src, kind) == want


def test_relative_keeps_frame():
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    out = one("{A} said that {B} lied.", "relative")
    assert out is not None and re.fullmatch(r"\{A\}, who [^,]+, said that \{B\} lied\.", out)
    assert any(r in out for r in R.REL_A) and "{B}" not in out.split(",")[1]


@pytest.mark.parametrize(
    "kind,src",
    [
        ("front", "{A} did not say that {B} lied."),  # negated frame: fronting would read as a denial
        ("front", "{A} testified, '{B} contradicted their own earlier testimony.'"),  # single-quoted speech
        ("direct", "{A} said that I saw {B} lie."),  # first person in the clause: who is "I"?
        ("direct", "{A} insisted that {B} lied and that {B} was paid."),
        ("reported", '{A} said: "You lied to me, {B}."'),
        ("nominal", "{A} told the court that {B} lied."),  # no noun for a verb with an object
        ("active", "The honesty of {B} was testified to by {A}."),  # stranded preposition
        ("passive", "{A} accused {B} of being insincere, claiming they never tell the truth."),  # would dangle
    ],
)
def test_unsure_gives_nothing(kind, src):
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    assert one(src, kind) is None


def test_every_variant_keeps_placeholders_speaker_and_target():
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    srcs = [
        "{A} said that {B} lied.",
        "{A} does not trust {B}.",
        "According to {A}, {B} was drunk that night.",
        "It was claimed by {A} that {B} had been paid by the defendant.",
        '{A} said: "{B} is honest."',
        "{A} told the jury that {B}'s account was not corroborated by anyone.",
    ]
    for s in srcs:
        vs = R.variants(s, "CRED")
        assert vs, s
        for v in vs:
            assert R.placeholders(v["template"]) == R.placeholders(s)
            assert v["label"] == "CRED" and v["template"] != s
            assert "{A}" in v["template"] and "{B}" in v["template"]


def test_speaker_is_agent_or_subject():
    """The speaker stays the one who speaks: subject, agent of a passive, cleft focus or possessor of the claim."""
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    for v in R.variants("{A} claimed that {B} lied.", "SINC"):
        t = v["template"]
        assert re.search(r"^\{A\}|by \{A\}|It was \{A\} who|^\{A\}'s|According to \{A\}|, \{A\} claimed", t), t


def test_merge_one_speaker():
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    m = R.merge("{A} said that {B} lied.", "SINC", "{A} said that {B} was drunk.", "COMP")
    assert m["template"] == "{A} said that {B} lied and that {D} was drunk."
    assert m["targets"] == {"{B}": "SINC", "{D}": "COMP"} and m["speakers"] == {"{B}": "{A}", "{D}": "{A}"}
    m = R.merge("{A} claimed that {B} lied.", "SINC", "{A} said that {B} was drunk.", "COMP")
    assert m["template"] == "{A} claimed that {B} lied and said that {D} was drunk."


def test_merge_two_speakers():
    m = R.merge("{A} said that {B} lied.", "SINC", "According to {A}, {B} lives nearby.", "OTHER", two_speakers=True)
    assert m["template"] == "{A} said that {B} lied, and according to {C}, {D} lives nearby."
    assert m["speakers"] == {"{B}": "{A}", "{D}": "{C}"} and m["targets"] == {"{B}": "SINC", "{D}": "OTHER"}


def test_merge_refuses_unsure():
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    assert R.merge("{A} said: 'no'.", "OTHER", "{A} said that {B} lied.", "SINC") is None  # no that-frame
    assert R.merge("{A} said that {B} lied to {D}.", "SINC", "{A} said that {B} lied.", "SINC") is None


def test_sample_name_in_template_gives_nothing():
    assert R.variants("{A} said that Kim lied to {B}.", "OTHER") == []


def test_passing_gate(tmp_path):
    md = tmp_path / "rewrite-check.md"
    md.write_text(
        "# Rewrite pilot check\n\nPilot: x\n\n| transform | n | m fail | m label changed | m unnatural |\n"
        "|---|---|---|---|---|\n| cleft | 10 | 0/10 | 0/10 | 9/10 |\n| passive | 10 | 1/10 | 0/10 | 0/10 |\n"
        "| front | 10 | 0/10 | 1/10 | 0/10 |\n"
    )
    assert R.passing(md) == ["cleft"]  # naturalness is reported, not gated
