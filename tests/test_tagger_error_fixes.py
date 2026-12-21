"""Fixes from a classification of the v12 tagger's errors. One minimal case per fix. Run from the repository root."""

from monologos import pipeline  # noqa: E402


def test_json_statement_unicode_escape_decoded():
    # an ASCII-escaped JSON list spells "Amélie" as "Amélie"; the speaker must not be cut to "Am"
    p = '[\n  {"text": "Am\\u00e9lie reported that Ilse is careless with facts"},\n  {"text": "Bo says \\"hi\\""}\n]'
    out = pipeline.prepare(p)
    assert "Amélie reported that Ilse is careless with facts" in out
    assert 'Bo says "hi"' in out
    assert "\\u00e9" not in out


def test_json_statement_bad_escape_falls_back():
    out = pipeline.prepare('{"statement": "Cy says that Di is a liar \\q"}')
    assert "Cy says that Di is a liar" in out


def test_rule_between_facts_heading_and_testimony_heading():
    # "... Now consider the following facts:" / roster / "Rule: ..." / "**Witness statements**": the rule line sits
    # between the first heading and the testimony heading; P was lost (combined-hard 59/100 rows without P)
    p = (
        "The following is a reasoning puzzle. The rule for this puzzle is stated among the facts. Now consider the\n"
        "following facts:\n\nThe witnesses are: Ann, Bo and Cy.\n\n"
        "Rule: a witness is believed unless there is believable testimony that they are unreliable.\n"
        "**Witness statements**\nStatement 1: Witness Ann says that Bo is unreliable.\n"
        "Statement 2: Witness Cy says that Cy owns a bicycle.\n\n"
        "Final question: which of the witnesses can be believed?\n"
    )
    pz = pipeline.parse(p, True)
    assert pz.attack == "unreliable"
    assert not any("believed unless" in ln for ln in pz.lines)
