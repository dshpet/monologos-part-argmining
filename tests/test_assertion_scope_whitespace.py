"""Assertion scope under whitespace-only mutations of existing quoted definitions."""

import json
import re

import pytest
import test_group_statements as assets

UNASSERTED_CUES = assets.rules_reader.UNASSERTED.pattern.removeprefix("(?i)(?:").removesuffix(")$").split("|")


@pytest.mark.parametrize("cue", UNASSERTED_CUES)
@pytest.mark.parametrize("separator", ["\n", ":\n"])
@pytest.mark.parametrize("indent", ["", "  "])
def test_standalone_unasserted_cue_keeps_scope(cue, separator, indent):
    group = assets.stress_rows(1, 1)[0]
    definition = next(line for line in group["multi_label_prompt"].splitlines() if "consists of" in line)
    assert assets.rules_reader.groups_of(indent + cue.capitalize() + separator + definition) == {}


@pytest.mark.parametrize("name", sorted(set(assets.genx.WORD_NAMES) & assets.rules_reader.STOP))
def test_explicit_word_name_label_reports_definition(name):
    group = assets.stress_rows(1, 1)[0]
    definition = next(line for line in group["multi_label_prompt"].splitlines() if "consists of" in line)
    marks = assets.test_labelled_or_denied_definition_defines_nothing.pytestmark
    frames = next(mark.args[1] for mark in marks if mark.args[0] == "frame")
    frame = next(value for value in frames if value.startswith("Witness"))
    for form in (name, name.upper(), name.lower()):
        assert assets.rules_reader.groups_of(frame.format(X=form, D=definition)) == {}


@pytest.mark.parametrize("row", assets.stress_rows(1, 6), ids=lambda r: r["id"])
@pytest.mark.parametrize("quotes", ['""', "“”", "‘’", "''", "«»"])
@pytest.mark.parametrize("member_first", [False, True])
def test_multiline_quoted_definition_does_not_assert_membership(row, quotes, member_first):
    lines = row["multi_label_prompt"].splitlines()
    k = next(i for i, line in enumerate(lines) if re.search(r"(?i)\bconsists of\b", line))
    # Quote the row's original definition. Only quote placement
    # and line breaks change; all words and names come from the generated asset.
    definition = lines[k]
    if member_first:
        # Reuse the inherited member-first definition template; words/names are
        # the same generated members, ordered by the existing frame.
        noun, items = assets.rules_reader.group_defs(definition)[0]
        frame = assets.test_frames_and_case.pytestmark[1].args[1][1]
        definition = frame.format(G=noun, A=items[0], B=items[1])
    lines[k] = quotes[0] + "\n" + definition + "\n" + quotes[1]
    text = "\n".join(lines)
    assert assets.rules_reader.groups_of(text) == {}
    parsed = assets.rules_reader.parse(text, True)
    assert assets.rules_reader.groups_of("\n".join(parsed.lines + [parsed.rule or ""])) == {}
    prepared = assets.pipeline.parse(text, True)
    assert assets.rules_reader.groups_of("\n".join(prepared.lines + [prepared.rule or ""])) == {}


@pytest.mark.parametrize("row", assets.stress_rows(1, 4), ids=lambda r: r["id"])
@pytest.mark.parametrize("lead", assets.test_unasserted_definition_defines_nothing.pytestmark[0].args[1])
def test_wrapped_unasserted_prefix_does_not_assert_membership(row, lead):
    lines = row["multi_label_prompt"].splitlines()
    k = next(i for i, line in enumerate(lines) if re.search(r"(?i)\bconsists of\b", line))
    head, determiner = lead.rsplit(" ", 1)
    lines[k] = head + "\n" + determiner + lines[k][len("The") :]
    text = "\n".join(lines)
    assert assets.rules_reader.groups_of(text) == {}
    for parsed in (assets.rules_reader.parse(text, True), assets.pipeline.parse(text, True)):
        assert assets.rules_reader.groups_of("\n".join(parsed.lines + [parsed.rule or ""])) == {}


@pytest.mark.parametrize("index", [33, 42])
def test_complete_noun_ending_statement_does_not_scope_next_definition(index):
    source = assets.RUN.parents[1] / "runs/ctxsys2/data/r5-dev.jsonl"
    with source.open() as handle:
        row = next(row for line in handle if (row := json.loads(line))["id"] == "g3-gemma4-L1-53630-120")
    group = assets.stress_rows(1, 1)[0]
    definition = next(line for line in group["multi_label_prompt"].splitlines() if "consists of" in line)
    expected = assets.rules_reader.groups_of(definition)
    assert expected
    assert assets.rules_reader.groups_of(row["statements"][index]["text"] + "\n" + definition) == expected


def source_row(row_id):
    source = assets.RUN.parents[1] / "runs/ctxsys2/data/r5-dev.jsonl"
    with source.open() as handle:
        return next(row for line in handle if (row := json.loads(line))["id"] == row_id)


@pytest.mark.parametrize("quotes", ["''", "‘’", '""'])
@pytest.mark.parametrize("break_after_quote", [False, True])
def test_lexical_possessive_does_not_close_clause_quote(quotes, break_after_quote):
    # statement 60 of g3-glm47-L3-53830-2, whose row left the fixtures with the ICTY quotations
    lexical = "Witness O'Mueller described Kamara's testimony as nothing more than an old wives' TALE, a fanciful myth perpetuated by folklore"
    if quotes == "‘’":
        lexical = lexical.replace("'", "’")
    group = assets.stress_rows(1, 1)[0]
    definition = next(line for line in group["multi_label_prompt"].splitlines() if "consists of" in line)
    text = quotes[0] + ("\n" if break_after_quote else "") + lexical + "\n" + definition + "\n" + quotes[1]
    assert assets.rules_reader._group_in_quote(text, text.index(definition))
    assert assets.rules_reader.groups_of(text) == {}


@pytest.mark.parametrize("row_id,index", [("g3-glm47-L1-53830-161", 1), ("g3-glm47-L1-53830-228", 14)])
@pytest.mark.parametrize("wrap_before_quote", [False, True])
def test_inline_plural_phrase_quote_closes(row_id, index, wrap_before_quote):
    lexical = source_row(row_id)["statements"][index]["text"]
    if wrap_before_quote:
        start = assets.rules_reader.quoted_spans(lexical)[0][0]
        assert lexical[start - 1].isspace()
        lexical = lexical[: start - 1] + "\n" + lexical[start:]
    group = assets.stress_rows(1, 1)[0]
    definition = next(line for line in group["multi_label_prompt"].splitlines() if "consists of" in line)
    text = lexical + "\n" + definition
    assert not assets.rules_reader._group_in_quote(text, text.index(definition))
    expected = assets.rules_reader.groups_of(definition)
    assert expected
    assert assets.rules_reader.groups_of(text) == expected


@pytest.mark.parametrize("quotes", ['""', "''", "‘’"])
@pytest.mark.parametrize("title", [False, True])
@pytest.mark.parametrize("verb_first", [False, True])
def test_s_ending_quote_closes_before_named_report_tag(quotes, title, verb_first):
    first, second = assets.stress_rows(1, 8)[7], assets.stress_rows(1, 1)[0]
    d1 = next(line for line in first["multi_label_prompt"].splitlines() if "consists of" in line)
    d2 = next(line for line in second["multi_label_prompt"].splitlines() if "consists of" in line)
    assert d1.rstrip(".").endswith("s")
    speaker = next(st["speaker"] for st in first["statements"] if st["speaker"] and not st.get("group"))
    if title:
        forms = assets.test_titled_member.pytestmark[0].args[1]
        prefix = next(
            re.search(r"([A-Z][a-z]+\.)\s*\{A\}", form).group(1)
            for form in forms
            if re.search(r"([A-Z][a-z]+\.)\s*\{A\}", form)
        )
        speaker = prefix + " " + speaker
    marks = assets.test_reported_definition_defines_nothing.pytestmark
    wrappers = next(mark.args[1] for mark in marks if mark.args[0] == "wrap")
    wrapper = next(frame for frame in wrappers if frame.startswith('"') and frame.endswith("said."))
    tag = wrapper.rsplit('"', 1)[1].format(X=speaker)
    if verb_first:
        source = assets.RUN.parents[1] / "runs/taggers2/r5/eval/nat-control.jsonl"
        with source.open() as handle:
            row = next(row for line in handle if (row := json.loads(line))["id"] == "nat-ctl-dev-control-gemma4-57")
        original = row["multi_label_prompt"].splitlines()[28]
        tag = assets.rules_reader.NAMED_TAG.search(original).group()[1:]
        if title:
            verb, who = tag.rsplit(" ", 1)
            tag = verb + " " + prefix + " " + who
    text = quotes[0] + d1.rstrip(".") + quotes[1] + tag + "\n" + d2
    assert not assets.rules_reader._group_in_quote(text, text.index(d2))
    protected = assets.rules_reader.protect_dots(text)
    assert not assets.rules_reader._group_in_quote(protected, protected.index(assets.rules_reader.protect_dots(d2)))
    expected = assets.rules_reader.groups_of(d2)
    assert expected
    assert assets.rules_reader.groups_of(text) == expected
