"""Five own-set counterexamples, copied mechanically into tests/fixtures/test_run2_q_fix2.json, read with and without
the wrapped-line join rule (PART_Q_JOIN)."""

import json
import re

import pytest
from paths import FIX  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    people,
    pipeline,
    rules_reader,  # noqa: E402
)

FIXTURES = json.loads((FIX / "test_run2_q_fix2.json").read_text())
ROWS = FIXTURES["ownsets"]


@pytest.fixture
def qjoin(monkeypatch):
    """PART_Q_JOIN=1: the wrapped-line join rule (rules_reader.Q_JOIN), off by default."""
    monkeypatch.setattr(rules_reader, "Q_JOIN", True)


def bare(names):
    return sorted(people.untitled(name).casefold() for name in names)


@pytest.mark.parametrize("record", ROWS, ids=lambda record: record["source"]["id"])
def test_complete_statements_keep_own_set_answers(record):
    row = record["source"]
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    binary, _ = driver.answer(row["binary_prompt"], scorer, "LIT", False, 300)
    multi, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True, 300)
    assert binary == record["base"]["binary"]
    assert bare(multi) == bare(record["base"]["multi_label"])


WRAPS = FIXTURES["wraps"]


@pytest.mark.parametrize("record", WRAPS, ids=lambda record: record["id"])
def test_existing_family_wraps_keep_their_reconstruction(qjoin, record):
    text = record["left"] + "\n" + record["right"]
    assert pipeline.prepare(text) == record["whole"]


@pytest.mark.parametrize("record", FIXTURES["boundaries"], ids=lambda record: record["id"])
def test_complete_attributions_keep_their_boundaries(qjoin, record):
    lines = record["lines"]
    assert pipeline.rules_reader.join_wrapped(lines) == lines
    assert pipeline.prepare("\n".join(lines)).splitlines() == lines


@pytest.mark.parametrize("record", FIXTURES["family_parse"], ids=lambda record: record["id"] + "-" + record["field"])
def test_existing_family_parser_lines_stay_whole(qjoin, record):
    lines = pipeline.parse(record["prompt"], record["field"] == "multi_label_prompt").lines
    assert all(whole in lines for whole in record["whole"])


def test_explicit_role_supplies_a_lowercase_speaker_frame():
    import test_parser_titled_names as existing

    assert pipeline.rules_reader.complete_frame(existing.CASE_ROWS["7"][0])


@pytest.mark.parametrize("named", [False, True])
def test_passive_predicate_without_a_subject_remains_a_complement(qjoin, named):
    import test_parser_titled_names as existing

    left, right, *_ = existing.CASE_ROWS["3"]
    prefix, _ = left.rsplit(" is ", 1)
    content = left[len(prefix) :].split()[0] + " " + right
    if named:
        content = content.rsplit(" ", 1)[0] + " " + existing.CASE_ROWS["3"][-1].split()[1]
    assert not pipeline.rules_reader.complete_frame(content)
    assert pipeline.rules_reader.join_wrapped([prefix, content]) == [prefix + " " + content]


def test_trailing_attribution_fragment_has_no_content_of_its_own():
    fragments = [
        line[line.rfind(",") :]
        for record in FIXTURES["boundaries"]
        for line in record["lines"]
        if re.search(r",\s+as\s+\S+\s+\S+$", line)
    ]
    assert fragments
    assert all(not pipeline.rules_reader.complete_frame(fragment) for fragment in fragments)


FLOOR = json.loads((FIX / "test_run2_q_floor.json").read_text())


@pytest.mark.parametrize("record", FLOOR, ids=lambda record: record["source"]["id"])
def test_floor_keeps_previously_correct_multi_answers(record):
    row = record["source"]
    scorer = pipeline.Oracle()
    scorer.use(row)
    multi, _ = driver.answer(
        row["multi_label_prompt"], scorer, record.get("policy", "LIT"), True, 300, identity_on=True
    )
    assert bare(multi) == bare(record["base"]["multi_label"])


@pytest.mark.parametrize("finding", ["4", "7"])
def test_quotation_layout_keeps_a_complete_attribution(qjoin, finding):
    import test_parser_titled_names as existing

    line = existing.CASE_ROWS[finding][-1]
    wrapped = "“" + line + "”"
    assert pipeline.rules_reader.complete_frame(wrapped)
    prefix = existing.CASE_ROWS["3"][0]
    assert pipeline.rules_reader.join_wrapped([prefix, wrapped]) == [prefix, wrapped]


def test_attribution_only_fragment_has_no_content_of_its_own():
    import test_parser_titled_names as existing

    line = existing.CASE_ROWS["4"][-1]
    suffix = line[line.index(",") :]
    assert not pipeline.rules_reader.complete_frame(suffix)


@pytest.mark.parametrize(
    "case",
    [
        "test_b288_wrapped_lines_are_joined",
        "test_b307_no_join_after_a_that_clause",
        "test_b318_prepare_keeps_two_reports_apart",
    ],
)
def test_existing_snapshot_boundary_contract(case):
    import test_parser_cells

    getattr(test_parser_cells, case)()
