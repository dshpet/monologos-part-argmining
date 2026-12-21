"""Title, name-frame, alias and independent-report inputs with their answers; variants reuse existing atoms."""

import re

import pytest
import test_parser_titled_names as q
from paths import FIX  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    people,
    rules_reader,
)

RUN = FIX / "runs/run2"  # the ladder data folder

# (testimony, witnesses to be believed) for the rule "not truthful"; every line is indented by three spaces.
cases = [
    # opposite courtesy titles on one surname are two people, also when the surname alone is resolved to a host
    (
        "   Witness Mr. John Carson says that Bo is not truthful\n"
        "   Witness Mrs. Carson says that the door is locked\n"
        "   Witness Bo says that the window is open",
        ["Mr. John Carson", "Mrs. Carson"],
    ),
    # a titled name keeps its title in a fronted "According to" frame, as in the speech frames
    ("   According to Dr. Can, Bo is not truthful\n   Witness Bo says that the door is locked", ["Dr. Can"]),
    # the same with a title word that is also a rank ("Major")
    ("   According to Major, Bo is not truthful\n   Witness Bo says that the door is locked", ["Major"]),
]


@pytest.mark.parametrize("body,expected", cases)
@pytest.mark.parametrize("variant", range(3))
def test_q9_review_frames_and_surname_hosts(monkeypatch, body, expected, variant):
    monkeypatch.setattr(people, "BARE_ANSWERS", False)
    if variant == 1:
        body = re.sub(rf"\b(?:{rules_reader.SPEECH})\b", lambda m: m.group().upper(), body, flags=re.I)
    if variant == 2:
        surname = people.untitled(expected[0]).split()[-1]
        replacement = next(s for s in q.GEN_POOLS["SUR_T"] if s not in body)
        body = re.sub(rf"\b{re.escape(surname)}\b", lambda m: replacement, body)
        expected = [re.sub(rf"\b{re.escape(surname)}\b", lambda m: replacement, n) for n in expected]
    prompt = q.HEAD.format(P=q.Q7_RULE["2"]) + body + q.MULTI
    assert sorted(q.v3_answer(prompt, True)) == sorted(expected)


import test_wrapped_alias_readers as m3

from monologos import pipeline

ATTACK = "unreliable"  # the rule phrase of both inputs below
# Two independent reports on one line: the gap in "the man who Bo said was unreliable" belongs to the embedded clause,
# so the line holds two testimonies. Expected: multi ["Amy", "Cy"], binary "yes" for REPORT_QUERY.
REPORT_QUERY = "the man who Bo said was unreliable arrived"
REPORT_EXPECTED = ["Amy", "Cy"]
REPORT_BINARY = "yes"
old_name = "Cy"
new_name = "Dr Cy Green"  # a titled multi-word name for Cy, in the last line below
REPORT_LINES = [  # the reporting verb varies (says, states, reports), then the name
    "Witness Amy says that Bo is unreliable, Witness Cy says that the man who Bo said was unreliable arrived",
    "Witness Amy states that Bo is unreliable, Witness Cy states that the man who Bo said was unreliable arrived",
    "Witness Amy reports that Bo is unreliable, Witness Cy reports that the man who Bo said was unreliable arrived",
    "Witness Amy says that Bo is unreliable, Witness Dr Cy Green says that the man who Bo said was unreliable arrived",
]
# An alias line with an ordinary introducer or modifier before the alias name ("as witness Bob") merges Alice and Bob:
# Carol's attack on Alice then covers Bob, so Bob's claim is not believed. Expected: multi ["Carol"], binary "no".
ALIAS_QUERY = "the meeting occurred"
ALIAS_EXPECTED = ["Carol"]
ALIAS_BINARY = "no"
ALIAS_BLOCKS = [
    "Alice is known by everyone as witness Bob\nWitness Carol says that Alice is unreliable\n"
    "Witness Bob says that the meeting occurred",
    "Alice is known by everyone as the witness Bob\nWitness Carol says that Alice is unreliable\n"
    "Witness Bob says that the meeting occurred",
    "Alice is known by everyone as simply Bob\nWitness Carol says that Alice is unreliable\n"
    "Witness Bob says that the meeting occurred",
    "Alice is known by everyone as Bob\nWitness Carol says that Alice is unreliable\n"
    "Witness Bob says that the meeting occurred",
]


def m32_variant(body, expected, variant):
    if variant == 1:
        body = re.sub(rf"\b(?:{rules_reader.SPEECH})\b", lambda m: m.group().upper(), body, flags=re.I)
    if variant == 2:
        old = expected[0]
        replacement = next(name for name in m3.NAMES if name not in body)
        body = re.sub(rf"\b{re.escape(old)}\b", lambda m: replacement, body)
        expected = [replacement if n == old else n for n in expected]
    return body, expected


@pytest.mark.parametrize("body", REPORT_LINES)
@pytest.mark.parametrize("variant", range(3))
@pytest.mark.parametrize("newline", [False, True])
def test_m32_independent_frame_ignores_embedded_gap(monkeypatch, body, variant, newline):
    monkeypatch.setattr(people, "BARE_ANSWERS", True)
    expected = [new_name if n == old_name and new_name in body else n for n in REPORT_EXPECTED]
    body, expected = m32_variant(body, expected, variant)
    # The titled input has the same bare identity and query.
    if newline:
        body = body.replace(", ", "\n", 1)
        assert pipeline.prepare(body).splitlines() == body.splitlines()
    assert len(rules_reader.split_testimony(body.replace("\n", ", "))) == 2
    row = m3.scaffold(body, ATTACK, REPORT_QUERY)
    neutral = next(st for st in m3.LADDER["statements"] if not st["targets"])
    lines = body.replace(", ", "\n", 1).splitlines()
    row.update(
        statements=[
            dict(neutral, text=line, speaker=rules_reader.DIRECT_SPEECH.match(line).group("name")) for line in lines
        ],
        edges=[],
    )
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    for engine in (rules_reader, pipeline):
        for multi, key in ((False, "binary_prompt"), (True, "multi_label_prompt")):
            got, _ = (
                rules_reader.answer(row[key], mode="rules", policy="literal", multi=multi)
                if engine is rules_reader
                else driver.answer(row[key], scorer, "LIT", multi)
            )
            if multi:
                assert sorted(map(people.untitled, got)) == sorted(map(people.untitled, expected))
            else:
                assert got == REPORT_BINARY


@pytest.mark.parametrize("variant", range(3))
def test_m32_complete_wrap_ignores_next_report_content(variant):
    # a complete first clause and a separate testimony whose content holds an embedded report: no forced join
    first = "Witness Amy says that Bo did that"
    second = REPORT_LINES[0].split(", ", 1)[1]
    body, _ = m32_variant(first + "\n" + second, REPORT_EXPECTED, variant)
    assert pipeline.prepare(body).splitlines() == body.splitlines()


@pytest.mark.parametrize("body", ALIAS_BLOCKS)
@pytest.mark.parametrize("variant", range(3))
def test_m32_alias_introducers_merge_and_answer(monkeypatch, body, variant):
    monkeypatch.setattr(people, "BARE_ANSWERS", True)
    body, expected = m32_variant(body, ALIAS_EXPECTED, variant)
    lines = body.splitlines()
    ppl = people.People(lines, [], frozenset(), fuzzy=False, pool=pipeline.pool())
    source = lines[0].split()[0]
    alias = rules_reader.DIRECT_SPEECH.match(lines[-1]).group("name")
    assert ppl.by_form[source] == ppl.by_form[alias]
    assert ppl.nick_lines == {0}
    row = m3.scaffold(body, ATTACK, ALIAS_QUERY)
    # Gold pair labels come from the existing ladder row, not authored labels.
    frame = rules_reader.DIRECT_SPEECH.match(lines[1])
    attack = next(st for st in m3.LADDER["statements"] if st["targets"])
    neutral = next(st for st in m3.LADDER["statements"] if not st["targets"])
    row.update(
        statements=[
            dict(attack, speaker=frame.group("name"), text=lines[1], targets=[source]),
            dict(neutral, speaker=alias, text=lines[2], targets=[]),
        ],
        edges=[(frame.group("name"), source, attack["label"])],
    )
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    for multi, key in ((False, "binary_prompt"), (True, "multi_label_prompt")):
        got, _ = driver.answer(row[key], scorer, "LIT", multi)
        assert got == (sorted(expected) if multi else ALIAS_BINARY)


@pytest.mark.parametrize("variant", range(3))
def test_m32_subject_gap_after_speech_word_name(variant):
    body = m3.P_PRONOUN_WRAP
    frame = rules_reader.DIRECT_SPEECH.match(q.WORDS[2])
    name = frame.group("name")
    assert rules_reader.SPEECH_FRAME.fullmatch(name)
    continuation = body.splitlines()[1]
    old = re.search(r"(?i)witness\s+(\w+)", continuation).group(1)
    body = body.replace(old, name)
    body, _ = m32_variant(body, REPORT_EXPECTED, variant)
    assert pipeline.prepare(body).splitlines() == [body.replace("\n", " ")]
