"""Additional assertion-scope regressions assembled from existing ladder data and fixed example lines."""

import json
import re

import pytest
import v_gap  # noqa: E402
from paths import FIX  # noqa: E402

from monologos import assertion_gate  # noqa: E402

RUN = FIX / "runs/run2"  # the ladder data folder
DATA = [json.loads(line) for line in (RUN / "ladder/sets/wild/w-nested.jsonl").open()]
META = [json.loads(line) for line in (RUN / "ladder/sets/meta/base-T4-ho.jsonl").open()]


def test_answer_verb_inside_report_abstains():
    source = next((row, st) for row in DATA for st in row["statements"] if st["rel"] == "hearsay")
    row, statement = source
    answer = next(m.group(0) for r in META for m in assertion_gate.ANSWER_RE.finditer(r["binary_prompt"]))
    # Inflect the data's verb for the existing singular reported subject.
    answer = answer[:-1] + "ies" if answer.endswith("y") else answer
    # Retain the existing outer speaker, embedded subject and predicate. Replace
    # only the embedded reporting verb and remove its indirect-object token.
    original = statement["text"]
    verbs = list(assertion_gate.SPEECH_RE.finditer(original))
    inner = verbs[1]
    connector = next(re.finditer(r"\bthat\b", original[inner.end() :]))
    line = original[: inner.start()] + answer + original[inner.end() :][connector.start() - 1 :]
    assert assertion_gate.read_pair(line, statement["targets"], [row["attack_word"]], [statement["speaker"]]) is None


@pytest.mark.parametrize("variant", range(3))
def test_fronted_review_hedge_preserves_scope(variant):
    # A hedge fronted before the whole statement ("perhaps, X is Y") keeps its scope over the attack.
    hedge = "perhaps"
    row, statement = next((row, st) for row in DATA for st in row["statements"] if st["rel"] == "attack")
    line = hedge + ", " + statement["text"]
    if variant == 1:
        line = line.replace(", ", " , ")
    elif variant == 2:
        line = line.replace(hedge, hedge.upper(), 1)
    assert assertion_gate.read_pair(line, statement["targets"], [row["attack_word"]], [statement["speaker"]]) is None


@pytest.mark.parametrize("document", [False, True])
def test_fronted_source_does_not_prove_speaker_assertion(document):
    row, statement = next((row, st) for row in DATA for st in row["statements"] if st["rel"] == "attack")
    frames = [
        m.group(0)
        for r in META
        for st in r["statements"]
        for m in re.finditer(r"(?i)^according to\b[^,]+,\s*", st["text"])
    ]
    frame = next(
        frame
        for frame in frames
        if bool(assertion_gate.DOC_SUBJ.search(frame)) == document and statement["speaker"] not in frame
    )
    # The reporting source and the complete asserted clause each come from data.
    # A speaker name at the end of the frame's subject cannot erase that source.
    line = frame + statement["text"]
    assert assertion_gate.read_pair(line, statement["targets"], [row["attack_word"]], [statement["speaker"]]) is None


def gap_input():
    """An accusation followed by a separate report by another speaker; the rule phrase is a two-word disjunction."""
    line = "Ada says that Ben is lying; Cara says that the train is late."
    phrase = "lying or untrustworthy"
    target = "Ben"
    return line, phrase, target


def test_gap_without_matching_predication_does_not_invent_nesting():
    line, phrase, target = gap_input()
    other = next(row["attack_word"] for row in DATA if row["attack_word"] not in phrase)
    assert v_gap.extra_kind(line, target, other) != "nested"


def test_gap_separate_earlier_report_does_not_govern_predication():
    line, phrase, target = gap_input()
    pieces = line.split("; ")
    assert len(pieces) == 2
    reordered = pieces[1].rstrip(".") + ". " + pieces[0] + "."
    assert v_gap.extra_kind(reordered, target, phrase) != "nested"
