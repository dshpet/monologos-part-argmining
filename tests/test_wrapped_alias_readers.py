"""Fixed testimony inputs for the wrapped-line, alias and outer-speaker readers; variants reuse ladder names and frame
atoms."""

import copy
import json
import re

import pytest
from paths import FIX  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    people,
    pipeline,
    rules_reader,
)

RUN = FIX / "runs/run2"  # the ladder data folder
ATTACK_KIND = "attack"  # the kind read_rules gives "Witness A says that B is the fake" (speaker A, attack on B)
EXPECTED_BINARY = ["no", "yes"]  # R[0]: the attacked Alice's claim is not believed; R[1]-R[4]: the outer speaker's is

# Testimony inputs, each with what the reader must do with it.
# "the fake" completes the clause, so this is two testimonies
P_DEFINITE_NP = "Witness A says that B is the fake, Witness C says that D is the fake"
# complete clauses stay on two lines
P_COMPLETE_CLAUSES = "Witness Amy says that Bo did that\nWitness Cy says that Dee is a liar"
# a relational predicate is no alias: two people
P_RELATIONAL_ALIAS = "Harley is known by police as an accomplice of Haro"
# a new report after a trailing attribution is a second testimony, whoever its subject is
P_INDEPENDENT_REPORT = "Witness Amy says that Bo is unreliable according to Cy, the witness said that Trent was honest"
# a coordinated relative clause in an apposition stays inside one testimony
P_RELATIVE_COORDINATION = "Witness Amy says that Bo is unreliable according to Cy, a man who is old and is honest"
# a wrapped noun phrase joins its next line
P_PRONOUN_WRAP = "Witness Amy says that he is that\nWitness Cy claimed was unreliable"

# Outer-speaker inputs (indexed by case).
R = [
    # 0: an adverb after a speaker's first name is no part of the name, although "Early" is Bob's surname elsewhere
    "Witness Carol says that Alice is unreliable\nWitness Bob Early says that the door was closed\n"
    "Witness Alice early says that the meeting occurred",
    # 1: an embedded passive report keeps the outer speaker
    "Witness Alice says that Bob is said by Carol to be unreliable",
    # 2: an embedded trailing attribution keeps the outer speaker
    "Witness Alice says that Bob is unreliable, according to Carol",
    # 3: an embedded joint report is no direct claim by its speakers
    "Witness Alice says that Bob and Carol say that the meeting occurred",
    # 4: an explicit object-name witness before a colon (expected failure: the documentary-heading gold disagrees)
    "Witness consent form: Alice says that the meeting occurred",
]
LADDER = json.loads((RUN / "ladder/sets/unit/u-D01-baseline.jsonl").open().readline())
NAMES = list(dict.fromkeys(st["speaker"] for st in LADDER["statements"]))


def changed(text, variant):
    if variant == 1:
        return re.sub(rf"\b(?:{rules_reader.SPEECH})\b", lambda m: m.group().upper(), text, flags=re.I)
    if variant == 2:
        atoms = list(
            dict.fromkeys(
                w
                for w in re.findall(r"\b[A-Z](?:[a-z]+)?\b", text)
                if w not in rules_reader.STOP and not rules_reader.speech_modifier(w)
            )
        )
        replacement = next(name for name in NAMES if name not in atoms)
        mapping = {atoms[0]: replacement} if atoms else {}
        return re.sub(r"\b[A-Z](?:[a-z]+)?\b", lambda m: mapping.get(m.group(), m.group()), text)
    return text


@pytest.mark.parametrize("variant", range(3))
# the rule phrase "the fake" itself, then other noun phrases in its place
@pytest.mark.parametrize("prop", [None, "the liar too", "the liar"])
def test_p7_1_predicate_np(variant, prop):
    line = changed(P_DEFINITE_NP, variant)
    attack = "the fake"
    if prop:
        line = line.replace(attack, prop)
        attack = prop
    pieces = rules_reader.split_testimony(line)
    assert len(pieces) == 2, pieces
    slotted, _ = rules_reader.slot(pieces[0], set(), frozenset(), attack)
    got = rules_reader.read_rules(slotted, attack, "literal")
    assert got and got[1] == ATTACK_KIND, got


@pytest.mark.parametrize("variant", range(3))
# clauses that end on these words are complete
@pytest.mark.parametrize("ending", [None, "Bo trusts her", "Bo has some", "Bo has all"])
def test_p7_2_complete_wrap(variant, ending):
    body = P_COMPLETE_CLAUSES
    if ending:
        body = body.replace(re.search(r"that (.+)", body.splitlines()[0]).group(1), ending)
    body = changed(body, variant)
    assert pipeline.prepare(body).splitlines() == body.splitlines()
    assert len(pipeline.parse(scaffold(body)["binary_prompt"]).lines) == 2


@pytest.mark.parametrize("variant", range(3))
def test_p7_3_relational_alias(variant):
    line = changed(P_RELATIONAL_ALIAS, variant)
    ppl = people.People([line], [], frozenset(), fuzzy=False, pool=pipeline.pool())
    assert ppl.nick_lines == set()
    assert len(ppl.ents) == 2


@pytest.mark.parametrize("variant", range(3))
# the reported subject, including names that end like modifiers
@pytest.mark.parametrize("alternative", [None, "Will", "Dee", "Bob Early"])
def test_p7_4_independent_report(variant, alternative):
    line = P_INDEPENDENT_REPORT
    subject = re.search(r"that (\w+) was", line).group(1)
    if alternative:
        line = line.replace(subject, alternative)
    line = changed(line, variant)
    assert len(rules_reader.split_testimony(line)) == 2


@pytest.mark.parametrize("variant", range(3))
def test_p7_4_relative_coordination(variant):
    line = changed(P_RELATIVE_COORDINATION, variant)
    assert len(rules_reader.split_testimony(line)) == 1


@pytest.mark.parametrize("variant", range(3))
def test_p7_5_pronoun_wrap(variant):
    body = changed(P_PRONOUN_WRAP, variant)
    assert pipeline.prepare(body).splitlines() == [body.replace("\n", " ")]


def scaffold(body, attack=None, claim=None):
    row = copy.deepcopy(LADDER)
    old_claim = re.search(r"can we believe that (.*?)\?", row["binary_prompt"]).group(1)
    for key in ("binary_prompt", "multi_label_prompt"):
        prompt = re.sub(
            r"(following facts:\n\n).*?(\n\nFinal question:)",
            lambda m: m.group(1) + body + m.group(2),
            row[key],
            flags=re.S,
        )
        if claim:
            prompt = prompt.replace(old_claim, claim)
        if attack:
            prompt = re.sub(r"(they are\s+).+?\.", lambda m: m.group(1) + attack + ".", prompt)
        row[key] = prompt
    return row


@pytest.mark.parametrize("variant", range(3))
@pytest.mark.parametrize("capitalized", [False, True])
def test_r3_1_identity_collision(variant, capitalized):
    body = changed(R[0], variant)
    if capitalized:
        lines = body.splitlines()
        framed = rules_reader.DIRECT_SPEECH.match(lines[-1])
        who = framed.group("name")
        lines[-1] = lines[-1].replace(who, " ".join(w.capitalize() for w in who.split()))
        body = "\n".join(lines)
    raw = body.splitlines()
    frame = [rules_reader.DIRECT_SPEECH.match(line) for line in raw]
    attacker = frame[0].group("name")
    attacked, attack = re.fullmatch(r"(.+?) is (.+)", frame[0].group("content")).groups()
    surname = frame[1].group("name")
    claim = frame[-1].group("content")
    row = scaffold(body, attack, claim)
    expected = sorted([attacker, surname])
    result, graph = rules_reader.answer(row["multi_label_prompt"], mode="rules", policy="literal", multi=True)
    assert result == expected, (result, graph)
    assert graph.attacks == {(attacker, attacked)}
    assert (
        rules_reader.answer(row["binary_prompt"], mode="rules", policy="literal", multi=False)[0] == EXPECTED_BINARY[0]
    )


@pytest.mark.parametrize("variant", range(3))
@pytest.mark.parametrize(
    "block",
    [
        1,
        2,
        3,
        pytest.param(
            4,
            marks=pytest.mark.xfail(
                strict=True,
                reason="an explicit object-name witness conflicts with the existing documentary-heading gold",
            ),
        ),
    ],
)
def test_r3_2_3_outer_speaker(block, variant):
    body = changed(R[block], variant)
    if block == 4:
        prefix, claim = body.split(": ", 1)
        speaker = re.sub(r"(?i)^witness\s+", "", prefix)
    else:
        frame = rules_reader.DIRECT_SPEECH.match(body)
        speaker, claim = frame.group("name", "content")
    row = scaffold(body, claim=claim)
    for engine in (rules_reader, pipeline):
        if engine is rules_reader:
            result, _ = rules_reader.answer(row["multi_label_prompt"], mode="rules", policy="literal", multi=True)
            binary, _ = rules_reader.answer(row["binary_prompt"], mode="rules", policy="literal", multi=False)
        else:
            # Constant no-attack scores exercise attribution and claim matching without an invented gold label.
            scorer = pipeline.OraclePairs()
            row.update(statements=[], edges=[], claimers=[speaker])
            scorer.use(row)
            result, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True)
            binary, _ = driver.answer(row["binary_prompt"], scorer, "LIT", False)
        assert result == [speaker]
        assert binary == EXPECTED_BINARY[1]


@pytest.mark.parametrize("variant", range(3))
def test_r3_1_capitalised_modifier_needs_span_evidence(variant):
    body = changed(R[0], variant)
    frames = [rules_reader.DIRECT_SPEECH.match(line) for line in body.splitlines()]
    target = re.fullmatch(r"(.+?) is (.+)", frames[0].group("content")).group(1)
    known = {target, frames[1].group("name")}
    who = frames[-1].group("name")
    full = " ".join(w.capitalize() for w in who.split())
    line = body.splitlines()[-1].replace(who, full)
    assert rules_reader.speech_names(line, known=known)[0][2] == target
    # A roster can establish the full form independently of its component words.
    assert rules_reader.speech_names(line, known=known | {full})[0][2] == full


@pytest.mark.parametrize("det", sorted(rules_reader.DETERMINERS))
@pytest.mark.parametrize("variant", range(3))
def test_predicate_np_all_determiners(det, variant):
    phrase = "the fake"
    if variant:
        phrase = "the liar too"
        if variant == 2:
            phrase = phrase.rsplit(None, 1)[0]
    tail = det + " " + phrase.split(None, 1)[1]
    assert not rules_reader._dangling_complement(tail)


@pytest.mark.parametrize("variant", range(3))
@pytest.mark.parametrize("quote", ["", chr(39), chr(0x2018)])
def test_alias_complement_direct_name_control(variant, quote):
    line = changed(P_RELATIONAL_ALIAS, variant)
    names = [n for _, _, n in people.runs(line)]
    alias = names[-1]
    line = re.sub(r"(\bas\s+).*?(?=" + re.escape(alias) + r"\b)", lambda m: m.group(1) + quote, line) + (
        chr(0x2019) if quote == chr(0x2018) else quote
    )
    ppl = people.People([line], [], frozenset(), fuzzy=False, pool=pipeline.pool())
    assert ppl.nick_lines == {0}
    assert len(ppl.ents) == 1


# the reported subject, including names that end like modifiers
@pytest.mark.parametrize("alternative", [None, "Will", "Dee", "Bob Early"])
def test_relative_walk_uniform_capitalisation(alternative):
    if alternative is None:
        pytest.importorskip("spacy")  # the unaltered report is read with spaCy's noun tagger
    independent = P_INDEPENDENT_REPORT
    if alternative:
        subject = re.search(r"that (\w+) was", independent).group(1)
        independent = independent.replace(subject, alternative)
    assert len(rules_reader.split_testimony(independent.upper())) == 2
    assert len(rules_reader.split_testimony(P_RELATIVE_COORDINATION.upper())) == 1


def test_uniform_caps_subject_before_perfect_chain():
    chain = "has been"
    subject = "Will"
    original = re.search(r"that (\w+) was", P_INDEPENDENT_REPORT).group(1)
    line = P_INDEPENDENT_REPORT.replace(original, subject)
    line = re.sub(r"\bwas\b", lambda _: chain, line)
    assert len(rules_reader.split_testimony(line.upper())) == 2
