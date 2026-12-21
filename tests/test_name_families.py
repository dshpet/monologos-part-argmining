"""Regressions selected from code-generated, independently checked name families."""

import json
import re
from functools import cache, lru_cache

import pytest
from paths import FIX, TRAIN  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    evaluate,
    people,
    pipeline,
    rules_reader,
)

DATA = FIX / "runs/run2/r"
REGRESSIONS = json.loads((DATA / "regression-receipts.json").read_text())["records"]


@pytest.mark.parametrize("family", ["LC", "LCALL", "OBJ", "PART", "CAPS"])
def test_r_name_slot(family):
    # Removing the shared speech-slot extraction loses these full, exact names.
    rows = [json.loads(x) for x in (DATA / (family + ".jsonl")).open()]
    # Every class is tested across several graphs without hand-authored puzzle text.
    for row in rows[:4] + rows[29:30] + rows[52:53] + rows[150:154]:
        got, _ = rules_reader.answer(row["multi_label_prompt"], mode="rules", multi=True)
        assert got == row["multi_label"], row["id"]
        scorer = pipeline.OraclePairs()
        scorer.use(row)
        got, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True)
        assert got == row["multi_label"], row["id"]


def test_r_object_speaker_can_commit_to_claim():
    rows = [json.loads(x) for x in (DATA / "OBJ.jsonl").open()]
    for row in rows[:20]:
        got, _ = rules_reader.answer(row["binary_prompt"], mode="rules", multi=False)
        assert got == row["binary"], row["id"]
        scorer = pipeline.OraclePairs()
        scorer.use(row)
        got, _ = driver.answer(row["binary_prompt"], scorer, "LIT", False)
        assert got == row["binary"], row["id"]


def test_r_reported_source_is_not_speaker():
    rows = _contrast_rows()
    ids = {"contrast-eval-seen-8", "contrast-eval-seen-24"}
    assert {r["id"] for r in rows if r["id"] in ids} == ids
    # Existing generated own-set records: no testimony or gold is authored here.
    for row in rows:
        if row["id"] not in {"contrast-eval-seen-8", "contrast-eval-seen-24"}:
            continue
        scorer = pipeline.OraclePairs()
        scorer.use(row)
        got, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True)
        assert got == evaluate.gold(row, "LIT")[1], row["id"]


def _contrast_rows():
    source = DATA.parents[1] / "contrast/eval-seen.jsonl"
    return [json.loads(x) for x in source.open()]


@pytest.mark.parametrize(
    "filename,ids",
    [
        ("r3b-gemma4-L1", {"g3-gemma4-L1-130-118"}),
        ("r3b-phi4-L2", {"g3-phi4-L2-230-76"}),
        ("r3b-glm47-L3", {"g3-glm47-L3-330-110", "g3-glm47-L3-330-174"}),
        ("r3b-mistral32-L1", {"g3-mistral32-L1-430-118"}),
        ("r3b-phi4-L3", {"g3-phi4-L3-230-186"}),
        (
            "nat-control",
            {
                "nat-ctl-dev-control-mistral32-18",
                "nat-ctl-dev-control-mistral32-36",
                "nat-ctl-dev-control-mistral32-48",
            },
        ),
        ("r5-cx-seen", {"cx-eval-seen-77", "cx-eval-seen-123", "cx-eval-seen-147", "cx-eval-seen-179"}),
    ],
)
def test_r_existing_attribution_and_name_prefixes(filename, ids):
    _check_own_rows(filename, ids)


def _check_own_rows(filename, ids, source=None):
    source = source or DATA.parents[1] / "taggers2/r5/eval" / (filename + ".jsonl")
    selected = [r for r in map(json.loads, source.open()) if r["id"] in ids]
    assert {r["id"] for r in selected} == ids
    for row in selected:
        scorer = pipeline.OraclePairs()
        scorer.use(row)
        got, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True)
        bare = lambda names: {people.untitled(n).casefold() for n in names}
        assert bare(got) == bare(evaluate.gold(row, "LIT")[1]), row["id"]


@pytest.mark.parametrize(
    "filename,ids",
    [
        ("r3b-mistral32-L3", {"g3-mistral32-L3-430-41", "g3-mistral32-L3-430-158"}),
        ("r3b-glm47-L1", {"g3-glm47-L1-330-120"}),
        ("r3b-gptoss-L2", {"g3-gptoss-L2-630-264"}),
        ("r3b-phi4-L3", {"g3-phi4-L3-230-35"}),
        ("r3b-qwen36-L1", {"g3-qwen36-L1-530-18", "g3-qwen36-L1-530-38", "g3-qwen36-L1-530-161"}),
    ],
)
def test_r_outer_report_preserves_attributed_witness(filename, ids):
    _check_own_rows(filename, ids)


def test_r_nominal_complement_is_outside_name_slot():
    _check_own_rows("r5-cx-seen", {"cx-eval-seen-37", "cx-eval-seen-101", "cx-eval-seen-266"})


def test_r_subordinate_opener_is_not_speaker():
    _check_own_rows("r5-cx-seen", {"cx-eval-seen-176"})


def test_r_name_slot_case_does_not_truncate_span():
    rows = [json.loads(x) for x in (DATA / "PART.jsonl").open()]
    for row in rows:
        for statement in row["statements"]:
            name = statement["speaker"]
            for changed in (name.swapcase(), name.lower()):
                line = changed + statement["text"][len(name) :]
                assert rules_reader.speech_names(line)[0][2] == changed


def test_r_speech_adverb_is_outside_name_slot():
    source = DATA.parents[1] / "gen4-r2/commitment.jsonl"
    rows = [r for r in map(json.loads, source.open()) if r["id"] == "g4-k-K12-clear-1"]
    assert len(rows) == 1
    row = rows[0]
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    got, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True)
    assert got == evaluate.gold(row, "LIT")[1]


def test_r_object_speaker_claim_can_have_passive_agent():
    source = DATA.parents[1] / "parser/pf/train-gold.jsonl"
    rows = [
        r
        for r in map(json.loads, source.open())
        if any(st["label"] == "CLAIM" and re.search(r"\bwas [a-z]+ by\b", st["text"]) for st in r["statements"])
    ][:4]
    assert rows
    object_name = json.loads((DATA / "OBJ.jsonl").read_text().splitlines()[0])["statements"][0]["speaker"]
    for row in rows:
        old_name = next(st["speaker"] for st in row["statements"] if st["label"] == "CLAIM")

        def rename(value):
            if isinstance(value, str):
                return re.sub(r"\b" + re.escape(old_name) + r"\b", lambda _: object_name, value)
            if isinstance(value, list):
                return [rename(v) for v in value]
            if isinstance(value, dict):
                return {k: rename(v) for k, v in value.items()}
            return value

        changed = rename(row)
        expected = changed["binary"], changed["multi_label"]
        for multi in (False, True):
            prompt = changed["multi_label_prompt" if multi else "binary_prompt"]
            got, _ = rules_reader.answer(prompt, mode="rules", multi=multi)
            assert got == expected[int(multi)]
            scorer = pipeline.OraclePairs()
            scorer.use(changed)
            got, _ = driver.answer(prompt, scorer, "LIT", multi)
            assert got == expected[int(multi)]


@cache
def _source_rows(source):
    return {r["id"]: r for r in map(json.loads, (FIX / source).open())}


@pytest.mark.parametrize("record", REGRESSIONS, ids=lambda r: r["set"] + ":" + r["id"])
def test_r_preserve_baseline_record(record):
    row = _source_rows(record["source"])[record["id"]]
    bare = lambda names: {people.untitled(n).casefold() for n in names}
    for multi in (False, True):
        prompt = row["multi_label_prompt" if multi else "binary_prompt"]
        expected = record["gold_multi" if multi else "gold_binary"]
        if record["check_multi" if multi else "check_binary"]:
            scorer = pipeline.OraclePairs()
            scorer.use(row)
            got, _ = driver.answer(prompt, scorer, "LIT", multi)
            typos = (
                {
                    f.casefold()
                    for n, fs in (row.get("aliases") or {}).items()
                    if any(f.casefold() != n.casefold() for f in fs)
                    for f in [n, *fs]
                }  # the whole split group
                if people.NO_FUZZY or people.SPEAKERS_APART or people.TESTIFIERS_APART_ALL
                else set()
            )
            if multi and typos:  # strict name switches: a typo spelling the gold joins is its own person
                assert bare(got) ^ bare(expected) <= typos  # answers differ only on the split group
            else:
                assert (bare(got) == bare(expected)) if multi else (got == expected)
        if record["check_part_multi" if multi else "check_part_binary"]:
            got, _ = rules_reader.answer(prompt, mode="rules", multi=multi)
            assert (bare(got) == bare(expected)) if multi else (got == expected)


def test_r_title_only_reference_reuses_existing_person():
    selected = [r for r in REGRESSIONS if "Major" in r["candidate_multi"] and "Major" not in r["gold_multi"]]
    assert len({r["id"] for r in selected}) == 3
    for record in selected:
        test_r_preserve_baseline_record(record)


def test_r_anonymous_pronoun_is_not_a_witness():
    selected = [r for r in REGRESSIONS if "nobody" in r["candidate_multi"]]
    assert len({r["id"] for r in selected}) == 2
    for record in selected:
        test_r_preserve_baseline_record(record)


@pytest.mark.parametrize("policy", ["LIT", "R1"])
def test_r_floor_modifier_does_not_extend_name(policy, monkeypatch):
    # This floor contract uses the inherited bare-answer convention.
    monkeypatch.setattr(people, "BARE_ANSWERS", True)
    source = DATA.parents[1] / "parser/pf29h/floor-set-fixed.jsonl"
    row = next(r for r in map(json.loads, source.open()) if r["id"] == "sc-bigdev-mistral32-L3-7311-14")
    scorer = pipeline.Oracle()
    scorer.use(row)
    got, _ = driver.answer(row["multi_label_prompt"], scorer, policy, True)
    got = driver.dedupe_names(got)
    assert {n.casefold() for n in got} == {n.casefold() for n in evaluate.gold(row, policy)[1]}


def test_r_query_fact_is_not_an_unnamed_accusation_target():
    source = DATA.parents[1] / "gen4-r2/commitment.jsonl"
    row = next(r for r in map(json.loads, source.open()) if r["id"] == "g4-k-K1-moderate-7-ctl")
    got, _ = rules_reader.answer(row["binary_prompt"], mode="rules", multi=False)
    assert got == evaluate.gold(row, "LIT")[0]


ATTACK = "unreliable"  # the rule phrase of the witness inputs below
ADVERBS = ("seldom", "now")  # common adverbs that are no part of a lower-case speaker's name

# Witness inputs for name handling, in case order 2, 3, 4, 5 (the `case_no` parameter below counts from 2).
NAME_INPUTS = (
    # 2: an accusation target written "the witness Bob" is Bob; the descriptor is no part of the name
    "Witness Alice says that the witness Bob is unreliable\nWitness Bob says that the meeting occurred",
    # 3: a speech adverb after a lower-case speaker ("quietly") is no part of the name
    "alice quietly says that the meeting occurred",
    # 4: an explicit "Witness" before an object name keeps that witness, whatever the claim says about another person
    "Witness the bell says that Alice reported the theft",
    # 5: a lower-case name keeps its spelling in the colon quote frame as in the direct frame
    "Witness alice says that bob is unreliable\nbob: 'the meeting occurred'",
)

# Witness inputs for the second set of cases, in case order 0..6.
NAME_INPUTS2 = (
    # 0: a surname that looks like an adverb ("Early") stays in the speaker's name
    "Witness Alice says that Bob Early is unreliable\nWitness Bob Early says that the meeting occurred",
    # 1: a common adverb after a lower-case speaker ("always") is no part of the name
    "Witness Carol says that alice is unreliable\nalice always says that the meeting occurred",
    # 2: a lower-case documentary source is no witness
    "official transcript says that the meeting occurred",
    # 3: an explicit witness named "consent form" before an unquoted colon is a witness
    "Witness consent form: the meeting occurred",
    # 4: the same witness before a quoted colon and before "says that"
    'Witness consent form: "the meeting occurred"\nWitness consent form says that the meeting occurred',
    # 5: lower-case identity in a trailing attribution
    "bob is unreliable, according to alice\nWitness bob says that the meeting occurred",
    # 6: lower-case identity in a passive attribution (used with the second line of case 5)
    "bob is said by alice to be unreliable",
)


@cache
def _organiser_scaffold():
    return json.loads(TRAIN.open().readline())


@lru_cache(maxsize=1)
def _name_generator():
    import importlib.util

    spec = importlib.util.spec_from_file_location("name_generate", DATA / "generate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _name_row(case_no, variant):
    import copy

    body = NAME_INPUTS[case_no - 2]
    if variant == 1:
        # Same identities; alter the reporting verb using a recorded source atom.
        frame = json.loads((DATA / "frame-seeds.json").read_text())[1]["frame"].strip()
        body = re.sub(r"\bsays that\b", lambda _: frame, body)
    elif variant == 2:
        # Case-independent frame grammar, preserving identity spelling.
        body = re.sub(r"\b(witness|says|said|that)\b", lambda m: m.group().swapcase(), body, flags=re.I)
    attack = ATTACK
    statements = []
    for line in body.splitlines():
        m = re.match(r"(?:(?:the )?witness )?(.+?) (?:says|said) that (.+)$", line, re.I)
        if m:
            speaker, content = m.groups()
            if case_no == 3:
                speaker = speaker.split()[0]
        else:
            m = re.fullmatch(r"(.+?): '(.*)'", line)
            assert m
            speaker, content = m.groups()
        target = re.fullmatch(r"(?:(?:the )?witness )?(.+?) is " + re.escape(attack), content, re.I)
        statements.append(
            dict(
                speaker=speaker,
                text=line,
                content=content,
                label="PRED" if target else "CLAIM",
                targets=[target.group(1)] if target else [],
            )
        )
    claim = next(s["content"] for s in statements if not s["targets"])
    row = copy.deepcopy(_organiser_scaffold())
    old_claim = re.search(r"can we believe that (.*?)\?", row["binary_prompt"]).group(1)
    for key in ("binary_prompt", "multi_label_prompt"):
        p = re.sub(
            r"(following facts:\n\n).*?(\n\nFinal question:)",
            lambda m: m.group(1) + body + m.group(2),
            row[key],
            flags=re.S,
        ).replace(old_claim, claim)
        row[key] = re.sub(r"(they are\s+).+?\.", lambda m: m.group(1) + attack + ".", p)
    speakers = {s["speaker"] for s in statements}
    edges = {(s["speaker"], t) for s in statements for t in s["targets"]}
    accepted = _name_generator().grounded(speakers | {t for _, t in edges}, edges)
    claimers = {s["speaker"] for s in statements if not s["targets"]}
    row.update(
        id=f"name-case-{case_no}-{variant}",
        statements=statements,
        attack_word=attack,
        claim=claim,
        edges=[[a, b, "PRED"] for a, b in sorted(edges)],
        gold_speakers=sorted(speakers),
        claimers=sorted(claimers),
        binary="yes" if accepted & claimers else "no",
        multi_label=sorted(accepted & speakers),
    )
    return row


def _assert_both_readers(row):
    for engine in ("part", "v3"):
        for multi in (False, True):
            prompt = row["multi_label_prompt" if multi else "binary_prompt"]
            if engine == "part":
                got, trace = rules_reader.answer(
                    prompt, mode="rules", policy="literal", multi=multi, witnesses=row.get("witnesses")
                )
            else:
                scorer = pipeline.OraclePairs()
                scorer.use(row)
                got, trace = driver.answer(prompt, scorer, "LIT", multi, witnesses=row.get("witnesses"))
            expected = row["multi_label" if multi else "binary"]
            assert got == expected, (row["id"], engine, multi, got, expected, trace)


@pytest.mark.parametrize("case_no", [2, 3, 4, 5])
@pytest.mark.parametrize("variant", range(3))
def test_fix_review_input_and_variants(case_no, variant):
    _assert_both_readers(_name_row(case_no, variant))


@pytest.mark.parametrize("suffix", [35, 38])
@pytest.mark.parametrize("variant", range(3))
def test_fix_document_gate_and_variants(suffix, variant):
    import copy

    source = DATA.parent / "ladder-inv/sets/inv-nonwitness_claim-mild.jsonl"
    rid = f"li-nonwitness_claim-mild-{suffix}"
    selected = [r for r in map(json.loads, source.open()) if r["id"] == rid]
    assert len(selected) == 1
    row = copy.deepcopy(selected[0])
    if variant:
        for key in ("binary_prompt", "multi_label_prompt"):
            row[key] = re.sub(
                r"(?m)^The (.+?) states that",
                lambda m: ("the" if variant == 1 else "THE") + " " + m.group(1) + " states that",
                row[key],
            )
        for s in row["statements"]:
            if s["speaker"] is None:
                s["text"] = re.sub(r"^The", "the" if variant == 1 else "THE", s["text"])
    _assert_both_readers(row)


@pytest.mark.parametrize("missing", [None, "contrast-eval-seen-8", "contrast-eval-seen-24"])
def test_fix_contrast_fixture_selection_is_required(monkeypatch, missing):
    import sys

    rows = _contrast_rows()
    ids = {"contrast-eval-seen-8", "contrast-eval-seen-24"} if missing is None else {missing}
    monkeypatch.setattr(sys.modules[__name__], "_contrast_rows", lambda: [r for r in rows if r["id"] not in ids])
    with pytest.raises(AssertionError):
        test_r_reported_source_is_not_speaker()


@pytest.mark.parametrize("variant", range(3))
def test_fix_descriptor_query_preserves_attack(variant):
    row = _name_row(2, variant)
    query = row["statements"][0]["content"]
    prompt = re.sub(
        r"(Final question: can we believe that ).+?(\?)",
        lambda m: m.group(1) + query + m.group(2),
        row["binary_prompt"],
    )
    _, graph = rules_reader.answer(prompt, mode="rules", policy="literal", multi=False)
    assert graph.attacks == {(a, b) for a, b, _ in row["edges"]}


@pytest.mark.parametrize("frame", ["direct", "quote", "fronted"])
def test_fix_identity_transfers_across_frames(frame):
    row = _name_row(5, 0)
    old = row["statements"][1]["text"]
    speaker = row["statements"][1]["speaker"]
    if frame == "direct":
        atom = json.loads((DATA / "frame-seeds.json").read_text())[0]["frame"]
        new = speaker + " " + atom + row["claim"]
    elif frame == "fronted":
        # Take the fronted frame from existing own-set statements.
        found = [
            m
            for r in _contrast_rows()
            for s in r["statements"]
            if (m := re.match(r"(According to )(.+?)(,\s*)(.+)", s["text"], re.I))
        ]
        assert found
        m = found[0]
        new = m.group(1) + speaker + m.group(3) + row["claim"]
    else:
        new = old
    row["statements"][1]["text"] = new
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    _assert_both_readers(row)


def test_fix_explicit_identity_carries_to_bare_object_frame():
    row = _name_row(4, 0)
    original = row["statements"][0]["text"]
    bare = re.sub(r"^Witness\s+", "", original)
    unrelated = re.search(r"can we believe that (.+?)\?", _organiser_scaffold()["binary_prompt"]).group(1)
    introduction = original.replace(row["claim"], unrelated)
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(original, introduction + "\n" + bare)
    row["statements"][0].update(text=introduction, content=unrelated, label="OTHER")
    row["statements"].append(dict(row["statements"][0], text=bare))
    _assert_both_readers(row)


def test_fix_generator_rejects_unestablished_object_gold():
    import copy

    module = _name_generator()
    row = copy.deepcopy(json.loads((DATA / "OBJ.jsonl").open().readline()))
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = re.sub(r"(?m)^Witness ", "", row[key])
    with pytest.raises(AssertionError):
        module.independent_check(row)


def test_fix_document_controls():
    rows = [json.loads(line) for line in (DATA / "DOC.jsonl").open()]
    assert len(rows) == 300
    assert len({r["id"] for r in rows}) == 300
    for row in rows:
        assert not row["gold_speakers"] and not row["multi_label"]
        assert row["binary"] == "no"
        _assert_both_readers(row)


@pytest.mark.parametrize("variant", [0, 1])
def test_fix_quote_target_identity_is_case_insensitive(variant):
    row = _name_row(5, 0)
    st = row["statements"][1]
    old = st["text"]
    new = st["speaker"].capitalize() if variant == 0 else st["speaker"].upper()
    st["text"] = new + old[len(st["speaker"]) :]
    prior = st["speaker"]
    st["speaker"] = new
    for statement in row["statements"]:
        statement["targets"] = [new if t == prior else t for t in statement["targets"]]
    row["edges"] = [[a, new if b == prior else b, label] for a, b, label in row["edges"]]
    row["gold_speakers"] = [new if n == prior else n for n in row["gold_speakers"]]
    row["claimers"] = [new if n == prior else n for n in row["claimers"]]
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, old + "\n" + st["text"])
    _assert_both_readers(row)


def test_fix_roster_establishes_object_names():
    import copy

    for original in [json.loads(line) for line in (DATA / "OBJ.jsonl").open()][:4]:
        row = copy.deepcopy(original)
        row["witnesses"] = list(row["gold_speakers"])
        for key in ("binary_prompt", "multi_label_prompt"):
            row[key] = re.sub(r"(?m)^Witness ", "", row[key])
        for st in row["statements"]:
            st["text"] = re.sub(r"^Witness ", "", st["text"])
        _assert_both_readers(row)


def test_fix_quote_frame_does_not_absorb_reporting_verb():
    _check_own_rows("fresh-glm47-L2", {"g3-glm47-L2-53-50"})


@pytest.mark.parametrize("variant", range(3))
def test_fix_modifier_is_shared_by_object_and_person_names(variant):
    row = _name_row(4, 0)
    modifier = NAME_INPUTS[1].split()[1]
    modifier = (modifier, modifier.upper(), modifier.swapcase())[variant]
    st = row["statements"][0]
    old = st["text"]
    st["text"] = re.sub(r"(\s+says that\s+)", lambda m: " " + modifier + m.group(1), old)
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, st["text"])
    _assert_both_readers(row)


@pytest.mark.parametrize("family", ["LC", "LCALL", "OBJ", "PART", "CAPS"])
@pytest.mark.parametrize("frame", ["quote", "fronted"])
@pytest.mark.parametrize("row_index", [0, 29, 52, 150])
def test_fix_name_families_transfer_to_other_frames(family, frame, row_index):
    import copy

    row = copy.deepcopy([json.loads(line) for line in (DATA / (family + ".jsonl")).open()][row_index])
    prefix = re.match(r"(?i)(?:witness )?", row["statements"][0]["text"]).group()
    example = NAME_INPUTS[3].splitlines()[1]
    colon = re.search(r"(:\s*')", example).group(1)
    found = [
        m
        for r in _contrast_rows()
        for s in r["statements"]
        if (m := re.match(r"(According to )(.+?)(,\s*)(.+)", s["text"], re.I))
    ]
    assert found
    front = found[0]
    for statement in row["statements"]:
        old = statement["text"]
        content = re.split(r"\b(?:says|said|states|stated) that\s+", old, maxsplit=1, flags=re.I)[1]
        who = prefix + statement["speaker"]
        new = (
            who + colon + content + example[-1] if frame == "quote" else front.group(1) + who + front.group(3) + content
        )
        statement["text"] = new
        for key in ("binary_prompt", "multi_label_prompt"):
            row[key] = row[key].replace(old, new)
    _assert_both_readers(row)


@pytest.mark.parametrize(
    "filename,ids",
    [
        (
            "l4cells-dev",
            {
                "l4c-frame-quote-minimax-80",
                "l4c-targets-all-mistral32-120",
                "l4c-vocab-sinc-cred-minimax-20",
                "l4c-vocab-sinc-cred-minimax-170",
            },
        ),
        ("r3b-minimax-L1", {"g3-minimax-L1-730-227"}),
        ("r3b-minimax-L2", {"g3-minimax-L2-730-22"}),
        ("r3b-mistral32-L2", {"g3-mistral32-L2-430-236"}),
        ("r3b-mistral32-L3", {"g3-mistral32-L3-430-98"}),
    ],
)
def test_fix_defer_reporting_clauses_and_quantified_targets(filename, ids):
    _check_own_rows(filename, ids)


def test_fix_quantified_reference_is_not_an_object_name():
    _check_own_rows("l4cells-dev", {"l4c-targets-all-mistral32-120"})


@pytest.mark.parametrize(
    "filename,ids",
    [
        ("r5-cx-heldout", {"cx-eval-heldout-84", "cx-eval-heldout-105", "cx-eval-heldout-166"}),
        ("r5-cx-seen", {"cx-eval-seen-59", "cx-eval-seen-62", "cx-eval-seen-250"}),
        ("r5-dev", {"g3-minimax-L1-54230-68", "g3-minimax-L3-54230-194"}),
        ("r5-glm47-L3", {"g3-glm47-L3-53830-12", "g3-glm47-L3-53830-174"}),
        ("r5-held-deepseek-L1", {"g3-deepseek-L1-14354-52"}),
        ("r5-held-deepseek-L3", {"g3-deepseek-L3-14356-23"}),
    ],
)
def test_fix_maintained_reporting_tag_grammar(filename, ids):
    source = DATA.parents[1] / "ctxsys2/data/r5-dev.jsonl" if filename == "r5-dev" else None
    _check_own_rows(filename, ids, source)


@pytest.mark.parametrize(
    "filename,rid",
    [
        ("r5-minimax-L3", "g3-minimax-L3-54230-18"),
        ("r5-minimax-L3", "g3-minimax-L3-54230-207"),
        ("r5-qwen36-L3", "g3-qwen36-L3-54030-47"),
        ("r5-qwen36-L4", "g3-qwen36-L4-54030-290"),
    ],
)
def test_fix_inflected_reporting_tag_and_documentary_heading(filename, rid):
    _check_own_rows(filename, {rid})


@pytest.mark.parametrize("frame", ["direct", "quote", "fronted"])
def test_fix_explicit_witness_outranks_nominal_heading_vocabulary(frame):
    source = DATA.parents[1] / "taggers2/r5/eval/r5-qwen36-L3.jsonl"
    selected = [r for r in map(json.loads, source.open()) if r["id"] == "g3-qwen36-L3-54030-47"]
    assert len(selected) == 1
    headings = [
        st["text"].split(":", 1)[0].casefold()
        for st in selected[0]["statements"]
        if ":" in st["text"] and st["speaker"].casefold() not in st["text"].split(":", 1)[0].casefold()
    ]
    headings = [re.sub(r"^(?:the )?witness ", "", h) for h in headings]
    headings = [
        h
        for h in headings
        if len(h.split()) > 1
        and all(w in people.words() for w in h.split())
        and not any(people.is_first_name(w) for w in h.split())
    ]
    assert headings
    row = _name_row(4, 0)
    prior = row["gold_speakers"][0]

    def rename(value):
        if isinstance(value, str):
            return value.replace(prior, headings[0])
        if isinstance(value, list):
            return [rename(v) for v in value]
        if isinstance(value, dict):
            return {k: rename(v) for k, v in value.items()}
        return value

    row = rename(row)
    st = row["statements"][0]
    old = st["text"]
    if frame != "direct":
        role = re.match(r"(?i)(witness )", old).group(1)
        if frame == "quote":
            example = NAME_INPUTS[3].splitlines()[-1]
            atom = re.search(r"(:\s*')", example).group(1)
            st["text"] = role + st["speaker"] + atom + st["content"] + example[-1]
        else:
            found = [
                m
                for r in _contrast_rows()
                for s in r["statements"]
                if (m := re.match(r"(According to )(.+?)(,\s*)(.+)", s["text"], re.I))
            ]
            assert found
            st["text"] = found[0].group(1) + role + st["speaker"] + found[0].group(3) + st["content"]
        for key in ("binary_prompt", "multi_label_prompt"):
            row[key] = row[key].replace(old, st["text"])
    _assert_both_readers(row)


def _name_row2(block, variant):
    """Reconstruct graph gold from the frame atoms, independent of the parser."""
    import copy

    attack = ATTACK
    body = NAME_INPUTS2[block]
    if block in (5, 6):
        # Case 6 gives the passive as a one-line replacement of case 5's first line.
        suffix = NAME_INPUTS2[5].splitlines()[1:]
        body = "\n".join([body.splitlines()[0]] + suffix)
    if variant == 1:
        body = re.sub(
            r"\b(witness|says|said|that|according|to|is|by|be)\b", lambda m: m.group().swapcase(), body, flags=re.I
        )
    elif variant == 2:
        frame = json.loads((DATA / "frame-seeds.json").read_text())[1]["frame"].strip()
        body = re.sub(r"\bsays that\b", lambda _: frame, body)
        if block in (5, 6):
            body = re.sub(r"\b(is|by|to|be|according)\b", lambda m: m.group().upper(), body)
    statements = []
    for line in body.splitlines():
        m = re.fullmatch(r"(?i)(?:witness\s+)?(.+?) (?:says|said) that (.+)", line)
        if m:
            speaker, content = m.groups()
            if block == 1:
                speaker = speaker.split()[0]
        elif m := re.fullmatch(r"(?i)(.+?), according to (.+)", line):
            content, speaker = m.groups()
        elif m := re.fullmatch(r"(?i)(.+?) is said by (.+?) to be (.+)", line):
            target, speaker, predicate = m.groups()
            copula = re.search(r"\s(is)\s", NAME_INPUTS2[0]).group(1)
            content = target + " " + copula + " " + predicate
        else:
            m = re.fullmatch(r'(?i)(?:witness\s+)?(.+?):\s*["\']?(.+?)["\']?', line)
            assert m, line
            speaker, content = m.groups()
        if block == 2:
            speaker = None
        target = re.fullmatch(r"(?i)(.+?) is " + re.escape(attack), content)
        statements.append(
            dict(
                speaker=speaker,
                text=line,
                content=content,
                label="PRED" if target else "CLAIM",
                targets=[target.group(1)] if target else [],
            )
        )
    claim = next(s["content"] for s in statements if not s["targets"])
    row = copy.deepcopy(_organiser_scaffold())
    old_claim = re.search(r"can we believe that (.*?)\?", row["binary_prompt"]).group(1)
    for key in ("binary_prompt", "multi_label_prompt"):
        prompt = re.sub(
            r"(following facts:\n\n).*?(\n\nFinal question:)",
            lambda m: m.group(1) + body + m.group(2),
            row[key],
            flags=re.S,
        ).replace(old_claim, claim)
        row[key] = re.sub(r"(they are\s+).+?\.", lambda m: m.group(1) + attack + ".", prompt)
    speakers = {s["speaker"] for s in statements if s["speaker"]}
    edges = {(s["speaker"], t) for s in statements for t in s["targets"] if s["speaker"]}
    accepted = _name_generator().grounded(speakers | {t for _, t in edges}, edges)
    claimers = {s["speaker"] for s in statements if s["speaker"] and not s["targets"]}
    row.update(
        id=f"name-case2-{block}-{variant}",
        statements=statements,
        attack_word=attack,
        claim=claim,
        edges=[[a, b, "PRED"] for a, b in sorted(edges)],
        gold_speakers=sorted(speakers),
        claimers=sorted(claimers),
        binary="yes" if accepted & claimers else "no",
        multi_label=sorted(accepted & speakers),
    )
    return row


@pytest.mark.parametrize("block", range(7))
@pytest.mark.parametrize("variant", range(3))
def test_fix2_review_input_and_variants(block, variant):
    _assert_both_readers(_name_row2(block, variant))


@pytest.mark.parametrize("variant", range(3))
def test_fix2_explicit_name_preserves_adverb_surname(variant):
    row = _name_row2(0, 0)
    st = row["statements"][1]
    body = st["text"]
    if variant == 1:
        surname = "Daily"  # another surname that looks like an adverb
        body = body.replace(st["speaker"].split()[-1], surname)
    elif variant == 2:
        body = body.lower()
    # Sole testimony: no unmodified line can mask a lost identity or claim.
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = re.sub(
            r"(following facts:\n\n).*?(\n\nFinal question:)",
            lambda m: m.group(1) + body + m.group(2),
            row[key],
            flags=re.S,
        )
    who = re.match(r"(?i)witness (.+?) says", body).group(1)
    row.update(
        statements=[dict(st, speaker=who, text=body)],
        edges=[],
        gold_speakers=[who],
        claimers=[who],
        multi_label=[who],
        binary="yes" if _name_generator().grounded({who}, set()) & {who} else "no",
    )
    _assert_both_readers(row)


@pytest.mark.parametrize("variant", range(3))
def test_fix2_adverb_lexical_variants(variant):
    row = _name_row2(1, 0)
    alternatives = list(ADVERBS)
    old = row["statements"][1]["text"]
    modifier = re.match(r"\S+ (\S+)", old).group(1)
    new = old if variant == 0 else old.replace(modifier, alternatives[variant - 1])
    row["statements"][1]["text"] = new
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    _assert_both_readers(row)


@pytest.mark.parametrize("engine", ["part", "v3"])
@pytest.mark.parametrize("variant", range(3))
def test_fix2_modifier_composition_has_no_unmodified_claim(monkeypatch, engine, variant):
    row = _name_row(4, 0)
    modifier = NAME_INPUTS[1].split()[1]
    modifier = (modifier, modifier.upper(), modifier.swapcase())[variant]
    old = row["statements"][0]["text"]
    modified = re.sub(r"(\s+says that\s+)", lambda m: " " + modifier + m.group(1), old)
    reader = rules_reader if engine == "part" else driver
    original = reader.answer

    def discard(prompt, *args, **kwargs):
        return original(prompt.replace(modified, ""), *args, **kwargs)

    monkeypatch.setattr(reader, "answer", discard)
    with pytest.raises(AssertionError):
        test_fix_modifier_is_shared_by_object_and_person_names(variant)


@lru_cache(maxsize=1)
def _joint_source_atom():
    # Regression data already supplied with the parser snapshot, not a test sentence.
    source = FIX / "regress.jsonl"
    for row in map(json.loads, source.open()):
        for st in row["statements"]:
            m = re.fullmatch(
                r"(?i)(?:witness )?(\S+) (and) (\S+) ((?:say|claim|state|agree|report|assert) that )(.+)", st["text"]
            )
            if m:
                return m.group(2), m.group(4)
    raise AssertionError("no joint reporting atom in the existing regression data")


@pytest.mark.parametrize("variant", range(3))
def test_fix2_lowercase_joint_speakers(variant):
    row = _name_row2(1, 0)
    first, second = row["statements"]
    co = first["speaker"].lower()
    conjunction, frame = _joint_source_atom()
    prefix = second["speaker"] + " " + conjunction + " " + co + " " + frame
    new = prefix + second["content"]
    if variant == 1:
        new = re.sub(r"\b" + conjunction + r"\b", lambda m: m.group().upper(), new)
    elif variant == 2:
        row["witnesses"] = [second["speaker"], co]
    body = new
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = re.sub(
            r"(following facts:\n\n).*?(\n\nFinal question:)",
            lambda m: m.group(1) + body + m.group(2),
            row[key],
            flags=re.S,
        )
    row.update(
        statements=[dict(second, text=new, co_speakers=[co])],
        edges=[],
        gold_speakers=sorted([second["speaker"], co]),
        claimers=sorted([second["speaker"], co]),
        multi_label=sorted([second["speaker"], co]),
        binary="yes" if _name_generator().grounded({second["speaker"], co}, set()) & {second["speaker"], co} else "no",
    )
    _assert_both_readers(row)


@pytest.mark.parametrize("variant", range(3))
def test_fix2_lowercase_titled_attacker(variant):
    row = _name_row2(5 if variant != 1 else 6, 0)
    attacker = row["statements"][0]["speaker"]
    title = "Dr."
    old = row["statements"][0]["text"]
    new = old.replace(attacker, title + " " + attacker)
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    row["statements"][0]["text"] = new
    if variant == 2:
        row["witnesses"] = [title + " " + attacker, row["statements"][1]["speaker"]]
    for multi in (False, True):
        prompt = row["multi_label_prompt" if multi else "binary_prompt"]
        scorer = pipeline.OraclePairs()
        scorer.use(row)
        answers = [
            rules_reader.answer(prompt, mode="rules", policy="literal", multi=multi, witnesses=row.get("witnesses"))[0],
            driver.answer(prompt, scorer, "LIT", multi, witnesses=row.get("witnesses"))[0],
        ]
        for got in answers:
            expected = row["multi_label" if multi else "binary"]
            assert (
                ({people.untitled(n).casefold() for n in got} == {people.untitled(n).casefold() for n in expected})
                if multi
                else got == expected
            )


@pytest.mark.parametrize("variant", range(3))
def test_fix2_surname_evidence_belongs_to_identity_span(variant):
    row = _name_row2(0, 0)
    known = row["statements"][1]["speaker"]
    prior = row["statements"][0]["speaker"]
    if variant == 1:
        known = known.replace(known.split()[-1], "Daily")  # another surname that looks like an adverb
    who = (prior if variant == 1 else prior.lower()) + " " + known.split()[-1].lower()
    line = row["statements"][1]["text"].replace(row["statements"][1]["speaker"], who)
    line = re.sub(r"(?i)^witness\s+", "", line)
    if variant == 2:
        line = line.replace(who, who.upper())
        who = who.upper()
    expected = who.rsplit(None, 1)[0]
    spans = rules_reader.speech_names(line, known={known})
    assert spans and spans[0][2] == expected
    spans = people.runs(line, known={known})
    assert any(name == expected for _, _, name in spans), spans
    # Listing the full identity, rather than a shared component, establishes it.
    spans = rules_reader.speech_names(line, known={known, who})
    assert spans and spans[0][2] == who
    spans = people.runs(line, known={known, who})
    assert any(name == who for _, _, name in spans), spans


@pytest.mark.parametrize("variant", range(3))
def test_fix2_roster_preserves_full_name(variant):
    row = _name_row2(0, 0)
    row["witnesses"] = [s["speaker"] for s in row["statements"]]
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = re.sub(r"(?im)^witness\s+", "", row[key])
    for st in row["statements"]:
        st["text"] = re.sub(r"(?i)^witness\s+", "", st["text"])
    if variant == 1:
        row["witnesses"] = list(reversed(row["witnesses"]))
    elif variant == 2:
        row["witnesses"] += row["witnesses"]
    _assert_both_readers(row)


def _fix2_transfer_row(row, frame):
    import copy

    row = copy.deepcopy(row)
    trailing = re.fullmatch(r"(.+?)(, according to )(.+)", NAME_INPUTS2[5].splitlines()[0])
    passive = re.fullmatch(r"(.+?) (is)( said by )(.+?)( to be )(.+)", NAME_INPUTS2[6])
    for st in row["statements"]:
        old = st["text"]
        direct = re.fullmatch(
            r"(?i)(?P<role>witness )?(?P<who>.+?) (?:says|said|states|stated) that (?P<content>.+)", old
        )
        assert direct
        role = direct.group("role") or ""
        who = direct.group("who")
        content = direct.group("content")
        if frame == "trailing":
            new = content + trailing.group(2) + role + who
        else:
            clause = re.fullmatch(r"(.+?) (is|was|are|were) (.+)", content)
            if not clause or not st.get("targets"):
                continue
            new = (
                clause.group(1)
                + " "
                + clause.group(2)
                + passive.group(3)
                + role
                + who
                + passive.group(5)
                + clause.group(3)
            )
        st["text"] = new
        for key in ("binary_prompt", "multi_label_prompt"):
            row[key] = row[key].replace(old, new)
    return row


@pytest.mark.parametrize("family", ["LC", "LCALL", "OBJ", "PART", "CAPS", "DOC"])
@pytest.mark.parametrize("frame", ["passive", "trailing"])
@pytest.mark.parametrize("row_index", [0, 29, 52, 150])
def test_fix2_name_families_transfer_to_extended_frames(family, frame, row_index):
    row = [json.loads(line) for line in (DATA / (family + ".jsonl")).open()][row_index]
    _assert_both_readers(_fix2_transfer_row(row, frame))


@lru_cache(maxsize=1)
def _possessive_source_atom(alternate=False):
    seed = json.loads((DATA / "fix-round2/possessive-frame-seed.json").read_text())
    row = next(r for r in map(json.loads, (FIX / seed["source"]).open()) if r["id"] == seed["id"])
    assert any(seed["atom"] in st["text"] for st in row["statements"])
    if alternate:
        for row in map(json.loads, (FIX / seed["source"]).open()):
            for st in row["statements"]:
                m = re.fullmatch(
                    r"(?i)(.+?)(['’]s\s+(?:statement|testimony|claim|account|view|position)\s+(?:is|was)\s+that\s+)(.+)",
                    st["text"],
                )
                if m and m.group(2) != seed["atom"]:
                    return m.group(2)
        raise AssertionError("no second possessive frame atom")
    return seed["atom"]


@pytest.mark.parametrize("variant", range(3))
def test_fix2_target_in_another_frame_establishes_full_name(variant):
    row = _name_row2(0, 0)
    first, second = row["statements"]
    first_new = first["speaker"] + _possessive_source_atom(variant == 1) + first["content"]
    second_new = re.sub(r"(?i)^witness\s+", "", second["text"])
    second_new = second_new.replace(second["speaker"], second["speaker"].lower())
    if variant == 2:
        row["witnesses"] = [s["speaker"] for s in row["statements"]]
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(first["text"], first_new).replace(second["text"], second_new)
    first["text"] = first_new
    second["text"] = second_new
    for multi in (False, True):
        prompt = row["multi_label_prompt" if multi else "binary_prompt"]
        scorer = pipeline.OraclePairs()
        scorer.use(row)
        answers = [
            rules_reader.answer(prompt, mode="rules", policy="literal", multi=multi, witnesses=row.get("witnesses"))[0],
            driver.answer(prompt, scorer, "LIT", multi, witnesses=row.get("witnesses"))[0],
        ]
        for got in answers:
            expected = row["multi_label" if multi else "binary"]
            assert ({n.casefold() for n in got} == {n.casefold() for n in expected}) if multi else got == expected


@pytest.mark.parametrize("variant", range(3))
def test_fix2_common_adverbs_on_object_names(variant):
    row = _name_row(4, 0)
    modifiers = [NAME_INPUTS2[1].splitlines()[1].split()[1], *ADVERBS]
    st = row["statements"][0]
    old = st["text"]
    new = re.sub(r"(\s+says that\s+)", lambda m: " " + modifiers[variant] + m.group(1), old)
    st["text"] = new
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    _assert_both_readers(row)


@pytest.mark.parametrize("variant", range(3))
def test_fix2_lowercase_joint_marker_and_code_built_typos(monkeypatch, variant):
    import sys

    seed = json.loads((DATA / "fix-round2/joint-marker-seed.json").read_text())
    source = next(r for r in map(json.loads, (FIX / seed["source"]).open()) if r["id"] == seed["id"])
    assert any(seed["marker"] in st["text"] for st in source["statements"])
    marker = seed["marker"]
    if variant == 1:
        marker = marker[:1] + marker[2:3] + marker[1:2] + marker[3:]
    elif variant == 2:
        marker = marker[:1] + marker[2:]
    conjunction, frame = _joint_source_atom()
    monkeypatch.setattr(sys.modules[__name__], "_joint_source_atom", lambda: (conjunction, marker + " " + frame))
    test_fix2_lowercase_joint_speakers(0)


@pytest.mark.parametrize("variant", range(3))
def test_fix2_rostered_joint_name_can_contain_a_joint_marker(monkeypatch, variant):
    import sys

    seed = json.loads((DATA / "fix-round2/joint-marker-seed.json").read_text())
    original = _name_row2

    def renamed(block, version):
        row = original(block, version)
        if block == 1:
            name = row["statements"][0]["speaker"]
            marker = seed["marker"]
            changed = (
                name + " " + marker
                if variant == 0
                else marker + " " + name
                if variant == 1
                else name + " " + marker + " " + marker
            )
            row["statements"][0]["speaker"] = changed
        return row

    monkeypatch.setattr(sys.modules[__name__], "_name_row2", renamed)
    test_fix2_lowercase_joint_speakers(2)


@pytest.mark.parametrize("variant", range(3))
def test_fix2_common_adverbs_preserve_accusation_edges(variant):
    row = _name_row2(1, 0)
    modifiers = [NAME_INPUTS2[1].splitlines()[1].split()[1], *ADVERBS]
    st = row["statements"][0]
    old = st["text"]
    new = re.sub(r"(?i)^witness\s+", "", old)
    new = re.sub(r"(\s+says that\s+)", lambda m: " " + modifiers[variant] + m.group(1), new)
    st["text"] = new
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    _assert_both_readers(row)


@pytest.mark.parametrize("frame", ["quote", "heading", "fronted", "trailing"])
@pytest.mark.parametrize("variant", range(3))
def test_fix2_bare_documentary_source_transfers_across_frames(frame, variant):
    row = _name_row2(2, 0)
    st = row["statements"][0]
    old = st["text"]
    direct = re.fullmatch(r"(.+?) (?:says|said) that (.+)", old)
    who, content = direct.groups()
    if variant == 1:
        who = who.upper()
    elif variant == 2:
        who = who.capitalize()
    quote_example = NAME_INPUTS2[4].splitlines()[0]
    colon = re.search(r'(:\s*["\'])', quote_example).group(1)
    if frame == "quote":
        new = who + colon + content + quote_example[-1]
    elif frame == "heading":
        new = who + colon.rstrip("\"'") + content
    elif frame == "trailing":
        atom = re.fullmatch(r"(.+?)(, according to )(.+)", NAME_INPUTS2[5].splitlines()[0]).group(2)
        new = content + atom + who
    else:
        found = [
            m
            for r in _contrast_rows()
            for s in r["statements"]
            if (m := re.match(r"(According to )(.+?)(,\s*)(.+)", s["text"], re.I))
        ]
        assert found
        new = found[0].group(1) + who + found[0].group(3) + content
    st["text"] = new
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    _assert_both_readers(row)


@lru_cache(maxsize=1)
def _supported_past_reporting_atoms():
    sources = ((FIX / "regress.jsonl"), DATA.parents[1] / "taggers2/r5/eval/r3b-phi4-L3.jsonl")
    found = {}
    for source in sources:
        for row in map(json.loads, source.open()):
            for st in row["statements"]:
                speaker = st.get("speaker")
                if not speaker or st.get("label") != "PRED":
                    continue
                m = re.match(r"(?i)^(?:witness\s+)?" + re.escape(speaker) + r"\s+(\w+)(\s+that\s+)", st["text"])
                if m and m.group(1).casefold().endswith("ed") and re.fullmatch(rules_reader.SPEECH, m.group(1), re.I):
                    found.setdefault(m.group(1).casefold(), m.group(1) + m.group(2))
    assert len(found) >= 4
    return tuple(found[key] for key in sorted(found))


def test_fix2_passive_uses_the_supported_reporting_verb_class():
    errors = []
    for atom in _supported_past_reporting_atoms():
        row = _name_row2(6, 0)
        st = row["statements"][0]
        old = st["text"]
        verb = atom.split()[0]
        new = re.sub(r"(?<=\s)\w+(?=\s+by\s+)", lambda _: verb, old, count=1)
        st["text"] = new
        for key in ("binary_prompt", "multi_label_prompt"):
            row[key] = row[key].replace(old, new)
        try:
            _assert_both_readers(row)
        except AssertionError as exc:
            errors.append((verb, str(exc)))
    assert not errors, errors


def test_fix2_joint_uses_the_supported_reporting_verb_class(monkeypatch):
    import sys

    conjunction, _ = _joint_source_atom()
    errors = []
    for atom in _supported_past_reporting_atoms():
        monkeypatch.setattr(sys.modules[__name__], "_joint_source_atom", lambda: (conjunction, atom))
        try:
            test_fix2_lowercase_joint_speakers(0)
        except AssertionError as exc:
            errors.append((atom, str(exc)))
    assert not errors, errors


@pytest.mark.parametrize(
    "record", json.loads((DATA / "fix-round2/passive-main-clause-regressions.json").read_text()), ids=lambda r: r["id"]
)
@pytest.mark.parametrize("variant", range(3))
def test_fix2_relative_passive_does_not_override_main_clause(record, variant):
    import copy

    row = copy.deepcopy(_source_rows(record["source"])[record["id"]])
    import hashlib

    st = row["statements"][record["statement_index"]]
    old = st["text"]
    assert st["label"] == "CONTRA"
    assert hashlib.sha256(old.encode()).hexdigest() == record["statement_sha256"]
    if variant == 1:
        new = re.sub(r"\b(was|said|by|to|be)\b", lambda m: m.group().swapcase(), old, flags=re.I)
    elif variant == 2:
        verb = _supported_past_reporting_atoms()[0].split()[0]
        new = re.sub(r"(?<=\s)\w+(?=\s+by\s+)", lambda _: verb, old, count=1)
    else:
        new = old
    st["text"] = new
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    scorer = pipeline.OraclePairs()
    scorer.use(row)
    for multi in (False, True):
        got, _ = driver.answer(row["multi_label_prompt" if multi else "binary_prompt"], scorer, "LIT", multi)
        expected = evaluate.gold(row, "LIT")[int(multi)]
        bare = lambda xs: {people.untitled(n).casefold() for n in xs}
        assert (bare(got) == bare(expected)) if multi else got == expected


@pytest.mark.parametrize("family", ["LC", "LCALL", "OBJ"])
@pytest.mark.parametrize("variant", range(3))
def test_fix2_explicit_role_preserves_joint_claimers(family, variant):
    import copy

    row = copy.deepcopy([json.loads(line) for line in (DATA / (family + ".jsonl")).open()][3])
    st = next(s for s in row["statements"] if s["label"] == "CLAIM")
    co = sorted(set(row["gold_speakers"]) - {st["speaker"]})[0]
    old = st["text"]
    m = re.fullmatch(r"(?i)(?P<role>witness )(?P<who>.+?) (?:says|said|states|stated) that (?P<content>.+)", old)
    assert m
    role = m.group("role")
    role = (role, role.upper(), role.swapcase())[variant]
    conjunction, frame = _joint_source_atom()
    new = role + st["speaker"] + " " + conjunction + " " + co + " " + frame + m.group("content")
    st["text"] = new
    st["co_speakers"] = [co]
    for key in ("binary_prompt", "multi_label_prompt"):
        row[key] = row[key].replace(old, new)
    claimers = set(row["claimers"]) | {co}
    accepted = _name_generator().grounded(
        set(row["gold_speakers"]) | {e[1] for e in row["edges"]}, {(e[0], e[1]) for e in row["edges"]}
    )
    row["claimers"] = sorted(claimers)
    row["binary"] = "yes" if accepted & claimers else "no"
    _assert_both_readers(row)
