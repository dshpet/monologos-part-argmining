"""Regressions for the assertion-scope reader (LIV), built from fixed example lines and existing ladder data."""

import copy
import importlib.util
import json
import os
import re
from types import SimpleNamespace

import pytest
from paths import FIX, SRC  # noqa: E402

from monologos import assertion_gate  # noqa: E402

RUN = FIX / "runs/run2"  # the ladder data folder

if os.environ.get("LIV_RED_BASE") == "1":
    source = (RUN / "v/base-litv.py").read_text()
    spec = importlib.util.spec_from_loader("_litv_red_base", loader=None)
    litv = importlib.util.module_from_spec(spec)
    assertion_gate.__file__ = str(SRC / "assertion_gate.py")
    exec(compile(source, assertion_gate.__file__, "exec"), assertion_gate.__dict__)

# Testimony lines, numbered by case: speaker Ada, target Ben, rule phrase PRED unless noted. The reader must keep the
# tagger's pair for every case except 5, where the explicit attack on Ben stands.
QUOTES = [
    "Ada asks: Ben is lying?",  # 0: a question is no assertion
    "Ada says that perhaps Ben is lying.",  # 1: a hedge before the target keeps its scope
    "Ada says that if the lights were off, Ben is lying.",  # 2: the comma after a conditional does not end its scope
    "Ada says that a rumour says Ben is lying.",  # 3: a reporter outside the verb list is not Ada's own assertion
    "Ada says that the suggestion that Ben is not to be believed is false.",  # 4: negation postposed (LONG_PRED)
    "Ada says that she doubts the train is late, but Ben is lying.",  # 5: an unrelated doubt does not retract the attack
    "Ada → Ben",  # 6: the bare pair notation, no sentence
    "Ada says that Ben is lying down.",  # 7: a longer predicate than the rule phrase (OTHER_PRED)
]
DATA = [json.loads(x) for x in (RUN / "ladder/sets/wild/w-nested.jsonl").open()]
NAMES = list(dict.fromkeys(st["speaker"] for row in DATA for st in row["statements"]))
PHRASES = list(dict.fromkeys(row["attack_word"] for row in DATA))
SPK = "Ada"
TGT = "Ben"
PRED = "lying"
OTHER_PRED = "lying"  # the rule phrase of case 7
LONG_PRED = "not to be believed"  # the rule phrase of case 4
LABEL = next(st["label"] for st in DATA[0]["statements"] if st["rel"] == "attack")


def fixture(i, variant=0, mass=0.4):
    line = QUOTES[i]
    phrase = LONG_PRED if i == 4 else OTHER_PRED if i == 7 else PRED
    spk, tgt = (SPK, TGT) if variant == 0 else NAMES[2 * variant : 2 * variant + 2]
    line = line.replace(SPK, spk).replace(TGT, tgt)
    if variant == 2 and i != 6:
        replacement = next(p for p in PHRASES if p != phrase)
        line = line.replace(phrase, replacement)
        phrase = replacement
    graph = {
        "speakers": [spk, tgt],
        "attacks": [(spk, tgt)] if mass > 0.5 else [],
        "claimers": [],
        "entities": [{"canon": x, "forms": [x]} for x in (spk, tgt)],
        "sentences": [
            {
                "line": line,
                "speaker": spk,
                "pairs": {tgt: {"p_attack": mass, "label": LABEL}},
            }
        ],
    }
    prompt = DATA[0]["multi_label_prompt"].split("following facts:")[0].replace(DATA[0]["attack_word"], phrase)
    return line, phrase, spk, tgt, graph, prompt


@pytest.mark.parametrize("i", range(8))
@pytest.mark.parametrize("variant", range(3))
@pytest.mark.parametrize("mass", [0.0, 0.4, 0.9])
def test_review_inputs_preserve_tagger_pair(i, variant, mass):
    _line, _phrase, spk, tgt, graph, prompt = fixture(i, variant, mass)
    base, cl = assertion_gate.decode_graph(graph, prompt, True, False, False)
    actual, _ = assertion_gate.decode_graph(graph, prompt, True, False, True)
    expected = {(spk, tgt)} if i == 5 and mass > 0 else base
    assert actual == expected
    assert assertion_gate.solve(graph, actual, cl, True, None) == assertion_gate.solve(graph, expected, cl, True, None)


@pytest.mark.parametrize("i", range(8))
@pytest.mark.parametrize("variant", range(3))
@pytest.mark.parametrize("mass", [0.0, 0.4, 0.9])
def test_review_inputs_through_live_helper(i, variant, mass):
    line, _, spk, tgt, graph, prompt = fixture(i, variant, mass)
    entities = {e["canon"]: SimpleNamespace(**e) for e in graph["entities"]}
    other = next(s["label"] for s in DATA[0]["statements"] if s["rel"] == "neutral")
    pair = {(spk, tgt): {LABEL: mass, other: 1 - mass}}
    actual = assertion_gate.pipeline.liv_read_pair(
        line,
        prompt,
        assertion_gate.pipeline.parse(prompt, True),
        pair,
        spk,
        SimpleNamespace(ents=list(entities.values())),
        entities,
        0.5,
    )
    if i == 5 and mass > 0:
        assert actual[(spk, tgt)][LABEL] == 1
    else:
        assert actual == pair


@pytest.mark.parametrize("variant", range(3))
def test_zero_mass_is_pair_local(variant):
    _, _, spk, tgt, graph, prompt = fixture(6, variant, 0)
    assert not assertion_gate.decode_graph(graph, prompt, True, False, True)[0]
    extra = copy.deepcopy(graph["sentences"][0])
    extra["speaker"] = tgt
    extra["pairs"] = {spk: {"p_attack": 0.01, "label": LABEL}}
    graph["sentences"].append(extra)
    assert not assertion_gate.decode_graph(graph, prompt, True, False, True)[0]


@pytest.mark.parametrize("variant", range(3))
def test_unit_without_asserting_speaker_abstains(variant):
    line, _phrase, _spk, tgt, graph, prompt = fixture(5, variant)
    graph["sentences"][0]["line"] = line[line.index(tgt) :]
    assert assertion_gate.decode_graph(graph, prompt, True, False, True)[0] == set()


def test_parser_normalization_precedes_reading():
    st = next(
        st
        for row in DATA
        for st in row["statements"]
        if st["rel"] == "attack"
        and st["text"].count(" is ") == 1
        and st["text"].split(" is ")[1].rstrip(".") == row["attack_word"]
    )
    row = next(row for row in DATA if st in row["statements"])
    target = next(b for a, b, label in row["edges"] if a == st["speaker"] and label == LABEL and b in st["text"])
    line = st["text"]
    # Format perturbation, no authored language.
    assert assertion_gate.read_pair(line, [target], [row["attack_word"]], [st["speaker"]]) == "attack"
    assert (
        assertion_gate.read_pair(
            line.replace(" is ", "\u200b is "),
            [target],
            [row["attack_word"]],
            [st["speaker"]],
        )
        == "attack"
    )


@pytest.mark.parametrize("i", [1, 2, 3, 4, 5, 6, 7])
def test_unresolved_scope_never_promotes_even_with_punctuation(i):
    line, _phrase, _spk, _tgt, graph, prompt = fixture(i)
    # Existing data supplies the entire extra clause. Punctuation alone cannot
    # make the partial predicate a complete asserted main clause.
    suffix = next(s["text"] for s in DATA[0]["statements"] if s["rel"] == "neutral").split(" that ")[-1].lower()
    graph["sentences"][0]["line"] = line.rstrip(".?") + ", " + suffix
    assert assertion_gate.decode_graph(graph, prompt, True, False, True)[0] == set()


@pytest.mark.parametrize("variant", range(3))
def test_gap_extra_kind_scopes_reporting_verbs(variant):
    import v_gap

    # An accusation followed by a separate report by another speaker is not a nested report.
    line = "Ada says that Ben is lying; Cara says that the train is late."
    phrase = "lying or untrustworthy"
    target = TGT
    if variant:
        target = NAMES[variant]
        line = line.replace(TGT, target)
        replacement = PHRASES[variant]
        line = line.replace(PRED, replacement)
        phrase = phrase.replace(PRED, replacement)
    assert v_gap.extra_kind(line, target, phrase) != "nested"


@pytest.mark.parametrize("variant", range(3))
def test_nested_pronoun_report_does_not_promote(variant):
    rows = [json.loads(x) for x in (RUN / "ladder/sets/wild/w-pronouns.jsonl").open()]
    pronoun = next(
        m.group(0)
        for row in rows
        for st in row["statements"]
        for m in re.finditer(r"\b(?:she|he|they)\b", st["text"], re.IGNORECASE)
    )
    row = DATA[0]
    st = next(s for s in row["statements"] if s["rel"] == "hearsay")
    # Replace only the reported subject, using the data's own pronoun.
    report = re.search(r"\bthat (.+?) told\b", st["text"])
    line = st["text"][: report.start(1)] + pronoun + st["text"][report.end(1) :]
    if variant:
        line = line.replace(st["speaker"], pronoun, 1)
    if variant == 2:
        line = line.upper()
    assert assertion_gate.read_pair(line, st["targets"], [row["attack_word"]], [st["speaker"]]) is None


# Items where the question form (26: "is Yannick a witness we can believe?") and the alias-only mention (2: "Juliet" for
# "Judge Juliet") decide the binary answer.
@pytest.mark.parametrize("pid", ["gx-combined-hard-9001-26", "gx-combined-hard-9001-2"])
@pytest.mark.parametrize("variant", range(3))
def test_review_question_and_alias_baseline(pid, variant):
    folder = RUN / "ladder/gpu/cont-s7/final/int/combined-hard-ho"
    rows = {r["id"]: r for r in map(json.loads, (RUN / "ladder/sets/int/combined-hard-ho.jsonl").open())}
    trace = {r["id"]: r for r in map(json.loads, (folder / "trace.jsonl").open())}[pid]
    own = {r["id"]: r for r in map(json.loads, (folder / "pred.jsonl").open())}[pid]
    row = dict(rows[pid])
    # Both metadata perturbations leave the live prompt and trace untouched.
    if variant == 1:
        row.pop("about", None)
    if variant == 2:
        row["about"] = NAMES[-1]
    base = assertion_gate.decode_item(row, trace, False, False)
    assert base["binary"] == own["binary"]
    assert assertion_gate.names(base["multi_label"]) == assertion_gate.names(own["multi_label"])


@pytest.mark.parametrize("variant", range(3))
def test_r1_projection_is_explicitly_lossy(variant):
    # One saved trace can hide different tagger mass for the rule phrase, so the projection loses information.
    _, _, spk, tgt, graph, prompt = fixture(6, variant, 0.75)
    graph["attacks"] = []
    assert assertion_gate.decode_graph(graph, prompt, True, False, False)[0] == set()
    assert assertion_gate.decode_graph(graph, prompt, True, True, False)[0] == {(spk, tgt)}


@pytest.mark.parametrize("variant", range(3))
def test_zero_abstention_is_independent_of_unrelated_scores(variant):
    row = [
        r
        for r in DATA
        if any(s["rel"] == "attack" for s in r["statements"]) and any(s["rel"] == "neutral" for s in r["statements"])
    ][variant]
    st = next(s for s in row["statements"] if s["rel"] == "attack")
    spk, tgt = st["speaker"], st["targets"][0]
    neutral = next(s for s in row["statements"] if s["rel"] == "neutral")
    graph = {
        "speakers": [spk, tgt],
        "attacks": [],
        "claimers": [],
        "entities": [{"canon": n, "forms": [n]} for n in (spk, tgt)],
        "sentences": [
            {
                "speaker": spk,
                "line": st["text"],
                "pairs": {tgt: {"p_attack": 0.0, "label": neutral["label"]}},
            }
        ],
    }
    assert assertion_gate.decode_graph(graph, row["multi_label_prompt"], True, False, True)[0] == set()
    graph["sentences"].append(
        {
            "speaker": tgt,
            "line": neutral["text"],
            "pairs": {spk: {"p_attack": 0.01, "label": neutral["label"]}},
        }
    )
    assert assertion_gate.decode_graph(graph, row["multi_label_prompt"], True, False, True)[0] == set()


@pytest.mark.parametrize("variant", range(3))
def test_fronted_hedge_keeps_its_scope_across_comma(variant):
    row = [r for r in DATA if any(s["rel"] == "attack" for s in r["statements"])][variant]
    st = next(s for s in row["statements"] if s["rel"] == "attack")
    hedge = "perhaps"
    line = hedge + ", " + st["text"]
    assert assertion_gate.read_pair(line, st["targets"], [row["attack_word"]], [st["speaker"]]) is None


@pytest.mark.parametrize("variant", range(3))
@pytest.mark.parametrize("mass", [0.2, 0.9])
def test_r1_missing_pred_mass_abstains(variant, mass):
    row = [
        r
        for r in DATA
        if any(s["rel"] == "attack" for s in r["statements"]) and any(s["rel"] == "neutral" for s in r["statements"])
    ][variant]
    st = next(s for s in row["statements"] if s["rel"] == "attack")
    neutral = next(s for s in row["statements"] if s["rel"] == "neutral")
    speaker, target = st["speaker"], st["targets"][0]
    graph = {
        "speakers": [speaker, target],
        "attacks": [],
        "claimers": [],
        "entities": [{"canon": n, "forms": [n]} for n in (speaker, target)],
        "sentences": [
            {
                "speaker": speaker,
                "line": st["text"],
                "pairs": {target: {"label": neutral["label"], "p_attack": mass}},
            }
        ],
    }
    assert assertion_gate.decode_graph(graph, row["multi_label_prompt"], True, True, True)[0] == set()


def _identity_regression():
    key = "int/int3"
    pid = "gx-int3-7001-66"
    row = next(r for r in map(json.loads, (RUN / "ladder/sets" / f"{key}.jsonl").open()) if r["id"] == pid)
    trace = next(
        r for r in map(json.loads, (RUN / "ladder/gpu/cont-s7/final" / key / "trace.jsonl").open()) if r["id"] == pid
    )
    return row, trace


def test_binary_regression_on_combined_alias_graph():
    row, trace = _identity_regression()
    baseline = assertion_gate.decode_item(row, trace, False, False)
    assert baseline["binary"] == row["gold"]["LIT"]["binary"]
    assert assertion_gate.decode_item(row, trace, False, True)["binary"] == baseline["binary"]


@pytest.mark.parametrize("variant", range(3))
def test_short_form_does_not_prove_full_entity_identity(variant):
    _row, trace = _identity_regression()
    graph = trace["binary"]
    fm = assertion_gate.forms_map(graph)
    candidates = [
        (s, t)
        for s in graph["sentences"]
        for t, pair in s.get("pairs", {}).items()
        if pair.get("p_attack", 0) > 0
        and (
            (s["speaker"] not in s["line"] and any(f in s["line"] for f in fm.get(s["speaker"], [])))
            or (t not in s["line"] and any(f in s["line"] for f in fm.get(t, [])))
        )
    ]
    sentence, target = candidates[variant]
    single = copy.deepcopy(graph)
    single["attacks"] = []
    single["sentences"] = [dict(sentence, pairs={target: sentence["pairs"][target]})]
    predicate = re.search(r"\b(?:is|are) (.+?)\.?$", sentence["line"]).group(1).rstrip(".")
    prompt = DATA[0]["multi_label_prompt"].split("following facts:")[0].replace(DATA[0]["attack_word"], predicate)
    assert assertion_gate.decode_graph(single, prompt, False, False, True)[0] == set()


@pytest.mark.parametrize("variant", range(3))
def test_rule_phrase_is_preserved_as_a_whole_complement(variant):
    if variant == 0:
        path = RUN.parents[1] / "runs/parser/pf29h/floor-set-fixed.jsonl"
        pid = "g3-deepseek-L4-14357-125"
    elif variant == 1:
        path = RUN / "ladder/sets/int/int3.jsonl"
        pid = "gx-int3-7001-66"
    else:
        path = RUN / "ladder/sets/unit/u-D06-extreme.jsonl"
        pid = "gx-u-D06-extreme-7001-3"
    row = next(r for r in map(json.loads, path.open()) if r["id"] == pid)
    prompt = row["multi_label_prompt"]
    parsed = assertion_gate.pipeline.parse(prompt, True)
    assert assertion_gate.phrases_of(prompt, parsed) == [parsed.attack]


def test_floor_disjunct_is_not_the_whole_rule_predicate():
    source = RUN.parents[1] / "runs/parser/pf29h/floor-set-fixed.jsonl"
    pid = "g3-deepseek-L4-14357-125"
    row = next(r for r in map(json.loads, source.open()) if r["id"] == pid)
    tr = next(t for t in map(json.loads, (RUN / "p/floor-base.LIT.trace.jsonl").open()) if t["id"] == pid)
    baseline = assertion_gate.decode_item(row, tr, False, False)
    actual = assertion_gate.decode_item(row, tr, False, True)
    assert actual["binary"] == baseline["binary"]
    assert assertion_gate.names(actual["multi_label"]) == assertion_gate.names(baseline["multi_label"])


@pytest.mark.parametrize("variant", range(3))
def test_testimony_cannot_add_an_authoritative_rule_phrase(variant):
    sources = [json.loads(x) for x in (RUN / "ladder/sets/wild/w-rule-amend.jsonl").open()]
    pattern = re.compile(
        r"(?i)testimony\s+that\s+(?:a|an|the)\s+witness\s+(?:is|are|was|were)\s+(.{2,80}?)\s+also\s+counts[^.]*\."
    )
    row = [r for r in DATA if any(s["rel"] == "attack" for s in r["statements"])][variant]
    statement = next(s for s in row["statements"] if s["rel"] == "attack")
    amendment = next(
        m.group(0)
        for source in sources
        for m in pattern.finditer(source["multi_label_prompt"])
        if m.group(1) != row["attack_word"]
    )
    frame = statement["text"].split(statement["targets"][0])[0]
    prompt = row["multi_label_prompt"].replace(statement["text"], frame + amendment)
    parsed = assertion_gate.pipeline.parse(prompt, True)
    assert assertion_gate.phrases_of(prompt, parsed) == [parsed.attack]
