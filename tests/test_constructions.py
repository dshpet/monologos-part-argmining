"""The construction space's gold (docs/constructions.md) and the generator's wording checks. Run from the repository root."""

import random
import re

import constructions as C  # noqa: E402
import pytest


def cx(rel, pol="affirmed", com="K1"):
    return {
        "relation": rel,
        "polarity": pol,
        "commitment": com,
        "frame": "speech_verb",
        "targets": "one",
        "speaker": "named",
    }


@pytest.mark.parametrize(
    "cell, policy, attack, label",
    [
        (cx("rule"), "R1", True, "PRED"),
        (cx("rule"), "P0", True, "PRED"),
        (cx("rule", "negated"), "R1", False, "NEG"),
        (cx("rule", "denied"), "R1+CONTRA+WEAK", False, "NEG"),
        (cx("rule", "double_negated"), "R1", False, "NEG"),
        (cx("attack_word", "false_that"), "R1", False, "NEG"),
        (cx("virtue"), "R1", False, "SUPPORT"),
        (cx("virtue", "negated"), "R1", True, "CRED"),
        (cx("virtue", "denied"), "R2", True, "CRED"),
        (cx("virtue", "negated"), "P0", False, "CRED"),
        (cx("competence"), "R1", True, "COMP"),
        (cx("competence"), "R2", False, "COMP"),
        (cx("contradiction"), "R1", False, "CONTRA"),
        (cx("contradiction"), "R1+CONTRA+WEAK", True, "CONTRA"),
        (cx("weak"), "R3", False, "WEAK"),
        (cx("weak"), "R1+CONTRA+WEAK", True, "WEAK"),
        (cx("bias", "negated"), "R1", False, "NEG"),
        (cx("bias", "denied"), "R1", False, "NEG"),
        (cx("rule", "affirmed", "K6"), "R1", False, "OTHER"),
        (cx("rule", "affirmed", "K7"), "R1", False, "OTHER"),
        (cx("sincerity", "affirmed", "K10"), "R1", False, "OTHER"),
        (cx("sincerity", "affirmed", "K11"), "R1", False, "OTHER"),
        (cx("sincerity", "affirmed", "K12"), "R1", False, "OTHER"),
        (cx("virtue", "negated", "K2n"), "R1", False, "OTHER"),
        (cx("neutral"), "R1+CONTRA+WEAK", False, "OTHER"),
    ],
)
def test_gold_and_label(cell, policy, attack, label):
    assert C.gold(cell, policy) is attack
    assert C.label(cell) == label


@pytest.mark.parametrize(
    "frame, ok",
    [
        ("{A} says that {C}", True),
        ('"{C}," {A} swore', True),
        ("That {C} was asserted by {A}.", True),
        ("{C}, as per {A}.", True),
        ("It is stated by {A} that {C} is false.", False),
        ("{A} [recounting events]: {C} happened next.", False),
    ],
)
def test_slot_takes_a_whole_clause(frame, ok):
    assert C.slot_ok(frame) is ok


@pytest.mark.parametrize(
    "template, kind",
    [
        ("Witness {A} says that {C}", "organiser"),
        ("{A} testified that {C}", "speech_verb"),
        ("It was stated by {A} that {C}", "passive_agent"),
        ("That {C} was claimed by {A}", "fronted"),
        ("According to {A}, {C}", "according_to"),
        ('"{C}," {A} said', "quote_after"),
        ('{A} said: "{C}."', "quote_before"),
    ],
)
def test_frame_types(template, kind):
    assert C.frame_type(template) == kind


def test_clause_of_needs_the_speaker_first():
    assert C.clause_of("{A} testified that {B} lied about the car") == "{B} lied about the car"
    assert C.clause_of("{B} lied, {A} said") is None


# ---- frames, commitment verbs, hedges and attack words; whole builds -------------------------------------------------
@pytest.mark.parametrize(
    "frame, ok",
    [
        ("Witness {A} says that {C}", True),
        ("{A} stated under oath that {C}", True),
        ("In the view of {A}, {C}.", True),
        ("Witness {A} rejected the allegation that {C}", False),  # mined from a NEG list: a denial, not an assertion
        ("{A} emphatically denied that {C}", False),
        ("{A} believes that {C}", False),  # belief: disputed commitment, left out of hard labels
        ("Witness {A} implied that {C}", False),
        ("{A} later retracted the claim that {C}", False),
        ("Witness {A} was annoyed that {C}", False),  # emotive: presupposes rather than asserts
        ("{A} testified that the visibility was so poor that {C}", False),  # two "that": garbled
        ("'{A}' testified that {C}", False),
        ("{A} remarked, 'It's clear that {C}", False),  # an opened quote never closed
        ("According to {A}, the allegation that {C}", False),
        ("According to {A}, it is that {C}.", False),
    ],
)
def test_assertion_frames_carry_no_operator(frame, ok):
    assert C.assertive(frame) is ok


def test_commitment_verb_classes():
    assert {"dreamed", "pretended", "hoped", "joked", "guessed", "heard"} <= C.K2N_VERBS
    assert not {"said", "claimed", "believed", "thought", "wrote", "complained", "implied"} & C.K2N_VERBS
    assert {"wrote", "posted", "recorded", "complained"} <= C.K1_WRITING


@pytest.mark.parametrize(
    "wrapper, strong",
    [
        ("{A} thinks it plausible that {C}", False),
        ("It is possible, according to {A}, that {C}.", False),
        ("Everett thinks it's probable that {C}", True),
        ("{A} expresses a likelihood that {C}.", True),
        ("{A} is fairly sure that {C}", True),
        ("It remains uncertain to {A} that {C}.", False),  # "uncertain" is not "certain"
    ],
)
def test_strong_hedges_leave_k6(wrapper, strong):
    assert bool(C.STRONG_HEDGE.search(wrapper)) is strong


def _inv():
    inv = C.Inventory([])
    inv.attack_vocab = {"not to be believed", "a liar", "unreliable", "not reliable"}
    return inv


@pytest.mark.parametrize(
    "text, rel, after",
    [
        ("Witness Skye says that Monroe is not to be believed", "credibility", "attack_word"),
        ("Witness Skye says that Monroe is a liar", "sincerity", "rule"),
        ("Witness Leah testified that the account provided by Monroe is unreliable", "credibility", "credibility"),
        ("Witness Skye says that Monroe lied about the car", "sincerity", "sincerity"),
    ],
)
def test_reason_line_naming_an_attack_word_is_the_attack_word_relation(text, rel, after):
    cx = {"relation": rel, "polarity": "affirmed", "commitment": "K1"}
    C.literal(cx, text, ["Monroe"], "a liar", _inv())
    assert cx["relation"] == after


def test_negated_virtue_that_is_an_attack_word_renders_as_that_word():
    inv = _inv()
    inv.frames["organiser"] = ["Witness {A} says that {C}"]
    cx = {
        "relation": "virtue",
        "polarity": "negated",
        "commitment": "K1",
        "frame": "organiser",
        "targets": "one",
        "speaker": "named",
    }
    text = C.render(cx, "Skye", ["Monroe"], "a liar", ["not reliable"], inv, {"reliable"}, random.Random(0), ["Zed"])
    assert text == "Witness Skye says that Monroe is not reliable"
    assert (cx["relation"], cx["polarity"]) == ("attack_word", "affirmed") and C.label(cx) == "WORD"


def _cyclic(edges):
    g = {}
    for a, b in edges:
        g.setdefault(a, set()).add(b)
    state = {}

    def dfs(u):
        state[u] = 1
        for v in g.get(u, ()):
            if state.get(v) == 1 or (v not in state and dfs(v)):
                return True
        state[u] = 2
        return False

    return any(dfs(u) for u in list(g) if u not in state)


@pytest.fixture(scope="module")
def small_build(tmp_path_factory):
    import argparse

    out = tmp_path_factory.mktemp("cx")
    C.build(argparse.Namespace(seed=5, out=str(out), n=150, n_eval=30, held=6, seen=str(C.CAND_A)))
    import json

    return (
        out,
        {n: [json.loads(x) for x in (out / f"{n}.jsonl").open()] for n in ("train", "eval-heldout")},
        json.loads((out / "manifest.json").read_text()),
    )


def test_build_graphs_are_acyclic_under_every_policy(small_build):
    from monologos import generator

    _, sets, _ = small_build
    for r in sets["train"]:
        for pol in generator.RUN_POLICIES:
            e = [
                (x, b)
                for st in r["statements"]
                if "cx" in st and C.gold(st["cx"], pol)
                for x in [st["speaker"]] + st.get("co_speakers", [])
                for b in st["targets"]
            ]
            assert not _cyclic(e), (r["id"], pol)


def test_heldout_words_unseen_and_absent_from_training(small_build):
    import re

    _, sets, man = small_build
    held = man["heldout_words"]
    assert held and all(r["attack_word"] in held for r in sets["eval-heldout"])
    rx = re.compile(r"\b(?:" + "|".join(map(re.escape, held)) + r")\b", re.I)
    assert not any(rx.search(st["text"]) or r["attack_word"] in held for r in sets["train"] for st in r["statements"])
    seen = C.CAND_A.read_text().lower()
    assert not any(w.lower() in seen for w in held)


def test_no_uncommitted_verb_outside_its_class(small_build):
    _, sets, _ = small_build
    for r in sets["train"]:
        for st in r["statements"]:
            cx = st.get("cx", {})
            if cx.get("commitment") == "K1" and cx.get("frame") != "template" and st["targets"][0] in st["text"]:
                head = st["text"][: st["text"].index(st["targets"][0])]  # the frame, before the clause
                assert not re.search(r"\b(?:believed|thought|implied|hinted|suspected|feared)\b", head), st["text"]


def test_neither_with_a_negative_rule_word_is_not_rendered():
    """Rule "not to be believed", negated cell: "neither B nor C is to be believed" would attack both."""
    inv = _inv()
    inv.frames["organiser"] = ["Witness {A} says that {C}"]
    cx = {
        "relation": "rule",
        "polarity": "negated",
        "commitment": "K1",
        "frame": "organiser",
        "targets": "neither",
        "speaker": "named",
    }
    assert (
        C.render(
            cx,
            "Leani",
            ["Kailani", "Salvador"],
            "not to be believed",
            ["not to be believed"],
            inv,
            set(),
            random.Random(0),
            ["Zed"],
        )
        is None
    )
    cx2 = {**cx, "relation": "rule"}
    text = C.render(cx2, "Leani", ["Kailani", "Salvador"], "a liar", ["a liar"], inv, set(), random.Random(0), ["Zed"])
    assert text == "Witness Leani says that neither Kailani nor Salvador is a liar"


@pytest.mark.parametrize(
    "clause, finite",
    [
        ("{B}'s close kinship with the accused, suggesting bias", False),
        ("{B} lied to the accused", True),
        ("{B} fabricated the account", True),
    ],
)
def test_a_noun_complement_is_no_clause(clause, finite):
    """The word "accused" made a noun phrase pass as a finite clause (14 broken construction lines)."""
    assert bool(C.FINITE.search(clause)) is finite


def test_negated_clauses_carry_their_own_negation():
    """The denial "{A} denied that {B} was being untruthful" gave the clause "{B} was being untruthful" as a
    negated sincerity clause, so "Witness Caleb says that Davina was being untruthful" trained as NEG."""
    assert C.CLAUSE_NEG.search("{B} was not being untruthful")
    assert C.CLAUSE_NEG.search("{B} wasn't lying")
    assert not C.CLAUSE_NEG.search("{B} was being untruthful")


@pytest.mark.parametrize("pol", ["denied", "false_that"])
def test_denials_carry_no_reason_tail(pol):
    """The denial "Ember denies the validity of the statement Isla is related to the defendant,
    raising questions about impartiality" reads as Ember's own charge; the tail is cut inside every denial."""
    inv = _inv()
    inv.clauses["bias"] = [
        "{B} is related to the defendant, raising questions about impartiality",
        "{B} was paid by the defendant, which makes her account partial",
    ]
    inv.wrappers[pol] = ["{A} denies the validity of the statement {C}"]
    cell = {
        "relation": "bias",
        "polarity": pol,
        "commitment": "K1",
        "frame": "wrapper",
        "targets": "one",
        "speaker": "named",
    }
    for seed in range(6):
        line = C.render(dict(cell), "Ember", ["Isla"], "a liar", ["a liar"], inv, set(), random.Random(seed), ["Noa"])
        assert line and not C.REASON_TAIL.search(line), line
        assert line.startswith("Ember denies the validity of the statement Isla")


@pytest.mark.parametrize(
    "text, name, found",
    [
        ("According to Zed, 'Monroe is a liar'", "Monroe", True),
        ('According to Zed, "Monroe is a liar"', "Monroe", True),
        ("Zed said: ‘Monroe is a liar’", "Monroe", True),
        ("'He lied,' said Monroe'", "Monroe", True),
        ("Zed says O'Brien lied", "Brien", False),
        ("Zed says O'Brien lied", "O'Brien", True),
        ("Bram's account", "Bram", True),
    ],
)
def test_names_after_quote_marks_are_found(text, name, found):
    """A name right after an opening single quote was no mention, so every K7 (quoted hearsay)
    puzzle was discarded; an apostrophe inside a word ("O'Brien") still joins."""
    assert bool(re.search(rf"{C.NAME_START}{re.escape(name)}{C.NAME_END}", text)) is found


def test_quoted_hearsay_renders(small_build):
    _, sets, _ = small_build
    k7 = [st for r in sets["train"] for st in r["statements"] if (st.get("cx") or {}).get("commitment") == "K7"]
    assert k7, "no K7 line rendered"
