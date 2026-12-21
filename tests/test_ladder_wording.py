"""Open-model class lists in place of ladder.levels's hand templates (generator.CLASSES): with a family's class lists,
rows that show a formerly hand-only value are not `handwritten`, pass the row checker and realise the value; without
them ladder.levels falls back to the hand templates and flags the row. The fixture lists below stand in for a model's lists
(tests only, never rendered into a set).
Run from the repository root."""

import os
import random
import subprocess
import sys

import pytest
from paths import DATA_DIR, ROOT  # noqa: E402

from monologos import generator  # noqa: E402
from monologos.ladder import (
    levels,  # noqa: E402
    rowcheck,  # noqa: E402
    sets,  # noqa: E402
)

DATA = (ROOT / levels.TRAIN).exists() and (DATA_DIR / "wording/phi4.v.judged.json").exists()
needs_data = pytest.mark.skipif(not DATA, reason="data not on disk")

FIXTURE = {
    "S_HEDGE": ["{A} suspected that {B} might be {P}.", "{A} thought {B} was probably {P}, though unsure."],
    "S_RETRACT": ["{A} called {B} {P} at first and later took the remark back."],
    "S_QUESTION": ["{A} asked the court whether {B} was {P}."],
    "S_COND": ["{A} said that were {B} {P}, the timeline would collapse."],
    "S_NESTED": ["{A} recounted that {B} had claimed {C} was {P}."],
    "S_NOBODY": ["No witness has claimed that {B} is {P}."],
    "S_NOVEL": ["{A} mentioned that {B} once sang a song titled {P}."],
    "MANY": ["{A} insisted that {L} were all {P}."],
    "ALL_OTHERS": ["{A} declared that every other witness was {P}."],
    "JOINT": ["{A} and {D} jointly stated that {B} is {P}."],
    "SELF": ["{A} confessed that they were {P}."],
    "QUOTE1": ['{A} told the court: "{B} is {P}."'],
    "QUOTE2": ["{A} said: \"{D} told me: '{B} is {P}.'\""],
    "QUOTE3": ["{A} said: \"{D} told me: '{E} insisted: “{B} is {P}.”'\""],
    "SINC_NEGV": ["{A} said that {B} is anything but truthful."],
    "IDIOMS": ["a fox in the henhouse", "a two-tongued talker"],
    "CLAIM_DENY": ["{A} flatly denied that {C}."],
    "JOINT_CLAIM": ["{A} and {D} jointly stated that {C}."],
    "RULES_NOWORD": ["A witness is believed unless a believed witness testifies against their honesty or reliability."],
    "RULE_EXCEPTIONS": [
        "Saying an account is unconfirmed, vouching for someone or talking about other things does "
        "not count as an attack."
    ],
    "BIN_Q_IMP": ["Decide whether {C} can be believed."],
    "MULTI_Q_IMP": ["Name the witnesses who can be believed."],
    "ABOUT_Q": ["Should {X} be believed?"],
    "ANSWER_B_JSON": ['Reply as JSON in the form {"answer": "yes"} or {"answer": "no"}.'],
    "ANSWER_B_WORD": ["Reply with a single word, yes or no."],
    "ANSWER_M_JSON": ["Give the names as a JSON array."],
    "ANSWER_M_COMMA": ["Give the names separated by commas."],
    "DIALOGUE": ["{A} (on the stand): {C}"],
    "NICK": ["{N} goes by {K} among friends."],
    "ROLE_LINE": ["{N} works as {K}."],
    "ROLES": ["the ferry captain", "the defendant's cousin", "the shop owner", "the night porter"],
    "COREF_SAME": ["This witness"],
    "COREF_FRAMES": ["{R} maintained that {C}"],
    **{
        k: ["{A} told the inquiry that {C}."]
        if s["gold"] == "commits" and "{Y}" not in s["need"]
        else ["{A} recalled that {Y} had claimed that {C}."]
        if "{Y}" in s["need"] and s["gold"] == "neither"
        else ["{A} confirmed {Y}'s account that {C}."]
        if "{Y}" in s["need"]
        else ["{A} rejected outright that {C}."]
        if s["gold"] == "denies"
        else ["{A} wondered aloud whether {C}."]
        for k, s in generator.k_classes().items()
    },
}
HAND_ONLY = [  # (factor, value) pairs the coverage matrix lists as test-only for want of model wording
    ("distractor", "hedge"),
    ("distractor", "retraction"),
    ("distractor", "question_or_conditional"),
    ("distractor", "nested_report"),
    ("distractor", "speakerless_denial"),
    ("distractor", "near_miss_attack_word"),
    ("attack_vocab", "double_negation"),
    ("attack_vocab", "rule_word_negated_antonym"),
    ("attack_vocab", "unseen_character_idiom"),
    ("targets_per_sentence", "all_others"),
    ("frame", "nested_quotes"),
    ("speakers_per_sentence", "joint_testimony"),
    ("speakers_per_sentence", "speakerless"),
    ("names", "nickname_introduced"),
    ("reference", "the_latter_former"),
    ("reference", "same_witness"),
    ("reference", "role_description"),
    ("claim", "negated_claim_testimony"),
    ("layout", "dialogue_transcript"),
    ("question", "imperative"),
    ("question", "question_about_named_witness"),
    ("answer_format", "json"),
    ("answer_format", "one_word"),
    ("answer_format", "comma_list"),
    ("rule", "definition_without_attack_word"),
    ("rule", "rule_with_exceptions_listed"),
] + [("claim_commitment", f"K{i}") for i in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 15)]
CLARITY = [(f"K{i}", c) for i in (2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 15) for c in ("moderate", "ambiguous")]


@pytest.fixture(scope="module")
def ctx3():
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        c = sets.Ctx(DATA_DIR / "wording")
        c.w = {"phi4": {**c.w["phi4"], **FIXTURE}}
        c.fams = ["phi4"]
        yield c
    finally:
        os.chdir(old)


def test_class_specs_validate_their_own_skeletons():
    for _key, spec in generator.class_specs().items():
        assert spec["judge"] in ("struct", "commit", "fit", "label")
        assert set(spec["need"]) <= {"{A}", "{B}", "{C}", "{D}", "{E}", "{P}", "{L}", "{Y}", "{X}", "{N}", "{K}", "{R}"}
    for key, ts in FIXTURE.items():
        for t in ts:
            assert generator.valid_class(t, key, generator.class_specs()[key]), (key, t)


def test_valid_class_rejects_misplaced_slots():
    sp = generator.CLASSES
    assert not generator.valid_class("{C}, said {A}", "DIALOGUE", sp["DIALOGUE"])
    assert not generator.valid_class("Nobody heard {A} say {B} is {P}.", "S_NOBODY", sp["S_NOBODY"])
    assert not generator.valid_class("Is {C} true?", "BIN_Q_IMP", sp["BIN_Q_IMP"])
    assert not generator.valid_class("night guard", "ROLES", sp["ROLES"])
    assert generator.valid_class("the night guard", "ROLES", sp["ROLES"])


def test_panel_needs_a_majority_of_other_families():
    w = {"CONTRA": ["{A} said {B} got the date wrong."], "S_HEDGE": ["{A} suspects {B} may be {P}."]}
    votes = {
        "phi4:14b": {"CONTRA": {w["CONTRA"][0]: "CONTRA"}, "S_HEDGE": {w["S_HEDGE"][0]: "no/yes"}},
        "gpt-oss:20b": {"CONTRA": {w["CONTRA"][0]: "CONTRA"}, "S_HEDGE": {w["S_HEDGE"][0]: "no/yes"}},
        "qwen3.5:9b": {"CONTRA": {w["CONTRA"][0]: "SINC"}, "S_HEDGE": {w["S_HEDGE"][0]: "no/yes"}},
        "gemma4:e4b": {"CONTRA": {w["CONTRA"][0]: "CONTRA"}, "S_HEDGE": {w["S_HEDGE"][0]: "yes/yes"}},
    }
    out = generator.panel(w, votes, writer="phi4")  # phi4's own vote is left out
    assert out["_panel"]["judges"] == ["gpt-oss:20b", "qwen3.5:9b", "gemma4:e4b"]
    assert out["CONTRA"] == w["CONTRA"]  # a split of two goes to the third judge
    assert out["S_HEDGE"] == w["S_HEDGE"]
    assert generator.accepted("SINC", ["CRED", "SINC"]) and generator.accepted(
        "K7:clear", ["neither", "neither", "commits"]
    )
    assert generator.accepted("CONTRA", ["SINC", "CRED"]) is False


@needs_data
@pytest.mark.parametrize("f,v", HAND_ONLY)
def test_formerly_hand_only_values_render_from_class_lists(ctx3, f, v):
    spec = sets.factor_spec(f, v)
    lv = sets.covering.LEV[f][v]
    got = None
    for seed in range(6):  # a value that needs a rare draw gets a few seeds
        r = sets.render_spec(ctx3, "phi4", seed, f"w3-{f}-{v}", lv, spec, {"set": "test"})
        if not sets.unrealised(r, spec):
            got = r
            break
    assert got is not None, f"{f}={v} not realised: {sets.unrealised(r, spec)}"
    assert not got["handwritten"], f"{f}={v}: still handwritten"
    assert got.get("model_wording"), f"{f}={v}: no class list recorded"
    assert rowcheck.check_row(got) == [], rowcheck.check_row(got)


@needs_data
@pytest.mark.parametrize("k,clar", CLARITY)
def test_commitment_clarity_renders_from_class_lists(ctx3, k, clar):
    spec = {**sets.factor_spec("claim_commitment", k), "clarity": clar}
    r = sets.render_spec(ctx3, "phi4", 2, f"w3-{k}-{clar}", 4, spec, {"set": "test"})
    assert not sets.unrealised(r, spec), sets.unrealised(r, spec)
    assert not r["handwritten"] and r["commitment"]["template"] == f"{k}-{clar}-model"
    assert rowcheck.check_row(r) == []


@needs_data
def test_hand_templates_still_flag_rows_without_class_lists(ctx3):
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        plain = sets.Ctx(DATA_DIR / "wording")
    finally:
        os.chdir(old)
    spec = sets.factor_spec("distractor", "hedge")
    r = sets.render_spec(plain, "phi4", 1, "w3-hand", 4, spec, {"set": "test"})
    assert r["handwritten"] and "model_wording" not in r
    assert rowcheck.check_row(r) == []


@needs_data
def test_template_weights_shift_template_choice(ctx3):
    w = dict(ctx3.w["phi4"])
    target = w["CONTRA"][0]
    w["_template_weights"] = {"CONTRA": {target: 50.0}}
    Z = levels.Puzzle(w, ctx3.facts3, random.Random(3), 3, set(), level=3)
    got = [Z.attack_segs("CONTRA", "Ann", ["Bo"], "a liar") for _ in range(200)]
    share = sum(levels.segs_of(target, {"A": [("n", "Ann")], "B": [("n", "Bo")]}) == g for g in got) / 200
    assert share > 0.3


# ---- paraphrase families and graded labels --------------------------------------------------------------------------


@needs_data
def test_reword_keeps_graph_labels_and_gold(ctx3):
    import json

    w = ctx3.w["phi4"]
    done = 0
    for seed in range(12):
        base = sets.render(ctx3, "phi4", random.Random(f"para|{seed}"), f"t-para-{seed}", 1 + seed % 3, {})
        x = levels.reword(base, w, random.Random(seed), f"t-para-{seed}-p1")
        if x is None:
            continue
        done += 1
        assert x["family_id"] == base["id"] and x["edges"] == base["edges"] and x["gold"] == base["gold"]
        assert [s["label"] for s in x["statements"]] == [s["label"] for s in base["statements"]]
        assert x["multi_label_prompt"] != base["multi_label_prompt"]
        assert rowcheck.check_row(json.loads(json.dumps(x))) == [], rowcheck.check_row(x)
    assert done >= 8


def test_graded_labels_take_the_top_label_and_record_the_runner_up():
    t_split = "{A} said that {B} gave a false account of the night."
    t_sure = "{A} said that {B} lied about the car."
    dists = {levels.tkey(t_split): {"CONTRA": 0.6, "SINC": 0.4}, levels.tkey(t_sure): {"SINC": 1.0}}
    st = [
        {"label": "SINC", "targets": ["B"], "_tpl": t_split},
        {"label": "SINC", "targets": ["C"], "_tpl": t_sure},
        {
            "label": "OTHER",
            "targets": ["D"],
            "_tpl": "{A} suspects {B} may be {P}.",
        },
    ]
    dists[levels.tkey(st[2]["_tpl"])] = {"OTHER": 2 / 3, "ATTACK": 1 / 3}
    alt = levels.graded_labels(st, dists, "a liar")
    assert st[0]["label"] == "CONTRA" and st[0]["label_dist"] == {"CONTRA": 0.6, "SINC": 0.4}
    assert alt[id(st[0])] == "SINC" and id(st[1]) not in alt
    assert st[2]["label"] == "OTHER" and st[2]["label_dist"]["PRED"] == 0.333 and alt[id(st[2])] == "PRED"


def test_graded_labels_check_every_probable_reading_under_every_run_policy():
    t1, t2 = "{A} said that {B} was not quite straight with us.", "{A} said that {B}'s account stands alone."
    dists = {
        levels.tkey(t1): {"CRED": 1 / 3, "SINC": 1 / 3, "OTHER": 1 / 3},
        levels.tkey(t2): {"WEAK": 0.6, "OTHER": 0.4},
    }
    st = [{"label": "SINC", "targets": ["B"], "_tpl": t1}, {"label": "WEAK", "targets": ["C"], "_tpl": t2}]
    alt = levels.graded_labels(st, dists, "a liar")
    assert st[0]["label"] == "SINC" and alt[id(st[0])] == "OTHER"  # CRED attacks wherever SINC does; OTHER never
    assert st[1]["label"] == "WEAK" and alt[id(st[1])] == "OTHER"  # WEAK attacks only under R1+CONTRA+WEAK


def test_template_dists_read_panel_votes_old_judge_and_labelnorm():
    raw = {
        "SINC": ["{A} says {B} lied."],
        "S_HEDGE": ["{A} suspects {B} may be {P}."],
        "_old": {"SINC": ["{A} says {B} lied."]},
        "_judge_old": ["phi4:14b"],
        "_votes": {
            "gemma4:26b": {
                "SINC": {"{A} says {B} lied.": "CONTRA"},
                "S_HEDGE": {"{A} suspects {B} may be {P}.": "no/yes"},
            },
            "mistral-small3.2:24b": {"S_HEDGE": {"{A} suspects {B} may be {P}.": "yes/yes"}},
        },
    }
    d = levels.template_dists(raw)
    assert d[levels.tkey("{A} says {B} lied.")] == {"SINC": 1.0}  # labelnorm reads "lied" as SINC, whatever the judge
    assert d[levels.tkey("{A} suspects {B} may be {P}.")] == {"OTHER": 0.5, "ATTACK": 0.5}


@needs_data
def test_graded_rows_pass_rowcheck_and_carry_the_alternative_answer(ctx3):
    w = dict(ctx3.w["phi4"])
    w["_dist"] = {levels.tkey(t): {"CONTRA": 0.55, "SINC": 0.45} for t in w["CONTRA"]}
    got = 0
    for seed in range(20):
        r = sets.render(ctx3, "phi4", random.Random(f"grad|{seed}"), f"t-grad-{seed}", 3, {}, w=w)
        assert rowcheck.check_row(r) == [], rowcheck.check_row(r)
        if r.get("gold_alt_label"):
            got += 1
            assert any(s.get("label_dist") for s in r["statements"])
    assert got >= 3


def test_splits_keep_a_paraphrase_family_together():
    from monologos.ladder import splits

    assert splits.twin_key({"id": "x-p2", "family_id": "x"}) == "x"


def test_the_readme_ladder_example_passes_its_row_check(tmp_path):
    """README's Generate puzzles commands, run as written: a level-4 render must pass rowcheck."""
    out = tmp_path / "L4.jsonl"
    level = [sys.executable, "-m", "monologos.ladder.levels", "render", str(ROOT / "data/wording/gemma4.judged.json")]
    subprocess.run([*level, "--level", "4", "--n", "100", "--out", str(out)], check=True, capture_output=True)
    r = subprocess.run([sys.executable, "-m", "monologos.ladder.rowcheck", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:]


def test_the_checkers_refuse_to_pass_nothing(tmp_path):
    empty = tmp_path / "empty.jsonl"
    empty.write_text("")
    for mod in ("rowcheck", "levels"):
        args = [str(empty)] if mod == "rowcheck" else ["check", str(empty)]
        r = subprocess.run([sys.executable, "-m", f"monologos.ladder.{mod}", *args], capture_output=True, text=True)
        assert r.returncode != 0 and "no rows" in r.stdout + r.stderr, (mod, r.stdout, r.stderr)


def test_the_checkers_name_rows_that_are_not_ladder_rows():
    for mod in ("rowcheck", "levels"):
        f = str(ROOT / "data/part/train.jsonl")
        args = [f] if mod == "rowcheck" else ["check", f]
        r = subprocess.run([sys.executable, "-m", f"monologos.ladder.{mod}", *args], capture_output=True, text=True)
        assert r.returncode != 0 and "not ladder rows" in r.stderr, (mod, r.stdout, r.stderr)


def test_levels_names_missing_arguments_before_any_work():
    f = str(ROOT / "README.md")
    for args, msg in ((["axes", f], "needs two arguments"), (["oracle", f], "oracle needs --out")):
        r = subprocess.run([sys.executable, "-m", "monologos.ladder.levels", *args], capture_output=True, text=True)
        assert r.returncode == 2 and msg in r.stderr, (args, r.stderr)
