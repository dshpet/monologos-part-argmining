"""Invariants of the ladder.levels generator on every ladder level: gold answers follow from the gold graph, the answer universe
is recorded, prompts name every speaker, rendering is deterministic, and the input `witnesses` roster (when present)
covers every speaker. Run from the repository root."""

import json
import random
from pathlib import Path

import pytest
from paths import DATA_DIR, ROOT  # noqa: E402

from monologos import generator  # noqa: E402
from monologos.ladder import levels  # noqa: E402

WORDING = DATA_DIR / "wording/phi4.judged.json"
pytestmark = pytest.mark.skipif(not WORDING.exists() or not (ROOT / levels.TRAIN).exists(), reason="data not on disk")


@pytest.fixture(scope="module")
def ctx(request):
    import os

    old = os.getcwd()
    os.chdir(ROOT)
    request.addfinalizer(lambda: os.chdir(old))
    facts3 = generator.train_facts(levels.TRAIN)
    w = levels.load_w(WORDING, facts3)
    train = [json.loads(x) for x in levels.TRAIN.open()]
    return w, facts3, train


def render(ctx, level: int, seed: int, n: int) -> list[dict]:
    w, facts3, train = ctx
    rng = random.Random(seed)
    tier = levels.LEVELS[level]["tier"]
    return [levels.build(w, facts3, train, rng, tier, f"t-L{level}-{seed}-{k}", None, level=level) for k in range(n)]


@pytest.fixture(scope="module")
def rows(ctx):
    return {L: render(ctx, L, 5, 12) for L in range(7)}


@pytest.mark.parametrize("level", range(7))
def test_gold_speakers_present_and_bound_answers(rows, level):
    for r in rows[level]:
        sp = set(r["gold_speakers"])
        assert sp, r["id"]
        for pol, g in r["gold"].items():
            assert set(g["multi_label"]) <= sp, (r["id"], pol)
            assert g["binary"] in ("yes", "no")


@pytest.mark.parametrize("level", range(7))
def test_gold_recomputes_from_edges(rows, level):
    for r in rows[level]:
        sp = set(r["gold_speakers"])
        nodes = sp | set(r.get("witnesses", [])) | {x for a, b, _ in r["edges"] for x in (a, b)}
        for pol, labs in generator.POLICIES.items():
            att = {(a, b) for a, b, lab in r["edges"] if lab in labs}
            bel = levels.grounded(nodes, att) & sp
            assert sorted(bel) == r["gold"][pol]["multi_label"], (r["id"], pol)
            if not r.get("about"):
                assert (r["gold"][pol]["binary"] == "yes") == bool(bel & set(r["claimers"])), (r["id"], pol)


@pytest.mark.parametrize("level", range(7))
def test_speakers_match_statements(rows, level):
    for r in rows[level]:
        from_stmts = {sp for s in r["statements"] if s["speaker"] for sp in [s["speaker"]] + s.get("co_speakers", [])}
        assert set(r["gold_speakers"]) == from_stmts, r["id"]
        assert {a for a, _, _ in r["edges"]} <= from_stmts, r["id"]


@pytest.mark.parametrize("level", range(7))
def test_roster_covers_speakers(rows, level):
    for r in rows[level]:
        if "witnesses" in r:
            assert set(r["gold_speakers"]) <= set(r["witnesses"]), r["id"]
            assert set(r.get("silent", [])) <= set(r["witnesses"]), r["id"]
            assert not set(r.get("silent", [])) & set(r["gold"]["R1"]["multi_label"]), r["id"]


@pytest.mark.parametrize("level", range(7))
def test_statement_spans_point_into_prompt(rows, level):
    for r in rows[level]:
        for s in r["statements"]:
            a, b = s["span"]
            assert r["multi_label_prompt"][a:b] == s["text"], r["id"]
            for x, y, _ in s["mentions"]:
                assert a <= x < y <= b, r["id"]


@pytest.mark.parametrize("level", [0, 2, 3, 5])
def test_deterministic(ctx, level):
    a, b = render(ctx, level, 11, 4), render(ctx, level, 11, 4)
    assert [json.dumps(x, sort_keys=True) for x in a] == [json.dumps(x, sort_keys=True) for x in b]


@pytest.mark.parametrize("level", range(7))
def test_level_and_breaks_recorded(rows, level):
    for r in rows[level]:
        assert r["level"] == level
        assert isinstance(r["breaks"], list)
        assert set(r["breaks"]) <= set(r["axes"])


def test_scale_names_do_not_reuse_one_word_names(ctx):
    w, facts3, train = ctx
    rng = random.Random(3)
    for k in range(3):
        r = levels.build(w, facts3, train, rng, 3, f"t-scale-{k}", {"scale"}, {"n": 150, "shape": "scale150"}, level=4)
        names = {n for n in r["gold_speakers"]} | set(r.get("witnesses", []))
        singles = {n for n in names if len(n.split()) == 1}
        clash = {(s, n) for n in names if len(n.split()) > 1 for s in singles if s in n.split()}
        assert not clash, (r["id"], sorted(clash)[:5])


def test_b89_idiom_prefix_is_stripped():
    assert levels.IDIOM_SLOT.sub("", "is a snake in the grass") == "a snake in the grass"
    assert levels.IDIOM_SLOT.sub("", "x is a con artist") == "a con artist"
    assert levels.IDIOM_SLOT.sub("", "a weaver of tall tales") == "a weaver of tall tales"


def test_literal_relabel_names_attack_words_and_spares_statements():
    def row(text, label):
        b = "Elysia"
        i = text.index(b)
        return {"label": label, "targets": [b], "mentions": [[i, i + len(b), b]], "text": text}

    cases = [
        ("Witness Kailani declared that Elysia is mendacious.", "CRED", "WORD"),
        ("Witness Kailani declared that Elysia is a liar.", "SINC", "PRED"),
        ("Genesis testified that the statement made by Elysia was false", "CONTRA", "CONTRA"),
        ("The testimony from Elysia is untrustworthy, said Kailani.", "CRED", "CRED"),
        ("Kailani said Elysia lied about the car.", "SINC", "SINC"),
    ]
    for text, before, after in cases:
        st = [row(text, before)]
        levels.literal_relabel(st, "a liar", text)
        assert st[0]["label"] == after, text


def _vrow(labels, form=True, intended="SINC", status="drop"):
    a = {"fluent": True, "sayer": "A" if form else "other", "commitment": "assert"}
    return {
        "kind": "label",
        "status": status,
        "intended": intended,
        "answers": {j: {**a, "label": lab} for j, lab in zip(("qwen", "deepseek", "minimax"), labels, strict=True)},
    }


def test_soft_verdict_readmits_form_passing_splits_with_their_votes():
    """PART_SOFT: a template every judge passes on form re-enters with the judges' votes as its distribution."""
    from monologos.ladder import levels

    assert levels.soft_verdict(_vrow(["SINC", "SINC", "OTHER"])) == ("SINC", {"OTHER": 0.333, "SINC": 0.667})
    assert levels.soft_verdict(_vrow(["OTHER", "OTHER", "OTHER"])) == ("OTHER", {"OTHER": 1.0})  # a clean relabel
    assert levels.soft_verdict(_vrow(["CRED", "SINC", "OTHER"])) is None  # a three-way split: no majority reading
    assert levels.soft_verdict(_vrow(["SINC", "SINC", "OTHER"], form=False)) is None  # form failures stay out
    assert levels.soft_verdict(_vrow(["SINC", "SINC", "SINC"], status="keep")) is None


def test_soft_switch_changes_the_cached_verdicts(tmp_path, monkeypatch):
    import json

    from monologos.ladder import levels

    row = {**_vrow(["SINC", "SINC", "OTHER"]), "family": "phi4", "list": "SINC", "text": "{A} said {B} lied."}
    p = tmp_path / "v.jsonl"
    p.write_text(json.dumps(row) + "\n")
    monkeypatch.setenv("PART_VERDICTS", str(p))
    monkeypatch.setattr(levels, "_VERDICTS", None)
    monkeypatch.delenv("PART_SOFT", raising=False)
    assert not levels.verdicts()["moves"]
    monkeypatch.setenv("PART_SOFT", "1")
    v = levels.verdicts()
    assert v["moves"][("phi4", "SINC")] == [("{A} said {B} lied.", "SINC")]
    assert v["dists"]["{A} said {B} lied."] == {"OTHER": 0.333, "SINC": 0.667}


def test_fresh_verdicts_set_every_distribution(tmp_path, monkeypatch):
    """With verdicts, only the three judges' votes give distributions (soft arm); the hard arm has none, so an
    older panel's reading can never relabel a verified template ("{B} was drunk": unanimous COMP, old panel CONTRA)."""
    import json

    from monologos.ladder import levels

    rows = [
        {
            **_vrow(["COMP", "COMP", "COMP"], intended="COMP", status="keep"),
            "family": "phi4",
            "list": "COMP",
            "text": "Witness {A} stated that {B} was drunk.",
        },
        {
            **_vrow(["SINC", "SINC", "CRED"], status="keep"),
            "family": "phi4",
            "list": "SINC",
            "text": "{A} said {B} lied to the court.",
        },
    ]
    p = tmp_path / "v.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("PART_VERDICTS", str(p))
    monkeypatch.setattr(levels, "_VERDICTS", None)
    monkeypatch.delenv("PART_SOFT", raising=False)
    assert levels.verdicts()["dists"] == {}
    monkeypatch.setenv("PART_SOFT", "1")
    d = levels.verdicts()["dists"]
    assert d["Witness {A} stated that {B} was drunk."] == {"COMP": 1.0}
    assert d["{A} said {B} lied to the court."] == {"CRED": 0.333, "SINC": 0.667}


def test_coordinated_targets_called_the_rule_word_are_pred():
    """The line "Solara along with Genesis are untrustworthy" under rule word "untrustworthy" is PRED for
    both; the subject test rejected Genesis after "with"."""
    from monologos.ladder import levels

    pr = "16:50, interrogation: Saia declared that Solara along with Genesis are untrustworthy."
    st = {
        "targets": ["Solara", "Genesis"],
        "label": "CRED",
        "mentions": [[pr.index(n), pr.index(n) + len(n), n] for n in ("Solara", "Genesis")],
    }
    assert levels.literal_relabel([st], "untrustworthy", pr) == 1 and st["label"] == "PRED"
    one = {
        "targets": ["Genesis"],
        "label": "CRED",
        "mentions": [[pr.index("Genesis"), pr.index("Genesis") + 7, "Genesis"]],
    }
    assert levels.literal_relabel([one], "untrustworthy", pr) == 0  # one target after "with": no coordinated subject


@pytest.mark.parametrize(
    "phrase, head",
    [  # a writer's reference phrase is cut to its noun phrase
        ("That informant revealed", "That informant"),
        ("This speaker added quietly", "This speaker"),
        ("The witness", "The witness"),
        ("The second witness added", None),
        ("The next caller noted", None),
    ],
)
def test_reference_phrases_are_cut_to_their_noun(phrase, head):
    assert levels.ref_head(phrase) == head


# ---- generator fixes: roles, names, attack words, templates -------------------------------------------------------


@pytest.mark.parametrize(
    "line, role, want",
    [  # the L4 cells: "is the the investigating officer" in 52 of 100 ref-role rows
        ("{N} is the {K}.", "the investigating officer", "Ana is the investigating officer."),
        ("{N} works as a {K}.", "the bank clerk", "Ana works as the bank clerk."),
        ("The {K} for this situation is {N}.", "the night guard", "The night guard for this situation is Ana."),
        ("As the {K}, {N} plays a crucial role.", "the prosecutor", "As the prosecutor, Ana plays a crucial role."),
        ("The role of {K} is held by {N}.", "the victim", "The role of the victim is held by Ana."),
        ("{N} is the {K}.", "night guard", "Ana is the night guard."),
        ("{N} is {K}.", "the defendant", "Ana is the defendant."),
    ],
)
def test_role_line_never_doubles_the_article(line, role, want):
    tpl, shown = levels.role_line(line, role)
    assert tpl.replace("{N}", "Ana").replace("{K}", shown) == want


def _puzzle(names=("Alice", "Eva", "Tom")):
    z = levels.Puzzle({}, (list(names), ["the car was red"], ["a liar"]), random.Random(1), 2, set())
    return z


@pytest.mark.parametrize(
    "first, second",
    [  # twins under titles and suffixes, after accent and case folding
        ("Sister Velásco", "Nurse Vélasco"),
        ("Mrs. Alïçe", "Alice Jr."),
        ("Evá", "Eva II"),
        ("Dr. Hale", "Professor Hále"),
    ],
)
def test_core_twins_are_taken(first, second):
    z = _puzzle()
    z.forms[first] = [first]
    z.used_tokens |= set(first.split())
    assert levels.core_key(first) == levels.core_key(second)
    assert z._taken(second) and z._twin(second)


def test_shared_words_on_purpose_are_not_twins():
    z = _puzzle()
    z.forms["Anna Smith"] = ["Anna Smith"]
    z.used_tokens |= {"Anna", "Smith"}
    assert not z._twin("Anna Jones")  # same_first_name_two_people shares the first name on purpose
    assert z._twin("Ánna Jones")  # an accent twin of the shared word is not the same word


def test_name_draws_never_make_core_twins():
    """Every name path, many draws: no two people whose cores fold to one key."""
    for mode in (
        "names_with_digits_or_initials",
        "titles",
        "diacritics_apostrophes",
        "same_first_name_two_people",
        None,
    ):
        for seed in range(40):
            z = levels.Puzzle(
                {},
                (["Alice", "Alíce", "Eva", "Evá", "Hale", "Hále", "Tom", "Ana"], ["x"], ["a liar"]),
                random.Random(seed),
                3,
                {"names"},
            )
            z.sp = {"names": mode} if mode else {}
            ids = [z.new_name() for _ in range(6)]
            keys = [levels.core_key(n) for n in ids]
            assert len(set(keys)) == len(keys), (mode, seed, ids)


MALFORMED_WORDS = [
    "x is a fraudster",
    "X is a slippery character",
    "is a wolf in sheep's clothing",
    "dishonest teller",
    "has a history of dishonesty",
    "unverifiable",
    "spurious testimony",
    "x is a con artist",
    "is an unreliable source",
    "X is full of hot air",
    "habitual falsifier",
    "has a personal stake",
]


def test_malformed_attack_words_are_repaired_or_dropped():
    """votes2 stage 2: 13 of 66 never-verified attack-word entries passed form ("x is ...", "is ...", verb heads,
    testimony words, nouns without their article). Every entry that survives reads in "{B} is <word>"."""
    w = levels.check_prompt_lists({"ATTACKS": list(MALFORMED_WORDS), "IDIOMS": list(MALFORMED_WORDS)})
    for key in ("ATTACKS", "IDIOMS"):
        assert all(levels.attack_word_ok(x) for x in w[key]), w[key]
        assert not any(x.lower().startswith(("x ", "is ", "has ")) or " is " in x for x in w[key])
        assert {"a fraudster", "a dishonest teller", "a habitual falsifier", "an unreliable source"} <= set(w[key])
        assert not {"unverifiable", "spurious testimony"} & set(w[key])


def test_verdicts_keep_only_judged_attack_words(tmp_path, monkeypatch):
    """With verdicts, a repaired word renders only if the judges kept that form for the family."""
    rows = [{"family": "phi4", "list": "ATTACKS", "kind": "word", "text": "a fraudster", "status": "keep"}]
    p = tmp_path / "v.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("PART_VERDICTS", str(p))
    monkeypatch.setattr(levels, "_VERDICTS", None)
    w = levels.check_prompt_lists({"ATTACKS": ["x is a fraudster", "habitual falsifier"]})
    w["_dropped"] = {}
    levels.apply_verdicts(w, "phi4")
    assert w["ATTACKS"] == ["a fraudster"]


@pytest.mark.parametrize(
    "t, blocked",
    [
        ("While {A} claimed the evidence was proven, {B} countered that it was not. (Plan: 7)", True),  # writer debris
        ("The witness said that {A} vouches for {B}.", True),  # a frame on the speaker
        ("{A} said that {B} lied.", False),
    ],
)
def test_templates_hygiene_blocks_never_render(t, blocked):
    assert levels.hygiene_blocked(t) is blocked
    assert levels.bad_template(t, "SINC") is blocked


def test_panel_verdicts_move_and_grade(tmp_path, monkeypatch):
    """Rows of the format panel_verdicts.py writes: a kept template renders under the panel's label (moved when it
    differs from its list) and carries the panel's distribution when it is soft; a dropped one never renders."""
    rows = [
        {
            "family": "phi4",
            "list": "SINC",
            "kind": "label",
            "text": "{A} said {B} lied.",
            "status": "keep",
            "rule": "D-hard",
            "label": "CRED",
        },
        {
            "family": "phi4",
            "list": "SINC",
            "kind": "label",
            "text": "{A} doubted {B}.",
            "status": "keep",
            "rule": "D-soft",
            "label": "SINC",
            "dist": {"SINC": 0.6, "CRED": 0.3, "OTHER": 0.1},
        },
        {
            "family": "phi4",
            "list": "SINC",
            "kind": "label",
            "text": "{A} eyed {B}.",
            "status": "drop",
            "rule": "D-contested",
        },
    ]
    p = tmp_path / "v.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("PART_VERDICTS", str(p))
    monkeypatch.setattr(levels, "_VERDICTS", None)
    monkeypatch.delenv("PART_SOFT", raising=False)
    w = {"SINC": [r["text"] for r in rows], "CRED": [], "_dropped": {}}
    levels.apply_verdicts(w, "phi4")
    assert w["SINC"] == ["{A} doubted {B}."] and w["CRED"] == ["{A} said {B} lied."]
    assert levels.verdicts()["dists"] == {"{A} doubted {B}.": {"SINC": 0.6, "CRED": 0.3, "OTHER": 0.1}}


def test_dropped_class_template_never_renders(tmp_path, monkeypatch):
    """An earlier verdict file had no class rows, so class templates the judges dropped rendered
    ("In her deposition, {A} declares that the record {C}."). With class verdicts a K15 cell whose only open-model
    template was dropped falls back to the hand-written frames (a test-only row), and the post-render check flags a
    row that still shows a dropped class template."""

    bad = "In her deposition, {A} declares that the record {C}."
    rows = [{"family": "phi4", "list": "K15:clear", "kind": "class", "text": bad, "status": "drop"}]
    p = tmp_path / "v.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("PART_VERDICTS", str(p))
    monkeypatch.setattr(levels, "_VERDICTS", None)
    w = {"K15:clear": [bad], "_dropped": {}}
    levels.apply_verdicts(w, "phi4")
    assert w["K15:clear"] == []
    z = levels.Puzzle(w, (["Ann", "Bo", "Cy", "Di"], ["the car was red"], ["a liar"]), random.Random(3), 2, set())
    groups: list = []
    got = levels.add_commitment(
        z,
        random.Random(3),
        {"claim_commitment": "K15", "clarity": "clear"},
        "the car was red",
        None,
        [],
        [],
        groups,
        "a liar",
    )
    tpls = [getattr(s["segs"], "tpl", None) for g in groups for s in g]
    assert bad not in tpls and (got is None or z.hand)
    from monologos.ladder import quarantine as q

    cs = {bad: {"phi4": "drop"}}
    assert q.class_dropped({"family": "phi4", "statements": [{"template": bad}]}, cs)
    assert not q.class_dropped({"family": "phi4", "statements": [{"template": "{A} said {B} lied."}]}, cs)
    # a family whose lists never held the text rendered it from a hand-written list (a test-only row)
    assert not q.class_dropped({"family": "gptoss", "statements": [{"template": bad}]}, cs)
    assert q.class_dropped({"id": "x", "statements": [{"template": bad}]}, cs)  # no family known: strict


def test_cycle_policies_cover_every_run_policy():
    """PRED B->A with WEAK A->B is a cycle under R1+CONTRA+WEAK only."""
    pol = levels.cycle_policies([("B", "A", "PRED"), ("A", "B", "WEAK")])
    assert pol == ["R1+CONTRA+WEAK"]
    assert levels.cycle_policies([("B", "A", "PRED"), ("A", "B", "CONTRA")]) == ["R3", "R1+CONTRA+WEAK"]


@pytest.mark.parametrize("level", [1, 2, 3])
def test_acyclic_levels_have_no_cycle_under_any_run_policy(ctx, level):
    for r in render(ctx, level, 11, 40):
        if "cycle" not in r["axes"]:
            assert not r["cycle_policies"] and not r["has_cycle"], (r["id"], r["cycle_policies"])


def test_repaired_attack_words_relabel_literally():
    """The phrase "unreliable witness" renders repaired as "an unreliable witness"; a line saying so is WORD."""
    if "an unreliable witness" not in levels.attack_vocab():
        pytest.skip("no wording list holds the raw entry")
    text = "Witness Kailani declared that Elysia is an unreliable witness."
    i = text.index("Elysia")
    st = [{"label": "SINC", "targets": ["Elysia"], "mentions": [[i, i + 6, "Elysia"]], "text": text}]
    levels.literal_relabel(st, "a liar", text)
    assert st[0]["label"] == "WORD"


def test_near_claims_are_never_stronger():
    """A STRONGER variant commits to the claim (K14); drawn as a no-claimer distractor it made the
    binary gold wrong ("the motion-picture camera recorded the hallway" for "the camera recorded the hallway")."""
    from monologos.ladder import nuance

    gold = nuance.load_gold()
    claims = [
        c
        for c, vs in gold.items()
        if any(v["relation"] == "STRONGER" for v in vs) and any(v["relation"] not in ("SAME", "STRONGER") for v in vs)
    ]
    if not claims:
        pytest.skip("no judged claim variants on disk")
    rng = random.Random(1)
    for c in claims[:30]:
        for _ in range(20):
            v = levels.claim_nuance(c, rng, 3, want_same=False)
            assert v is None or v["relation"] != "STRONGER"


def test_attack_vocab_is_the_admitted_vocabulary(tmp_path, monkeypatch):
    """With verdicts, a rejected word ("a bad apple") never forces WORD; a kept word in its
    repaired form ("unreliable witness" -> "an unreliable witness") does."""
    rows = [
        {"family": "phi4", "list": "ATTACKS", "kind": "word", "text": "unreliable witness", "status": "keep"},
        {"family": "phi4", "list": "IDIOMS", "kind": "word", "text": "a bad apple", "status": "drop"},
    ]
    p = tmp_path / "v.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("PART_VERDICTS", str(p))
    monkeypatch.setattr(levels, "_VERDICTS", None)
    monkeypatch.setattr(levels, "_VOCAB", None)
    v = levels.attack_vocab()
    assert "an unreliable witness" in v and "a bad apple" not in v

    def line(text):
        i = text.index("Elysia")
        st = [{"label": "SINC", "targets": ["Elysia"], "mentions": [[i, i + 6, "Elysia"]], "text": text}]
        levels.literal_relabel(st, "a liar", text)
        return st[0]["label"]

    assert line("Witness Kailani declared that Elysia is a bad apple.") == "SINC"
    assert line("Witness Kailani declared that Elysia is an unreliable witness.") == "WORD"
    monkeypatch.setattr(levels, "_VOCAB", None)


def test_self_attack_rules_need_no_other_witness():
    """A self-attack puzzle never states a rule that needs another witness to attack."""
    other = "Believe every witness unless another believable witness says they are {P}."
    plain = "Witnesses should always be believed unless there is believable testimony that they are {P}."
    assert levels.rules_for([other, plain], True) == [plain]
    assert levels.rules_for([other, plain], False) == [other, plain]
    assert levels.OTHER_WITNESS.search("unless a different, believable witness denies their reliability")


def test_rowcheck_reads_weak_edges_overlaps_and_alt_rosters(rows):
    """A WEAK statement without its edge, overlapping mentions and an invented name in the
    alternative roster answer all fail rowcheck."""
    import copy
    import sys as _s

    _s.path.insert(0, str(Path(levels.__file__).parent / "spec"))
    from monologos.ladder import rowcheck

    rs = [r for L in rows for r in rows[L]]
    weak = next((r for r in rs if any(s["label"] == "WEAK" and s["targets"] for s in r["statements"])), None)
    if weak:
        r = copy.deepcopy(weak)
        r["edges"] = [e for e in r["edges"] if e[2] != "WEAK"]
        assert any(c == "edge" for c, _ in rowcheck.check_row(r))
    r = copy.deepcopy(next(r for r in rs if any(len(s["mentions"]) >= 1 for s in r["statements"])))
    st = next(s for s in r["statements"] if s["mentions"])
    a, b, n = st["mentions"][0]
    st["mentions"].append([a + 1, b, n])
    assert any(c == "overlap" for c, _ in rowcheck.check_row(r))
    assert levels.disjoint([[0, 6, "O'Will"], [2, 6, "Will"], [10, 14, "Will"]]) == [[0, 6, "O'Will"], [10, 14, "Will"]]
    alt = next((r for r in rs if r.get("gold_alt_roster")), None)
    if alt:
        r = copy.deepcopy(alt)
        assert not [e for e in rowcheck.check_row(r) if e[0] == "altroster"]
        r["gold_alt_roster"]["R1"] = r["gold_alt_roster"]["R1"] + ["Completely Invented"]
        assert any(c == "altroster" for c, _ in rowcheck.check_row(r))


def test_two_targets_without_two_target_lists():
    """Class verdicts empty SINC2 and CRED2 for families no class verification covered (deepseek, llama4): a
    two-target accusation takes the other list, else the many-targets frame with the attack word (a PRED line)."""
    w = {
        "SINC2": [],
        "CRED2": ["{A} says {B} and {D} cannot be trusted."],
        "ATTACKS": ["a liar"],
        "FRAMES": [],
        "MANY": [],
    }
    z = levels.Puzzle(w, (["Ann", "Bo", "Cy"], ["x"], ["a liar"]), random.Random(2), 2, set())
    segs = z.attack_segs("SINC", "Ann", ["Bo", "Cy"], "a liar")
    assert z.relabel == "CRED" and "cannot be trusted" in "".join(x[1] for x in segs if x[0] == "t")
    w["CRED2"] = []
    z = levels.Puzzle(w, (["Ann", "Bo", "Cy"], ["x"], ["a liar"]), random.Random(2), 2, set())
    z.attack_segs("SINC", "Ann", ["Bo", "Cy"], "a liar")
    assert z.relabel == "PRED" and z.hand


def test_no_function_or_title_words_as_names():
    """The words "Per" and "Major" as witness names cannot be told from the words."""
    bad = {"Per", "Else", "True", "Major", "Judge", "Justice", "King", "Prince", "Dean", "Bishop"}
    assert not bad & set(levels.WORD_NAMES) and not bad & set(levels.WILD_NAMES) - {"Witness"}


@pytest.mark.parametrize(
    "t, bad",
    [
        ("Mr. {A} stated that {B} lied.", True),
        ("Courtman {A} said {B} lied.", True),
        ("It was recorded that {A} stated {B} is honest.", True),
        ("The witness stated that {A} would always trust {B}.", True),
        ("I suspect that {A} might doubt {B}.", True),
        ("Witness {A} says that {B} lied.", False),
        ("The witness stated that {B} had embroidered the testimony, {A} indicated.", True),
        ("{A} told Mr. Hale that {B} lied.", False),
    ],
)
def test_titled_slots_and_reported_speakers_never_load(t, bad):
    """A title before a name slot, or the speaker slot inside someone else's report."""
    assert levels.slot_defect(t) is bad
    w = levels.check_prompt_lists({"SINC": [t], "FRAMES": [t.replace("{B} lied", "{C}")]})
    assert (t in w["SINC"]) is not bad


def test_negated_virtue_lists_get_the_load_checks():
    t = "\"{A} asserts, 'I don't trust {B} to tell the truth'\""
    w = levels.check_prompt_lists({"SINC~": [t, "{A} denies that {B} is honest."]})
    assert w["SINC~"] == ["{A} denies that {B} is honest."]
