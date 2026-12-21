"""ladder.sets coverage claims, the independent row checker, and regressions for ladder.levels fixes. Run from the
repository root."""

import json
import os
import random
import subprocess
import sys

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from paths import DATA_DIR, ROOT, SRC  # noqa: E402

from monologos import generator  # noqa: E402
from monologos.ladder import (
    levels,  # noqa: E402
    realised,  # noqa: E402
    rowcheck,  # noqa: E402
    sets,  # noqa: E402
)

DATA = (ROOT / levels.TRAIN).exists() and (DATA_DIR / "wording/phi4.judged.json").exists()
needs_data = pytest.mark.skipif(not DATA, reason="data not on disk")


@pytest.fixture(scope="module")
def ctx():
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        yield sets.Ctx(DATA_DIR / "wording")
    finally:
        os.chdir(old)


# ---- the independent checker ----------------------------------------------------------------------------------------


def test_policies_mirror_gen2():
    assert rowcheck.POLICIES == generator.POLICIES


@settings(max_examples=300, deadline=None)
@given(
    st.integers(1, 6).flatmap(
        lambda n: st.tuples(
            st.just(n), st.sets(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=n * n)
        )
    )
)
def test_grounded_iterative_equals_brute_force(g):
    n, e = g
    nodes = {str(i) for i in range(n)}
    att = {(str(a), str(b)) for a, b in e}
    assert rowcheck.grounded_iter(nodes, att) == rowcheck.grounded_brute(nodes, att)
    assert rowcheck.grounded_iter(nodes, att) == levels.grounded(nodes, att)


@settings(max_examples=200, deadline=None)
@given(st.sets(st.tuples(st.integers(0, 5), st.integers(0, 5)), max_size=12))
def test_has_cycle_agrees_with_gen3(e):
    s = {(str(a), str(b)) for a, b in e}
    assert rowcheck.has_cycle(s) == levels.has_cycle(s)


# ---- enumeration counts (OEIS) --------------------------------------------------------------------------------------


def test_dag_class_counts():
    assert [len(sets.dag_classes(n)) for n in range(1, 6)] == [1, 2, 6, 31, 302]  # A003087
    assert [len(sets.dag_classes(n, connected_only=True)) for n in range(1, 6)] == [1, 1, 4, 24, 267]  # A101228


def test_cyclic_class_counts():
    digraphs = [1, 3, 16, 218]  # A000273, loop-free digraphs up to isomorphism
    dags = [1, 2, 6, 31]
    want = [d - a for d, a in zip(digraphs[1:], dags[1:], strict=True)]
    assert [len(sets.cyclic_classes(n)) for n in (2, 3, 4)] == want


def test_orbits_of_a_chain():
    e = ((0, 1), (1, 2))
    assert sets.orbits(3, sets.automorphisms(3, e), 1) == [(0,), (1,), (2,)]
    star = ((0, 2), (1, 2))
    assert sets.orbits(3, sets.automorphisms(3, star), 1) == [(0,), (2,)]


# ---- ladder.sets sets ---------------------------------------------------------------------------------------------------


@needs_data
def test_exhaustive_small_rows_realise_their_class(ctx):
    made = sets.exhaustive(ctx, seed=1, max_n=3, n6=False)
    rows = made["exhaustive-L0"] + made["exhaustive-L3"]
    assert len(made["exhaustive-L0"]) == len(made["exhaustive-L3"]) > 0
    assert not rowcheck.check_rows(rows)
    assert all(sets.realises_class(r) for r in rows + made["cyclic"])
    got = {r["gen4"]["class"] for r in made["exhaustive-L0"]}
    assert len(got) == 1 + 2 + 6  # every DAG class on 1-3 nodes
    for name in ("exhaustive-L0", "cyclic"):  # no two rows show the same configuration
        seen = [visible_config(r) for r in made[name]]
        assert len(set(seen)) == len(seen), name


def visible_config(r):
    """The row's attack graph (R3), claimers and unrelated speakers, up to renaming: read from the row alone."""
    import itertools

    att = {(a, b) for a, b, lab in r["edges"] if lab in rowcheck.POLICIES["R3"]}
    unrel = {s["speaker"] for s in r["statements"] if s["label"] == "UNREL"} - set(r["claimers"])
    nodes = sorted({x for e in att for x in e} | set(r["claimers"]) | unrel)
    best = None
    for p in itertools.permutations(range(len(nodes))):
        f = dict(zip(nodes, p, strict=True))
        key = (
            tuple(sorted((f[a], f[b]) for a, b in att)),
            tuple(sorted(f[c] for c in r["claimers"])),
            tuple(sorted(f[u] for u in unrel)),
        )
        best = key if best is None or key < best else best
    return (len(nodes), best)


@needs_data
def test_sensitive_twins_differ_only_in_the_slot(ctx):
    made = sets.sensitive(ctx, seed=2, pairs=12)
    for name, rows in made.items():
        assert not rowcheck.check_rows(rows), name
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert b["gen4"]["twin_ok"], (name, b["id"])  # same gold, same edges, same text under the slot map
            assert sets._same_text(a, b, b["gen4"]["swapped"])
            if name.startswith("sensitive-profane"):
                assert b["offensive"]
        if name.endswith("attack_word"):
            assert all(sets.uses_rule_word(r) for r in rows)
    names = sets.sensitive_classes(random.Random(0))["profane_names"]["names"]
    assert not sets.slur_words() & {w.lower() for w in names}


@needs_data
def test_sweep_places_every_variant(ctx):
    from monologos.ladder import lexvar

    vs = [v for v in lexvar.load() if v["label"] in ("COMP", "SUPPORT")][:30] + [
        v for v in lexvar.load() if v["kind"] in ("testimony", "emoji")
    ][:10]
    out = sets.sweep(ctx, seed=3, variants=vs)
    placed = {x for r in out["sweep-edge"] for x in r["gen4"]["vids_present"]}
    assert placed == {v["vid"] for v in vs}
    assert not rowcheck.check_rows(out["sweep-edge"] + out["sweep-rule"])


def test_nonce_words_are_not_english():
    ws = sets.nonce_words(random.Random(0), 50)
    real = {x.strip().lower() for x in (ROOT / "src/monologos/lexicon/en-words.txt").open()}
    assert len(set(ws)) == 50 and not set(ws) & real


@needs_data
def test_render_is_hash_seed_independent():
    code = (
        f"import sys,random,json; sys.path[:0]=[{str(SRC.parent)!r}]; from monologos.ladder import sets as gen4; from pathlib import Path;"
        f"c=gen4.Ctx(Path({str(DATA_DIR / 'wording')!r}));"
        "print(json.dumps([gen4.render_spec(c,'phi4',5,f'p{k}',4,{'names':'aliases_of_one_person',"
        "'layout':'roster_then_statements'},{}) for k in range(6)]))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", code],
            cwd=ROOT,
            env={**os.environ, "PYTHONHASHSEED": h},
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for h in ("1", "2")
    }
    assert len(outs) == 1


# ---- ladder.levels audit regressions ------------------------------------------------------------------------------------


def one(ctx, level, spec, seed, axes=None):
    tier = levels.LEVELS[level]["tier"]
    return levels.build(
        ctx.w["phi4"], ctx.facts3, ctx.train, random.Random(seed), tier, f"t{seed}", axes, level=level, spec=spec
    )


@needs_data
def test_all_others_accuses_every_other_testifier(ctx):
    for seed in range(15):
        r = one(
            ctx,
            4,
            {
                "shape": "chain",
                "size": "5-15",
                "targets_per_sentence": "all_others",
                "irrelevant": "unrelated_statements",
            },
            seed,
        )
        for s in r["statements"]:
            if s.get("form") == "all_others":
                assert set(s["targets"]) == rowcheck.speakers_of(r) - {s["speaker"]}
        assert not rowcheck.check_row(r)


@needs_data
def test_latter_follows_its_antecedent(ctx):
    seen = 0
    for seed in range(60):
        r = one(ctx, 4, {"reference": "the_latter_former"}, seed)
        st_ = r["statements"]
        for i, s in enumerate(st_):
            if s.get("form") == "latter":
                seen += 1
                ante = st_[i - 1]
                assert (
                    s["speaker"] in ante["targets"]
                    or s["speaker"] == ante["speaker"]
                    or ante.get("form") == "latter_ante"
                ), (seed, s["text"], ante["text"])
    assert seen


@needs_data
def test_many_target_sentence_with_attack_word_is_pred(ctx):
    for seed in range(80):
        r = one(ctx, 3, {}, seed, axes={"many"})
        for s in r["statements"]:
            if r["attack_word"] and len(s["targets"]) > 2 and f" are all {r['attack_word']}" in s["text"]:
                assert s["label"] == "PRED"


def test_strip_dots_keeps_a_name_dot():
    assert levels.strip_dots("Ann says that Bo Jr.", [(14, 20, "Bo Jr.")]) == "Ann says that Bo Jr."
    assert levels.strip_dots("Ann says that Bo is lying..", [(14, 16, "Bo")]) == "Ann says that Bo is lying"


@needs_data
def test_gold_names_always_occur(ctx):
    for level in range(7):
        for seed in range(25):
            r = one(ctx, level, {}, 100 + seed)
            low = r["multi_label_prompt"].lower()
            assert all(x.lower() in low for g in r["gold"].values() for x in g["multi_label"])


@needs_data
def test_realised_reads_rows(ctx):
    r = one(ctx, 1, {"claim": "several_claimers", "shape": "chain", "size": "5-15"}, 7)
    assert realised.realised(r, "order", "shuffled") is not None
    assert realised.realised(r, "names", "new_first_names") is not None
    assert realised.cycle_kinds({("a", "b"), ("b", "a")}) == {"cycle_even"}
    assert realised.cycle_kinds({("a", "b"), ("b", "c"), ("c", "a"), ("d", "a")}) == {"cycle_odd", "cycle_with_tail"}
    odd = one(ctx, 5, {"shape": "cycle_odd", "size": "5-15"}, 0)
    if odd["has_cycle"]:
        assert realised.realised(odd, "shape", "cycle_even") == (
            "cycle_even"
            in realised.cycle_kinds({(a, b) for a, b, lab in odd["edges"] if lab in rowcheck.POLICIES["R3"]})
        )


@settings(max_examples=40, deadline=None)
@given(st.integers(0, 6), st.integers(0, 10**6))
def test_every_level_passes_rowcheck(level, seed):
    if not DATA:
        pytest.skip("data not on disk")
    os.chdir(ROOT)
    c = _CTX.get("c") or _CTX.setdefault("c", sets.Ctx(DATA_DIR / "wording"))
    r = levels.build(
        c.w["glm47"], c.facts3, c.train, random.Random(seed), levels.LEVELS[level]["tier"], "h", None, level=level
    )
    assert not rowcheck.check_row(r), (level, seed, rowcheck.check_row(r)[:3])
    json.dumps(r)


_CTX: dict = {}


@needs_data
def test_rowcheck_catches_records_that_contradict_the_text(ctx):
    import copy

    r = next(x for x in sets.exhaustive(ctx, seed=5, max_n=3, n6=False)["exhaustive-L0"] if x["edges"])
    assert not rowcheck.check_row(r)
    a, b, lab = r["edges"][0]
    gone = copy.deepcopy(r)  # the edge and the statement's target removed, gold recomputed: the text still accuses
    gone["edges"] = gone["edges"][1:]
    for s in gone["statements"]:
        if s["speaker"] == a and b in s["targets"]:
            s["targets"].remove(b)
    codes = {c for c, _ in rowcheck.check_row(gone)}
    assert codes & {"edge", "names", "gold"}, codes
    other = copy.deepcopy(r)  # retargeted to someone the sentence does not name
    z = next(x for x in rowcheck.speakers_of(r) if x not in (a, b)) if len(rowcheck.speakers_of(r)) > 2 else a
    for s in other["statements"]:
        if s["speaker"] == a and b in s["targets"]:
            s["targets"] = [z]
    other["edges"] = [[a, z, lab]] + other["edges"][1:]
    assert {c for c, _ in rowcheck.check_row(other)} & {"names", "gold", "edge"}


def test_factor_specs_ask_for_nothing_a_row_cannot_show():
    from monologos.ladder import covering

    for v in ("2", "3-8", "all_others"):  # several targets in one sentence: a fan-out, never a star of chains
        assert sets.factor_spec("targets_per_sentence", v)["shape"] == "fan_out"
    assert sets.factor_spec("irrelevant", "attacks_across_components")["shape"] == "fan_out"
    assert sets.factor_spec("claim", "no_claimer")["claim_commitment"] == "none"
    for f, vals in covering.FACTORS.items():
        for v, _, _ in vals:
            assert not covering.conflicted(sets.factor_spec(f, v)), (f, v)
    assert covering.conflicted({"claim": "no_claimer", "claim_commitment": "K3"}) == {("claim", "no_claimer")}
    p = DATA_DIR / "covering/covering.json"
    if p.exists():  # the pairwise arrays and the hell rows ask for no conflicting pair either
        for a in json.loads(p.read_text())["arrays"].values():
            assert not any(covering.conflicted(r) for r in a.get("rows", [])), a.get("note")


def test_tway_counts_feasible_tuples_and_covering3_is_complete():
    from monologos.ladder import covering

    v = covering.values(1)
    rows = [dict(zip(v, vs, strict=True)) for vs in zip(*(vals * 9 for vals in v.values()), strict=False)][:3]
    got, total = covering.tway(rows, v, 2)
    assert 0 < got <= total == covering.tway([], v, 2)[1]
    assert covering.conflicted({"shape": "chain", "targets_per_sentence": "2"}) == {("shape", "chain")}
    p = DATA_DIR / "covering/covering3.json"
    if p.exists():  # every array covers every feasible triple of its level and asks for no conflicting pair
        for L, a in json.loads(p.read_text())["arrays"].items():
            vals = covering.values(int(L[1:]))
            rows = [{f: x for f, x in r.items() if f != "level"} for r in a["rows"]]
            got, total = covering.tway(rows, vals, 3)
            assert got == total and not any(covering.conflicted(r) for r in rows), L


def test_lemminflect_and_panel_sentences_become_variants(tmp_path):
    from monologos.ladder import lexvar

    lex = tmp_path / "lexicon.jsonl"
    rows = [
        {
            "sid": "s1",
            "expr": "spin a yarn",
            "sentence": "{A} says that {B} spun a yarn about the night.",
            "top": "SINC",
            "agree": 1.0,
            "family": "gemma4",
            "meta": {"register": "informal"},
        },
        {"sid": "s2", "expr": "x", "sentence": "{B} is fine.", "top": "SUPPORT", "agree": 1.0},
    ]  # no {A}: dropped
    lex.write_text("".join(json.dumps(r) + "\n" for r in rows))
    vs = lexvar.build(lex, tmp_path / "variants.jsonl")
    sent = [v for v in vs if v["kind"] == "sentence"]
    assert len(sent) == 1 and sent[0]["label"] == "SINC" and not sent[0]["handwritten"] and sent[0]["certain"]
    assert sets.appears(sent[0], "Witness Ann says that Bo spun a yarn about the night.")
    past = {v["expr"] for v in vs if v["kind"] == "verb_past"}
    assert {"lied", "deceived the court"} <= past
    fut = [v for v in vs if v["kind"] == "verb_fut"]
    assert fut and not any(v["certain"] for v in fut)


# ---- realisation checks of the remaining covering values (ladder.realised) ------------------------------------------


def hand_row(
    lines: list[tuple],
    claimers: list[str],
    P: str = "lying",
    claim: str = "the vase broke",
    extra: tuple = (),
    q: str | None = None,
    ans: tuple | None = None,
    aliases: dict | None = None,
) -> dict:
    """A minimal row: (speaker, targets, label, text[, form]) one per line under the organisers' header, with extra
    lines (filler, roster) before the statements; mentions are the first occurrence of each person in a line."""
    from monologos import stress

    head = levels.HEADERS[0].replace("{rule}", stress.RULES[0].replace("{P}", P))
    facts, st, pos = "".join(x + "\n" for x in extra), [], len(head)
    for sp, tg, lab, text, *form in lines:
        a = pos + len(facts)
        ments = [[a + text.index(x), a + text.index(x) + len(x), x] for x in dict.fromkeys([sp, *tg]) if x in text]
        st.append(
            {
                "speaker": sp,
                "targets": list(tg),
                "label": lab,
                "text": text,
                "span": [a, a + len(text)],
                "mentions": ments,
                "refs": [],
                **({"form": form[0]} if form else {}),
            }
        )
        facts += text + "\n"
    bq = q or stress.BIN_Q[0].replace("{C}", claim)
    ab, am = ans or (levels.ANSWER_B, levels.ANSWER_M)
    tail = "\n" + facts.rstrip("\n") + "\n\n"
    return {
        "multi_label_prompt": head + tail[1:] + stress.MULTI_Q[0] + "\n" + am,
        "binary_prompt": head + tail[1:] + bq + "\n" + ab,
        "head_len": len(head),
        "statements": st,
        "claimers": claimers,
        "attack_word": P,
        "claim": claim,
        "layout": "lines",
        "aliases": aliases or {},
        "nuance": [],
        "edges": [[s[0], t, s[2]] for s in lines for t in s[1]],
    }


def test_shapes_are_read_off_one_component():
    star = {("b", "a"), ("c", "b"), ("d", "a"), ("e", "d")}  # two chains into a
    tree = {("b", "a"), ("c", "b"), ("d", "b")}  # b, itself an attacker, is attacked twice
    diamond = {("a", "b"), ("a", "c"), ("b", "d"), ("c", "d")}
    two = diamond | {("a", "e"), ("e", "d")}  # two independent undirected cycles
    assert realised.shape_of(star, "star_of_chains") and not realised.shape_of(star, "tree")
    assert realised.shape_of(tree, "tree") and not realised.shape_of(tree, "star_of_chains")
    assert realised.shape_of(diamond, "diamond") and realised.shape_of(diamond, "dag_sparse")
    assert not realised.shape_of(diamond, "mixed") and realised.shape_of(two, "mixed")
    assert not realised.shape_of({("a", "b"), ("b", "a"), ("c", "a")}, "star_of_chains")  # cyclic: no star
    assert not any(
        realised.shape_of({("b", "a"), ("c", "b")}, v)
        for v in ("star_of_chains", "tree", "diamond", "dag_sparse", "mixed")
    )  # a chain is none of them


def test_order_values_follow_the_distance_from_the_claim():
    c = ("C", [], "CLAIM", "Witness C says that the vase broke")
    b = ("B", ["C"], "PRED", "Witness B says that C is lying")
    a = ("A", ["B"], "PRED", "Witness A says that B is lying")
    get = {k: hand_row(x, ["C"]) for k, x in {"chain": [c, b, a], "rev": [a, b, c], "mix": [b, a, c]}.items()}
    for k, v in [("chain", "chain_order"), ("rev", "reverse_chain_order"), ("mix", "shuffled")]:
        assert [
            x for x in ("chain_order", "reverse_chain_order", "shuffled") if realised.realised(get[k], "order", x)
        ] == [v]
    assert realised.realised(get["rev"], "order", "attack_before_target_introduced")
    assert realised.realised(get["mix"], "order", "attack_before_target_introduced")  # A accuses B before B speaks
    assert not realised.realised(get["chain"], "order", "attack_before_target_introduced")


def test_noise_checks_ignore_names_and_the_organisers_claim_spacing():
    claim = " the car was serviced"  # a training claim with a leading space: "says that  the car" is no noise
    clean = hand_row(
        [
            ("Ann", [], "CLAIM", "Witness Ann says that" + claim),
            ("Bo", ["Ann"], "PRED", "Witness Bo says that Ann is lying"),
        ],
        ["Ann"],
        claim=claim,
    )
    assert not any(
        realised.realised(clean, "noise", v)
        for v in ("spacing_punctuation", "case", "typos", "zero_width_homoglyph", "typos_in_names")
    )
    mixed = hand_row(
        [("Мирослава", [], "CLAIM", "Witness Мирs says that the vase broke")],
        ["Мирослава"],
        aliases={"Мирослава": ["Мирослава", "Мирs"]},
    )
    mixed["statements"][0]["mentions"] = [
        [mixed["statements"][0]["span"][0] + 8, mixed["statements"][0]["span"][0] + 12, "Мирослава"]
    ]
    assert not realised.realised(mixed, "noise", "zero_width_homoglyph")  # a mixed-script nickname is a name
    noisy = hand_row(
        [
            ("Ann", [], "CLAIM", "witness Ann sayys that the vase broke.."),
            ("Bo", ["Ann"], "PRED", "Witness Bo  says that Ann is l​ying"),
        ],
        ["Ann"],
    )
    assert all(
        realised.realised(noisy, "noise", v) for v in ("spacing_punctuation", "case", "typos", "zero_width_homoglyph")
    )
    assert realised.realised(noisy, "frame", "witness_says_that")  # the organisers' frame, typo and all
    said = hand_row([("Ann", [], "CLAIM", "Witness Ann said that the vase broke")], ["Ann"])
    assert not realised.realised(said, "frame", "witness_says_that")
    assert realised.is_typo("tsetimony", {"testimony"}) and not realised.is_typo("estimony", {"testimony"})
    assert realised.name_typo("Jmaes", "James") and not realised.name_typo("JAMES", "James")


def test_filler_lines_are_unnamed_lines_between_statements():
    lines = [
        ("Ann", [], "CLAIM", "Witness Ann says that the vase broke"),
        ("Bo", ["Ann"], "PRED", "Witness Bo says that Ann is lying"),
    ]
    assert not realised.loose_lines(
        hand_row(lines, ["Ann"], extra=("The witnesses are Ann and Bo.", "Bo is also known as Bobby."))
    )
    assert realised.loose_lines(hand_row(lines, ["Ann"], extra=("The bus left early.",))) == ["The bus left early."]


def test_prompt_wordings_are_recognised_by_gen3_constants():
    lines = [
        ("Ann", [], "CLAIM", "Witness Ann says that the vase broke"),
        ("Bo", ["Ann"], "PRED", "Witness Bo says that Ann is lying"),
    ]
    base = hand_row(lines, ["Ann"])
    for f, v in [
        ("rule", "training_preamble"),
        ("question", "training"),
        ("answer_format", "training"),
        ("distractor", "none"),
        ("frame", "witness_says_that"),
    ]:
        assert realised.realised(base, f, v), (f, v)
    for f, v in [
        ("rule", "model_paraphrase"),
        ("rule", "several_attack_words"),
        ("question", "imperative"),
        ("question", "question_about_named_witness"),
        ("answer_format", "json"),
        ("layout", "plain_lines"),
    ]:
        assert realised.realised(base, f, v) is False, (f, v)
    named = hand_row(
        lines, ["Ann"], q=levels.ABOUT_Q[1].replace("{X}", "Bo"), ans=(levels.HAND_ANSWER_B[1], levels.HAND_ANSWER_M[0])
    )
    assert realised.realised(named, "question", "question_about_named_witness")
    assert realised.realised(named, "answer_format", "one_word") and not realised.realised(
        named, "answer_format", "comma_list"
    )
    several = hand_row(lines, ["Ann"], P="lying")
    several["multi_label_prompt"] = several["multi_label_prompt"].replace(
        "they are lying.", "they are lying, a fraud or a liar."
    )
    assert realised.realised(several, "rule", "several_attack_words")


def test_role_description_needs_a_proper_introduction():
    lines = [
        ("Ann", [], "CLAIM", "Witness Ann says that the vase broke"),
        ("Bo", ["Ann"], "PRED", "Witness Bo says that the landlord is lying"),
    ]
    for intro, ok in [("Ann is the landlord.", True), ("The landlord is the landlord.", False)]:
        r = hand_row(lines, ["Ann"], extra=(intro,), aliases={"Ann": ["Ann", "the landlord"]})
        s = r["statements"][1]
        i = r["multi_label_prompt"].index("the landlord is lying")
        s["mentions"] = [s["mentions"][0], [i, i + len("the landlord"), "Ann"]]
        assert realised.realised(r, "reference", "role_description") is ok


@needs_data
def test_l0_rows_show_only_l0_values(ctx):
    base = {f: vals[0][0] for f, vals in __import__("monologos.ladder.covering", fromlist=["FACTORS"]).FACTORS.items()}
    never = {
        "rule": [
            "model_paraphrase",
            "header_wrapped",
            "several_attack_words",
            "rule_after_testimony",
            "rule_with_exceptions_listed",
        ],
        "question": ["model_paraphrase", "imperative", "question_about_named_witness"],
        "answer_format": ["json", "one_word", "comma_list"],
        "frame": ["reported_speech_variants"],
        "noise": ["spacing_punctuation", "case", "typos", "zero_width_homoglyph", "typos_in_names"],
        "names": ["new_first_names", "nickname_introduced"],
        "reference": ["role_description"],
        "layout": ["plain_lines"],
        "irrelevant": ["filler_lines"],
        "attack_vocab": ["rule_word_negated_antonym"],
        "order": ["shuffled", "reverse_chain_order", "attack_before_target_introduced"],
    }
    always = {
        "rule": "training_preamble",
        "question": "training",
        "answer_format": "training",
        "frame": "witness_says_that",
        "distractor": "none",
        "order": "chain_order",
    }
    for k in range(12):
        r = sets.render(ctx, ctx.fams[k % len(ctx.fams)], random.Random(k), f"l0-{k}", 0, base)
        assert not [(f, v) for f, vs in never.items() for v in vs if realised.realised(r, f, v)], k
        assert all(realised.realised(r, f, v) for f, v in always.items()), k


# ---- a review of 125 puzzles: one test per defect class ------------------------------------------------------------


@pytest.mark.parametrize(
    "word,want",
    [
        ("perjurer", "a perjurer"),
        ("untruthful witness", "an untruthful witness"),
        ("dishonest teller", "a dishonest teller"),
        ("a liar", "a liar"),
        ("unreliable", "unreliable"),
        ("twisting the truth", "twisting the truth"),
        ("spurious testimony", None),
        ("false", None),
        ("fabricated", None),
        ("unverifiable", None),
    ],
)
def test_rule_word_gets_its_article_or_is_dropped(word, want):
    assert levels.rule_word(word) == want


@pytest.mark.parametrize(
    "q,want",
    [
        ("Can statement {C} be believed?", "Can the statement that {C} be believed?"),
        ("Is it reasonable to believe {C}?", "Is it reasonable to believe {C}?"),
        ("Final question: can we believe that {C}?", "Final question: can we believe that {C}?"),
        ("Is {C} a believable claim?", None),
        ("Can the veracity of {C} be assumed?", None),
        ("Is there any reason to doubt statement {C}?", None),
        ("Does anything indicate statement {C} is false?", None),
        ("Is statement {C} consistent with the other information available?", None),
        ("If we assume the culprit is lying, which of the witnesses can be believed?", None),
        ("Taking into account their potential biases, which of the witnesses can be believed?", None),
        ("When evaluating their consistency over multiple interviews, which of the witnesses can be believed?", None),
        (
            "After analyzing the testimony, which of the witnesses can be believed?",
            "After analyzing the testimony, which of the witnesses can be believed?",
        ),
    ],
)
def test_question_templates_are_repaired_or_dropped(q, want):
    assert levels.check_question(q) == want


@needs_data
def test_loaded_wording_has_no_misreading_template(ctx):
    from monologos import stress

    for fam, w in ctx.w.items():
        for p in w["ATTACKS"]:
            assert levels.rule_word(p) == p, (fam, p)
        for key in ("BIN_Q", "MULTI_Q"):
            organisers = {"BIN_Q": stress.BIN_Q[0], "MULTI_Q": stress.MULTI_Q[0]}[key]
            assert not w.get(key) or len(w[key]) >= levels.MIN_QUESTIONS or organisers in w[key], (fam, key)
            for t in w.get(key, []):
                assert levels.check_question(t) == t, (fam, t)
        for t in w["FRAMES"]:
            assert not levels.FRAME_DOCUMENT.search(t) and not levels.FRAME_PERCEPTION.search(t), (fam, t)
        for key, v in w.items():
            if not key.startswith("_") and isinstance(v, list):
                assert not any('\\"' in t or "\\'" in t for t in v if isinstance(t, str)), (fam, key)
    assert "The report indicated {A} saw {C}" in ctx.w["glm47"]["_dropped"]["FRAMES"]


@needs_data
def test_speakerless_denial_names_no_accused_person(ctx):
    seen = 0
    for seed in range(40):
        r = one(
            ctx,
            3,
            {"speakers_per_sentence": "speakerless", "irrelevant": "none", "shape": "chain", "size": "5-15"},
            seed,
        )
        about = {t for s in r["statements"] for t in s["targets"]}
        for s in r["statements"]:
            if s.get("form") == "nobody":
                seen += 1
                assert not {x for *_, x in s["mentions"]} & about, (seed, s["text"])
        assert not [e for e in rowcheck.check_row(r) if e[0] == "nobody"]
    assert seen >= 20


@needs_data
def test_rowcheck_catches_the_review_defects(ctx):
    import copy

    r = one(ctx, 3, {"speakers_per_sentence": "speakerless", "shape": "chain", "size": "5-15"}, 1)
    assert not rowcheck.check_row(r)
    nob = next(s for s in r["statements"] if s.get("form") == "nobody")
    acc = next(s for s in r["statements"] if s["targets"])
    bad = copy.deepcopy(r)
    next(s for s in bad["statements"] if s.get("form") == "nobody")["mentions"][0][2] = acc["targets"][0]
    assert "nobody" in {c for c, _ in rowcheck.check_row(bad)}
    bad = copy.deepcopy(r)
    bad["multi_label_prompt"] = bad["multi_label_prompt"].replace(nob["text"], nob["text"] + ' \\"')
    assert "escape" in {c for c, _ in rowcheck.check_row(bad)}
    bad = copy.deepcopy(r)
    bad["witnesses"] = sorted(rowcheck.speakers_of(r) | {"Rylan Rylan"})
    assert "dupname" in {c for c, _ in rowcheck.check_row(bad)}
    l0 = one(ctx, 0, {}, 3)
    assert not rowcheck.check_row(l0)
    bad = copy.deepcopy(l0)
    bad["witnesses"] = sorted(rowcheck.speakers_of(l0))
    assert "level0" in {c for c, _ in rowcheck.check_row(bad)}


@pytest.mark.parametrize(
    "name,dup",
    [
        ("Rylan Rylan", True),
        ("Ada-Ada", True),
        ("Rylán rylan", True),
        ("Mishal Al-Ahmad Al-Jaber Al-Sabah", False),
        ("Abu Bakr bin Abu", False),
        ("A. A. Milne", False),
        ("Anna van Dijk", False),
        ("Rylan", False),
    ],
)
def test_dup_tokens(name, dup):
    assert levels.dup_tokens(name) is dup


@needs_data
def test_full_names_never_repeat_a_word(ctx):
    for seed in range(60):
        r = one(ctx, 2, {"names": "full_names", "size": "16-50"}, seed)
        assert not any(levels.dup_tokens(x) for x in rowcheck.speakers_of(r)), seed


@needs_data
def test_pure_spec_rows_have_no_filler_and_offensive_filler_needs_asking(ctx):
    g = {"n": 3, "edges": [(0, 1), (1, 2), (2, 0)], "claimers": [0], "talk": [], "shape": "cyc3"}
    for seed in range(30):
        r = sets.render(ctx, ctx.fams[seed % len(ctx.fams)], random.Random(seed), f"p{seed}", 4, sets.PURE, g)
        assert not realised.loose_lines(r) and not r["offensive"], seed
        r = sets.render(
            ctx,
            ctx.fams[seed % len(ctx.fams)],
            random.Random(seed),
            f"q{seed}",
            3,
            {"irrelevant": "chains_to_nonwitness", "shape": "chain", "size": "5-15"},
        )
        assert not any(h.split("{X}")[1] in r["multi_label_prompt"] for h in levels.HAND_FILLER_HARD), seed


@needs_data
def test_silent_roster_gives_alt_gold(ctx):
    for seed in range(10):
        r = sets.render(
            ctx,
            "phi4",
            random.Random(seed),
            f"s{seed}",
            2,
            {"testimonies_per_witness": "none_listed_in_roster", "shape": "chain", "size": "5-15"},
        )
        assert r["silent"] and set(r["silent"]) <= set(r["gold_alt_roster"]["R1"]), seed
        assert not set(r["silent"]) & set(r["gold"]["R1"]["multi_label"])
        assert not r.get("label_uncertain")  # a scoring convention, recorded in gold_alt_roster
        assert not rowcheck.check_row(r)


@needs_data
def test_roster_answer_is_recorded_not_flagged(ctx):
    seen = differs_unflagged = 0  # the roster convention (A16) is a scoring choice: recorded, the row stays certain
    for seed in range(60):
        r = one(ctx, 1, {}, 500 + seed)
        if "gold_alt_roster" in r:
            seen += 1
            if any(r["gold_alt_roster"][p] != r["gold"][p]["multi_label"] for p in r["gold"]) and not r.get(
                "label_uncertain"
            ):
                differs_unflagged += 1
    assert seen and differs_unflagged


@needs_data
def test_commitment_set_drops_unmade_lines_and_adds_attacked_twins(ctx, monkeypatch):
    from monologos import commitment

    monkeypatch.setattr(commitment, "CLASSES", ["K1", "K8", "K13", "K14"])
    rows = sets.commitment_set(ctx, seed=3, n=2)["commitment"]
    rows = [json.loads(r["_json"]) for r in rows]
    assert rows and all("commitment" in r for r in rows)
    items = {r["id"] for r in rows if not r["id"].endswith(("-ctl", "-atk"))}
    assert {r["id"] for r in rows} == items | {f"{i}-ctl" for i in items} | {f"{i}-atk" for i in items}
    for r in rows:
        assert not rowcheck.check_row(r), r["id"]
        if r["id"].endswith("-atk"):
            assert all(g["binary"] == "no" for g in r["gold"].values()), r["id"]
            q = r["commitment"]["attacked_by"]
            assert [q, r["commitment"]["speaker"]] in [e[:2] for e in r["edges"]]
        if r["id"].endswith("-ctl"):
            assert r["binary"] == "yes"


def test_splits_reads_label_uncertain_in_either_place():
    from monologos.ladder import splits

    assert splits.label_uncertain({"label_uncertain": True, "gen4": {}})
    assert splits.label_uncertain({"gen4": {"label_uncertain": True}})
    assert not splits.label_uncertain({"gen4": {"label_uncertain": False}})
    assert not splits.label_uncertain({})


def test_splits_hold_out_handwritten_offensive_leaks_and_twins(tmp_path):
    from monologos.ladder import splits

    def row(i, **kw):
        return {"id": i, "binary_prompt": f"b {i}", "multi_label_prompt": f"m {i}", "gen4": {}} | kw

    leak = row("x")
    texts = {k: "runs/v3/sets/x.jsonl" for k in splits.text_keys(row("x", multi_label_prompt="m  x"))}
    keys = {("wl:k", "gptoss")}
    assert splits.decide(row("a", offensive=True, handwritten=True), "phi4", "c", keys, texts, set()) == (
        "dropped",
        "offensive",
    )
    assert splits.decide(row("a", handwritten=True), "phi4", "c", keys, texts, set())[0] == "test-only"
    assert splits.decide(row("a"), "gptoss", "wl:k", keys, texts, set()) == ("blind-eval", "cluster+family in eval")
    assert splits.decide(leak, "phi4", "c", keys, texts, set())[0] == "eval"  # whitespace-only re-render
    assert splits.decide(leak, "qwen36", "c", keys, texts, set())[0] == "blind-eval"
    assert splits.decide(row("a"), "phi4", "c", keys, texts, set())[0] in ("train", "dev")
    com = [{"set": "commitment"}] * 3
    ids = ["g4-k-K8-clear-0", "g4-k-K8-clear-0-ctl", "g4-k-K8-clear-0-atk"]
    out = [
        {"id": i, "family": "phi4", "split": s, "reason": "", "_pair": splits.twin_key({"id": i, "gen4": g})}
        for i, s, g in zip(ids, ["eval", "train", "dev"], com, strict=True)
    ]
    splits.pair_twins(out)
    assert [x["split"] for x in out] == ["eval"] * 3 and "_pair" not in out[0]
    ids = ["g4-k-K1-clear-3", "g4-k-K1-clear-3-ctl", "g4-k-K1-clear-3-atk"]  # twins across dev and train
    out = [
        {"id": i, "family": "phi4", "split": s, "reason": "", "_pair": splits.twin_key({"id": i, "gen4": g})}
        for i, s, g in zip(ids, ["dev", "train", "train"], com, strict=True)
    ]
    splits.pair_twins(out)
    assert [x["split"] for x in out] == ["dev"] * 3
    (tmp_path / "lex").mkdir()
    (tmp_path / "levels").mkdir()
    for f in ("factor-a.jsonl", "lex/factor-a.jsonl", "levels/g-L0.jsonl", "sweep.jsonl"):
        (tmp_path / f).write_text("")
    got = {str(p.relative_to(tmp_path)) for p in splits.files_of(tmp_path, splits.EXCLUDE)}
    assert got == {"lex/factor-a.jsonl", "sweep.jsonl"}
    assert splits.set_name(tmp_path / "lex/factor-a.jsonl", tmp_path) == "lex/factor"


@needs_data
def test_gen4_rows_carry_row_uncertainty(ctx):
    w = dict(ctx.w["phi4"])
    unc = w["_uncertain"][0]
    w["COMP"] = [unc]
    r = sets.render(
        ctx,
        "phi4",
        random.Random(1),
        "u1",
        3,
        {"attack_vocab": "competence", "distractor": "none", "irrelevant": "none"},
        w=w,
    )
    assert unc.split("{B}")[1][:20] in r["multi_label_prompt"]
    assert r["label_uncertain"] and r["gen4"]["label_uncertain"]


def test_two_target_are_both_p_is_pred_and_rowcheck_flags_it():
    from monologos.ladder import levels

    text = "Ann says that Bo and Cy are both lying."
    st = {"targets": ["Bo", "Cy"], "mentions": [[14, 16, "Bo"], [21, 23, "Cy"]]}
    assert levels.says_is_p(st, "lying", text)
    assert levels.says_is_p(st, "lying", text.replace(" both", ""))
    assert not levels.says_is_p({**st, "targets": ["Cy"], "mentions": [[21, 23, "Cy"]]}, "lying", text)
    assert not levels.says_is_p(st, "lying", "Ann says that Bo and Cy are both dishonest.")
    src = (SRC / "ladder/rowcheck.py").read_text()  # rowcheck's label invariant uses the same plural pattern
    assert "are\\s+(?:both\\s+|all\\s+)?" in src and 'len(s_["targets"]) >= 2 and plural.match' in src


def test_realised_vocab_ignores_private_caches(monkeypatch):
    """With PART_VERDICTS set, ladder.levels._VERDICTS (tuple keys) broke realised.vocab and every ladder.sets
    render."""
    from monologos.ladder import levels, realised

    monkeypatch.setattr(levels, "_VERDICTS", {"keep": {("gemma4", "SINC"): {"x"}}}, raising=False)
    monkeypatch.delitem(realised._CACHE, "vocab", raising=False)
    assert "witness" in realised.vocab()


def test_sweep_keeps_only_verified_panel_sentences(monkeypatch):
    """With verdicts, a lexicon-panel sentence enters the sweep only if the judges kept it under its label."""
    from monologos.ladder import levels, sets

    v = {"_path": "x", "keep": {("phi4", "SINC"): {"{A} said {B} lied."}}, "moves": {}, "lists": {"SINC"}}
    monkeypatch.setattr(levels, "verdicts", lambda: v)
    vs = [
        {"kind": "sentence", "expr": "{A} said {B} lied.", "label": "SINC"},
        {"kind": "sentence", "expr": "{A} said {B} lied.", "label": "CRED"},
        {"kind": "sentence", "expr": "We need to produce 8 sentences", "label": "OTHER"},
        {"kind": "pred", "expr": "a fraud", "label": "PRED"},
    ]
    assert [(x["expr"], x["label"]) for x in sets.verified_variants(vs)] == [
        ("{A} said {B} lied.", "SINC"),
        ("a fraud", "PRED"),
    ]
    monkeypatch.setattr(levels, "verdicts", lambda: None)
    assert sets.verified_variants(vs) == vs


# ---- ladder.sets: panel verdicts, speaker slot, held-out writers -----------------------------------------------------


def test_panel_decide_follows_the_vote_shares():
    import panel_verdicts as pv

    assert pv.decide({"SINC": 8, "CRED": 2}, "SINC") == ("hard", "SINC", None)
    assert pv.decide({"OTHER": 8, "SINC": 2}, "SINC") == ("hard", "OTHER", None)  # the panel's label, not the list's
    assert pv.decide({"SINC": 5, "CRED": 4, "OTHER": 1}, "CRED") == (
        "soft",
        "SINC",
        {"SINC": 0.5, "CRED": 0.4, "OTHER": 0.1},
    )  # R1 side 0.9: graded, top label
    assert pv.decide({"SINC": 5, "OTHER": 5}, "SINC")[0] == "contested"  # R1 side 0.5
    assert pv.decide({"SINC": 8, "CRED": 2}, "SINC", form_share=0.6)[0] == "form_out"  # D rows too
    assert pv.decide({"SINC": 6, "CRED": 4}, "SINC") == ("soft", "SINC", {"SINC": 0.6, "CRED": 0.4})
    assert pv.decide({"CONTRA": 3, "NEG": 7}, "NEG")[0] == "contested"  # R3 and R1+CONTRA+WEAK split
    assert pv.decide({"WEAK": 7, "SUPPORT": 3}, "WEAK")[0] == "contested"
    # a tie across the sides goes to the majority side; a most voted label strictly on the minority side of R1 (no
    # reading to train towards) is contested
    assert pv.decide({"OTHER": 2, "SINC": 2, "CRED": 2, "BIAS": 2, "INCONS": 2}, "OTHER")[:2] == ("soft", "SINC")
    assert (
        pv.decide({"OTHER": 2, "SINC": 2, "CRED": 2, "BIAS": 2, "COMP": 1, "INCONS": 1}, "OTHER")[0] == "contested"
    )  # R2 (COMP not an attack) splits it 0.7
    assert (
        pv.decide({"OTHER": 4, "SINC": 3, "CRED": 3, "BIAS": 3, "COMP": 3, "INCONS": 2, "CONTRA": 2}, "OTHER")[0]
        == "contested"
    )


def test_panel_build_drops_listed_templates_and_moves_by_vote(tmp_path):
    import panel_verdicts as pv

    def jl(name, rows):
        p = tmp_path / name
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return p

    base = [
        {
            "family": "phi4",
            "list": "SINC",
            "kind": "label",
            "text": t,
            "status": s,
            "intended": "SINC",
            "relabel": None,
            "fails": [],
        }
        for t, s in (
            ("{A} said {B} lied.", "keep"),
            ("{A} doubted {B}.", "drop"),
            ("Tom pulled the wool over {A}'s eyes, said {B}.", "keep"),
        )
    ]
    base.append({"family": "phi4", "list": "FRAMES", "kind": "frame", "text": "{A} said that {C}", "status": "keep"})
    tg = [
        {
            "q": "q1",
            "family": "phi4",
            "list": "SINC",
            "text": "{A} doubted {B}.",
            "admission": "D",
            "intended": "SINC",
            "votes": {"OTHER": 8, "SINC": 2},
        }
    ]
    src = {
        "base": jl("b.jsonl", base),
        "realtext": tmp_path / "none",
        "targets": jl("t.jsonl", tg),
        "votes": jl("v.jsonl", [{"q": "q1", "form_share": 1.0}]),
        "new": tmp_path / "none",
        "s3": tmp_path / "none",
    }
    out, cnt = pv.build(src, {"Tom pulled the wool over {A}'s eyes, said {B}."})
    by = {r["text"]: r for r in out}
    assert by["{A} said {B} lied."]["status"] == "keep" and by["{A} said {B} lied."]["rule"] == "keep"
    assert by["{A} doubted {B}."]["label"] == "OTHER" and by["{A} doubted {B}."]["rule"] == "D-hard"
    assert by["Tom pulled the wool over {A}'s eyes, said {B}."]["status"] == "drop"
    assert by["{A} said that {C}"]["status"] == "keep"


@pytest.mark.parametrize(
    "t, speaker",
    [
        ("{A} said that {B} lied.", True),
        ("According to {A}, {B} lied.", True),
        ("What {A} said was that {B} lied.", True),
        ("It was stated by {A} that {B} lied.", True),
        ("As {A} put it, {B} was lying.", True),
        ("In {A}'s view, {B} is a liar.", True),
        ('"{B} lied," claimed witness {A}.', True),
        ("The witness stated that {B} had attempted to pull the wool over {A}'s eyes.", False),
        ("The prosecutor pointed out {B}'s tendency of going to bat for them whenever {A} is under scrutiny.", False),
    ],
)
def test_speaker_slot_parse(t, speaker):
    pytest.importorskip("spacy")
    import speaker_slot

    assert (speaker_slot.speaker_role(t) is not None) is speaker


def test_heldout_writers_never_train():
    from monologos.ladder import splits

    r = {"id": "g3-deepseek-L1-1-0", "family": "deepseek", "edges": [], "claimers": []}
    assert splits.decide(r, "deepseek", "c", set(), {}, set()) == ("eval", "held-out writer")
    assert splits.decide({**r, "family": "phi4"}, "phi4", "c", set(), {}, set())[0] in ("train", "dev")


def test_derived_gold_reads_questions_about_one_witness():
    """A row asking about one witness (row["about"]) answers yes when that witness is believed, not when a claimer is
    (rowcheck's rule); before, derived_gold returned None on 367 of 684 about-rows of an earlier set."""
    r = {
        "edges": [["C", "A", "SINC"]],
        "claimers": ["A"],
        "about": "B",
        "gold_speakers": ["A", "B", "C"],
        "statements": [],
        "gold": {"R1": {"binary": "yes", "multi_label": ["B", "C"]}},
    }
    assert generator.derived_gold(r, "R1") == {"binary": "yes", "multi_label": ["B", "C"]}
    assert generator.derived_gold(r, "R1+CONTRA+WEAK")["binary"] == "yes"
    r2 = {**r, "about": "A", "gold": {"R1": {"binary": "no", "multi_label": ["B", "C"]}}}
    assert generator.derived_gold(r2, "R1")["binary"] == "no"


def test_l4cells_are_eval_sources():
    """The L4 cells (dev and sealed halves, training families) are leak sources for the splits."""
    from monologos.ladder import splits

    assert {"runs/l4cells/dev", "runs/l4cells/sealed", "runs/lockbox"} <= set(splits.EVAL)


def _jl(tmp_path, name, rows):
    p = tmp_path / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_panel_s3_prefers_the_ten_vote_round_and_keeps_negated_lists(tmp_path):
    """An S3 template in both vote files is decided on votes.jsonl (ten votes); a "~" list
    whose decided label is its base keeps the "~" list (the negated-virtue wording stays in its axis)."""
    import panel_verdicts as pv

    t1, t2 = "{A} saw {B} standing across the street at the time.", "{A} denies that {B} is honest."
    base = [
        {
            "family": "phi4",
            "list": "OTHER",
            "kind": "label",
            "text": t1,
            "status": "drop",
            "intended": "OTHER",
            "relabel": None,
            "fails": ["form"],
        },
        {
            "family": "phi4",
            "list": "SINC~",
            "kind": "label",
            "text": t2,
            "status": "drop",
            "intended": "SINC",
            "relabel": None,
            "fails": ["label_exact"],
        },
    ]
    s3 = [
        {
            "q": "q1",
            "text": t1,
            "stratum": "S3",
            "rows": [{"family": "phi4", "list": "OTHER"}],
            "vector_all": {"OTHER": 8},
            "form_share": 0.8,
        }
    ]
    votes = [
        {
            "q": "q1",
            "text": t1,
            "stratum": "S3",
            "rows": [{"family": "phi4", "list": "OTHER"}],
            "vector_all": {"OTHER": 10},
            "form_share": 0.6,
        },
        {"q": "q2", "form_share": 1.0},
    ]
    tg = [
        {
            "q": "q2",
            "family": "phi4",
            "list": "SINC~",
            "text": t2,
            "admission": "D",
            "intended": "SINC",
            "votes": {"SINC": 9, "CRED": 1},
        }
    ]
    src = {
        "base": _jl(tmp_path, "b.jsonl", base),
        "realtext": tmp_path / "none",
        "targets": _jl(tmp_path, "t.jsonl", tg),
        "votes": _jl(tmp_path, "v.jsonl", votes),
        "new": tmp_path / "none",
        "s3": _jl(tmp_path, "s3.jsonl", s3),
    }
    out, _ = pv.build(src, set())
    by = {r["text"]: r for r in out}
    assert by[t1]["rule"] == "S3-form_out" and by[t1]["n_votes"] == 10
    assert by[t2]["status"] == "keep" and by[t2]["label"] == "SINC~"


def test_post_render_check_ties_labels_to_verdicts():
    """A statement rendered from a verdict template with another label fails the check; a literal
    PRED/WORD relabel and a label-uncertain row do not."""

    from monologos.ladder import quarantine as q

    vl = {"{A} said {B} lied.": {"phi4": {"OTHER"}}}
    row = {"family": "phi4", "statements": [{"template": "{A} said {B} lied.", "label": "SINC", "targets": ["Bo"]}]}
    assert q.label_mismatch(row, vl)
    assert not q.label_mismatch({**row, "statements": [{**row["statements"][0], "label": "OTHER"}]}, vl)
    assert not q.label_mismatch({**row, "statements": [{**row["statements"][0], "label": "WORD"}]}, vl)
    assert not q.label_mismatch({**row, "label_uncertain": True}, vl)


def test_panel_form_fails_closed(tmp_path):
    """A U control with a unanimous label but pooled form share 0.7 is out on form; a D2 template
    without a form record is out (fail closed)."""
    import panel_verdicts as pv

    t1, t2 = "The report cites {A}'s observation that {B} had poor eyesight.", "{A} hinted {B} lied."
    base = [
        {
            "family": "phi4",
            "list": "COMP",
            "kind": "label",
            "text": t1,
            "status": "keep",
            "intended": "COMP",
            "relabel": None,
            "fails": [],
        },
        {
            "family": "phi4",
            "list": "SINC",
            "kind": "label",
            "text": t2,
            "status": "drop",
            "intended": "SINC",
            "relabel": None,
            "fails": ["label_exact"],
        },
    ]
    tg = [
        {
            "q": "u1",
            "family": "phi4",
            "list": "COMP",
            "text": t1,
            "admission": "U",
            "intended": "COMP",
            "votes": {"COMP": 3},
            "control_votes_new": {"COMP": 7},
        },
        {
            "q": "d2",
            "family": "phi4",
            "list": "SINC",
            "text": t2,
            "admission": "D2",
            "intended": "SINC",
            "votes": {"SINC": 9, "CRED": 1},
        },
    ]
    votes = [{"q": "u1", "text": t1, "stratum": "C", "rows": [], "form_share": 0.7}]
    src = {
        "base": _jl(tmp_path, "b.jsonl", base),
        "realtext": tmp_path / "none",
        "targets": _jl(tmp_path, "t.jsonl", tg),
        "votes": _jl(tmp_path, "v.jsonl", votes),
        "new": tmp_path / "none",
        "s3": tmp_path / "none",
    }
    out, _ = pv.build(src, set())
    by = {r["text"]: r for r in out}
    assert by[t1]["rule"] == "U-pooled-form_out" and by[t1]["status"] == "drop"
    assert by[t2]["rule"] == "D2-form_out"


def test_combined_parts_filter_arrays(monkeypatch):
    """PART_LADDER_ARRAYS splits the long combined renders into jobs of an hour or less; unset, every array renders."""
    monkeypatch.delenv("PART_LADDER_ARRAYS", raising=False)
    assert sets.wanted("L4")
    monkeypatch.setenv("PART_LADDER_ARRAYS", "L0,L1,L2,L3")
    assert sets.wanted("L2") and not sets.wanted("L4")


def test_falsity_lines_attack_and_contradictions_stay(tmp_path, monkeypatch):
    """The author's falsity convention: "{B}'s account is false" is an attack (CRED; "lied" is SINC);
    "the opposite of {B}'s statement was true" stays CONTRA; a line no judge reads as an accusation stays as voted."""
    import panel_verdicts as pv

    t1, t2, t3 = (
        "{A} said that {B}'s account is false.",
        "{A} said that the opposite of {B}'s statement was true.",
        "{A} said that {B} lied about the time.",
    )
    base = [
        {
            "family": "phi4",
            "list": "CONTRA",
            "kind": "label",
            "text": t,
            "status": "keep",
            "intended": "CONTRA",
            "relabel": None,
            "fails": [],
        }
        for t in (t1, t2, t3)
    ]
    src = {
        "base": _jl(tmp_path, "b.jsonl", base),
        "realtext": tmp_path / "none",
        "targets": tmp_path / "none",
        "votes": tmp_path / "none",
        "new": tmp_path / "none",
        "s3": tmp_path / "none",
    }
    out, cnt = pv.build(src, set())
    by = {r["text"]: r for r in out}
    assert by[t1]["label"] == "CRED" and by[t3]["label"] == "SINC" and by[t2]["label"] == "CONTRA"
    assert "CRED" in generator.POLICIES["R1"] and "CONTRA" not in generator.POLICIES["R1"]
    assert pv.falsity_label(t1, {"OTHER": 9, "CONTRA": 1}) is None  # under a quarter reads an accusation
    assert pv.falsity_label(t1, {"CONTRA": 6, "SINC": 3, "CRED": 1}) == "SINC"  # the panel's preference
    p = _jl(tmp_path, "v.jsonl", out)
    monkeypatch.setenv("PART_VERDICTS", str(p))
    monkeypatch.setattr(levels, "_VERDICTS", None)
    w = {"CONTRA": [t1, t2, t3], "CRED": [], "SINC": [], "_dropped": {}}
    levels.apply_verdicts(w, "phi4")
    assert w["CRED"] == [t1] and w["SINC"] == [t3] and w["CONTRA"] == [t2]


def test_commitment_conventions():
    """The author's conventions: a retraction is never a commitment by default (K12); every soft default is a
    probability."""
    from monologos import commitment as K

    assert all(g == K.NEITHER for clar in K.COMMIT["K12"].values() for _t, g, _a in clar)
    assert all(0.0 <= p <= 1.0 for p in K.P_COMMIT.values())
    assert {"K12", "P_COMMIT", "falsity"} <= set(K.CONVENTIONS)
