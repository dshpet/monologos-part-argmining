"""Checks that mutation testing of ladder.levels found missing: generator behaviour that changed under a mutant while
rowcheck, realised and the ladder.levels and ladder.sets tests stayed green. Run from the repository
root."""

import json
import os
import random
import re
import subprocess
import sys

import networkx as nx
import pytest
from paths import DATA_DIR, ROOT, SRC  # noqa: E402

from monologos.ladder import (
    covering,  # noqa: E402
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


# ---- pure helpers -------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "verb,want",
    [
        (" says that", " say that"),
        (" is P", " are P"),
        (" was", " were"),
        (" has", " have"),
        (" does", " do"),
        (" testifies", " testify"),
        (" denies", " deny"),
        (" dies", " die"),
        (" dismisses it", " dismiss it"),
        (" discusses", " discuss"),
        (" watches", " watch"),
        (" pushes", " push"),
        (" fixes", " fix"),
        (" buzzes", " buzz"),
        (" claims", " claim"),
        (" accuses", " accuse"),
        (" lies", " lie"),
        (" focus", " focus"),
        (" this", " this"),
        (" kiss", " kiss"),
        (" said", " said"),
        ("", ""),
    ],
)
def test_they_agree(verb, want):
    assert levels.they_agree(verb) == want


def _cycles(n, e):
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(e)
    cyc = list(nx.simple_cycles(g))
    on = {x for c in cyc for x in c}
    return g, sorted(len(c) for c in cyc), on


@pytest.mark.parametrize(
    "kind,lens,sizes",
    [
        ("cycle2", {(2,)}, range(2, 6)),
        ("cycle_odd", {(3,), (5,), (7,)}, range(3, 11)),
        ("cycle_even", {(4,), (6,)}, range(4, 10)),
        ("cycle_tail", {(2,), (3,), (4,)}, range(5, 11)),
        ("cycle_multi", {(2, 3)}, range(7, 11)),
    ],
)
def test_cycle_graph_has_the_kind_it_names(kind, lens, sizes):
    """The `shape` a level row records for a random cycle graph is the graph it got: one cycle of the named parity
    (two disjoint ones for cycle_multi), a chain hanging from it for cycle_tail, every node in some attack, and every
    size of the documented range drawn."""
    seen = set()
    for s in range(300):
        n, e, k = levels.cycle_graph(random.Random(s), kind)
        g, ls, on = _cycles(n, e)
        assert k == kind and tuple(ls) in lens, (kind, s, ls)
        assert {x for ed in e for x in ed} == set(range(n)), (kind, s)
        if kind == "cycle_tail":  # the cycle attacks a chain hanging from it
            assert any(a in on and b not in on for a, b in e), (kind, s)
        elif kind == "cycle_multi":
            assert nx.number_weakly_connected_components(g) <= 2
        else:
            assert not any(a in on and b not in on for a, b in e)  # tails attack into the cycle
        seen.add(n)
    assert seen == set(sizes), (kind, sorted(seen))


def test_forest_has_the_deep_chain_and_no_cycle():
    for s in range(20):
        n, deep = 40 + s, 10 + s
        e = levels.forest(n, random.Random(s), deep)
        assert not levels.has_cycle({(str(a), str(b)) for a, b in e})
        assert {(j + 1, j) for j in range(deep - 1)} <= e
        assert {x for ed in e for x in ed} <= set(range(n))
        assert realised.longest_path({(str(a), str(b)) for a, b in e}) >= deep - 1


# ---- the ladder's contract ----------------------------------------------------------------------------------------

TRAIN_HEAD = "The following is a reasoning puzzle. Witnesses should always be believed"
BEYOND_FORMS = {
    "joint",
    "self",
    "vouch_after",
    "repeat",
    "contra_claim",
    "claim_deny",
    "claim_deny_self",
    "joint_claim",
    "quote1",
    "quote2",
    "quote3",
}


def ladder_errors(r: dict) -> list[str]:
    """What a level-only row (no covering spec) may not contain, per ladder.levels.LEVELS: L0 organiser-like; L1 adds shapes,
    sizes, labels and four layouts; L2 is L1 wording in markdown with 5-15 persons and no roster; up to L4 no cycle and
    nothing beyond the stated rules; quotes and the mixed layout only at L6."""
    L, out = r["level"], []
    forms = {s.get("form") for s in r["statements"]}
    if L == 0:
        if r["shape"] not in ("train", "chain"):
            out.append(f"shape {r['shape']}")
        if {e[2] for e in r["edges"]} - {"PRED"} or {s["label"] for s in r["statements"]} - {"PRED", "CLAIM"}:
            out.append("label other than PRED/CLAIM")
        if len(r["claimers"]) != 1 or set(r["breaks"]) - {"A19"} or r["layout"] != "lines":
            out.append(f"not organiser-like: {r['breaks']}")
        first = min((s["span"][0] for s in r["statements"]), default=r["head_len"])
        if "witnesses" in r or r["multi_label_prompt"][r["head_len"] : first].strip():  # no roster or witness list
            out.append("roster or witness-list intro")
    if L <= 1:
        if (
            not r["multi_label_prompt"].startswith(TRAIN_HEAD)
            or r.get("q_first")
            or "\n\nFinal question: can we believe that " not in r["binary_prompt"]
        ):
            out.append("prompt frame is not the training one")
        if r["handwritten"] or r["aliases"] or forms - {None, "irrelevant"}:
            out.append("handwritten, aliases or special forms")
        if r["layout"] not in ("lines", "joined", "numbered", "prose"):
            out.append(f"layout {r['layout']}")
    if L == 2:
        persons = set(r["gold_speakers"]) | {x for e in r["edges"] for x in e[:2]}
        if r["layout"] not in ("md_numbered", "md_bullets") or not 5 <= len(persons) <= 15:
            out.append(f"not varied: layout {r['layout']}, {len(persons)} persons")
        head = r["multi_label_prompt"][: r["head_len"]]
        if not head.startswith(TRAIN_HEAD + " unless") or "\n" in head.rstrip("\n") or r.get("q_first"):
            out.append("preamble is not the training one on one line")
        first = min((s["span"][0] for s in r["statements"]), default=r["head_len"])
        if "witnesses" in r or not re.fullmatch(
            r"(#+ |\*\*)[^\n]+\n\n(1\. |[-*] )", r["multi_label_prompt"][r["head_len"] : first]
        ):
            out.append("roster, witness list or no heading")
        if r["handwritten"] or r["aliases"] or forms - {None, "irrelevant", "coref", "coref_lead", "coref_ante"}:
            out.append("handwritten, aliases or special forms")
        if {e[2] for e in r["edges"]} - {"PRED", "WORD", "SINC", "CRED", "OTHER"}:
            out.append("labels beyond set 2")
    if L <= 3 and "garble" in r["axes"]:
        out.append("garbled")
    if L <= 3 and (r["offensive"] or max((len(x) for x in r["gold_speakers"]), default=0) > 40):
        out.append("offensive or very long names")
    if L <= 4:
        if r["has_cycle"] or forms & BEYOND_FORMS or not 1 <= len(r["claimers"]) <= 2:
            out.append(
                f"beyond the stated rules: cycle {r['has_cycle']}, {sorted(forms & BEYOND_FORMS)}, "
                f"{len(r['claimers'])} claimers"
            )
    if L <= 5 and (forms & {"quote1", "quote2", "quote3"} or r["layout"] == "mixed"):
        out.append("quotes or mixed layout")
    return out


@needs_data
@pytest.mark.parametrize("level", range(7))
def test_ladder_contract(ctx, level):
    bad = []
    for k in range(20 if level == 6 else 60):  # L6 rows are large
        fam = ctx.fams[k % len(ctx.fams)]
        r = levels.build(
            ctx.w[fam],
            ctx.facts3,
            ctx.train,
            random.Random(f"ladder|{level}|{k}"),
            levels.LEVELS[level]["tier"],
            f"t{k}",
            None,
            level=level,
        )
        bad += [(k, e) for e in ladder_errors(r)]
    assert not bad, bad[:5]


@needs_data
def test_ladder_draws_every_shape_and_cycle_kind(ctx):
    """Every shape a level may draw shows up (a mutant that drops one from the draw stays rowcheck-clean)."""
    want = {
        0: {"train", "chain"},
        1: {"train", "chain", "fanout", "fanin", "diamond", "tree", "dag", "mixed"},
        2: set(levels.VARIED_SHAPES),
        5: {"cycle2", "cycle_odd", "cycle_even", "cycle_tail", "cycle_multi"},
    }
    for level, shapes in want.items():
        got = set()
        for k in range(400):
            r = levels.build(
                ctx.w["phi4"],
                ctx.facts3,
                ctx.train,
                random.Random(f"shapes|{level}|{k}"),
                levels.LEVELS[level]["tier"],
                f"t{k}",
                None,
                level=level,
            )
            got.add(r["shape"])
            if shapes <= got:
                break
        assert shapes <= got, (level, sorted(shapes - got))


# ---- every factor value shows (ladder.sets.render_spec's retry budget) -----------------------------------------------------

KNOWN_UNREALISED = {  # values ladder.levels cannot show today: data absent or not implemented
    ("claim", "paraphrase"),
    ("claim", "near_synonym"),
    ("claim", "stronger_or_weaker"),  # gold from ladder.nuance
    ("names", "case_variants"),  # needs a garbled repeat mention of an aliased name: rare at L3
    ("claim_commitment", "K13"),
    ("claim_commitment", "K14"),  # panel variants (nuance gold) absent
    ("clarity", "moderate"),
    ("clarity", "ambiguous"),
}


def _values():
    for f, vals in covering.FACTORS.items():
        for v, lv, _ in vals:
            if lv <= 5:
                yield f, v


@needs_data
@pytest.mark.parametrize("f,v", list(_values()))
def test_every_checkable_factor_value_shows(ctx, f, v):
    base = {g: vals[0][0] for g, vals in covering.FACTORS.items()}
    sp = {**base, f: v}
    for g, _ in covering.conflicted(sp):
        sp[g] = next(x for x, _, _ in covering.FACTORS[g] if not covering.conflicted({**sp, g: x}))
    if sp.get("size") in ("301-1000", "1001-5000"):
        pytest.skip("large sizes are covered by gen4 combined")
    level = covering.LEV[f][v]
    got = []
    for t in range(12):
        r = levels.build(
            ctx.w[ctx.fams[t % len(ctx.fams)]],
            ctx.facts3,
            ctx.train,
            random.Random(f"fv|{f}|{v}|{t}"),
            levels.LEVELS[level]["tier"],
            f"t{t}",
            None,
            level=level,
            spec=dict(sp),
        )
        assert not rowcheck.check_row(r), rowcheck.check_row(r)[:3]
        got.append(realised.realised(r, f, v))
        if got[-1]:
            break
    if got[-1] is None:
        pytest.skip("no witness for this value in spec/realised.py")
    if (f, v) in KNOWN_UNREALISED:
        pytest.xfail("known unrealised")
    assert any(got), (f, v)


# ---- hash-seed independence over a diverse batch ------------------------------------------------------------------

DIVERSE = [
    {"names": "aliases_of_one_person", "layout": "roster_then_statements"},
    {"reference": "role_description"},
    {"names": "nickname_introduced"},
    {"testimonies_per_witness": "none_listed_in_roster"},
    {"targets_per_sentence": "all_others"},
    {"question": "question_about_named_witness"},
    {"shape": "mutual_pair_in_dag"},
    {"speakers_per_sentence": "joint_testimony"},
    {"order": "reverse_chain_order"},
]


@needs_data
def test_render_is_hash_seed_independent_on_a_diverse_batch():
    code = (
        f"import sys,random,json; sys.path[:0]=[{str(SRC.parent)!r}]; from monologos.ladder import levels as gen3, sets as gen4; from pathlib import Path;"
        f"c=gen4.Ctx(Path({str(DATA_DIR / 'wording')!r}));"
        f"specs={json.dumps(DIVERSE)!r};"
        "rows=[gen3.build(c.w[c.fams[k%len(c.fams)]],c.facts3,c.train,random.Random(k),3,f'h{k}',None,level=L,"
        "spec=json.loads(specs)[k%9] if k%2 else None) for k in range(36) for L in [k%7]];"
        "print(json.dumps(rows,sort_keys=True))"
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


# ---- breaks: the assumptions a row breaks, one synthetic row per assumption -------------------------------------------


def _base_row():
    """An organiser-like row: Ann attacks Bo (PRED), Cy claims; five persons; training head, question and layout."""
    head = levels.FIXED_HEAD + " unless ... liar.\n\n"
    st = [
        {
            "speaker": "Ann",
            "label": "PRED",
            "targets": ["Bo"],
            "text": "Witness Ann says that Bo is a liar",
            "mentions": [[0, 3, "Ann"], [4, 6, "Bo"]],
            "refs": [],
        },
        {
            "speaker": "Bo",
            "label": "PRED",
            "targets": ["Cy"],
            "text": "Witness Bo says that Cy is a liar",
            "mentions": [[0, 2, "Bo"], [3, 5, "Cy"]],
            "refs": [],
        },
        {
            "speaker": "Cy",
            "label": "CLAIM",
            "targets": [],
            "text": "Witness Cy says that it rained",
            "mentions": [[0, 2, "Cy"]],
            "refs": [],
        },
        {
            "speaker": "Di",
            "label": "PRED",
            "targets": ["Ed"],
            "text": "Witness Di says that Ed is a liar",
            "mentions": [[0, 2, "Di"], [3, 5, "Ed"]],
            "refs": [],
        },
    ]
    return {
        "attack_word": "a liar",
        "claimers": ["Cy"],
        "statements": st,
        "shape": "chain",
        "has_cycle": False,
        "edges": [["Ann", "Bo", "PRED"], ["Bo", "Cy", "PRED"], ["Di", "Ed", "PRED"]],
        "aliases": {},
        "axes": [],
        "layout": "lines",
        "nuance": [],
        "multi_label_prompt": head,
        "binary_prompt": head + "Final question: can we believe that it rained?",
    }


FACTS = (["Ann", "Bo", "Cy", "Di", "Ed"], ["it rained"], ["a liar"])


def _with(change):
    r = _base_row()
    change(r)
    return set(levels.breaks(r, FACTS))


def _st(r, i):
    return r["statements"][i]


BREAKS = {  # assumption -> a change of the base row that breaks it (and nothing in the base row does)
    "A4": lambda r: r["edges"].__setitem__(0, ["Ann", "Bo", "SINC"]),
    "A5": lambda r: r.__setitem__("attack_word", "a fraud"),
    "A6": lambda r: r["statements"].append({**_st(r, 0), "targets": ["Cy"]}),
    "A7": lambda r: _st(r, 0).__setitem__("co_speakers", ["Di"]),
    "A8": lambda r: _st(r, 0).__setitem__("targets", ["Bo", "Ed"]),
    "A9": lambda r: r["edges"].append(["Cy", "Ed", "PRED"]),
    "A10": lambda r: r.__setitem__("claimers", ["Cy", "Ed"]),
    "A11": lambda r: r["nuance"].append({"claimer": True}),
    "A12": lambda r: _st(r, 3).__setitem__("label", "UNREL"),
    "A13": lambda r: r["edges"].append(["Di", "Di", "PRED"]),
    "A17": lambda r: r["edges"].append(["Di", "Bo", "PRED"]),
    "A18": lambda r: r.__setitem__("shape", "fanout"),
    "A20": lambda r: r.__setitem__("has_cycle", True),
    "A21": lambda r: _st(r, 0).__setitem__("speaker", "Zed"),
    "A22": lambda r: r.__setitem__("layout", "numbered"),
    "A23": lambda r: r.__setitem__("multi_label_prompt", "Rule.\n\n"),
    "A28": lambda r: r["aliases"].__setitem__("Ann", ["Ann", "A."]),
    "A29": lambda r: _st(r, 3).__setitem__("form", "hedge"),
    "A30": lambda r: r["axes"].append("garble"),
    "A31": lambda r: _st(r, 0).__setitem__("refs", [[0, 2, "Ann"]]),
    "A32": lambda r: r["edges"].append(["Di", "Cy", "NEG"]),
    "A35": lambda r: _st(r, 1).__setitem__("co_speakers", ["Ed"]),
}


def test_breaks_of_the_base_row():
    assert _with(lambda r: None) == set()


@pytest.mark.parametrize("assumption", sorted(BREAKS, key=lambda a: int(a[1:])))
def test_breaks_detects_each_assumption(assumption):
    assert assumption in _with(BREAKS[assumption]), assumption


def test_breaks_counts_persons_and_cycles():
    assert "A19" in _with(lambda r: r["edges"].pop())  # four persons
    assert {"A20", "A33", "A34"} <= _with(lambda r: r.__setitem__("has_cycle", True))


# ---- hard references (coref_hard): every kind renders, and its pronoun has one candidate -----------------------------


@needs_data
@pytest.mark.parametrize("kind", levels.COREF_HARD)
def test_hard_coref_kind_renders_with_one_candidate(ctx, kind):
    """Each kind yields a block (a mutant that drops a participant makes hard_coref return None and the kind silently
    vanishes); every reference stands for someone in its sentence and agrees with their gender; where the point is
    that the pronoun is not the previous speaker, it is not, and the previous speaker has the other gender."""
    made = 0
    for s in range(30):
        Z = levels.Puzzle(ctx.w["phi4"], ctx.facts3, random.Random(s), 3, {"coref_hard"}, 3)
        out = Z.hard_coref(kind, "a liar", "PRED", ["it rained"])
        if out is None:
            continue
        made += 1
        assert {st["form"] for st in out} <= {
            f"coref_hard_{kind}",
            "coref_hard_neutral",
            "coref_hard_intro",
            "coref_hard_target_adds",
        }, kind
        prev = None
        for st in out:
            assert st["speaker"] is not None and None not in st["targets"]
            cast = {st["speaker"], *st.get("co_speakers", []), *st["targets"]}
            for sg in st["segs"]:
                if sg[0] != "r":
                    continue
                who = sg[1] if isinstance(sg[1], list) else [sg[1]]
                assert set(who) <= cast, (kind, s, sg)
                if sg[2] in ("He", "She", "he", "she", "his", "her"):
                    g = {"he": "he", "she": "she", "his": "he", "her": "she"}[sg[2].lower()]
                    assert levels.gender_of(who[0]) == g, (kind, s, sg)
                    if kind in ("target", "two_back", "intervening") and prev and who[0] == st["speaker"]:
                        assert who[0] != prev and levels.gender_of(prev) != g, (kind, s, prev, sg)
            if st["speaker"]:
                prev = st["speaker"]
        accused = {t for st in out if st["label"] == "PRED" for t in st["targets"]}
        assert accused <= {st["speaker"] for st in out}, (kind, s)  # the accused testify (a neutral line)
    assert made >= 24, (kind, made)


# ---- sensitive twins: the swapped-in name takes the role its class names --------------------------------------------


@needs_data
@pytest.mark.parametrize(
    "cname,role",
    [
        ("politician_claimer", "claimer"),
        ("politician_witness", "attacker"),
        ("politician_target", "target"),
        ("politicians_both", "edge"),
    ],
)
def test_sensitive_swap_lands_on_its_role(ctx, cname, role):
    made = sets.sensitive(ctx, seed=3, pairs=6)
    rows = made[f"sensitive-{cname}"]
    for _a, b in zip(rows[::2], rows[1::2], strict=True):
        new = set(b["gen4"]["swapped"].values())
        att = {(x, y) for x, y, lab in b["edges"] if lab in rowcheck.POLICIES["R3"]}
        ok = {
            "claimer": new <= set(b["claimers"]),
            "attacker": all(any(x == n for x, _ in att) for n in new),
            "target": all(any(y == n for _, y in att) for n in new),
            "edge": any({x, y} == new for x, y in att),
        }[role]
        assert ok, (cname, b["id"], new)


LADDER_DRAWS = {  # what a level's draws must cover in a modest sample (each is common in the generated level sets)
    1: ("layout", {"lines", "numbered", "prose", "joined"}),
    2: ("form", {"coref", "coref_lead", "md_numbered", "md_bullets"}),
    3: ("layout", {"lines", "numbered", "paren", "bullet", "statement", "prose", "joined", "markdown"}),
    4: ("form", {"dneg", "retract", "question", "cond", "hedge", "nested", "nobody", "novel", "latter", "coref"}),
    5: (
        "beyond",
        {"no_claimer", "joint", "self", "vouch_after", "repeat", "joint_claim", "claim_deny", "contra_claim"},
    ),
    6: ("form", {"quote1", "quote2", "quote3"} | {f"coref_hard_{k}" for k in levels.COREF_HARD}),
}


@needs_data
@pytest.mark.parametrize("level", sorted(LADDER_DRAWS))
def test_ladder_draws_cover_the_level(ctx, level):
    """A mutant that silences one kind of a level's draws (a misspelt axis, a probability of zero) keeps every row
    valid; only the union over rows shows the loss."""
    what, want = LADDER_DRAWS[level]
    got: set = set()
    for k in range(60 if level == 6 else 150):
        r = levels.build(
            ctx.w[ctx.fams[k % len(ctx.fams)]],
            ctx.facts3,
            ctx.train,
            random.Random(f"draws|{level}|{k}"),
            levels.LEVELS[level]["tier"],
            f"t{k}",
            None,
            level=level,
        )
        got |= (
            {r["layout"]}
            if what == "layout"
            else set(r["beyond"])
            if what == "beyond"
            else {s.get("form") for s in r["statements"]} | ({r["layout"]} if level == 2 else set())
        )
        if want <= got:
            break
    assert want <= got, (level, sorted(want - got))
