"""The parser's input space (pspace.py): puzzles generated from a small grammar of surface forms (attack-line frames,
name shapes, layouts, claim frames, question forms) and read by pipeline with gold labels (OraclePairs: gold labels, the
parser's own names, speakers, references, segmentation and claims), scored against a grounded solver that shares no
code with the parser. Exhaustive where a sub-grammar is small, pairwise over the whole chain grammar, property-based
(Hypothesis) over random acyclic puzzles, and metamorphic: renaming, reordering, re-laying out, adding an irrelevant
line or a new witness, and repeating a line leave the answer unchanged (proved in formal/PartCore.lean:
grounded_rename, grounded_ofList_congr).

Known limitations are xfail tests (strict=False: a fix shows as XPASS), named in LIMITS, each with its minimal
input. The multi-label comparison is the official one: case-insensitive sets. Run from the repository root."""

import itertools

import pspace  # noqa: E402
import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from monologos import rules_reader  # noqa: E402

FAST = settings(deadline=None, suppress_health_check=list(HealthCheck))  # examples from the profile (conftest.py)


REF = set(pspace.REF_FRAMES)
TAG_FRAMES = {"quote_before", "quote_before_inv", "as_observed"}  # the speaker named after the clause
NONSUBJ = TAG_FRAMES | {"adverb_lead", "according", "passive", "possessive_passive", "cleft", "in_view"}


def known(frame: str, s: str, t: str, lay: str) -> str | None:
    """The proposed bug that makes a chain puzzle of the grammar fail, if any (measured on the whole product
    of the grammar)."""
    if (s == "lower" and (frame in NONSUBJ or lay == "markdown")) or (
        t == "lower" and frame in REF | {"colon", "possessive_subject"}
    ):
        return "lower-case name"
    return None


LIMITS = {  # known limitations of the reader, each with its minimal input in a test below
    "lower-case name": "a name written only in lower case, outside the subject slot",
    "name in capitals": "a two-word name in capitals in a possessive, passive, cleft or trailing-said slot",
    "named hearsay": "hearsay with a named reported speaker (claim commitment class K7, gold neither)",
    "modal belief": 'a modal frame ("X says that C might be the case") whose gold is neither',
}


def xf(limit: str | None, why: str = ""):
    return pytest.mark.xfail(strict=False, reason=why or LIMITS.get(limit, limit))


def check(row: dict, multi: bool = True):
    got, _ = pspace.oracle_answer(row, multi)
    want = row["multi_label"] if multi else row["binary"]
    assert pspace.same_answer(got, want), (got, want)


# ---- the independent solver ------------------------------------------------------------------------------------------


@FAST
@given(
    st.integers(1, 7).flatmap(
        lambda n: st.tuples(
            st.just(n), st.sets(st.tuples(st.integers(0, n - 1), st.integers(0, n - 1)), max_size=n * 3)
        )
    )
)
def test_independent_solver_equals_part_grounded(g):
    n, edges = g
    args = {f"p{i}" for i in range(n)}
    att = {(f"p{a}", f"p{b}") for a, b in edges}
    assert pspace.grounded(args, att) == rules_reader.grounded(args, att)


# ---- the chain grammar: every pair of values of frame x speaker shape x target shape x layout ------------------------


READ_RIGHT = {  # grid cells inside a known limitation that the reader gets right (measured)
    ("according", "lower", "long", "semicolons"),
    ("colon", "cjk", "lower", "lines"),
    ("possessive_subject", "suffix", "lower", "markdown"),
    ("ref_same", "word_month", "lower", "numbered_paren"),
    ("ref_they", "first_initial_last", "lower", "prose"),
    ("ref_this", "particle", "lower", "lines"),
}


def _grid_params():
    out = []
    for c in pspace.grid():
        bug = None if tuple(c) in READ_RIGHT else known(*c)
        out.append(pytest.param(*c, marks=xf(bug)) if bug else pytest.param(*c))
    return out


@pytest.mark.parametrize("frame, s_shape, t_shape, lay", _grid_params())
def test_chain_grammar_pairwise(frame, s_shape, t_shape, lay):
    """A accuses B, B accuses C, C states the claim: multi [A, C] (pspace.chain_row)."""
    check(pspace.chain_row(frame, s_shape, t_shape, lay))


@pytest.mark.parametrize(
    "frame, lay",
    [
        pytest.param(f, lay, marks=xf(known(f, "first", "first", lay))) if known(f, "first", "first", lay) else (f, lay)
        for f in list(pspace.FRAMES) + list(pspace.REF_FRAMES)
        for lay in pspace.LAYOUTS
    ],
)
def test_every_frame_in_every_layout(frame, lay):
    """Exhaustive over frames x layouts with plain first names."""
    check(pspace.chain_row(frame, "first", "first", lay))


@pytest.mark.parametrize("shape, role", [(s, r) for s in pspace.NAME_SHAPES for r in ("speaker", "target")])
def test_every_name_shape_in_the_organiser_frame(shape, role):
    """Exhaustive over name shapes in both slots of "Witness A says that B is P", lines layout."""
    s, t = (shape, "first") if role == "speaker" else ("first", shape)
    check(pspace.chain_row("organiser", s, t, "lines"))


SLOTS = [
    "Witness {N} says that Quincy is lying.",
    "{N} says that Quincy is lying.",
    "Quincy says that {N} is lying.",
    "Quincy says that {N}'s testimony is false.",
    "According to {N}, Quincy is lying.",
    '"Quincy is lying," said {N}.',
    '"Quincy is lying," {N} said.',
    "Quincy was called a liar by {N}.",
    "In {N}'s view, Quincy is lying.",
    "Quincy is lying, as {N} observed.",
    "{N}: Quincy is lying.",
    "It was {N} who said that Quincy is lying.",
]


LOWER_READ = ("Witness {N}", "According to {N}", "{N}: ", "{N} says that")  # slots that read a lower-case name
CAPS_MISSED = {  # slots where a two-word name in capitals is not read
    "Quincy says that {N}'s testimony is false.",
    '"Quincy is lying," said {N}.',
    "Quincy was called a liar by {N}.",
    "In {N}'s view, Quincy is lying.",
    "It was {N} who said that Quincy is lying.",
}


def _slot_bug(name: str, slot: str) -> str | None:
    if name == name.lower() != name.upper() and not slot.startswith(LOWER_READ):
        return "lower-case name"
    if name == "ELLIS WADE" and slot in CAPS_MISSED:
        return "name in capitals"
    return None


@pytest.mark.parametrize(
    "name, slot",
    [
        pytest.param(n, sl, marks=xf(_slot_bug(n, sl))) if _slot_bug(n, sl) else (n, sl)
        for xs in pspace.NAME_SHAPES.values()
        for n in xs
        for sl in SLOTS
    ],
)
def test_people_pass_finds_every_name_shape_in_every_slot(name, slot):
    """Exhaustive over the grammar's 66 names x 12 slots: the people pass finds exactly the two persons (a suffix's dot
    may drop from the canonical form: the answer restores the prompt's spelling)."""
    from monologos import people, pipeline

    ppl = people.People([slot.format(N=name)], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    got = {e.canon.casefold().rstrip(".") for e in ppl.ents}
    assert got == {name.casefold().rstrip("."), "quincy"}


# ---- random acyclic puzzles from the grammar (Hypothesis) ------------------------------------------------------------

SAFE_SHAPES = [s for s in pspace.NAME_SHAPES if s not in ("lower", "caps", "suffix", "word_month")]
ALL_FRAMES = list(pspace.FRAMES) + list(pspace.REF_FRAMES)
SAFE_LAYOUTS = [x for x in pspace.LAYOUTS if x != "markdown"]


@st.composite
def puzzles(draw, layouts=SAFE_LAYOUTS):
    n = draw(st.integers(3, 7))
    shapes = draw(st.lists(st.sampled_from(SAFE_SHAPES), min_size=n, max_size=n))
    pool = {s: list(pspace.NAME_SHAPES[s]) for s in SAFE_SHAPES}
    names = []
    for s in shapes:  # distinct names, no shared token (the shape lists share none)
        left = [x for x in pool[s] if x not in names]
        assume(left)
        names.append(draw(st.sampled_from(left)))
    order = draw(st.permutations(list(range(n))))  # a topological order: edges go forward in it
    pos = {v: k for k, v in enumerate(order)}
    pairs = [(a, b) for a in range(n) for b in range(n) if pos[a] < pos[b]]
    edges = draw(st.lists(st.sampled_from(pairs), unique=True, max_size=min(len(pairs), n + 2))) if pairs else []
    lay = draw(st.sampled_from(layouts))
    frames = {}
    for a, b in edges:
        ok = [f for f in ALL_FRAMES if known(f, shapes[a], shapes[b], lay) is None]
        frames[(a, b)] = draw(st.sampled_from(ok))
    claimer = draw(st.integers(0, n - 1))
    speakers = {a for a, _ in edges} | {claimer}
    unrelated = draw(
        st.lists(st.sampled_from([i for i in range(n) if i not in speakers] or [claimer]), unique=True, max_size=2)
    )
    unrelated = [u for u in unrelated if u not in speakers]
    units = len(edges) + 1 + len(unrelated)
    perm = draw(st.permutations(list(range(units))))
    return {
        "names": names,
        "shapes": shapes,
        "edges": edges,
        "frames": frames,
        "claimer": claimer,
        "unrelated": unrelated,
        "layout": lay,
        "order": list(perm),
    }


def render(p: dict, **over) -> dict:
    q = {**p, **over}
    return pspace.dag_row(q["names"], q["edges"], q["frames"], q["claimer"], q["unrelated"], q["layout"], q["order"])


@FAST
@given(puzzles())
def test_random_puzzles_from_the_safe_grammar(p):
    """Every acyclic puzzle over the grammar's defect-free values gets the gold multi and binary answers."""
    r = render(p)
    check(r)
    check(r, multi=False)


@FAST
@given(puzzles(), st.randoms(use_true_random=False))
def test_metamorphic_rename(p, rnd):
    """Renaming the persons by a bijection within each name shape (so no defect class is entered) renames the answer
    (grounded_rename)."""
    got, _ = pspace.oracle_answer(render(p))
    new = []
    for nm, shape in zip(p["names"], p["shapes"], strict=True):
        left = [
            x
            for x in pspace.NAME_SHAPES[shape]
            if x not in new and (x == nm or x not in p["names"] or x in p["names"][: len(new)])
        ]
        new.append(rnd.choice(left) if left else nm)
    assume(len(set(new)) == len(new))
    back = dict(zip(new, p["names"], strict=True))
    from monologos import people  # answers may give names without titles

    back |= {people.untitled(a): people.untitled(b) for a, b in zip(new, p["names"], strict=True)}
    got2, _ = pspace.oracle_answer(render(p, names=new))
    assert pspace.same_answer([back.get(x, x) for x in got2], got)


@FAST
@given(puzzles(), st.randoms(use_true_random=False))
def test_metamorphic_order(p, rnd):
    """Testimony in any order gives the same answer (grounded_ofList_congr)."""
    got, _ = pspace.oracle_answer(render(p))
    order = list(p["order"])
    rnd.shuffle(order)
    got2, _ = pspace.oracle_answer(render(p, order=order))
    assert pspace.same_answer(got2, got)


RUNNING = ("prose", "semicolons")  # layouts that run sentences together


@FAST
@given(puzzles(), st.sampled_from(SAFE_LAYOUTS))
def test_metamorphic_layout(p, lay):
    """Lines, numbered, bulleted, prose or semicolon layouts of the same testimony give the same answer."""
    got, _ = pspace.oracle_answer(render(p))
    got2, _ = pspace.oracle_answer(render(p, layout=lay))
    assert pspace.same_answer(got2, got)


@FAST
@given(puzzles(), st.sampled_from(["world", "witness", "dup"]), st.randoms(use_true_random=False))
def test_metamorphic_irrelevant_and_repeated_lines(p, kind, rnd):
    """A line naming nobody, a repeated line, or a new witness with an unrelated statement (who is then believed)
    leave the rest of the answer unchanged."""
    r = render(p)
    got, _ = pspace.oracle_answer(r)
    t = {"world": pspace.t_world, "witness": pspace.t_witness, "dup": pspace.t_dup}[kind](r, rnd)
    assume(t is not None)
    r2, back = t
    got2, _ = pspace.oracle_answer(r2)
    assert pspace.expected_ok(got2, back)
    assert pspace.same_answer(pspace.map_back(got2, back), got)


# ---- claim commitment over the claim-frame grammar (gold of docs/claim-commitment.md) -------------------------------


def _claim_params():
    out = []
    for c in pspace.claim_cases():
        bug = None  # a comma inside the claim: fixed, comma claims follow the same frames as the others
        if c["class"] == "K7" and "{Y} " in c["frame"] and not any(w in c["frame"] for w in ("heard", "told by")):
            bug = "named hearsay"
        elif c["class"] == "MODAL" and c["gold"] == "neither":
            bug = "modal belief"
        p = (c["line"], c["claim"], c["gold"])
        out.append(
            pytest.param(*p, marks=xf(bug), id=f"{c['class']}:{c['line'][:50]}")
            if bug
            else pytest.param(*p, id=f"{c['class']}:{c['line'][:50]}")
        )
    return out


@pytest.mark.parametrize("line, claim, gold", _claim_params())
def test_claim_frames_commit_as_the_taxonomy_says(line, claim, gold):
    """rules_reader.commits_to over every claim frame x claim shape: commits exactly when the taxonomy's gold commits."""
    assert rules_reader.commits_to(line, claim) == (gold == "commits")


CLAIM_WORDS = [
    "car",
    "was",
    "red",
    "left",
    "at",
    "8:15",
    "office",
    "not",
    "guard",
    "Lee",
    "and",
    "door",
    "locked",
    "3.5",
    "km",
    "away",
    "it's",
    "O'Neil",
    "said",
    "that",
    "no",
    "one",
    "saw",
    "him",
    "dark-blue",
    "defendant's",
    "été",
    "never",
    "Quincy",
    "open",
    "the",
    "a",
]
K1_FRAMES = [
    "Witness Davina says that {C}",
    "Davina testified that {C}",
    "According to Davina, {C}",
    "Davina stated under oath that {C}",
]


@FAST
@given(st.lists(st.sampled_from(CLAIM_WORDS), min_size=2, max_size=8), st.sampled_from(K1_FRAMES))
def test_any_plain_assertion_of_a_claim_commits(words, frame):
    """A plain assertion (class K1) of any clause over the defect-free vocabulary commits its speaker; a denial
    ("denies that") of the same clause does not."""
    assume(any(w not in ("the", "a", "that", "and", "no", "not", "one") for w in words))  # a clause, not function words
    c = "the " + " ".join(words)
    assert rules_reader.commits_to(frame.format(C=c), c)
    assert not rules_reader.commits_to(f"Davina denies that {c}", c)


@pytest.mark.parametrize(
    "claim", ["Mrs. Lee left early", "the meeting ended at 9 p.m. sharp", "the U.S. embassy was closed"]
)
def test_b214_claim_with_an_abbreviation(claim):
    items = [(f"Witness Quincy says that {claim}", "Quincy", [], "CLAIM")]
    r = pspace.make_row(items)
    r["binary_prompt"] = r["binary_prompt"].replace(
        f"can we believe that {pspace.CLAIM}?", f"can we believe that {claim}?"
    )
    r["binary"] = "yes"
    check(r, multi=False)


@pytest.mark.parametrize(
    "claim", ["the price rose by 50%", "the suspect (a tall man) fled", "the $20,000 car was sold"]
)
def test_b215_claim_with_percent_or_parentheses(claim):
    assert rules_reader.commits_to(f"Witness Quincy says that {claim}", claim)


# ---- question forms (binary prompts, end to end) ---------------------------------------------------------------------


def _about_bug(shape: str, q: str, who: int) -> str | None:
    """Measured: the believed person (who 0) asked about gets "no", the accused one (who 1) "yes"."""
    if who == 0 and shape in ("lower", "cjk") and "testimony of" in q:
        return "lower-case name"
    return None


@pytest.mark.parametrize(
    "q, shape, who",
    [
        pytest.param(q, s, w, marks=xf(_about_bug(s, q, w))) if _about_bug(s, q, w) else (q, s, w)
        for q in pspace.ABOUT_QUESTIONS
        for s in pspace.NAME_SHAPES
        for w in (0, 1)
    ],
)
def test_question_about_a_named_witness(q, shape, who):
    """Chain A -> B -> C; asked about A the answer is yes, about B no."""
    r = pspace.chain_row("organiser", shape, shape)
    name = pspace.NAME_SHAPES[shape][who]
    r["binary_prompt"] = r["binary_prompt"].replace(f"can we believe that {pspace.CLAIM}?", q.format(N=name))
    r["binary"] = "yes" if who == 0 else "no"
    check(r, multi=False)


@pytest.mark.parametrize(
    "q, claim, gold",
    [(q, c, g) for q in pspace.CLAIM_QUESTIONS for c in pspace.CLAIMS for g in ("yes", "no")],
)
def test_question_about_the_claim(q, claim, gold):
    """The claimer believed: yes; the claimer accused by an unattacked witness: no."""
    items = [(f"Witness Quincy says that {claim}", "Quincy", [], "CLAIM")]
    if gold == "no":
        items.append(("Witness Nolan says that Quincy is not truthful", "Nolan", ["Quincy"], "PRED"))
    r = pspace.make_row(items)
    r["binary_prompt"] = r["binary_prompt"].replace(f"can we believe that {pspace.CLAIM}?", q.format(C=claim))
    r["binary"] = gold
    check(r, multi=False)


# ---- the proposed bugs, one minimal input each -----------------------------------------------------------------------


def _block(items: list, block: str) -> dict:
    r = pspace.make_row(items)
    plain = pspace.layout([x for x, *_ in items], "lines")
    for k in ("multi_label_prompt", "binary_prompt"):
        r[k] = r[k].replace(plain, block)
    return r


CHAIN_REF = [
    ("Witness Kamara says that the bus was late", "Kamara", [], "OTHER"),
    ("The same witness says that Odessa is not truthful", "Kamara", ["Odessa"], "PRED"),
    ("Witness Odessa says that Quincy is not truthful", "Odessa", ["Quincy"], "PRED"),
    ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
]


@pytest.mark.parametrize(
    "mark", ["- Statement {i}: ", "{i}. Statement {i}: ", "* **Statement {i}:** ", "**Statement {i}:** ", "> "]
)
def test_b200_item_label_before_a_reference(mark):
    block = "\n".join(mark.format(i=i) + x for i, (x, *_) in enumerate(CHAIN_REF, 1))
    check(_block(CHAIN_REF, block))


def test_b200_item_label_before_a_quote_first_line():
    items = [
        ('"Odessa is not truthful," said Kamara', "Kamara", ["Odessa"], "PRED"),
        ("Witness Odessa says that Quincy is not truthful", "Odessa", ["Quincy"], "PRED"),
        ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
    ]
    check(_block(items, "\n".join(f"* Statement {i}: {x}" for i, (x, *_) in enumerate(items, 1))))


@pytest.mark.parametrize("mark", ["- ", "Statement {i}: ", "Testimony {i}: "])
def test_b200_control_a_bare_label_or_a_bare_list_mark_reads_the_reference(mark):
    check(_block(CHAIN_REF, "\n".join(mark.format(i=i) + x for i, (x, *_) in enumerate(CHAIN_REF, 1))))


@pytest.mark.parametrize("name", ["ELLIS WADE", "ELLIS", "BRONWYN KAY"])  # fixed in the Witness slot
def test_b201_name_in_capitals_outside_the_name_lists(name):
    check(
        pspace.make_row(
            [
                (f"Witness {name} says that Odessa is not truthful", name, ["Odessa"], "PRED"),
                ("Witness Odessa says that Quincy is not truthful", "Odessa", ["Quincy"], "PRED"),
                ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
            ]
        )
    )


def test_reference_after_a_speaker_in_capitals():  # fixed in the Witness slot
    check(
        pspace.make_row(
            [
                ("Witness Kamara says that ELLIS WADE is not truthful", "Kamara", ["ELLIS WADE"], "PRED"),
                ("Witness ELLIS WADE says that the bus was late", "ELLIS WADE", [], "OTHER"),
                ("The same witness says that Quincy is not truthful", "ELLIS WADE", ["Quincy"], "PRED"),
                ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
            ]
        )
    )


@pytest.mark.parametrize("name", ["ZORA", "EVA ARABELLA", "Ellis Wade"])
def test_b201_control_capitals_of_known_names_and_mixed_case(name):
    check(
        pspace.make_row(
            [
                (f"Witness {name} says that Odessa is not truthful", name, ["Odessa"], "PRED"),
                ("Witness Odessa says that Quincy is not truthful", "Odessa", ["Quincy"], "PRED"),
                ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
            ]
        )
    )


@pytest.mark.parametrize(
    "line", ['"Odessa is not truthful," Mallory Sr. said', "Odessa is not truthful, as Mallory Sr. observed"]
)
def test_b202_suffix_name_in_a_trailing_speaker_tag(line):
    check(
        pspace.make_row(
            [
                (line, "Mallory Sr.", ["Odessa"], "PRED"),
                ("Witness Odessa says that Quincy is not truthful", "Odessa", ["Quincy"], "PRED"),
                ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
            ]
        )
    )


def test_b203_month_name_as_possessive_speaker():  # fixed: a month name before "'s" is no date
    check(
        pspace.make_row(
            [
                ("In May's view, Odessa is not truthful", "May", ["Odessa"], "PRED"),
                ("Witness Odessa says that Quincy is not truthful", "Odessa", ["Quincy"], "PRED"),
                ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
            ]
        )
    )


@pytest.mark.parametrize(
    "line",
    [
        "According to tamar, Odessa is not truthful",
        pytest.param('"Odessa is not truthful," said tamar', marks=xf("lower-case name")),
    ],
)
def test_lower_case_name_outside_the_subject_slot(line):
    check(
        pspace.make_row(
            [
                (line, "tamar", ["Odessa"], "PRED"),
                ("Witness Odessa says that Quincy is not truthful", "Odessa", ["Quincy"], "PRED"),
                ("Witness Quincy says that the defendant is innocent", "Quincy", [], "CLAIM"),
            ]
        )
    )


def test_b205_claim_with_a_comma_inside():
    c = "the car, a red sedan, was parked outside"
    assert rules_reader.commits_to(f"Witness Quincy says that {c}", c)


@pytest.mark.parametrize(
    "q, name, accused, bug",
    [
        ("Can R. Hale be believed?", "R. Hale", False, None),  # fixed
        ("Can H. F. Olwen be believed?", "H. F. Olwen", False, None),  # fixed
        ("Can Mallory Sr. be believed?", "Mallory Sr.", False, None),  # fixed
        ("Can ELLIS WADE be believed?", "ELLIS WADE", True, None),  # fixed
        ("Should we believe what Dr. Saoirse says?", "Dr. Saoirse", False, None),  # fixed
    ],
)
def test_question_about_a_named_witness_minimal(q, name, accused, bug, request):
    """The person asked about is believed (yes) or accused by a believed witness (no)."""
    if bug:
        request.applymarker(xf(bug))
    if accused:
        items = [
            (f"Witness Odessa says that {name} is not truthful", "Odessa", [name], "PRED"),
            (f"Witness {name} says that the defendant is innocent", name, [], "CLAIM"),
        ]
    else:
        items = [
            (f"Witness {name} says that Odessa is not truthful", name, ["Odessa"], "PRED"),
            ("Witness Odessa says that the defendant is innocent", "Odessa", [], "CLAIM"),
        ]
    r = pspace.make_row(items)
    r["binary_prompt"] = r["binary_prompt"].replace(f"can we believe that {pspace.CLAIM}?", q)
    r["binary"] = "no" if accused else "yes"
    check(r, multi=False)


def test_b210_sentence_split_after_a_quote_before_a_caseless_name():
    """Found by test_metamorphic_layout: the same two testimonies read right as lines and wrong as prose."""
    items = [
        ('Kamara said, "Odessa is not truthful."', "Kamara", ["Odessa"], "PRED"),
        ("张伟 says that Brielle is not truthful", "张伟", ["Brielle"], "PRED"),
    ]
    check(pspace.make_row(items, "prose"))


def test_b210_control_the_same_as_lines():
    items = [
        ('Kamara said, "Odessa is not truthful."', "Kamara", ["Odessa"], "PRED"),
        ("张伟 says that Brielle is not truthful", "张伟", ["Brielle"], "PRED"),
    ]
    check(pspace.make_row(items, "lines"))


# found by pairs of single-difficulty cells: each cell reads well alone, and a line in
# capitals (noise-caps) breaks the name forms of the other cell


@pytest.mark.parametrize(
    "items",
    [
        [
            ("Witness F. C. Jayden says that Meadow is not truthful", "F. C. Jayden", ["Meadow"], "PRED"),
            ("WITNESS DAISY SAYS THAT F. C. JAYDEN IS NOT TRUTHFUL", "Daisy", ["F. C. Jayden"], "PRED"),
            ("Witness Meadow says that the defendant is innocent", "Meadow", [], "CLAIM"),
        ],
        [
            (
                "WITNESS NOA VAN DER OAKLEY SAYS THAT AVERY KENNEDY IS NOT TO BE TRUSTED",
                "Noa van der Oakley",
                ["Avery Kennedy"],
                "PRED",
            ),
            ("Witness Avery Kennedy says that the defendant is innocent", "Avery Kennedy", [], "CLAIM"),
        ],
    ],
    ids=["initials", "particle"],
)
def test_b211_name_forms_in_a_line_in_capitals(items):
    check(pspace.make_row(items))


def test_b212_possessive_in_a_line_in_capitals():
    check(
        pspace.make_row(
            [
                ("ACCORDING TO FAYE'S STATEMENT, WOJCIECH IS A FRAUD", "Faye", ["Wojciech"], "PRED"),
                ("Witness Wojciech says that the defendant is innocent", "Wojciech", [], "CLAIM"),
            ]
        )
    )


def test_b213_title_in_a_line_in_capitals():
    check(
        pspace.make_row(
            [
                (
                    "WITNESS CAPTAIN KATHERINE SAYS THAT DETECTIVE INEZ IS A CON ARTIST",
                    "Captain Katherine",
                    ["Detective Inez"],
                    "PRED",
                ),
                ("Witness Detective Inez says that the defendant is innocent", "Detective Inez", [], "CLAIM"),
            ]
        )
    )


def test_b211_to_b213_control_the_same_lines_in_mixed_case():
    check(
        pspace.make_row(
            [
                (
                    "Witness Captain Katherine says that F. C. Jayden is a con artist",
                    "Captain Katherine",
                    ["F. C. Jayden"],
                    "PRED",
                ),
                (
                    "According to Faye's statement, Noa van der Oakley is a fraud",
                    "Faye",
                    ["Noa van der Oakley"],
                    "PRED",
                ),
                ("Witness F. C. Jayden says that the defendant is innocent", "F. C. Jayden", [], "CLAIM"),
            ]
        )
    )


@xf("named hearsay")
def test_named_hearsay_does_not_commit():
    c = "the defendant is innocent"
    assert not rules_reader.commits_to(f"Davina says Nolan said that {c}", c)


def test_the_grammar_names_share_no_token():
    """No two names of the grammar share a token, so no two persons can merge by a core name."""
    from monologos import people

    affix = set(people.TITLE_WORDS) | {"Jr", "Sr", "II", "III", "IV", "PhD"} | set(rules_reader.PARTICLES)
    names = [x for xs in pspace.NAME_SHAPES.values() for x in xs] + pspace.PLAIN
    toks = [{t.strip(".,") for t in x.split()} - affix for x in names]
    toks = [{t for t in ts if len(t) > 1} for ts in toks]  # initials are no core
    for (a, ta), (b, tb) in itertools.combinations(zip(names, toks, strict=True), 2):
        assert not ta & tb, (a, b)
