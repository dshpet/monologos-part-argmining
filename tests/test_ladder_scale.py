"""Scale: meta tiers T3-T4 and graph size. Every puzzle here is ladder data (tests/fixtures/runs/run2/ladder/sets)
or built by the ladder's own generator (ladder/genx.py, fresh seeds) and its metamorphic transforms
(ladder/metamorph.py); gold by construction (gold.LIT, checked with ladder/refsolve.py). Rows are selected by
construction fields, never by their words."""

import json
import random
import re

import pytest
from paths import FIX  # noqa: E402

RUN = FIX / "runs/run2"  # fixtures taken from the submitted system's development sets
from monologos import (
    claim_nli,  # noqa: E402
    driver,  # noqa: E402
    reference_reader,  # noqa: E402
)

claim_nli.configure("off")
reference_reader.configure("off")
import genx  # noqa: E402
import metamorph  # noqa: E402
import refsolve  # noqa: E402

from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)

SETS = RUN / "ladder" / "sets"


def rows(rel: str) -> list[dict]:
    return [json.loads(x) for x in (SETS / rel).open() if x.strip()]


def built(spec: str, seed: int, n: int) -> list[dict]:
    out = genx.gen_set("scale", genx.parse_spec(spec), seed, n)
    assert all(refsolve.check(r) is True for r in out)
    return out


def v3_read(row: dict, multi: bool = True):
    sc = pipeline.OraclePairs()
    sc.use(row)
    return driver.answer(row["multi_label_prompt" if multi else "binary_prompt"], sc, "LIT", multi, 300)


def gold(row: dict, multi: bool = True):
    g = row["gold"]["LIT"]
    return sorted(g["multi_label"]) if multi else g["binary"]


# ---------------------------------------------------------------- 1. lower-case distractor words
def noise_words(row: dict) -> set[str]:
    """First words of the row's speakerless noise statements that the text writes in lower case and that are no
    dictionary word (the construction's irrelevant material, not a person)."""
    out = set()
    for st in row["statements"]:
        if st.get("speaker") or st.get("rel") != "noise":
            continue
        w = st["text"].split()[0].strip(".,")
        if w.islower() and not people.dict_word(w) and not rules_reader.stopword(w.capitalize()):
            out.add(w)
    return out


LOWER_LADDER = [
    r
    for rel in ("meta/base-T3.jsonl", "meta/base-T4.jsonl", "unit/u-D09-extreme.jsonl")
    for r in rows(rel)
    if noise_words(r)
]
LOWER_BUILT = [r for r in built("D09=extreme", 9301, 80) if noise_words(r)]


def test_lower_noise_rows_exist():
    assert len(LOWER_LADDER) >= 10 and len(LOWER_BUILT) >= 5


@pytest.mark.parametrize("row", LOWER_LADDER + LOWER_BUILT, ids=lambda r: r["id"])
def test_lower_noise_word_is_no_person(row):
    """A lower-case word that opens a line with no speech frame is no name: the capital the reader adds to a line
    start is no evidence of one."""
    words = {w.casefold() for w in noise_words(row)}
    for multi in (False, True):
        _, g = v3_read(row, multi)
        assert not words & {s.casefold() for s in g["speakers"]}, g["speakers"]
        assert not words & {f.casefold() for e in g["entities"] for f in e["forms"]}
        _, pg = rules_reader.answer(
            row["multi_label_prompt" if multi else "binary_prompt"],
            mode="rules",
            model="",
            memo={},
            policy="literal",
            multi=multi,
        )
        assert not words & {s.casefold() for s in pg.speakers}


@pytest.mark.parametrize("row", LOWER_BUILT, ids=lambda r: r["id"])
def test_lower_noise_built_answers(row):
    """D09 extreme alone: both pipeline answers equal the gold."""
    for multi in (False, True):
        a, _ = v3_read(row, multi)
        assert (sorted(a) if multi else a) == gold(row, multi)


@pytest.mark.parametrize("transform", metamorph.TRANSFORMS)
def test_lower_noise_metamorphic(transform):
    """The same rows under the ladder's five transforms keep the noise word out of the speakers."""
    for k, row in enumerate(LOWER_BUILT[:5]):
        v = metamorph.apply(row, transform, random.Random(f"scale|{transform}|{k}"))
        words = {w.casefold() for w in noise_words(row)}
        _, g = v3_read(v, True)
        assert not words & {s.casefold() for s in g["speakers"]}


# ---------------------------------------------------------------- 2. a roster's entries are distinct people
def roster_twins(row: dict) -> list[tuple[str, str]]:
    """Pairs of the row's roster entries (its witnesses field, rendered as the roster line) that share their name
    once titles are dropped (people.core): the roster lists them as two people."""
    ros = row.get("witnesses") or []
    out = []
    for i, a in enumerate(ros):
        for b in ros[i + 1 :]:
            if a != b and people.core(a).casefold() == people.core(b).casefold():
                out.append((a, b))
    return out


TWIN_LADDER = [
    r
    for rel in ("meta/base-T2.jsonl", "meta/base-T3.jsonl", "meta/base-T4.jsonl")
    for r in rows(rel)
    if any(a in r["gold_speakers"] and b in r["gold_speakers"] for a, b in roster_twins(r))
]
TWIN_BUILT = [
    r
    for spec, seed in (("D05=hard,D08=hard,D10=hard", 9302), ("D05=hard,D08=hard,D10=hard,D13=hard", 9303))
    for r in built(spec, seed, 60)
    if any(a in r["gold_speakers"] and b in r["gold_speakers"] for a, b in roster_twins(r))
]


def test_roster_twin_rows_exist():
    assert len(TWIN_LADDER) >= 3 and len(TWIN_BUILT) >= 5
    assert sum(r["spec"]["D13"] == "hard" for r in TWIN_BUILT) >= 3  # the roster before a testimony heading


@pytest.mark.parametrize(
    "row", [r for r in TWIN_LADDER + TWIN_BUILT if r["spec"]["D13"] != "baseline"], ids=lambda r: r["id"]
)
def test_roster_before_heading_is_read(row):
    """A roster line above the testimony heading ("### Testimony") is still the puzzle's roster."""
    p = pipeline.parse(row["multi_label_prompt"], True)
    listed = [n for ln in p.lines for n in (pipeline.roster_names(ln) or [])]
    assert set(row["witnesses"]) <= set(listed), sorted(set(row["witnesses"]) - set(listed))[:5]


@pytest.mark.parametrize("row", TWIN_LADDER + TWIN_BUILT, ids=lambda r: r["id"])
def test_roster_twins_stay_apart(row):
    """Two roster entries that differ by a title ("Judge X" and "X") are two witnesses: both speak in pipeline's reading."""
    for multi in (False, True):
        _, g = v3_read(row, multi)
        spk = set(g["speakers"])
        for a, b in roster_twins(row):
            if a in row["gold_speakers"] and b in row["gold_speakers"]:
                assert a in spk and b in spk, (a, b, sorted(spk))


@pytest.mark.parametrize("row", TWIN_BUILT, ids=lambda r: r["id"])
def test_roster_twins_built_answers(row):
    for multi in (False, True):
        a, _ = v3_read(row, multi)
        assert (sorted(people.untitled(x) for x in a) if multi else a) == (
            sorted(people.untitled(x) for x in gold(row, multi)) if multi else gold(row, multi)
        )


@pytest.mark.parametrize("transform", metamorph.TRANSFORMS)
def test_roster_twins_metamorphic(transform):
    for k, row in enumerate(TWIN_BUILT[:5]):
        v = metamorph.apply(row, transform, random.Random(f"scale-twin|{transform}|{k}"))
        _, g = v3_read(v, True)
        assert len(set(g["speakers"])) == len(set(v["gold_speakers"])), (
            sorted(g["speakers"]),
            sorted(v["gold_speakers"]),
        )


# ---------------------------------------------------------------- 3. two names one edit apart at the first letter
def ed1(a: str, b: str) -> bool:
    a, b = a.casefold(), b.casefold()
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) == 1
    s, t = (a, b) if len(a) < len(b) else (b, a)
    return any(t[:i] + t[i + 1 :] == s for i in range(len(t)))


def initial_twins(row: dict) -> list[tuple[str, str]]:
    """Pairs of the row's single-word gold speakers one letter added or dropped at the start apart ("Lena",
    "Olena"): the construction's two people, and no typing slip of any kind the generators make (ladder.levels.typo edits
    interior letters; genx._apply_typos substitutes one letter, the length kept)."""
    persons = set(row["gold_speakers"]) | {x for e in row["edges"] for x in e[:2]}
    first = [people.untitled(n).split()[0].casefold() for n in persons]
    sp = sorted(n for n in set(row["gold_speakers"]) if " " not in n and first.count(n.casefold()) == 1)
    return [
        (a, b)
        for i, a in enumerate(sp)
        for b in sp[i + 1 :]
        if ed1(a, b) and len(a) != len(b) and a[0].casefold() != b[0].casefold()
    ]


INITIAL_LADDER = [
    r
    for rel in ("unit/u-D10-extreme.jsonl", "unit/u-D10-hard.jsonl", "meta/base-T4.jsonl")
    for r in rows(rel)
    if initial_twins(r)
]
INITIAL_BUILT = [r for r in built("D10=extreme", 9304, 40) if initial_twins(r)]


def test_initial_twin_rows_exist():
    assert len(INITIAL_LADDER) >= 5 and len(INITIAL_BUILT) >= 1


@pytest.mark.parametrize("row", INITIAL_LADDER + INITIAL_BUILT, ids=lambda r: r["id"])
def test_initial_twins_stay_apart(row):
    """A letter added or dropped at the start of a name is no typing slip: both witnesses speak."""
    _, g = v3_read(row, True)
    for a, b in initial_twins(row):
        assert a in g["speakers"] and b in g["speakers"], (a, b)


def test_generator_slips_are_not_lead_edits():
    """No typing slip any project generator makes is a lead edit, so the rule blocks none of them: the ladder's
    typo forms (genx wild=typo aliases) and ladder.levels.typo over the ladder's names."""
    from monologos.ladder import levels

    pairs = [(n, f) for r in built("wild=typo", 9305, 60) for n, fs in r["aliases"].items() for f in fs]
    names = sorted({n for r in rows("meta/base-T4.jsonl") for n in r["gold_speakers"] if " " not in n})
    rng = random.Random("scale-gen3-typo")
    pairs += [(n, levels.typo(n, rng)) for n in names for _ in range(5)]
    pairs = [(a, b) for a, b in pairs if a != b]
    assert len(pairs) >= 200
    assert not [p for p in pairs if people.lead_edit(p[0].casefold(), p[1].casefold())]


# ---------------------------------------------------------------- 4. trailing speaker tags with an addressee
D02_BUILT = built("D02=extreme", 9306, 60)


@pytest.mark.parametrize("row", D02_BUILT, ids=lambda r: r["id"])
def test_d02_extreme_speakers(row):
    """D02 extreme alone (fronted, trailing, according-to frames): pipeline finds every gold speaker and no other."""
    for multi in (False, True):
        _, g = v3_read(row, multi)
        assert set(g["speakers"]) == set(row["gold_speakers"]), (
            sorted(set(row["gold_speakers"]) - set(g["speakers"])),
            sorted(set(g["speakers"]) - set(row["gold_speakers"])),
        )


# ---------------------------------------------------------------- 5. a question about one witness (D07 hard)
ABOUT_ROWS = [
    r
    for rel in ("meta/base-T2.jsonl", "meta/base-T3.jsonl", "meta/base-T4.jsonl", "unit/u-D07-hard.jsonl")
    for r in rows(rel)
    if r.get("about")
] + [r for r in built("D07=hard", 9307, 60) if r.get("about")]


def test_about_rows_exist():
    assert len(ABOUT_ROWS) >= 30


@pytest.mark.parametrize("row", ABOUT_ROWS, ids=lambda r: r["id"])
def test_about_question_names_the_witness(row):
    """The binary question asks about the row's `about` witness; pipeline's reading (wide) names that witness, and pipeline
    answers about that witness."""
    p = pipeline.parse(row["binary_prompt"], False)
    assert rules_reader.about_name(p.question, wide=True) == row["about"], p.question


@pytest.mark.parametrize("row", ABOUT_ROWS, ids=lambda r: r["id"])
def test_rules_reader_keeps_narrow_about(row):
    """part rules read a question about a witness as before; only ABOUT_WIDE's wording is left to pipeline."""
    q = pipeline.parse(row["binary_prompt"], False).question
    narrow = rules_reader.about_name(q)
    wide_only = bool(rules_reader.ABOUT_WIDE.match(rules_reader._ABOUT_TAIL.sub("", q.rstrip("?").strip()).strip()))
    assert narrow == (None if wide_only else row["about"]), q


def test_v3_wide_about_answers(monkeypatch):
    """pipeline (oracle pairs, LIT) on the T3/T4 rows worded "is X a witness we can believe?": reading the question as one
    about X answers more of them as the construction's gold than reading it as a claim, and loses none."""
    sel = [
        r
        for r in ABOUT_ROWS
        if r["id"].startswith(("gx-meta-T3", "gx-meta-T4"))
        and rules_reader.ABOUT_WIDE.match(pipeline.parse(r["binary_prompt"], False).question.rstrip("?").strip())
    ]
    assert len(sel) >= 5
    wide = [v3_read(r, multi=False)[0] == gold(r, multi=False) for r in sel]
    monkeypatch.setattr(rules_reader, "ABOUT_WIDE", re.compile(r"(?!)"))
    narrow = [v3_read(r, multi=False)[0] == gold(r, multi=False) for r in sel]
    assert sum(wide) > sum(narrow) and all(w or not n for w, n in zip(wide, narrow, strict=True))


# ---------------------------------------------------------------- 6. a sentence wrapped across list items (D01 extreme)
D01_BUILT = [
    r
    for spec, seed in (("D01=extreme", 9308), ("D01=extreme,D13=mild", 9309), ("D01=extreme,D03=hard", 9310))
    for r in built(spec, seed, 40)
]


@pytest.mark.parametrize("row", D01_BUILT, ids=lambda r: r["id"])
def test_d01_extreme_graph(row):
    """D01 extreme (wrapped, joined and split lines) with list numbering or group targets: pipeline's speakers and LIT
    attacks equal the construction's."""
    want = {(a, b) for a, b, lab in row["edges"] if lab == "PRED"}
    for multi in (False, True):
        _, g = v3_read(row, multi)
        got = {tuple(x) for x in g["attacks"]}
        assert set(g["speakers"]) == set(row["gold_speakers"]) and got == want, (sorted(want - got), sorted(got - want))


OWN = RUN.parent / "taggers2" / "r5" / "eval"
OWN_JOIN = [
    ("fresh-phi4-L2.jsonl", "g3-phi4-L2-53-85"),
    ("r5-held-llama4-L4.jsonl", "g3-llama4-L4-14357-6"),
    ("r5-realtext-L4.jsonl", "g3-realtext-L4-54530-8"),
    ("r5-gemma4-L4.jsonl", "g3-gemma4-L4-53630-37"),
    ("r5-held-llama4-L4.jsonl", "g3-llama4-L4-14357-11"),
    ("r5-gptoss-L4.jsonl", "g3-gptoss-L4-54130-60"),
    ("r5-qwen36-L4.jsonl", "g3-qwen36-L4-54030-7"),
    ("r5-ling-L4.jsonl", "g3-ling-L4-54430-186"),
    ("r5-phi4-L4.jsonl", "g3-phi4-L4-53730-193"),
]


@pytest.mark.parametrize("name,rid", OWN_JOIN)
def test_item_with_own_report_is_not_joined(name, rid):
    """Own-set rows an earlier version lost on scale: a list item whose first clause carries its own reporting verb or
    source frame opens a new item, even when the item before ends on a preposition or a verb of saying."""
    row = next(json.loads(x) for x in (OWN / name).open() if json.loads(x)["id"] == rid)
    prompt = row["multi_label_prompt"]
    items = [ln.strip() for ln in prompt.split("\n") if pipeline.ITEM_START.match(ln.strip())]
    prepared = [ln.strip() for ln in pipeline.prepare(prompt).split("\n")]
    assert len([ln for ln in prepared if pipeline.ITEM_START.match(ln)]) == len(items)


# Saved own-set regressions; the manifest is frozen independently of later gate summaries.
NIGHT_CASES = json.loads((RUN / "scale/night-loss-cases.json").read_text())


@pytest.mark.parametrize("case", NIGHT_CASES, ids=lambda c: c["id"])
def test_independent_list_sources_preserve_own_set_answers(case):
    row = next(r for r in map(json.loads, (FIX / case["source"]).open()) if r["id"] == case["id"])
    # Do not repair reader scores by changing an inconsistent graph fixture.
    assert not refsolve.inconsistency(row)
    expected = pipeline.generator.derived_gold(row, "LIT")
    assert refsolve.recompute(row)["LIT"] == expected
    got, _ = v3_read(row)
    key = lambda names: {people.untitled(str(n)).casefold() for n in names}
    assert key(got) == key(expected["multi_label"])


# Ordinary floor failures from the preserved completed gate; strict XPASS rows are improvements.
_NIGHT_FLOOR_IDS = set(
    (RUN / "scale/night-floor-ids.txt").read_text().split()
)  # the ids of that gate, from its junit record
_NIGHT_FLOOR_ROWS = [
    row
    for row in map(json.loads, (RUN.parents[1] / "runs/parser/pf29h/floor-set-fixed.jsonl").open())
    if row["id"] in _NIGHT_FLOOR_IDS
]
assert len(_NIGHT_FLOOR_ROWS) == len(_NIGHT_FLOOR_IDS) > 0


@pytest.mark.parametrize("row", _NIGHT_FLOOR_ROWS, ids=lambda row: row["id"])
def test_independent_list_sources_preserve_floor_answers(row):
    scorer = pipeline.Oracle()
    scorer.use(row)
    got, _ = driver.answer(row["multi_label_prompt"], scorer, "LIT", True, 300)
    expected = pipeline.generator.derived_gold(row, "LIT")
    assert expected is not None
    independent = refsolve.recompute(row)["LIT"]
    assert expected["binary"] == independent["binary"]
    assert set(expected["multi_label"]) == set(independent["multi_label"])
    key = lambda names: {people.untitled(str(n)).casefold() for n in names}  # with or without PART_BARE_NAMES
    assert key(got) == key(expected["multi_label"])


# ---------------------------------------------------------------- 8. one accusation of several witnesses (part rules)
def group_statements(limit: int = 400) -> list[tuple[str, str, dict]]:
    """(set, attack word, statement) for ladder statements whose construction gives one speaker several targets;
    every set, a fixed stride so each tier and transform is represented."""
    out = []
    for f in sorted(SETS.rglob("*.jsonl")):
        if f.name.endswith("-ho.jsonl"):
            continue
        for row in rows(str(f.relative_to(SETS))):
            for st in row["statements"]:
                if (
                    st.get("speaker")
                    and len(st.get("targets") or []) >= 2
                    and all(x in st["text"] and not rules_reader.stopword(x.split()[0]) for x in st["targets"])
                ):
                    # a target that is also a sentence word ("Court") stays the reader's ambiguity
                    out.append((f"{f.relative_to(SETS)}:{row['id']}", row.get("attack_word"), st))
    return out[:: max(1, len(out) // limit)]


GROUPS = group_statements()


def test_group_statements_exist():
    assert len(GROUPS) >= 100
    assert any(st["label"] == "PRED" for _, _, st in GROUPS) and any(st["label"] != "PRED" for _, _, st in GROUPS)


@pytest.mark.parametrize("where,attack,st", GROUPS, ids=[f"{k}-{w}" for k, (w, _, _) in enumerate(GROUPS)])
def test_group_accusation_attacks_each_target(where, attack, st):
    """part rules (literal attacks): an accusation of several witnesses attacks each of them, and a statement of
    another kind about several witnesses attacks none; the speaker is never one of the targets."""
    p = rules_reader.Puzzle("", attack, [st["text"]], None, True, "")
    g = rules_reader.build(p, "rules", "", {}, policy="literal", witnesses=[st["speaker"], *st["targets"]])
    if st["label"] == "PRED" and st["rel"] == "attack":
        if g.unread:  # a wording the rules never read: no attack either way, the model's job
            assert not g.attacks
        else:
            assert g.attacks == {(st["speaker"], t) for t in st["targets"]}
    else:
        assert not g.attacks


def test_conjuncts_keep_speaker_and_plain_target():
    """The speaker span and a single-name target pass unchanged (spans from the ladder's own lines)."""
    for _, attack, st in GROUPS[:50]:
        spans = rules_reader.speech_names(st["text"], attack)
        assert rules_reader.conjuncts(st["text"], spans)[:1] == spans[:1]
        for a, b, n in rules_reader.conjuncts(st["text"], spans)[1:]:
            assert st["text"][a:b] == n


# ---------------------------------------------------------------- 9. a whole statement is never a continuation
OWN_EVAL = RUN.parents[1] / "runs/taggers2/r5/eval"  # own sets with construction statements (gate rows, own-set gate)


def statement_items(limit: int = 3000) -> list[tuple[str, str, str]]:
    """(row id, previous list item, item) where the item's text is exactly one of the row's constructed statements
    with a speaker: by construction a new item, whatever the previous one ends with."""
    out = []
    for f in sorted(OWN_EVAL.glob("*.jsonl")):
        for row in map(json.loads, f.open()):
            texts = {st["text"].rstrip(".").strip() for st in row.get("statements") or [] if st.get("speaker")}
            items = [ln for ln in row["multi_label_prompt"].splitlines() if pipeline.ITEM_START.match(ln)]
            for prev, ln in zip(items, items[1:]):
                body = pipeline.ITEM_START.sub("", ln, 1).strip()
                if body.rstrip(".").strip() in texts and not re.search(r"[.!?:;\"”]$", prev.rstrip()):
                    out.append((row["id"], prev, body))
    return out[:: max(1, len(out) // limit)]


STATEMENT_ITEMS = statement_items()


def test_statement_items_exist():
    assert len(STATEMENT_ITEMS) >= 50


def test_whole_statement_items_stay_apart():
    """No constructed statement is joined to the unpunctuated item before it (a passive "is not to be believed"
    is no reporting verb without its object; "The record shows X claiming that ..." is a report of its own)."""
    joined = [(rid, prev, body) for rid, prev, body in STATEMENT_ITEMS if pipeline.item_continues(prev, body)]
    assert not joined, joined[:5]
