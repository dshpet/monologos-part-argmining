"""A defined group's statement ("The Jury says that T is P") is an attack by each of its members, in
both readers; capitalised and compound group nouns ("Tribunal Panel") are no people; a definition counts only when
its sentence asserts it ("It is false that the panel consists of ...", "X is not a member of ..." define nothing);
nested groups ("The Jury consists of A and the Board") and definitions after use resolve. Rows: the stress groups
family (committed sets and fresh seeds of the same generator), genx w-collective rows (fresh seeds), and further
inputs built in code from those rows. Run from the repository root."""

import importlib.util
import json
import re

import pytest

from monologos import (
    claim_nli,  # noqa: E402
    driver,  # noqa: E402
    pipeline,  # noqa: E402
    reference_reader,  # noqa: E402
    rules_reader,  # noqa: E402
)

claim_nli.configure("off")
reference_reader.configure("off")
from paths import FIX  # noqa: E402

RUN = FIX / "runs/run2"  # the ladder data folder
import genx  # noqa: E402

_spec = importlib.util.spec_from_file_location("ladder_stress", RUN / "ladder/stress.py")
stress = importlib.util.module_from_spec(_spec)  # the ladder's generator, not this tree's stress.py
_spec.loader.exec_module(stress)

SETS = RUN / "stress/sets/groups"
FRESH = (4242, 5151)  # not the stress sets' seeds (101, 202, 303)


def stress_rows(level: int, n: int = 40) -> list[dict]:
    return [json.loads(x) for x in (SETS / f"groups-L{level}.jsonl").open() if x.strip()][:n]


def fresh_rows(level: int, n: int = 15) -> list[dict]:
    return [stress.gen_groups(s, level, k) for s in FRESH for k in range(n)]


def collective_rows(n: int = 20) -> list[dict]:
    spec = {"D08": "hard", "D04": "hard", "wild": "collective"}
    return [r for s in FRESH for r in genx.gen_set("w-collective", spec, s, n)]


def v3_answers(row: dict) -> tuple[str, list[str]]:
    sc = pipeline.OraclePairs()
    sc.use(row)
    b, _ = driver.answer(row["binary_prompt"], sc, "LIT", False, 300)
    m, _ = driver.answer(row["multi_label_prompt"], sc, "LIT", True, 300)
    return b, m


def rules_graph(row: dict):
    return rules_reader.answer(row["multi_label_prompt"], mode="rules", model="", memo={}, policy="literal", multi=True)


def group_edges(row: dict) -> set[tuple[str, str]]:
    """The gold attacks a group statement makes: one per member and target."""
    return {
        (sp, t)
        for st in row["statements"]
        if st.get("group") and st["rel"] == "attack"
        for sp in [st["speaker"], *(st.get("co_speakers") or [])]
        for t in st["targets"]
    }


def check_v3(row: dict) -> None:
    gold = row["gold"]["LIT"]
    b, m = v3_answers(row)
    assert sorted(m) == sorted(gold["multi_label"]), (row["id"], m, gold["multi_label"])
    assert b == gold["binary"], (row["id"], b, gold["binary"])


def check_rules_groups(row: dict) -> None:
    """The rules reader reads every member's attack from the group's line and takes no group noun for a person."""
    m, g = rules_graph(row)
    assert group_edges(row) <= g.attacks, (row["id"], sorted(group_edges(row) - g.attacks))
    nouns = {w for x in row.get("group_nouns", []) for w in x.split()}
    assert not [x for x in g.speakers + m if {w.lower() for w in x.split()} <= nouns], (row["id"], g.speakers, m)


ALL = [r for lv in (1, 2, 3) for r in stress_rows(lv)] + [r for lv in (2, 3) for r in fresh_rows(lv)]


@pytest.mark.parametrize("row", ALL, ids=lambda r: r["id"])
def test_v3_groups(row):
    check_v3(row)


@pytest.mark.parametrize("row", ALL, ids=lambda r: r["id"])
def test_rules_groups(row):
    check_rules_groups(row)


@pytest.mark.parametrize("row", collective_rows(), ids=lambda r: r["id"])
def test_collective_fresh(row):
    check_v3(row)
    check_rules_groups(row)


# ---- the definitions read (rules_reader.groups_of, shared by both readers); names drawn from stress rows ----------------
def names(k: int = 6) -> list[str]:
    row = stress_rows(1, 1)[0]
    return list(dict.fromkeys(st["speaker"] for st in row["statements"] if st["speaker"]))[:k]


def test_prefix_nouns_keep_their_own_members():
    a, b, c, d, e, _ = names()
    text = f"The committee consists of {a} and {b}.\nThe committee panel consists of {c} and {d}."
    gs = rules_reader.groups_of(text)
    assert gs == {"committee": [a, b], "committee panel": [c, d]}
    assert rules_reader.group_line(f"The committee panel says that {e} is lying.", gs)[0] == "committee panel"
    assert rules_reader.group_line(f"The committee says that {e} is lying.", gs)[0] == "committee"


@pytest.mark.parametrize(
    "frame",
    ["The {G} consists of {A} and {B}.", "{A} and {B} form the {G}.", "The members of the {G} are {A} and {B}."],
)
@pytest.mark.parametrize("noun", ["jury", "Jury", "Tribunal Panel", "board committee"])
def test_frames_and_case(frame, noun):
    a, b, *_ = names()
    assert rules_reader.groups_of(frame.format(G=noun, A=a, B=b)) == {noun.lower(): [a, b]}
    if noun[0].isupper():  # "the Tribunal Panel": the noun and its words are no person
        assert {noun, *noun.split()} <= rules_reader.group_nouns_said(frame.format(G=noun, A=a, B=b))


@pytest.mark.parametrize("lead", ["It is false that the", "If the", "Suppose the", "Nobody says the"])
def test_unasserted_definition_defines_nothing(lead):
    a, b, *_ = names()
    assert rules_reader.groups_of(f"{lead} panel consists of {a} and {b}.") == {}


def test_negated_membership_defines_nothing():
    a, b, c, *_ = names()
    gs = rules_reader.groups_of(f"{c} is not a member of the panel.\nThe panel consists of {a} and {b}.")
    assert gs == {"panel": [a, b]}


def test_nested_group_any_order():
    a, b, c, *_ = names()
    text = f"The Jury consists of {c} and the Board.\nThe members of the Board are {a} and {b}."
    assert rules_reader.groups_of(text)["jury"] == [c, a, b]
    assert (
        rules_reader.groups_of(f"The jury consists of {c} and the board.") == {}
    )  # an undefined inner group: no members


def test_group_line_needs_a_definition():
    a, *_ = names()
    assert rules_reader.group_line(f"The committee says that {a} is lying.", {}) is None


# ---- group definitions that are reported, supposed or hidden in names, and neighbours built from rows ----
PRE = (
    "The following is a reasoning puzzle. A witness must be believed unless there is believable testimony that they "
    "are deceiving. Now consider the\nfollowing facts:\n\n"
)
POST = (
    '\n\nFinal question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be '
    "believed\".\nE.g. Answer: ['Alice', 'Bob']"
)


def case_row(lines: list[str], statements: list[dict]) -> dict:
    """A puzzle of the given lines (the attack word is "deceiving"), gold from statements."""
    edges = [
        [sp, t]
        for st in statements
        if st["rel"] == "attack"
        for sp in [st["speaker"], *st.get("co_speakers", [])]
        for t in st["targets"]
    ]
    return {
        "id": "case",
        "multi_label_prompt": PRE + "\n".join(lines) + POST,
        "statements": statements,
        "edges": edges,
        "aliases": {},
    }


def said(text: str, speaker: str | None, targets=(), co=()) -> dict:
    rel = "attack" if targets else "neutral"
    return {
        "text": text,
        "speaker": speaker,
        "targets": list(targets),
        "label": "PRED" if targets else "OTHER",
        "rel": rel,
        "co_speakers": list(co),
    }


def v3_multi(row: dict) -> list[str]:
    sc = pipeline.OraclePairs()
    sc.use(row)
    return sorted(driver.answer(row["multi_label_prompt"], sc, "LIT", True, 300)[0])


def noun_rx(row: dict) -> re.Pattern:
    """ "the <group noun>" for every group noun of the row, the longest first, any case."""
    alt = "|".join(r"\s+".join(map(re.escape, g.split())) for g in sorted(row["group_nouns"], key=len, reverse=True))
    return re.compile(rf"(?i)\b(the)\s+({alt})\b")


def rewrite(row: dict, fn) -> dict:
    """The row with fn applied to its prompts and to its statements' texts (gold unchanged)."""
    r = json.loads(json.dumps(row))
    for k in ("binary_prompt", "multi_label_prompt"):
        r[k] = fn(r[k])
    for st in r["statements"]:
        st["text"] = fn(st["text"])
    r["id"] += "-" + fn.__name__
    return r


def upper(row: dict) -> dict:
    rx = noun_rx(row)

    def upper_nouns(t: str) -> str:
        return rx.sub(lambda m: m.group(1) + " " + m.group(2).upper(), t)

    return rewrite(row, upper_nouns)


def name_prefixed(row: dict) -> dict:
    """The group renamed "<a non-member speaker> <Noun>" ("the Cooper Tribunal"): the speaker's name inside the noun."""
    rx = noun_rx(row)
    members = {x for st in row["statements"] if st.get("group") for x in [st["speaker"], *st.get("co_speakers", [])]}
    other = next(
        st["speaker"]
        for st in row["statements"]
        if st["speaker"] and not st.get("group") and st["speaker"] not in members and " " not in st["speaker"]
    )

    def prefixed(t: str) -> str:
        return rx.sub(lambda m: f"{m.group(1)} {other} {m.group(2).title()}", t)

    return rewrite(row, prefixed)


def according(row: dict, trailing: bool) -> dict:
    """ "The <noun> says that X." as "According to the <noun>, X." or "X, according to the <noun>."."""
    rx = re.compile(
        rf"(?m)^The\s+(?P<g>{noun_rx(row).pattern[len('(?i)\\b(the)\\s+(') : -len(')\\b')]})\s+says\s+that\s+"
        r"(?P<c>[^.\n]+)\.",
        re.I,
    )

    def fronted(t: str) -> str:
        return rx.sub(lambda m: f"According to the {m.group('g')}, {m.group('c')}.", t)

    def trailed(t: str) -> str:
        return rx.sub(lambda m: f"{m.group('c')[0].upper() + m.group('c')[1:]}, according to the {m.group('g')}.", t)

    return rewrite(row, trailed if trailing else fronted)


NEIGHBOURS = [r for lv in (1, 2, 3) for r in stress_rows(lv, 12)]


# A definition someone reports, or one supposed, is no fact
def test_review_quoted_definition():
    row = case_row(
        [
            'Alice says: "The jury consists of Bob and Carol."',
            "The jury says that David is deceiving.",
            "David says that the train is late.",
        ],
        [],
    )
    assert rules_reader.groups_of("\n".join(row["multi_label_prompt"].split("\n"))) == {}
    _, g = rules_graph(row)
    assert not {("Bob", "David"), ("Carol", "David")} & g.attacks


def test_review_supposed_definition():
    row = case_row(
        [
            "Suppose:",
            "The jury consists of Alice and Bob.",
            "The jury says that Carl is deceiving.",
            "Carl says that the train is late.",
        ],
        [],
    )
    assert rules_reader.groups_of(row["multi_label_prompt"]) == {}
    _, g = rules_graph(row)
    assert not {("Alice", "Carl"), ("Bob", "Carl")} & g.attacks


@pytest.mark.parametrize(
    "wrap",
    [
        '{X} says: "{D}"',
        "{X} says:\n{D}",
        "Suppose:\n{D}",
        "Imagine: {D}",
        'Assume:\n"{D}"',
        '"{D}," {X} said.',
        "{X} stated: {D}",
    ],
)
@pytest.mark.parametrize("row", stress_rows(1, 6), ids=lambda r: r["id"])
def test_reported_definition_defines_nothing(wrap, row):
    lines = row["multi_label_prompt"].split("\n")
    k = next(i for i, x in enumerate(lines) if re.search(r"(?i)\bconsists of\b", x))
    d = lines[k].strip()
    members = {x for st in row["statements"] if st.get("group") for x in [st["speaker"], *st.get("co_speakers", [])]}
    other = next(st["speaker"] for st in row["statements"] if st["speaker"] and st["speaker"] not in members)
    text = "\n".join(
        lines[:k] + [wrap.format(X=other, D=d.rstrip(".") if wrap.startswith('"') else d)] + lines[k + 1 :]
    )
    assert rules_reader.groups_of(text) == {}, (wrap, text)
    assert rules_reader.groups_of("\n".join(lines))  # the bare line after "following facts:" defines the group


# A person's name inside a group's name
def test_review_name_inside_group_noun():
    row = case_row(
        [
            "The Green Committee consists of Alice and Bob.",
            "Green says that the train is late.",
            "The Green Committee says that Carl is deceiving.",
            "Carl says that the train is late.",
        ],
        [
            said("Green says that the train is late.", "Green"),
            said("The Green Committee says that Carl is deceiving.", "Alice", ["Carl"], ["Bob"]),
            said("Carl says that the train is late.", "Carl"),
        ],
    )
    assert v3_multi(row) == ["Alice", "Bob", "Green"]
    m, g = rules_graph(row)
    assert {("Alice", "Carl"), ("Bob", "Carl")} <= g.attacks and sorted(m) == ["Alice", "Bob", "Green"]


@pytest.mark.parametrize("row", NEIGHBOURS, ids=lambda r: r["id"])
def test_name_prefixed_group_neighbours(row):
    r = name_prefixed(row)
    check_v3(r)
    check_rules_groups(r)


# All-capitals group nouns
def test_review_all_caps_noun():
    row = case_row(
        [
            "The JURY consists of Alice and Bob.",
            "The JURY says that Carl is deceiving.",
            "Carl says that the train is late.",
        ],
        [
            said("The JURY says that Carl is deceiving.", "Alice", ["Carl"], ["Bob"]),
            said("Carl says that the train is late.", "Carl"),
        ],
    )
    assert rules_reader.groups_of(row["multi_label_prompt"]) == {"jury": ["Alice", "Bob"]}
    assert v3_multi(row) == ["Alice", "Bob"]
    m, g = rules_graph(row)
    assert {("Alice", "Carl"), ("Bob", "Carl")} <= g.attacks and sorted(m) == ["Alice", "Bob"]


@pytest.mark.parametrize("row", NEIGHBOURS, ids=lambda r: r["id"])
def test_all_caps_neighbours(row):
    r = upper(row)
    check_v3(r)
    check_rules_groups(r)


# Attribution frames other than "The G says"
def test_review_according_to_group():
    row = case_row(
        [
            "The panel consists of Alice and Bob.",
            "According to the panel, Carl is deceiving.",
            "Carl says that the train is late.",
        ],
        [
            said("According to the panel, Carl is deceiving.", "Alice", ["Carl"], ["Bob"]),
            said("Carl says that the train is late.", "Carl"),
        ],
    )
    assert v3_multi(row) == ["Alice", "Bob"]
    m, g = rules_graph(row)
    assert {("Alice", "Carl"), ("Bob", "Carl")} <= g.attacks and sorted(m) == ["Alice", "Bob"]


@pytest.mark.parametrize("trailing", [False, True])
@pytest.mark.parametrize("row", NEIGHBOURS, ids=lambda r: r["id"])
def test_according_neighbours(row, trailing):
    r = according(row, trailing)
    assert r["multi_label_prompt"] != row["multi_label_prompt"]
    check_v3(r)
    check_rules_groups(r)


def test_group_as_target_is_no_speaker():
    a, b, c, *_ = names()
    gs = rules_reader.groups_of(f"The panel consists of {a} and {b}.")
    assert rules_reader.group_speaking(f"{c} says that the panel is deceiving.", gs) is None
    assert rules_reader.group_speaking(f"According to {c}, the panel is deceiving.", gs) is None
    assert rules_reader.group_speaking(f"According to the panel, {c} is deceiving.", gs)[2] == "panel"


# SYNTHETIC (logged, checked here as cheap bounds): long sentences, shared nested groups
def test_long_sentence_is_linear():
    import time

    t = time.monotonic()
    assert rules_reader.groups_of("word " * 10000 + ".") == {}
    assert time.monotonic() - t < 1.0


def test_shared_nested_groups_memoised():
    import time

    keys = ["aa", "ab"] + [x + y for x in "ab" for y in "abcdefghijklmnopqrstuvwxyz"][2:28]
    defs = ["The aa consists of Alice and Bob.", "The ab consists of Carol and David."]
    defs += [f"The {keys[i]} consists of the {keys[i - 1]} and the {keys[i - 2]}." for i in range(2, len(keys))]
    t = time.monotonic()
    gs = rules_reader.groups_of("\n".join(defs))
    assert time.monotonic() - t < 1.0
    assert sorted(gs[keys[-1]]) == ["Alice", "Bob", "Carol", "David"] and len(gs) == len(keys)
    cyc = rules_reader.groups_of("The aa consists of Alice and the ab.\nThe ab consists of Bob and the aa.")
    assert cyc == {}


# compatibility with the wild-set parser rules: labels, denials after the sentence, titled members
@pytest.mark.parametrize("frame", ["Witness {X}: {D}", '"{D}" is false.', "'{D}' is a lie.", "{D}; {X} says so."])
@pytest.mark.parametrize("row", stress_rows(1, 4), ids=lambda r: r["id"])
def test_labelled_or_denied_definition_defines_nothing(frame, row):
    lines = row["multi_label_prompt"].split("\n")
    k = next(i for i, x in enumerate(lines) if re.search(r"(?i)\bconsists of\b", x))
    other = next(st["speaker"] for st in row["statements"] if st["speaker"] and not st.get("group"))
    d = lines[k].strip() if frame.startswith("Witness") else lines[k].strip().rstrip(".")
    assert rules_reader.groups_of("\n".join(lines[:k] + [frame.format(X=other, D=d)] + lines[k + 1 :])) == {}


@pytest.mark.parametrize(
    "form",
    [
        "The panel consists of Dr. {A} and {B}.",
        "Dr. {A} and {B} form the panel.",
        "The members of the panel are Dr. {A} and {B}.",
    ],
)
def test_titled_member(form):
    a, b, *_ = names()
    assert rules_reader.groups_of(form.format(A=a, B=b)) == {"panel": [f"Dr. {a}", b]}
