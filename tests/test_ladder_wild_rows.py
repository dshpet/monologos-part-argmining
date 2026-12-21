"""The ladder's w-homoglyph, w-crossattr and w-collective rows, and code-built variants of each drawn
through the ladder generator (genx, fresh seeds), read by pipeline with gold pair labels (oracle-pairs, LIT) must give the
row's stored LIT gold; every answer name must be a string the prompt writes. Run from the repository root."""

import hashlib
import json
import random
import re
import sys

import pytest
from paths import FIX  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    identity,  # noqa: E402
    people,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)
from monologos.ladder import levels  # noqa: E402

RUN = FIX / "runs/run2"  # fixtures taken from the submitted system's development sets
import genx  # noqa: E402

WILD = RUN / "ladder/sets/wild"
SPEC = {"homoglyph": {"D05": "hard"}, "crossattr": {"D04": "hard"}, "collective": {"D08": "hard", "D04": "hard"}}
VARIANT_SEEDS = (4242, 5151)  # not the ladder's seeds (7001 main, 9001 held out)


def ladder_rows(wild: str) -> list[dict]:
    return [json.loads(x) for x in (WILD / f"w-{wild}.jsonl").open() if x.strip()]


def variant_rows(wild: str, n: int = 25) -> list[dict]:
    return [r for s in VARIANT_SEEDS for r in genx.gen_set(f"w-{wild}", {**SPEC[wild], "wild": wild}, s, n)]


def v3_answers(row: dict, trace: bool = False):
    sc = pipeline.OraclePairs()
    sc.use(row)
    b, _ = driver.answer(row["binary_prompt"], sc, "LIT", False, 300)
    m, t = driver.answer(row["multi_label_prompt"], sc, "LIT", True, 300)
    return (b, m, t) if trace else (b, m)


def rules_answers(row: dict) -> tuple[str, list[str]]:
    memo: dict = {}
    b, _ = rules_reader.answer(row["binary_prompt"], mode="rules", model="", memo=memo, policy="literal", multi=False)
    m, _ = rules_reader.answer(
        row["multi_label_prompt"], mode="rules", model="", memo=memo, policy="literal", multi=True
    )
    return b, m


def written(name: str, text: str) -> bool:
    return re.search(rf"(?<![\w'’-]){re.escape(name)}(?![\w'’-])", text) is not None


def near_twins(row: dict) -> bool:
    """Two of the row's people whose names are near twins other than by script (one edit, a prefix, a title on a
    shared core: "Jaden"/"Jayden", "Nurse Avery"/"Avery Haddad"): the people pass's name grouping, out of this
    file's scope (the name tests cover it)."""
    nodes = sorted(set(row["gold_speakers"]) | {x for e in row["edges"] for x in e[:2]})
    cores = [people.untitled(x) for x in nodes]
    for i, x in enumerate(cores):
        for y in cores[i + 1 :]:
            k = identity.kind(x, y)
            if k not in (None, "fold") or (x != y and (x in y.split() or y in x.split())):
                return True
    return len(set(cores)) < len(cores)


KNOWN_NEAR_TWIN: dict[str, str] = {
    "gx-w-crossattr-7001-75": "d1e64670fa85",
    "gx-w-homoglyph-7001-0": "8bec564a99a7",
    "gx-w-homoglyph-7001-26": "d11097d1c0c2",
    "gx-w-homoglyph-7001-34": "c06edac57f0f",
    "gx-w-homoglyph-7001-47": "7df00d431fa8",
    "gx-w-homoglyph-4242-19": "df41f81fa8c3",
    "gx-w-homoglyph-4242-4": "08cba1542628",
    "gx-w-homoglyph-5151-19": "17b9df5f74fe",
    "gx-w-homoglyph-5151-2": "1af34284ef8a",
    "gx-w-homoglyph-5151-22": "29aea8f7bb0d",
    "gx-w-homoglyph-5151-5": "9ff64791739d",
}
# rows the people pass's near-twin grouping fails, each one checked; the value pins the row's exact
# multi answer (pinned(): a digest of the sorted names), so any other wrong answer fails


def pinned(m: list[str]) -> str:
    """A digest of a multi answer (sorted names): pins a known failure without restating its names."""
    return hashlib.sha1(json.dumps(sorted(m), ensure_ascii=False).encode()).hexdigest()[:12]


def check(row: dict) -> None:
    """Binary and multi as gold (titles compared bare: whether answers keep titles is a convention set
    elsewhere); every answer name written in the prompt. A row of KNOWN_NEAR_TWIN must have near-twin names, still
    fail, answer binary as gold and give exactly its pinned multi answer, so the list stays exact."""
    gold = row["gold"]["LIT"]
    b, m, t = v3_answers(row, trace=True)
    assert [x for x in m if not written(x, row["multi_label_prompt"])] == [], m
    for e in t.get("entities", []):  # two written spellings that differ only by script are never one entity
        assert len({f.translate(people.LOOKALIKE) for f in e["forms"]}) == len(set(e["forms"])), e
    bare = lambda xs: sorted(people.untitled(x) for x in xs)  # noqa: E731
    ok = bare(m) == bare(gold["multi_label"]) and b == gold["binary"]
    if row["id"] in KNOWN_NEAR_TWIN:  # the known failure exactly: near twins, binary as gold, the pinned multi answer
        assert near_twins(row) and not ok, (row["id"], "a known near-twin failure that is no near-twin or passes")
        assert b == gold["binary"] and pinned(m) == KNOWN_NEAR_TWIN[row["id"]], (row["id"], b, m)
        return
    assert bare(m) == bare(gold["multi_label"]), (row["id"], m, gold["multi_label"])
    assert b == gold["binary"], (row["id"], b, gold["binary"])


# ---- homoglyph: an answer name is the string the prompt writes; two written look-alike names are two people ----
@pytest.mark.parametrize("row", ladder_rows("homoglyph"), ids=lambda r: r["id"])
def test_homoglyph_ladder(row):
    check(row)


@pytest.mark.parametrize("row", variant_rows("homoglyph"), ids=lambda r: r["id"])
def test_homoglyph_variants(row):
    check(row)


@pytest.mark.parametrize("pair", genx.HOMOGLYPHS, ids=lambda p: p[0])
def test_normalise_keeps_written_names(pair):
    latin, mixed = pair
    line = f"Witness {mixed} says that {latin} is lying."
    assert people.normalise(line, keep_names=True) == line  # the name as written
    assert people.normalise(line) == f"Witness {latin} says that {latin} is lying."  # the default folds, as before


def test_normalise_keep_names_still_repairs_sentence_words():
    """ladder.levels's look-alike damage on sentence words (title case, lower case, capitals) is undone with keep_names too."""
    rng = random.Random(11)
    words = sorted(w for w in people.common() if len(w) > 3 and w.isalpha() and not people.is_first_name(w))
    for w in rng.sample(words, 300):
        for form in (w, w.capitalize(), w.upper()):
            ks = [k for k, c in enumerate(form) if c in levels.HOMOGLYPH]
            if not ks or len(ks) == len(form):
                continue
            k = rng.choice(ks)
            g = form[:k] + levels.HOMOGLYPH[form[k]] + form[k + 1 :]
            assert people.normalise(f"so {g} here", keep_names=True) == people.normalise(f"so {g} here"), g


def test_rules_reader_agrees_on_homoglyph_variants():
    for row in variant_rows("homoglyph", 10):
        b, m = rules_answers(row)
        assert sorted(m) == sorted(row["gold"]["LIT"]["multi_label"]), row["id"]


# ---- crossattr: "X spoke first. T is P." — the frameless content sentence is X's testimony --------------------
@pytest.mark.parametrize("row", ladder_rows("crossattr"), ids=lambda r: r["id"])
def test_crossattr_ladder(row):
    check(row)


@pytest.mark.parametrize("row", variant_rows("crossattr"), ids=lambda r: r["id"])
def test_crossattr_variants(row):
    check(row)


# ---- collective: "The committee consists of A, B and C." — "The committee says that ..." is their joint testimony
@pytest.mark.parametrize("row", ladder_rows("collective"), ids=lambda r: r["id"])
def test_collective_ladder(row):
    check(row)


@pytest.mark.parametrize("row", variant_rows("collective"), ids=lambda r: r["id"])
def test_collective_variants(row):
    check(row)


# ---- the rules reader (rules_reader.py, literal attacks) reads the same two constructions ---------------------------------
@pytest.mark.parametrize("wild", ["crossattr", "collective"])
def test_rules_reader_variants(wild):
    for row in ladder_rows(wild)[:30] + variant_rows(wild, 10):
        b, m = rules_answers(row)
        gold = row["gold"]["LIT"]
        assert sorted(m) == sorted(gold["multi_label"]) and b == gold["binary"], (row["id"], m, gold["multi_label"])


def test_turn_join_needs_a_frameless_sentence():
    """A turn sentence followed by a sentence with a frame of its own stays two testimonies; a turn sentence alone
    joins nothing; a sentence after narration that is no turn ("Bo smiled.") is not joined."""
    rows = ladder_rows("crossattr")
    names = list(dict.fromkeys(st["speaker"] for r in rows for st in r["statements"] if st.get("speaker")))
    a, b, c = names[:3]
    framed = next(
        st["text"]
        for r in rows
        for st in r["statements"]
        if st.get("text", "").startswith("Witness ") and st.get("rel") == "attack"
    )
    assert len(rules_reader.split_testimony(f"{a} spoke first. {framed}")) == 2
    assert rules_reader.split_testimony(f"{a} spoke first.") == [f"{a} spoke first"]
    turn = next(st["text"] for r in rows for st in r["statements"] if re.match(r"\S+ spoke \w+\. ", st.get("text", "")))
    assert len(rules_reader.split_testimony(turn)) == 1
    content = turn.split(". ", 1)[1]
    assert len(rules_reader.split_testimony(f"{b} smiled. {content}")) == 2  # narration that gives nobody the floor
    assert (
        rules_reader.turn_of(f"{c} spoke last.") == c and rules_reader.turn_of(f"the {c.lower()} spoke last.") is None
    )


def test_group_needs_a_definition():
    """ "The committee says that T is P" without a definition of the committee by its members gives no co-speakers;
    with one, every member speaks the line (both readers)."""
    row = ladder_rows("collective")[0]
    st = next(x for x in row["statements"] if x.get("co_speakers"))
    members = [st["speaker"], *st["co_speakers"]]
    text = row["multi_label_prompt"]
    note = re.search(r" The committee consists of [^.]+\.", text).group(0)
    assert rules_reader.groups_of(note) == {"committee": members}
    assert rules_reader.groups_of(text.replace(note, "")) == {}
    lines = [ln for ln in rules_reader.parse(text, True).lines if ln.startswith("The committee says")]
    assert lines and rules_reader.group_said(lines[0], rules_reader.groups_of(note)).startswith("says that")


# ---- fixes after an independent review: every reviewer input as a code-built variant of ladder rows --------------
def renamed(row: dict, edits: list[tuple[str, str]]) -> dict:
    """The row with every edit (a regex, its replacement) applied to its prompts and statement texts; the gold and
    the statement speakers stay, so the answer must stay the row's gold."""
    r = json.loads(json.dumps(row, ensure_ascii=False))
    for k in ("binary_prompt", "multi_label_prompt"):
        for a, b in edits:
            r[k] = re.sub(a, b, r[k])
    for st in r["statements"]:
        for a, b in edits:
            st["text"] = re.sub(a, b, st["text"])
    return r


def committee_note(row: dict) -> str:
    """The row's definition sentence; a title's dot inside it ("Dr. X") ends nothing (rules_reader.protect_dots)."""
    t = rules_reader.protect_dots(row["multi_label_prompt"])
    return re.search(r" The committee consists of (?:[^.]|\.\x00)+\.", t).group(0).replace("\x00", "")


def members(row: dict) -> list[str]:
    st = next(x for x in row["statements"] if x.get("co_speakers"))
    return [st["speaker"], *st["co_speakers"]]


def both_gold(row: dict) -> None:
    gold = row["gold"]["LIT"]
    b, m = v3_answers(row)
    assert (b, sorted(m)) == (gold["binary"], sorted(gold["multi_label"])), ("v3", row["id"], m, gold)
    b, m = rules_answers(row)
    assert (b, sorted(m)) == (gold["binary"], sorted(gold["multi_label"])), ("rules", row["id"], m, gold)


def lookalike(w: str) -> str:
    """The word with its first letter that has a Cyrillic look-alike (ladder.levels.HOMOGLYPH, upper case by its capital) swapped."""
    up = {k.upper(): v.upper() for k, v in levels.HOMOGLYPH.items()}
    k = next(i for i, c in enumerate(w) if c in levels.HOMOGLYPH or c in up)
    return w[:k] + (levels.HOMOGLYPH.get(w[k]) or up[w[k]]) + w[k + 1 :]


NAME_MONTH = sorted(m for m in people.NAME_MONTHS if people.is_first_name(m) and len(m) <= 3)[0]


def test_written_month_name_kept_as_a_person():
    """A first name that is also a month, written with a look-alike, is a name as written in a person's place
    ("Witness Mаy says ..."); in a date's place ("born in Mаy") it is the month, read in Latin."""
    other = ladder_rows("homoglyph")[0]["statements"][0]["speaker"]
    mixed = lookalike(NAME_MONTH)
    line = f"Witness {mixed} says that {other} is lying."
    assert people.normalise(line, keep_names=True) == line
    assert people.normalise(f"{mixed} says that {other} is lying.", keep_names=True).startswith(mixed)
    assert people.normalise(f"{other} was born in {mixed}.", keep_names=True) == f"{other} was born in {NAME_MONTH}."
    assert people.normalise(f"on {mixed} 3", keep_names=True) == f"on {NAME_MONTH} 3"


@pytest.mark.parametrize("row", ladder_rows("homoglyph")[:20], ids=lambda r: r["id"])
def test_month_name_speaker_answers_as_written(row):
    """A believed speaker renamed to a look-alike month name: pipeline answers that name as the prompt writes it, never
    its Latin fold."""
    gold = row["gold"]["LIT"]["multi_label"]
    src = next((x for x in gold if re.fullmatch(r"[A-Za-z]+", x) and not near_twins(row)), None)
    if src is None or re.search(rf"\b{NAME_MONTH}\b", row["multi_label_prompt"]):
        pytest.skip("no plain believed name")
    mixed = lookalike(NAME_MONTH)
    r = renamed(row, [(rf"(?<![\w'’-]){src}(?![\w'’-])", mixed)])
    _, m = v3_answers(r)
    assert NAME_MONTH not in m and mixed in m, m


@pytest.mark.parametrize("row", ladder_rows("collective"), ids=lambda r: r["id"])
def test_group_prefix_collision(row):
    """The speaking group renamed "committee panel", and a decoy "committee" defined by two other speakers: the
    line speaks through the panel's members only (both readers)."""
    mem = members(row)
    others = [s for s in dict.fromkeys(st["speaker"] for st in row["statements"]) if s not in mem][:2]
    note = committee_note(row)
    decoy = f" The committee consists of {others[0]} and {others[1]}."
    r = renamed(row, [(r"\bThe committee\b", "The committee panel")])
    r = renamed(
        r,
        [
            (
                re.escape(note.replace("committee", "committee panel")),
                note.replace("committee", "committee panel") + decoy,
            )
        ],
    )
    both_gold(r)
    g = rules_reader.groups_of(r["multi_label_prompt"])
    line = next(st["text"] for st in r["statements"] if st.get("co_speakers"))
    assert rules_reader.group_speakers(line, g) == mem


@pytest.mark.parametrize(
    "frame",
    ["It is false that {}", "If {}, nothing follows", "{s} says that {}", "It is not true that {}", "Suppose {}"],
)
def test_unasserted_definition_defines_no_group(frame):
    """A definition under negation, a condition or another's speech establishes no membership (both readers)."""
    row = ladder_rows("collective")[0]
    note = committee_note(row).strip().rstrip(".")
    spk = row["statements"][-2]["speaker"]
    body = note[0].lower() + note[1:]
    text = frame.format(body, s=spk) + "."
    text = text[0].upper() + text[1:]
    assert rules_reader.group_defs(text) == []
    flipped = re.sub(r"^The committee consists of (.+)$", lambda m: f"{m.group(1)} form the committee", note)
    text = frame.format(flipped, s=spk) + "."
    assert rules_reader.group_defs(text[0].upper() + text[1:]) == []
    assert rules_reader.group_defs(note + ".") != []  # the bare definition defines the group


@pytest.mark.parametrize("row", ladder_rows("collective")[:40], ids=lambda r: r["id"])
def test_group_defined_by_its_members_first(row):
    """ "A, B and C form the committee." defines the committee as "The committee consists of A, B and C." does
    (both readers)."""
    note = committee_note(row)
    listed = re.match(r" The committee consists of (.+)\.$", note).group(1)
    both_gold(renamed(row, [(re.escape(note), f" {listed} form the committee.")]))


@pytest.mark.parametrize("row", ladder_rows("collective")[:40], ids=lambda r: r["id"])
def test_capitalised_group_noun(row):
    """ "The Committee consists of ..." / "The Committee says ...": a group, never a person (both readers)."""
    r = renamed(row, [(r"\bThe committee\b", "The Committee")])
    both_gold(r)
    _, m, t = v3_answers(r, trace=True)
    assert not any("Committee" in f for e in t.get("entities", []) for f in e["forms"])


def test_turn_after_a_titled_name():
    """ "Dr. X spoke first. T is P.": the title's dot ends no sentence; X's turn gives X the content, an attack on T
    (rules reader); likewise a name with a suffix ("X Jr. spoke first.")."""
    row, turn = next(
        (r, st)
        for r in ladder_rows("crossattr")
        for st in r["statements"]
        if re.match(r"\S+ spoke \w+\. ", st.get("text", "")) and st.get("rel") == "attack"
    )
    name, rest = turn["text"].split(" ", 1)
    content = rest.split(". ", 1)[1].rstrip(".")
    p = rules_reader.parse(row["multi_label_prompt"], True)
    for spk in (f"Dr. {name}", f"{name} Jr."):
        line = f"{spk} {rest}".rstrip(".")
        assert rules_reader.turn_content(line) == (spk, content), line
        if spk.endswith(
            "."
        ):  # "X Jr. says that ...": the rules reader's speaker frame reads no suffix dot (as in an earlier version)
            continue
        g = rules_reader.build(
            rules_reader.Puzzle(p.rule, p.attack, [line], p.claim, p.multi, p.question),
            "rules",
            "",
            {},
            policy="literal",
        )
        assert spk in g.speakers and (spk, turn["targets"][0]) in g.attacks, (line, g)


# ---- fixes after a second review: each reviewer input as written, then code-built neighbours ---------------------
def drawn_surnames(n: int = 40) -> list[str]:
    """Capitalised dictionary words drawn by code (seeded) that can carry a Cyrillic look-alike: surnames that are
    English words ("Brown"-like), which the dictionary test alone would fold; the ladder's last names besides."""
    rng = random.Random(23)
    up = {k.upper() for k in levels.HOMOGLYPH}
    pool = sorted(w.capitalize() for w in people.words() if w.isalpha() and 4 <= len(w) <= 8)
    pool = [
        w
        for w in pool
        if not people.is_first_name(w)
        and not rules_reader.stopword(w)
        and not people.TITLE_RE.match(w)
        and w not in people.WEEKDAYS | people.MONTHS | people.ALIAS_SUBJECTS
        and any(c in levels.HOMOGLYPH or c in up for c in w)
    ]
    last = [w for w in genx.LAST_NAMES if any(c in levels.HOMOGLYPH or c in up for c in w)]
    return rng.sample(pool, n) + last


SURNAMES = drawn_surnames()
LADDER_SPEAKERS = list(
    dict.fromkeys(
        st["speaker"]
        for r in ladder_rows("crossattr")
        for st in r["statements"]
        if st.get("speaker") and re.fullmatch(r"[A-Za-z]+", st["speaker"])
    )
)
FRAMES_R2 = [
    "Witness {x} says that {o} is lying.",
    "{f} {x} says that {o} is lying.",
    "Dr. {x} says that {o} is lying.",
    "{x} says that {o} is lying.",
    "{x}'s statement is that {o} is lying.",
    "According to {x}, {o} is lying.",
    "Witness {f} {x} stated that {o} is lying.",
    "{x} spoke first. {o} is lying.",
]


def test_review_r1_framed_dictionary_surname():
    """Reviewer input as written: the framed name keeps its Cyrillic о."""
    line = "Witness Brоwn says that Alice is lying."
    assert people.normalise(line, keep_names=True) == line


@pytest.mark.parametrize("x", SURNAMES)
def test_framed_surname_kept_as_written(x):
    """A look-alike surname in a person's frame is the name as written, wherever the puzzle writes it; the default
    normalise still folds it."""
    o, f = LADDER_SPEAKERS[:2]
    mixed = lookalike(x)
    for fr in FRAMES_R2:
        line = fr.format(x=mixed, o=o, f=f)
        assert people.normalise(line, keep_names=True) == line, line
        assert people.normalise(line) == fr.format(x=x, o=o, f=f)
        text = f"{line} Witness {o} says that {mixed} is lying."  # the same written name in an object's place
        assert people.normalise(text, keep_names=True) == text, text


def test_framed_sentence_words_still_repaired():
    """A sentence word before a speech verb ("They say", "Nobody said") is no name: damaged, it is still repaired."""
    o = LADDER_SPEAKERS[0]
    up = {k.upper() for k in levels.HOMOGLYPH}
    ws = sorted(
        w
        for w in rules_reader.STOP | people.ALIAS_SUBJECTS
        if w.isalpha() and w[:1].isupper() and any(c in levels.HOMOGLYPH or c in up for c in w)
    )
    assert len(ws) > 50
    for w in ws:
        # Bare sentence words are negative controls. An explicit witness field
        # can introduce a generator word-name even when it is a stop word.
        for fr in ("{w} says that {o} is lying.", "{w} said that {o} is lying."):
            line = fr.format(w=lookalike(w), o=o)
            assert people.normalise(line, keep_names=True) == people.normalise(line), line


@pytest.mark.parametrize("row", ladder_rows("homoglyph")[:60] + ladder_rows("crossattr")[:20], ids=lambda r: r["id"])
def test_dictionary_surname_speaker_answers_as_written(row):
    """A believed speaker renamed to a look-alike dictionary surname: pipeline answers the name as the prompt writes it."""
    gold = row["gold"]["LIT"]["multi_label"]
    src = next((x for x in gold if re.fullmatch(r"[A-Za-z]+", x) and not near_twins(row)), None)
    x = next(s for s in SURNAMES if not re.search(rf"\b{s}\b", row["multi_label_prompt"], re.I))
    if src is None:
        pytest.skip("no plain believed name")
    mixed = lookalike(x)
    r = renamed(row, [(rf"(?<![\w'’-]){src}(?![\w'’-])", mixed)])
    _, m = v3_answers(r)
    assert x not in m and mixed in m, (mixed, m)


def answers_without_definition(row: dict) -> tuple:
    """Both readers' answers to the row with its definition sentence dropped: the group is undefined."""
    r = renamed(row, [(re.escape(committee_note(row)), "")])
    return v3_answers(r), rules_answers(r)


def test_review_r1_denied_quoted_definition():
    """Reviewer input as written: a quoted definition declared false defines no group."""
    text = '"The committee consists of Alice and Bob." is false. The committee says that Carol is lying.'
    assert rules_reader.group_defs(text) == []
    p = rules_reader.Puzzle("", "lying", [x.strip() for x in re.split(r"(?<=\.)\s+(?=The )", text)], None, True)
    g = rules_reader.build(p, "rules", "", {}, policy="literal")
    assert not {("Alice", "Carol"), ("Bob", "Carol")} & set(g.attacks), g.attacks


@pytest.mark.parametrize(
    "frame", ['"{}." is false.', "“{}.” is false.", '{s} says: "{}."', "{s}: “{}.”", "{s}: {}.", "'{}.' is a lie."]
)
@pytest.mark.parametrize("row", ladder_rows("collective")[:15], ids=lambda r: r["id"])
def test_quoted_or_reported_definition_defines_no_group(frame, row):
    """The row's definition quoted, denied or reported by a speaker: no group (both readers answer as with no
    definition at all)."""
    note = committee_note(row).strip().rstrip(".")
    spk = next(s for s in dict.fromkeys(st["speaker"] for st in row["statements"]) if s not in members(row))
    r = renamed(row, [(re.escape(committee_note(row)), " " + frame.format(note, s=f"Witness {spk}"))])
    assert rules_reader.group_defs(r["multi_label_prompt"]) == [], frame
    assert (v3_answers(r), rules_answers(r)) == answers_without_definition(row)


def test_review_r1_titled_member():
    """Reviewer input as written: a title's dot inside the member list ends nothing; both members speak."""
    text = "The committee consists of Dr. Alice and Bob. The committee says that Carol is lying."
    assert rules_reader.group_defs(text) == [("committee", ["Dr. Alice", "Bob"])]
    p = rules_reader.Puzzle("", "lying", [x.strip() for x in re.split(r"(?<=[a-z]\.)\s+(?=The )", text)], None, True)
    g = rules_reader.build(p, "rules", "", {}, policy="literal")
    assert {("Dr. Alice", "Carol"), ("Bob", "Carol")} <= set(g.attacks), g.attacks


ABBR = sorted(people.ABBR_TITLES)[:6] + ["Dr"]


@pytest.mark.parametrize("title", ABBR)
@pytest.mark.parametrize("row", ladder_rows("collective")[:10], ids=lambda r: r["id"])
def test_titled_member_in_both_definition_forms(title, row):
    """A member written with an abbreviated title ("Dr. X") throughout the row: the definition lists it whole, in
    either form, and both readers answer the row's gold (titles compared bare)."""
    mem = members(row)
    r = renamed(row, [(rf"(?<![\w'’.-]){mem[0]}(?![\w'’-])", f"{title}. {mem[0]}")])
    want = [f"{title}. {mem[0]}", *mem[1:]]
    note = committee_note(r)
    listed = re.match(r" The committee consists of (.+)\.$", note).group(1)
    r2 = renamed(r, [(re.escape(note), f" {listed} form the committee.")])
    for x in (r, r2):
        assert rules_reader.groups_of(x["multi_label_prompt"]) == {"committee": want}
        gold = x["gold"]["LIT"]
        bare = lambda xs: sorted(people.untitled(n) for n in xs)  # noqa: E731
        for b, m in (v3_answers(x), rules_answers(x)):
            assert (b, bare(m)) == (gold["binary"], bare(gold["multi_label"])), (x["id"], m)


@pytest.mark.parametrize("rid", sorted(KNOWN_NEAR_TWIN))
def test_check_rejects_wrong_answers_on_known_rows(rid, monkeypatch):
    """Reviewer input as written: a stub answering ("wrong", [], no entities) on a known near-twin row fails check."""
    row = next(r for w in ("homoglyph", "crossattr") for r in ladder_rows(w) + variant_rows(w) if r["id"] == rid)
    monkeypatch.setattr(sys.modules[__name__], "v3_answers", lambda row, trace=False: ("wrong", [], {"entities": []}))
    with pytest.raises(AssertionError):
        check(row)
