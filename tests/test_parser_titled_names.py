"""Parser fixes for wrapped lines, titled names and word-like names. One minimal case per bug, gold from our own
lines. Run from the repository root."""

import ast
import os
import re

import pytest
from paths import FIX  # noqa: E402

from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are {P}. Now consider the\nfollowing facts:\n\n"
)
MULTI = "\n\nFinal question: which witnesses can be believed?\n"
BIN = "\n\nFinal question: can we believe that {c}?\n"


class Rules:
    """A scorer that reads a rewritten line by part's rules: the first name speaks; an attack when the rule's own
    word is said of another name ("literal")."""

    gold_labels = False

    def score(self, P, line, ments, ctx=None):
        t, names = rules_reader.slot(line, set(), frozenset())
        got = rules_reader.read_rules(t, P, "literal")
        ph = list(dict.fromkeys(n for _, _, n in ments))
        spk = dict.fromkeys(ph, 0.0)
        pair = {}
        idx = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if got:
            s, kind, tgt, _ = got
            who = names[idx.index(s)] if s in idx and idx.index(s) < len(names) else ph[0]
            spk[who] = 1.0
            if kind == "attack" and tgt in idx and idx.index(tgt) < len(names):
                pair[(who, names[idx.index(tgt)])] = {x: float(x == "PRED") for x in pipeline.LABELS}
        return spk, pair


KW = {
    "coref": "rules",
    "ph_mode": "names",
    "repair": False,
    "mav": None,
    "spk_min": 0.0,
    "fuzzy": True,
    "thr": 0.5,
    "multi_spk": None,
    "roster": "out",
    "guard": True,
    "identity_on": False,
    "band": None,
}


def v3_answer(prompt, multi):
    return pipeline.read(prompt, Rules(), "LIT", multi=multi, **KW)[0]


def part_answer(prompt, multi):
    return rules_reader.answer(prompt, "rules", "none", policy="literal", multi=multi)[0]


def wrap(text, width):
    """The organisers' prose wrap: lines of at most `width` columns, broken at word boundaries."""
    out, cur = [], ""
    for w in text.split(" "):
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    out.append(cur)
    return "\n".join(out)


CHAIN = [  # a chain into the claimer: Quill -> Rune -> Wren -> Okafor (who states the claim)
    "Witness A. L. Quill says that Capt. Rune A is a fraudster",
    "Witness Capt. Rune A says that Sgt. Wren B is a fraudster",
    "Witness Sgt. Wren B says that Rev. Okafor C is a fraudster",
    "Witness Rev. Okafor C says that the car was serviced",
]
WORDS = [  # word-like names; Will -> Hope -> Said (the claimer); Claim <-> Witness (a cycle); Truth -> Liar
    "Witness Will says that Hope is a liar",
    "Witness Hope says that Said is a liar",
    "Witness Said says that the car was serviced",
    "Witness Claim says that Witness is a liar",
    "Witness Witness says that Claim is a liar",
    "Witness Truth says that Liar is a liar",
    "Witness Liar says that the door is locked",
]


@pytest.fixture
def framed():
    """part.FRAMED as a puzzle with a person named Witness frames it, restored afterwards."""
    old = set(rules_reader.FRAMED)
    rules_reader.FRAMED.clear()
    yield rules_reader.FRAMED
    rules_reader.FRAMED.clear()
    rules_reader.FRAMED.update(old)


@pytest.fixture
def qjoin(monkeypatch):
    """PART_Q_JOIN=1: the wrapped-line join rule (part.Q_JOIN), off by default."""
    monkeypatch.setattr(rules_reader, "Q_JOIN", True)


# ---- Q1: a wrapped statement row joins the statement before it -------------------------------------------------------


def test_q1_rows_that_open_no_statement_join_the_row_before(qjoin):
    rows = [
        "Witness Merrin says that Amari is a snake-oil",
        "salesman",
        "Witness Miles says that the defendant entered the",
        "building",
        "Witness Aubree says that Eviana is a snake-oil",
        "salesman.",
        "Witness Nolan says that Elle is not to be",
        "believed",
        "Witness Annabell says that",
        "Carl is a fraudster",
    ]
    assert rules_reader.join_wrapped(rows) == [
        "Witness Merrin says that Amari is a snake-oil salesman",
        "Witness Miles says that the defendant entered the building",
        "Witness Aubree says that Eviana is a snake-oil salesman.",
        "Witness Nolan says that Elle is not to be believed",
        "Witness Annabell says that Carl is a fraudster",
    ]


def test_q1_rows_that_open_a_statement_stay_apart(qjoin):
    rows = [
        "Witness Bo says that Cy is a liar",
        "The witnesses are A, B and C",
        "According to Bo, Cy lied",
        "Bo: Cy is a liar",
        "Witness Dee testifies that Bo is honest",
    ]
    assert rules_reader.join_wrapped(rows) == rows


@pytest.mark.parametrize("width", [48, 50, 52])
def test_q1_a_wrapped_puzzle_answers_like_the_unwrapped_one(qjoin, width):
    lines = ["Witness Veda says that the evidence is admissible", *CHAIN]
    plain = HEAD.format(P="a fraudster") + "\n".join(lines) + BIN.format(c="the car was serviced")
    wrapped = (
        HEAD.format(P="a fraudster") + "\n".join(wrap(x, width) for x in lines) + BIN.format(c="the car was serviced")
    )
    assert any("\n" in wrap(x, width) for x in lines)
    assert (part_answer(plain, False), part_answer(plain, True)) == ("no", ["A. L. Quill", "Sgt. Wren B", "Veda"])
    assert (part_answer(wrapped, False), part_answer(wrapped, True)) == ("no", ["A. L. Quill", "Sgt. Wren B", "Veda"])
    assert v3_answer(wrapped, False) == "no"
    assert sorted(map(people.untitled, v3_answer(wrapped, True))) == sorted(
        map(people.untitled, ["A. L. Quill", "Sgt. Wren B", "Veda"])
    )


def test_q1_a_row_v3_prepare_leaves_apart_is_joined_by_part_parse(qjoin):
    prompt = (
        HEAD.format(P="not to be believed") + "Witness Bo says that Cy is not to be\nbelieved\n"
        "Witness Cy says that the door is locked" + BIN.format(c="the door is locked")
    )
    assert rules_reader.parse(prompt).lines == [
        "Witness Bo says that Cy is not to be believed",
        "Witness Cy says that the door is locked",
    ]
    assert v3_answer(prompt, False) == "no"


# ---- Q2: a break inside a word is glued ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "prev, row, want",
    [
        ("Witness Annab", "ell says that Carl is a fraudster", "Witness Annabell says that Carl is a fraudster"),
        ("Witness Aubree says t", "hat Eviana is a fraudster", "Witness Aubree says that Eviana is a fraudster"),
        ("Witness Elina says that Jayden is a fr", "audster", "Witness Elina says that Jayden is a fraudster"),
        ("Witness Jayden says that the fingerpr", "int matches", "Witness Jayden says that the fingerprint matches"),
        ("Witness Skya says that Aubr", "ee is a fraudster", "Witness Skya says that Aubree is a fraudster"),
        ("Witness X says that E", "viana is a fraudster", "Witness X says that Eviana is a fraudster"),
        ("Witness Alli", "son is untruthful", "Witness Allison is untruthful"),
        (
            "Witness Rhett says that Jayden is a snake",
            "-oil salesman",
            "Witness Rhett says that Jayden is a snake-oil salesman",
        ),
        ("Witness Lay", "ne says that Bo is a fraudster", "Witness Layne says that Bo is a fraudster"),
    ],
)
def test_q2_a_break_inside_a_word_is_glued(qjoin, prev, row, want):
    assert rules_reader.join_wrapped([prev, row]) == [want]


@pytest.mark.parametrize(
    "prev, row",
    [
        ("Witness Bo says that Carl is a", "fraudster"),
        ("Witness Bo says that Will", "is a fraudster"),  # "Willis" would be a name too: the row opens the predicate
        ("Witness Bo says that Lou", "is unreliable"),
        ("Witness Bo says that the letter was brought in", "to court"),
        ("Witness Bo says that Anna", "a witness, was late"),
    ],
)
def test_q2_a_break_at_a_word_boundary_takes_a_space(qjoin, prev, row):
    assert rules_reader.join_wrapped([prev, row]) == [prev + " " + row]


def test_q2_v3_prepare_glues_a_name_broken_in_two(qjoin):
    text = pipeline.prepare(HEAD.format(P="a fraudster") + "Witness Annab\nell says that Carl is a fraudster" + MULTI)
    assert "Witness Annabell says that Carl is a fraudster" in text
    text = pipeline.prepare(HEAD.format(P="a fraudster") + "Witness Bo says that E\nviana is a fraudster" + MULTI)
    assert "Witness Bo says that Eviana is a fraudster" in text


def test_q2_a_puzzle_broken_mid_word_answers_like_the_whole_one(qjoin):
    lines = ["Witness Veda says that the evidence is admissible", *CHAIN]
    plain = HEAD.format(P="a fraudster") + "\n".join(lines) + MULTI
    broken = HEAD.format(P="a fraudster") + "\n".join(x[:19] + "\n" + x[19:] for x in lines) + MULTI
    assert part_answer(plain, True) == ["A. L. Quill", "Sgt. Wren B", "Veda"]
    assert part_answer(broken, True) == ["A. L. Quill", "Sgt. Wren B", "Veda"]
    assert sorted(map(people.untitled, v3_answer(broken, True))) == sorted(
        map(people.untitled, ["A. L. Quill", "Sgt. Wren B", "Veda"])
    )


# ---- Q3: dotted initials and abbreviated titles stay in one name (rules_reader.py) -------------------------------------


def test_q3_initials_and_abbreviated_titles_are_one_name():
    t, names = rules_reader.slot("Witness A. L. Quill says that Capt. Rune A is a fraudster", set(), frozenset())
    assert (t, names) == ("Witness A says that B is a fraudster", ["A. L. Quill", "Capt. Rune A"])
    assert rules_reader.read_rules(t, "a fraudster", "literal") == ("A", "attack", "B", "B is a fraudster")
    assert rules_reader.slot("rejected by X. Witness H says that Bo lied", set(), frozenset())[1] == [
        "X",
        "H",
        "Bo",
    ]  # two
    # sentences: an initial does not reach over the role word
    assert rules_reader.split_testimony(
        "Sgt. Wren B says that Bo is a liar. Capt. Rune A says that Cy is a con artist"
    ) == ["Sgt. Wren B says that Bo is a liar", "Capt. Rune A says that Cy is a con artist"]


def test_q3_titled_names_are_answered_as_written():
    lines = [*CHAIN, "Witness Veda says that the evidence is admissible"]
    multi = HEAD.format(P="a fraudster") + "\n".join(lines) + MULTI
    assert part_answer(multi, True) == ["A. L. Quill", "Sgt. Wren B", "Veda"]
    assert sorted(map(people.untitled, v3_answer(multi, True))) == sorted(
        map(people.untitled, ["A. L. Quill", "Sgt. Wren B", "Veda"])
    )
    binary = HEAD.format(P="a fraudster") + "\n".join(lines) + BIN.format(c="the car was serviced")
    assert (v3_answer(binary, False), part_answer(binary, False)) == ("no", "no")  # the claimer is attacked


# ---- Q4: answers spell names as the prompt does -------------------------------------------------------------------

TITLED = [
    "Judge Holly says that Mara is not truthful.",
    "Mara says that the bus was late that morning.",
    "Officer Ray says that the bus was early.",
]
TITLED_PZ = HEAD.format(P="not truthful") + "\n".join(TITLED) + MULTI


def test_q4_answer_names_keep_the_titles_the_prompt_writes(monkeypatch):
    monkeypatch.setattr(people, "BARE_ANSWERS", False)
    ppl = people.People(TITLED, [], frozenset())
    assert ppl.answer_name(ppl.find("Judge Holly")) == "Judge Holly"
    assert ppl.answer_name(ppl.find("Officer Ray")) == "Officer Ray"
    assert ppl.answer_name(ppl.find("Mara")) == "Mara"
    assert people.untitled("Judge Holly") == "Holly"  # the bare form stays a function (cmp_bare, the switch)


def test_q4_the_bare_forms_are_a_switch(monkeypatch):
    monkeypatch.setattr(people, "BARE_ANSWERS", True)
    ppl = people.People(TITLED, [], frozenset())
    assert ppl.answer_name(ppl.find("Judge Holly")) == "Holly"


def test_q4_v3_answers_titled_names_as_written(monkeypatch):
    monkeypatch.setattr(people, "BARE_ANSWERS", False)
    assert sorted(pipeline.read(TITLED_PZ, Rules(), "LIT", multi=True, **KW)[0]) == ["Judge Holly", "Officer Ray"]


# ---- Q5: a title word the title list does not know, after the role word ------------------------------------------


def test_q5_the_word_after_the_role_word_is_the_name_slot():
    assert [t for _, _, t in people.runs("Witness Coach Dylan A says that Commissioner Rex C is a traitor")] == [
        "Coach Dylan A",
        "Commissioner Rex C",
    ]
    assert [t for _, _, t in people.runs("Witness Beckham Maxine stated that Saffron Stella was dishonest.")] == [
        "Beckham Maxine",
        "Saffron Stella",
    ]
    assert [t for _, _, t in people.runs("Witness Genesis Joseph pointed to Zuna Ian's maps.")] == [
        "Genesis Joseph",
        "Zuna Ian",
    ]
    assert [t for _, _, t in people.runs("Claims made regarding Bo were checked")] == ["Claims", "Bo"]
    assert [t for _, _, t in people.runs("Forget Sabel said so")] == ["Sabel"]
    assert [t for _, _, t in people.runs("According to Kofi Annan, Bo lied")] == ["Kofi Annan", "Bo"]


def test_q5_two_people_with_unlisted_titles_are_two_people():
    lines = [
        "Witness Coach Dylan A says that Commissioner Rex C is a traitor",
        "Witness Commissioner Rex C says that Coach Dylan A is a traitor",
    ]
    ppl = people.People(lines, [], frozenset())
    assert sorted(e.canon for e in ppl.ents) == ["Coach Dylan A", "Commissioner Rex C"]
    assert v3_answer(HEAD.format(P="a traitor") + "\n".join(lines) + MULTI, True) == []  # they defeat each other


# ---- Q6: the role word is no part of a name (rules_reader.py) -------------------------------------------------------------


def test_q6_the_role_word_that_opens_a_line_is_no_part_of_the_name(framed):
    rules_reader.FRAMED.update(rules_reader.framed_stopwords(["Witness Witness says that Jade is a double agent"]))
    assert rules_reader.FRAMED == {"Witness"}
    assert rules_reader.slot("Witness Doubt says that the evidence is admissible", set(), frozenset()) == (
        "Witness A says that the evidence is admissible",
        ["Doubt"],
    )
    assert rules_reader.slot("Witness Witness says that Jade is a double agent", set(), frozenset()) == (
        "Witness A says that B is a double agent",
        ["Witness", "Jade"],
    )
    assert rules_reader.speaker_of("Witness Honest says that Witness is a double agent", frozenset()) == "Honest"


def test_q6_rules_answer_a_puzzle_with_word_like_names():
    multi = HEAD.format(P="a liar") + "\n".join(WORDS) + MULTI
    assert part_answer(multi, True) == ["Said", "Truth", "Will"]
    assert (
        part_answer(HEAD.format(P="a liar") + "\n".join(WORDS) + BIN.format(c="the car was serviced"), False) == "yes"
    )
    assert part_answer(HEAD.format(P="a liar") + "\n".join(WORDS) + BIN.format(c="the door is locked"), False) == "no"


# ---- Q7: a person named Witness is found (people.py) ---------------------------------------------------------------


def test_q7_a_person_named_witness_is_a_person(framed):
    rules_reader.FRAMED.update(rules_reader.framed_stopwords(WORDS))
    assert [t for _, _, t in people.runs("Witness Witness says that Claim is a liar")] == ["Witness", "Claim"]
    assert [t for _, _, t in people.runs("Witness Claim says that Witness is a liar")] == ["Claim", "Witness"]
    assert [t for _, _, t in people.runs("Witness stated that Bo lied")] == ["Bo"]  # the role word alone: no name
    ppl = people.People(WORDS, [], frozenset())
    assert ppl.find("Witness") is not None and ppl.name(ppl.find("Witness")) == "Witness"
    assert [(a, b, ppl.name(e)) for a, b, e in ppl.mentions("Witness Witness says that Claim is a liar")] == [
        (8, 15, "Witness"),
        (26, 31, "Claim"),
    ]  # the role word is no mention of the person named Witness
    assert [ppl.name(e) for _, _, e in ppl.mentions("Witness Claim says that Witness is a liar")] == [
        "Claim",
        "Witness",
    ]
    assert [ppl.name(e) for _, _, e in ppl.mentions("Witness Will says that Hope is a liar")] == ["Will", "Hope"]


# ---- Q8: a word-like name one edit from a function word is no garbled sentence word -----------------------------


def test_q8_a_dictionary_word_in_a_name_slot_is_a_name():
    assert [t for _, _, t in people.runs("Witness Claim says that Justice is a fraudster")] == ["Claim", "Justice"]
    assert [t for _, _, t in people.runs("Witness Bo says that Claim is a fraudster")] == ["Bo", "Claim"]
    assert [t for _, _, t in people.runs("Taht said Bo lied")] == ["Bo"]  # a garbled "that" is still no name
    assert [t for _, _, t in people.runs("It is hardly as if the State presented any evidence")] == []  # a common
    # noun outside a name slot


def test_q8_v3_answers_a_puzzle_with_word_like_names(framed):
    rules_reader.FRAMED.update(rules_reader.framed_stopwords(WORDS))
    assert sorted(v3_answer(HEAD.format(P="a liar") + "\n".join(WORDS) + MULTI, True)) == ["Said", "Truth", "Will"]
    assert v3_answer(HEAD.format(P="a liar") + "\n".join(WORDS) + BIN.format(c="the door is locked"), False) == "no"


# ---- Q9: a lower-case row that holds a speech frame mid-row opens a statement of its own --------------------------


def test_q9_a_row_with_a_name_before_gave_testimony_opens_a_statement(qjoin):
    rows = [
        "Hunter testified under oath that Kyrah is dishonest",
        "in open court, Collins gave  testimony that the coffee machine broke",
        "she stated that no weight should be given",
        "to Braelyn's evidence.",
    ]
    assert rules_reader.join_wrapped(rows) == [
        "Hunter testified under oath that Kyrah is dishonest",
        "in open court, Collins gave  testimony that the coffee machine broke",
        "she stated that no weight should be given to Braelyn's evidence.",
    ]


def test_q9_a_complete_clause_does_not_absorb_an_adjunct_row(qjoin):
    rows = [
        "Hunter testified under oath that Kyrah is dishonest",
        "in open court",
        "Witness Kyrah says that Hunter is a liar",
    ]
    assert rules_reader.join_wrapped(rows) == rows


def test_q9_v3_keeps_the_speaker_of_a_row_with_its_own_testimony_frame(qjoin):
    lines = [
        "Witness Hunter says that Kyrah is a liar",
        "in open court, Collins gave testimony that the machine broke",
        "Witness Kyrah says that Collins is a liar",
    ]
    plain = HEAD.format(P="a liar") + "\n".join(lines) + MULTI
    assert len(rules_reader.parse(plain).lines) == 3  # the testimony-frame row is no continuation of the row before
    assert sorted(v3_answer(plain, True)) == ["Collins", "Hunter"]


# Row groups by case. 1-3: a statement cut across rows that the join rule must continue (1: a lower-case accented name
# on the second row; 2: a name that is also a prefix of another witness's name; 3: a predicate cut inside "not to be
# believed"). 4-5: a complete statement followed by an attribution row that stays separate. 6: a role word that speaks.
# 7: a lower-case name and a word-like name ("Claim") after the role word.
CASE_ROWS = {
    "1": ["Witness Bo says that", "élodie is a liar"],
    "2": [
        "Witness Bo says that Will",
        "is a liar",
        "Witness Will says that the door is locked",
        "Witness Willis says that the window is open",
    ],
    "3": ["Witness Bo says that Cy is not to be", "believed by anyone", "Witness Cy says that the door is locked"],
    "4": ["Witness Bo says that Cy is a liar", "the door was locked, according to Dee"],
    "5": ["Witness Bo says that Cy is a liar", "in open court, Collins gave sworn testimony that the machine broke"],
    "6": ["Witness says that Bo is a liar"],
    "7": ["Witness ashby says that Claim is a liar"],
}


@pytest.mark.parametrize("case", ["1", "2", "3"])
def test_fix_round_incomplete_statement_continues(qjoin, case):
    rows = CASE_ROWS[case]
    want = [rows[0] + " " + rows[1], *rows[2:]]
    assert rules_reader.join_wrapped(rows) == want
    prompt = HEAD.format(P=WORDS[0].split(" is ")[-1]) + "\n".join(rows) + MULTI
    assert "\n".join(want) in pipeline.prepare(prompt)
    assert rules_reader.parse(prompt).lines == want


@pytest.mark.parametrize("case", ["4", "5"])
def test_fix_round_complete_attribution_stays_separate(qjoin, case):
    rows = CASE_ROWS[case]
    assert rules_reader.join_wrapped(rows) == rows
    prompt = HEAD.format(P=WORDS[0].split(" is ")[-1]) + "\n".join(rows) + MULTI
    assert "\n".join(rows) in pipeline.prepare(prompt)
    assert [x.casefold() for x in rules_reader.parse(prompt).lines] == [x.casefold() for x in rows]


def test_fix_round_established_role_word_can_speak(framed):
    row = CASE_ROWS["6"][0]
    names = [row.split()[0], row.split()[3]]
    rules_reader.FRAMED.add(names[0])
    template, got = rules_reader.slot(row, set(names), frozenset())
    assert got == names
    assert template == row.replace(names[0], chr(65), 1).replace(names[1], chr(66), 1)


def test_fix_round_role_before_lowercase_known_name_is_no_mention():
    row = CASE_ROWS["7"][0]
    names = [row.split()[1].capitalize(), row.split()[4]]
    ppl = people.People(WORDS, [[row.split()[0], *names]], frozenset())
    assert [ppl.name(e) for _, _, e in ppl.mentions(row)] == [ppl.name(ppl.find(n)) for n in names]


def test_fix_round_predicate_boundary_preserves_answers(qjoin):
    rows = CASE_ROWS["2"]
    attack = rows[1].split(" ", 1)[1]
    prompt = HEAD.format(P=attack) + "\n".join(rows) + MULTI
    expected = sorted([rows[0].split()[1], rows[-1].split()[1]])
    assert part_answer(prompt, True) == expected
    assert sorted(v3_answer(prompt, True)) == expected


def test_fix_round_extended_predicate_preserves_binary_answer(qjoin):
    rows = CASE_ROWS["3"]
    attack = rows[0].split(" is ", 1)[1] + " " + rows[1]
    claim = rows[-1].split(" says that ", 1)[1]
    prompt = HEAD.format(P=attack) + "\n".join(rows) + BIN.format(c=claim)
    assert part_answer(prompt, False) == "no"
    assert v3_answer(prompt, False) == "no"


def test_fix_round_every_extended_predicate_word_boundary(qjoin):
    rows = CASE_ROWS["3"]
    whole = rows[0] + " " + rows[1]
    prefix, predicate = whole.split(" is ", 1)
    words = predicate.split()
    for cut in range(len(words)):
        left = prefix + " is" + (" " + " ".join(words[:cut]) if cut else "")
        right = " ".join(words[cut:])
        assert rules_reader.join_wrapped([left, right, *rows[2:]]) == [whole, *rows[2:]], cut


@pytest.mark.parametrize("source", ["1", "7"])
def test_fix_round_role_exclusion_accepts_unicode_and_lowercase_names(source):
    row = CASE_ROWS["7"][0]
    name = CASE_ROWS[source][-1].split()[0] if source == "1" else row.split()[1]
    row = row.replace(row.split()[1], name, 1)
    names = [name.capitalize(), row.split()[4]]
    ppl = people.People(WORDS, [[row.split()[0], *names]], frozenset())
    assert [ppl.name(e) for _, _, e in ppl.mentions(row)] == [ppl.name(ppl.find(n)) for n in names]


TRAIN_BOUNDARIES = [
    ("Witness Isha say", "s that Amity is a fraudster", "Witness Isha says that Amity is a fraudster"),
    ("Witness Annabell", "e says that Isha is a fraudster", "Witness Annabelle says that Isha is a fraudster"),
    ("Witness Charlotte s", "ays that Holden is a fraudster", "Witness Charlotte says that Holden is a fraudster"),
    ("Witness Eli sa", "ys that Harper is a fraudster", "Witness Eli says that Harper is a fraudster"),
    ("Witness In", "ez says that Caleb is a fraudster", "Witness Inez says that Caleb is a fraudster"),
    ("Witness Al", "aina says that Owen is a fraudster", "Witness Alaina says that Owen is a fraudster"),
]


@pytest.mark.parametrize("left, right, whole", TRAIN_BOUNDARIES)
def test_fix_round_incomplete_frame_fragments_keep_joining(qjoin, left, right, whole):
    assert rules_reader.join_wrapped([left, right]) == [whole]


TRAIN_INTERACTIONS = [
    ("Witness Kenna says that Ramiro is a slee", "per agent", ["Witness Kenna says that Ramiro is a sleeper agent"]),
    ("Witness Kieran says that Yara is a slee", "per agent", ["Witness Kieran says that Yara is a sleeper agent"]),
    (
        "Witness Serenity says that Summer is a slee",
        "per agent",
        ["Witness Serenity says that Summer is a sleeper agent"],
    ),
    (
        "Witness Christian says that the susp",
        "ect knew the schedule",
        ["Witness Christian says that the suspect knew the schedule"],
    ),
]


@pytest.mark.parametrize("left, right, expected", TRAIN_INTERACTIONS)
def test_fix_round_existing_name_and_attribution_fragments(qjoin, left, right, expected):
    assert rules_reader.join_wrapped([left, right]) == expected


@pytest.mark.parametrize(
    "module, case",
    [
        ("test_parser_merged_cases", "test_rule_after_the_testimony"),
        ("test_parser_cells", "test_b322_a_stray_closing_quote_opens_nothing"),
    ],
)
def test_fix_round_preserves_existing_document_boundaries(module, case):
    import importlib

    getattr(importlib.import_module(module), case)()


EXISTING_FRAME_BOUNDARIES = [
    (
        "ON THE STAND, MILLIE COLLINS ALLEGED THAT RINA JORJA IS INCONSISTENT",
        "as noted in the transcript, Monroe Wyatt maintained that Alia Leoni is inconsistent",
    ),
    (
        "In a sworn deposition, Adrian affirmed that Ezra is deceitful",
        "as noted in the transcript, Ariana maintained that the train arrived late",
    ),
    (
        "On the stand, Lynx alleged that Melina is dishonest",
        "to the assembled court, Nathan asserted that the kettle boiled over",
    ),
    (
        'Mr. Lañdry said, "What D’Joseph stated is false.",',
        "to the judge, Greer maintained that the streetlights flickered at midnight",
    ),
    (
        'She maintained, "The opposite of Earnest\'s testimony is true.",',
        "during the trial, Charlie testified that Skye is an unreliable witness",
    ),
    (
        "MAX GAE EVIDENCE THAT NOLAN IS INCONSISTENT",
        "in a sworn statement, Anilingus Andrew expressed skepticism about Sariyah's assertions, labelinng them 'dubious'",
    ),
    (
        "Kenna stated on record that Emory is not trustworthy",
        "during the trial, it was stated by Juliet that Zadie is a liar",
    ),
    (
        "Sorrel Abigail swore that Brielle Theo is known to fabricate",
        "the asserrtions made by Sienna Mason were disputed by Kyla Mary as lacking credibility",
    ),
    (
        "According to Elsie Liam, the litigant made the phone call",
        "during the trial, it was stated by Layne Lorelei that the driver was not wearing sunglasses",
    ),
    (
        "She swore that Adalyn Kiera is known to fabricate",
        "a financial interest in the defendant's acquitttal was attributed to Grace Riley by Gracie Kelsey",
    ),
    (
        "The statement made by Kaliyah Kendra was that Janiyah Landon is known to fabricate",
        "in court, Ezra Gabriel declared that the driver was wearing a uniform",
    ),
    (
        "On February 10th, Jiggaboo testified that Alaina was prone to exaggeration",
        "in court, Hattie Callie declared that the driver was not wearing sunglasses",
    ),
    (
        "In open court, Alivia gave testimony that Zafira is a swindler",
        "aked to confirm, Indigo answered that the shop closed for lunch",
    ),
]


@pytest.mark.parametrize("left, right", EXISTING_FRAME_BOUNDARIES)
def test_fix_round_complete_frames_after_introductory_phrases(qjoin, left, right):
    assert rules_reader.join_wrapped([left, right]) == [left, right]


# ---- the join rule is a switch (PART_Q_JOIN) ------------------------------------------------------------------------


@pytest.fixture
def nojoin(monkeypatch):
    """PART_Q_JOIN unset: the join rule is off (the default)."""
    monkeypatch.setattr(rules_reader, "Q_JOIN", False)


@pytest.mark.skipif(os.environ.get("PART_Q_JOIN") == "1", reason="this run sets PART_Q_JOIN=1")
def test_q_join_is_off_by_default():
    assert "PART_Q_JOIN" not in os.environ and rules_reader.Q_JOIN is False


def test_q_join_off_keeps_rows_as_code_run2_reads_them(nojoin):
    rows = [
        "Witness Merrin says that Amari is a snake-oil",
        "salesman",
        "Witness Annab",
        "ell says that Carl is a",
        "fraudster",
    ]
    assert rules_reader.join_wrapped(rows) == rows
    prompt = HEAD.format(P="a fraudster") + "\n".join(rows) + BIN.format(c="Carl is a fraudster")
    lines = rules_reader.parse(prompt).lines
    assert len(lines) == len(rows)  # every row stays a line of its own: none is joined or glued
    assert not any(ln.lower().startswith("witness merrin says that amari is a snake-oil salesman") for ln in lines)
    assert not any("annabell" in ln.lower() for ln in lines)


def test_q_join_v3_prepare_joins_wrapped_rows_only_with_the_switch(nojoin, monkeypatch):
    text = HEAD.format(P="a fraudster") + "Witness Annab\nell says that Carl is a fraudster" + MULTI
    assert "Witness Annabell says that Carl is a fraudster" not in pipeline.prepare(text)
    monkeypatch.setattr(rules_reader, "Q_JOIN", True)
    assert "Witness Annabell says that Carl is a fraudster" in pipeline.prepare(text)


# ---- titled names, suffix attributions and word-like names in speaker slots ----

Q7_ROWS = {  # testimony rows by case: 1 suffix attribution, 2 opposite titles, 3 stopword name, 4 title-word name
    "1": ["Witness Bo says that Cy is a", "liar, according to Dee", "Witness Cy says that the door is locked"],
    "2": [
        "Witness Mr. Carson says that Bo is not truthful",
        "Witness Mrs. Carson says that the door is locked",
        "Witness Bo says that the window is open",
    ],
    "3": ["Witness Dr. Can says that Bo is not truthful", "Witness Bo says that the door is locked"],
    "4": ["Witness Major says that Bo is not truthful", "Witness Bo says that the door is locked"],
}
Q7_RULE = {"1": "a liar", "2": "not truthful", "3": "not truthful", "4": "not truthful"}

GEN_POOLS: dict[str, list[str]] = {}  # the family generator's name pools, read without running it
for _node in ast.parse((FIX / "runs/run2/q/gen.py").read_text()).body:
    if (
        isinstance(_node, ast.Assign)
        and len(_node.targets) == 1
        and isinstance(_node.targets[0], ast.Name)
        and isinstance(_node.value, ast.List)
        and _node.targets[0].id in ("TITLES", "FIRSTS", "SUR_T")
    ):
        GEN_POOLS[_node.targets[0].id] = [e.value for e in _node.value.elts if isinstance(e, ast.Constant)]

ATTRIBUTION_PHRASES: list[str] = []  # the attribution phrases of the ATTRIBUTION detector
for _a in re.findall(r"(?<=\(\?i:)([^)]+)(?=\))", rules_reader.ATTRIBUTION.pattern)[0].split("|"):
    _a = _a.replace(r"\s+", " ")
    _g = re.fullmatch(r"in the \(\?:(\w+)\|(\w+)\|(\w+)\) of", _a)
    ATTRIBUTION_PHRASES += [f"in the {w} of" for w in _g.groups()] if _g else [_a]


def _swap_names(rows, mapping):
    out = rows
    for old, new in mapping.items():
        out = [re.sub(rf"(?<![\w'’-]){re.escape(old)}(?![\w'’-])", new, ln) for ln in out]
    return out


def case_variants(key: str) -> list[list[str]]:
    """Two code-built variants per input: names, titles and attribution phrases substituted from the q
    family generator's pools and the parser's own lists; no wording, name or label is written by hand."""
    rows = Q7_ROWS[key]
    if key == "1":
        free = [f for f in GEN_POOLS["FIRSTS"] if not any(re.search(rf"\b{f}\b", ln) for ln in rows)]
        renamed = _swap_names(rows, {"Bo": free[0], "Cy": free[1], "Dee": free[2]})
        phrase = next(p for p in ATTRIBUTION_PHRASES if p not in rows[1])
        return [renamed, [rows[0], rows[1].replace("according to", phrase), rows[2]]]
    if key == "2":
        surs = [s for s in GEN_POOLS["SUR_T"] if not any(re.search(rf"\b{s}\b", ln) for ln in rows)]
        return [_swap_names(rows, {"Carson": surs[0]}), _swap_names(rows, {"Carson": surs[1], "Mrs.": "Ms."})]
    if key == "3":
        stop = sorted(
            w
            for w in rules_reader.STOP
            if w.istitle() and len(w) >= 4 and not any(re.search(rf"\b{w}\b", ln) for ln in rows)
        )
        dotted = [t for t in GEN_POOLS["TITLES"] if t.endswith(".") and t != "Dr."]
        return [_swap_names(rows, {"Can": stop[0]}), _swap_names(rows, {"Dr.": dotted[-1]})]
    titles = [
        t for t in GEN_POOLS["TITLES"] if not t.endswith(".") and not any(re.search(rf"\b{t}\b", ln) for ln in rows)
    ]
    return [_swap_names(rows, {"Major": titles[0]}), _swap_names(rows, {"Major": titles[1]})]


Q7_CASES = {
    key: [("review", Q7_ROWS[key]), *[(f"v{i}", rows) for i, rows in enumerate(case_variants(key))]] for key in Q7_ROWS
}


@pytest.mark.parametrize("rows", [r for _, r in Q7_CASES["1"]], ids=[t for t, _ in Q7_CASES["1"]])
def test_fix4_q7_1_the_suffix_attribution_row_joins_as_code_run2_reads_it(nojoin, rows):
    """With PART_Q_JOIN unset, pipeline.prepare joins the wrapped row to the statement before it as before, and no word of
    the text leaks into the answer."""
    prompt = HEAD.format(P=Q7_RULE["1"]) + "\n".join(rows) + MULTI
    assert " ".join(rows[:2]) in pipeline.prepare(prompt)
    assert v3_answer(prompt, True) == [rows[0].split()[1], rows[2].split()[1]]


def test_fix4_q7_1_the_frame_detector_change_is_behind_the_switch(nojoin, monkeypatch):
    row = Q7_ROWS["1"][1]
    assert pipeline.own_statement(row) is False  # the earlier detector alone: the row opens no statement of its own
    monkeypatch.setattr(rules_reader, "Q_JOIN", True)
    assert pipeline.own_statement(row) is True  # the join rule reads the suffix attribution as one


def test_fix4_q7_1_with_the_switch_the_suffix_row_stays_apart(qjoin):
    rows = Q7_ROWS["1"]
    prompt = HEAD.format(P=Q7_RULE["1"]) + "\n".join(rows) + MULTI
    assert "\n".join(rows[1:]) in pipeline.prepare(prompt)


@pytest.mark.parametrize("rows", [r for _, r in Q7_CASES["2"]], ids=[t for t, _ in Q7_CASES["2"]])
def test_fix4_q7_2_a_titled_name_is_one_surface_of_its_person(rows):
    """Two titled surfaces with one bare name and opposite gendered courtesy titles are two people,
    in either answer convention (the bare form is shared, so both spell the answer with titles)."""
    prompt = HEAD.format(P=Q7_RULE["2"]) + "\n".join(rows) + MULTI
    titled = sorted(" ".join(ln.split()[1:3]) for ln in rows[:2])
    assert part_answer(prompt, True) == titled
    assert v3_answer(prompt, True) == titled


@pytest.mark.parametrize("lines", [Q7_ROWS["2"], Q7_ROWS["2"][::-1]], ids=["forward", "reversed"])
def test_fix4_q7_2_the_two_surfaces_stay_two_whatever_the_merge_order(lines):
    ppl = people.People(lines, [], frozenset())
    owners = [ppl.find(f) for f in ("Mr. Carson", "Mrs. Carson")]
    assert None not in owners and owners[0] != owners[1]  # two people, whatever order the forms merge in


@pytest.mark.parametrize("rows", [r for _, r in Q7_CASES["3"]], ids=[t for t, _ in Q7_CASES["3"]])
def test_fix4_q7_3_a_stopword_name_after_a_dotted_title_is_a_name(rows):
    """A name that is also a common word stays a name when the text uses it as a speaker (a stopword
    word after a dotted title, in the frame's name slot)."""
    prompt = HEAD.format(P=Q7_RULE["3"]) + "\n".join(rows) + MULTI
    speaker = " ".join(rows[0].split()[1:3])
    assert [t for _, _, t in people.runs(rows[0])] == [speaker, "Bo"]
    assert part_answer(prompt, True) == [speaker]
    assert sorted(map(people.untitled, v3_answer(prompt, True))) == [people.untitled(speaker)]


@pytest.mark.parametrize("rows", [r for _, r in Q7_CASES["4"]], ids=[t for t, _ in Q7_CASES["4"]])
def test_fix4_q7_4_a_title_word_in_the_name_slot_is_a_name(rows):
    """A name that is also a title word stays a name when the text uses it as a speaker."""
    prompt = HEAD.format(P=Q7_RULE["4"]) + "\n".join(rows) + MULTI
    speaker = rows[0].split()[1]
    assert [t for _, _, t in people.runs(rows[0])] == [speaker, "Bo"]
    assert part_answer(prompt, True) == [speaker]
    assert sorted(map(people.untitled, v3_answer(prompt, True))) == [people.untitled(speaker)]
