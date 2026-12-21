"""Fixes for testimony headings, look-alike and full-width names, and holes in the name check, end to
end through pipeline eval (oracle-pairs, LIT, the submitted runs' switches, strict surface) with the harness of
test_names_adversarial.
Expected answers: the policy's identity solved by rules_reader.grounded over the written statements."""

import pytest
import test_names_adversarial as adv  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    rules_reader,  # noqa: E402
)

P = adv.P


def says(a, b, text=None):
    return (
        a,
        b,
        text or (f"Witness {a} says that {b} is {P}" if b else f"Witness {a} says that the defendant is innocent"),
    )


def row(cid, stmts, same=None, head=None, extra=None):
    """adv.build with an optional own header and heading rows inserted at given positions (extra: {index: text})."""
    r = adv.build(cid, stmts, same or {})
    if head is not None or extra:
        lines = [t for _, _, t in stmts]
        for k in sorted(extra or {}, reverse=True):
            lines.insert(k, extra[k])
        r["multi_label_prompt"] = r["binary_prompt"] = (
            (head if head is not None else adv.HEAD) + "\n".join(lines) + adv.TAIL
        )
    return r


RULE = f"Every witness deserves belief unless believable testimony establishes that they are {P}."
ST3 = [says("Ann", "Bo"), says("Bo", "Cy"), says("Cy", None)]

ROWS = [
    # a second testimony heading in mid-testimony continues the testimony
    row(
        "m3-rule-between",
        ST3,
        head=f"The following is a reasoning puzzle. Consider the following facts:\n\nRule: {RULE}\n\n"
        "Witness statements:\n",
    ),
    row(
        "m3-mid-heading",
        ST3,
        head=f"The following is a reasoning puzzle. Consider the following facts:\n\nRule: {RULE}\n\n"
        "Witness statements:\n",
        extra={2: "Additional statements:"},
    ),
    row(
        "m3-heading-after-testimony",
        ST3,
        head=f"The following is a reasoning puzzle. {RULE} Testimony:\n",
        extra={1: "Further statements:"},
    ),
    row(
        "m3-markdown-second-heading",
        ST3,
        head=f"The following is a reasoning puzzle. {RULE}\n\n## Testimony\n",
        extra={1: "## Testimony (continued)", 2: "### More statements"},
    ),
]
# a lower-case homoglyph mention of a speaker whose Latin reading is a dictionary word is that speaker
for cid, name in (
    ("m2-baker", "Bаker"),
    ("m2-stone", "Stоne"),
    ("m2-tuesday", "Tuеsday"),
    ("m2-latin-control", "Baker"),
):
    low = name[:1].lower() + name[1:]
    ROWS.append(
        row(
            cid,
            [says(name, "Zed"), says("Zed", None), ("Josiah", name, f"Witness Josiah says that {low} is {P}")],
            same={low: name},
        )
    )
    ROWS.append(
        row(
            cid + "-silent",
            [says("Zed", "Quincy"), says(name, None), ("Josiah", name, f"Witness Josiah says that {low} is {P}")],
            same={low: name},
        )
    )

# full-width template words are read in ASCII; a full-width name stays as written
FW = str.maketrans({c: c + 0xFEE0 for c in range(0x21, 0x7F)})
for cid, name in (
    ("m1-ascii-name", "Ann"),
    ("m1-fullwidth-name", "Ann".translate(FW)),
    ("m1-dict-name", "Baker".translate(FW)),
):
    ROWS.append(
        row(
            cid,
            [
                (
                    name,
                    "Bo",
                    f"{'Witness'.translate(FW)} {name} {'says that'.translate(FW)} Bo "
                    f"{'is not truthful'.translate(FW)}",
                ),
                says("Bo", "Cy"),
                says("Cy", None),
            ],
        )
    )

# name-check holes on the reader path: a sub-word name, the rule phrase as a name, a silent roster member
LIAR = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are a liar. Now consider the\nfollowing facts:\n\n"
)
ROWS += [
    row(
        "n-anna-ann-mention",
        [says("Anna", "Bo"), ("Bo", None, "Witness Bo says that Ann left early"), says("Cy", None)],
    ),
    row(
        "n-anna-possessive",
        [
            ("Anna", "Bo", f"Anna's testimony: Bo is {P}."),
            ("Bo", None, "Witness Bo says that the bus left"),
            says("Cy", None),
        ],
        head=adv.HEAD,
    ),
    row(
        "n-liar-appositive",
        [
            ("Bo", "Cy", "Bo, a liar, says that Cy is a liar"),
            ("Cy", None, "Witness Cy says that the bus left"),
            says("Ann", None),
        ],
        head=LIAR,
    ),
    row(
        "n-liar-generic-speaker",
        [
            ("Bo", None, "A liar told the court that Cy is a liar."),
            ("Cy", None, "Witness Cy says that the bus left"),
            ("Bo", None, "Witness Bo says that the door was open"),
        ],
        head=LIAR,
    ),
    row(
        "n-roster-silent",
        [says("Ann", "Bo"), ("Bo", None, "Witness Bo says that the bus left")],
        head=adv.HEAD + "The witnesses are Ann, Bo and Dee.\n",
    ),
]


@pytest.fixture(scope="module")
def answers():
    return adv.run(ROWS, True)


@pytest.mark.parametrize("r", ROWS, ids=[r["id"] for r in ROWS])
def test_review_answers(r, answers):
    assert sorted(answers[r["id"]]) == r["expected"]


def test_m3_parse_keeps_lines_above_second_heading():
    text = (
        f"Puzzle. {RULE}\n\nTestimony:\nWitness Ann says that Bo is {P}\nAdditional statements:\n"
        f"Witness Bo says that Cy is {P}\n\nFinal question: which witnesses can be believed?"
    )
    p = rules_reader.parse(text, True)
    assert [ln for ln in p.lines if "Ann" in ln] and [ln for ln in p.lines if "Bo says" in ln]
    assert not [ln for ln in p.lines if "statements" in ln.lower()]


def test_m3_rule_between_headings_is_not_testimony():
    text = (
        f"Consider the following facts:\n\nRule: {RULE}\n\nWitness statements:\nWitness Ann says that Bo is {P}\n\n"
        "Final question: which witnesses can be believed?"
    )
    p = rules_reader.parse(text, True)
    assert p.lines == [f"Witness Ann says that Bo is {P}"]


# name check: an answer name must occur in its prompt as whole words
@pytest.mark.parametrize(
    "name,prompt,ok",
    [
        ("Ann", "Witness Anna says that Bo is not truthful", False),
        ("Anna", "Witness Anna says that Bo is not truthful", True),
        ("Ann", "Ann's testimony: Bo is not truthful", True),
        ("Anne", "Witness Anne-Marie says that Bo lied", True),
        ("Esin3", "Witness Esin37 says that Bo lied", False),
        ("ann", "WITNESS ANN SAYS THAT BO LIED", True),
        ("Rene", "Witness René says that Bo lied", False),
        ("李明", "证人李明说", True),
    ],
)
def test_name_in_prompt_whole_words(name, prompt, ok):
    from monologos import people

    assert people.name_in_prompt(name, people.prompt_text(prompt)) is ok


def test_check_format_refuses_partial_name():

    rows = [{"id": "x", "multi_label_prompt": "Witness Anna says that Bo is not truthful"}]
    assert driver.check_format(rows, [{"id": "x", "binary": "no", "multi_label": ["Anna"]}]) == []
    assert driver.check_format(rows, [{"id": "x", "binary": "no", "multi_label": ["Ann"]}])


@pytest.mark.parametrize(
    "heads",
    [
        ("Example statements:", "Actual testimony:"),
        ("Testimony:", "Actual testimony:"),
        ("Example statements:", "Statements:"),
    ],
)
def test_m3_section_reset_ends_the_example_block(heads):
    text = (
        f"Puzzle. {RULE}\n\n{heads[0]}\nWitness Ann says that Bo is {P}\n{heads[1]}\n"
        f"Witness Cy says that Di is {P}\n\nFinal question: which witnesses can be believed?"
    )
    p = rules_reader.parse(text, True)
    assert p.lines == [f"Witness Cy says that Di is {P}"]


@pytest.mark.parametrize(
    "head", ["Further true statements:", "Further statements about the real facts:", "Witness Sample's statements:"]
)
def test_m3_reset_words_inside_a_heading_continue(head):
    text = (
        f"Puzzle. {RULE}\n\nTestimony:\nWitness Ann says that Bo is {P}\n{head}\n"
        f"Witness Cy says that Di is {P}\n\nFinal question: which witnesses can be believed?"
    )
    p = rules_reader.parse(text, True)
    assert p.lines == [f"Witness Ann says that Bo is {P}", f"Witness Cy says that Di is {P}"]


def test_m3_name_sample_in_block_heading_is_no_example():
    text = (
        f"Puzzle. {RULE}\n\nWitness Sample's statements:\nWitness Ann says that Bo is {P}\nFurther statements:\n"
        f"Witness Cy says that Di is {P}\n\nFinal question: which witnesses can be believed?"
    )
    p = rules_reader.parse(text, True)
    assert p.lines == [f"Witness Ann says that Bo is {P}", f"Witness Cy says that Di is {P}"]
