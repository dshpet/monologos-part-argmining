"""Fixes from a sweep over the ladder sets, one case per fix and its guards. Run from the repository root with the
switches of the submitted runs (RUN_DEFAULTS in src/monologos/cli.py)."""

from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
)


def _ments(lines):
    ppl = people.People(lines, [], frozenset(), fuzzy=False, pool=pipeline.pool(), attack="a liar")
    return ppl, [[ln[a:b] for a, b, _ in ppl.mentions(ln)] for ln in lines]


def _speaker(ln, others=()):
    lines = [ln, *others]
    ppl = people.People(lines, [], frozenset(), fuzzy=False, pool=pipeline.pool(), attack="a liar")
    ms = ppl.mentions(ln)
    e = pipeline.guess_speaker(ln, ms, ppl, frozenset())
    return ppl.name(e) if e is not None else None


def test_or_so_tag_speaker():  # L1: wild w-frames
    assert _speaker("Ada is a liar — or so Hope would have the court believe") == "Hope"
    assert _speaker("Ada is a liar, or so Hope claims") == "Hope"
    assert _speaker("Zelda is beyond reproach — or so Zane would have the court believe") == "Zane"


def test_or_so_guards():
    assert _speaker("Witness Ann says that Bo is a liar") == "Ann"
    assert _speaker("Ann says that Bo is a liar or so") == "Ann"  # no name after the tag


def test_document_label_with_identifier():  # L2: sets-w document labels
    for s in (
        "Docket entry X: Ann states Bo drank coffee.",
        "Document X: Ann states Bo is a liar.",
        "Minute book page X: Ann states Bo is honest.",
        "Case number X: Ann states Bo is a liar.",
        "File page X: Ann states Bo is a liar.",
        "Exhibit 4: Ann says that Bo is a liar.",
    ):
        assert pipeline.layout_label(s).startswith("Ann "), s


def test_document_label_guards():
    assert pipeline.layout_label("Rosa page X: Ann states Bo is a liar.").startswith("Rosa")  # a name opens the label
    assert pipeline.layout_label("Document X: the car was red.").startswith("Document")  # no speaker of its own
    assert pipeline.layout_label("Ann: Bo is a liar.").startswith("Ann:")  # a person's label stays


def test_document_compound_not_a_person():  # L3
    _, ms = _ments(
        [
            "Oral argument by Farid posits the bus was red",
            "Copy signed by Gil reads Hana sat in the room",
            "Filing recorded by Ivo shows Jon sings in a choir",
            "Legal proceedings show Kim identifying Lea as a liar",
            "Brief from Dana argues Ezra prefers tea",
        ]
    )
    assert ms == [["Farid"], ["Gil", "Hana"], ["Ivo", "Jon"], ["Kim", "Lea"], ["Dana", "Ezra"]]


def test_document_compound_guards():
    _, ms = _ments(
        [
            "Grace from Ohio says that Bo is a liar",
            "Rose signed by hand that Bo is a liar",
            "Witness Ann says that Bo is a liar",
        ]
    )
    assert ms[0][0] == "Grace" and ms[1][0] == "Rose" and ms[2] == ["Ann", "Bo"]


def test_let_it_be_not_a_name():  # L4
    ppl, ms = _ments(["Let it be noted that Basil stated Dmitri was in the room"])
    assert ms == [["Basil", "Dmitri"]]
    assert _speaker("Let it be noted that Basil stated Dmitri was in the room") == "Basil"


def test_narrative_noise_opener_not_a_person():  # L5
    _, ms = _ments(
        [
            "Boots tracked mud",
            "Dust motes drifted in a shaft of light.",
            "Afternoon shadows stretched",
            "Hope tracked mud",
            "Justice says the car was red",
            "Witness Ann says that Bo is a liar",
        ]
    )
    assert ms[:3] == [[], [], []]
    assert ms[3] == ["Hope"] and ms[4] == ["Justice"] and ms[5] == ["Ann", "Bo"]


def test_affiant_is_a_role_word():  # L6
    _, ms = _ments(["Affiant Tori declares in writing: Mariah wore a hat.", "Deponent Ivo states: Bo is a liar."])
    assert ms == [["Tori", "Mariah"], ["Ivo", "Bo"]]


def test_wrapped_speaker_slot_title_and_cleft():  # L7: candidate3 wrap transforms
    assert "33. Witness Scarlett Mallory stated that Roslyn is mendacious." in pipeline.prepare(
        "Facts:\n33. Witness Scarlett Mallory\n34. stated that Roslyn is mendacious.\n35. Witness Dario says that Bo is honest.\n"
    )
    assert "Witness Ines says that Prof. Mary is not truthful." in pipeline.prepare(
        "Facts:\n32. Witness Ines says that Prof\n33. . Mary is not truthful.\n"
    )
    out = pipeline.prepare('[\n  {"text": "It was Sylvie"},\n  {"text": "who insisted that Olena is dishonest"}\n]')
    assert "It was Sylvie who insisted that Olena is dishonest" in out


def test_wrap_guards():
    out = pipeline.prepare("Facts:\n- Witness Ann says that Bo is a liar.\n- Witness Cy says that Di is honest.\n")
    assert "Witness Ann says that Bo is a liar." in out and "Witness Cy says that Di is honest." in out
    assert pipeline.wrap_glue("The witnesses are:", "said nothing") is None
    assert pipeline.wrap_glue("Witness Ann says that Bo is a liar.", "stated that Cy is honest") is None


def test_title_period_line_break():  # L8: "says that Prof." + newline + "Mary is ..." (sets meta base-T1)
    out = pipeline.prepare(
        "Facts:\nWitness Ines says that Prof.\nMary is not truthful.\nWitness Clara stated that Bo is honest.\n"
    )
    assert "Witness Ines says that Prof. Mary is not truthful." in out
    assert (
        pipeline.wrap_glue("Statement 95: It was Zelda", "Statement 96: who insisted that Edith is mendacious")
        == "Statement 95: It was Zelda who insisted that Edith is mendacious"
    )
    assert pipeline.wrap_glue("Ann met the Prof.", "Mary is not truthful.") is None
    assert pipeline.wrap_glue("Bo works with Dr.", "Cy said that Di is a liar.") is None


def test_noise_opener_keeps_lookalike_target():  # L5 guard: a Cyrillic capital is still a name after the opener
    line = "Verity defined \u0410nn\u0430 as a false witness"  # Cyrillic A and a
    assert _ments([line])[1][0][0] == "Verity"
    assert _speaker(line) == "Verity"
