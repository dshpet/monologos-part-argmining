"""Parser fixes: one minimal case per fix, and the names each fix must keep. Run from the repository root."""

import pytest

from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
)


def names(lines: list[str]) -> set[str]:
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    return {e.canon for e in ppl.ents}


@pytest.mark.parametrize(
    "line, want",
    [
        ('Witness Ruby declared: "Do not believe Veda\'s testimony."', {"Ruby", "Veda"}),
        ("Joy insisted, 'Do not rely on Destiny for the truth.'", {"Joy", "Destiny"}),
        ('"Do not trust Kelsey," Teagan told the court.', {"Kelsey", "Teagan"}),
        (
            "Claims made regarding the untrustworthiness of Sienna Leo were put forward by Roslyn Salvador.",
            {"Sienna Leo", "Roslyn Salvador"},
        ),
        (
            "Accusations concerning Inspector Anwen's deceitfulness are voiced exclusively by Peyton.",
            {"Inspector Anwen", "Peyton"},
        ),
        ("Christopher noted, 'Trust is misplaced in Sky Calista.'", {"Christopher", "Sky Calista"}),
    ],
)
def test_b66_sentence_words_are_no_witnesses(line, want):
    assert names([line]) == want


@pytest.mark.parametrize(
    "lines, keep",
    [
        (["Justice explained that Bo is lying."], "Justice"),
        (["Hope says that Bo is lying."], "Hope"),
        (["Witness Story says that the car was red.", "Bo says: 'Story is lying.'"], "Story"),
        (["Witness Lux says that Bo is lying."], "Lux"),
        (["Trust, a clerk, says that Bo is lying."], "Trust"),
        (
            ["Witness Zaria Lopez says that the car was red.", 'Jett argued: "Lopez is attempting to deceive."'],
            "Zaria Lopez",
        ),
        (["Bo says that True Raelynn is lying.", 'Jett said, "True is the defendant\'s partner."'], "True Raelynn"),
    ],
)
def test_b66_keeps_names_that_are_words(lines, keep):
    assert keep in names(lines)


@pytest.mark.parametrize(
    "lines, gone",
    [
        (["Accordig to Rylan, Jamiya has a history of animosity with the plaintiff."], "Accordig"),
        (["Accordinng to Trenton Charlotte, Callista is a trickster."], "Accordinng"),
        (["\"Oh, I'm sure Harper didn't just aggrandise the truth,\" Mia said."], "Oh"),
        (["Isn't it true, Monroe, that you began to blandish Landon?"], "Isn't"),
        (["12:30, Office: Sable Elsie advised that Philomena Arden's testimony should not be relied on"], "Office"),
    ],
)
def test_b71_sentence_words_and_labels_are_no_witnesses(lines, gone):
    assert gone not in names(lines)


@pytest.mark.parametrize(
    "lines, keep",
    [
        (["Lopez says that Bo is lying.", "Witness Zaria Lopez says that the car was red."], "Zaria Lopez"),
    ],
)
def test_b71_keeps_alias_words(lines, keep):
    assert keep in names(lines)


def joint(line: str) -> set[str]:
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    return {ppl.name(e) for e in pipeline.joint_subject(line, ppl.mentions(line))}


@pytest.mark.parametrize(
    "line, want",
    [
        ("The two witnesses Juniper and Oakley concur that Claire is dishonest", {"Juniper", "Oakley"}),
        ("In a single statement, Lorelei and Liana say Chloe is a fake", {"Lorelei", "Liana"}),
        ("Madison and Jackson make a joint allegation that Azura is a perjurer", {"Madison", "Jackson"}),
        ("In concert, Jovie and Elijah profess that Dalia is unreliable", {"Jovie", "Elijah"}),
        ("Both witnesses Briella and Nathan aver that Angel is a double agent", {"Briella", "Nathan"}),
        ("Ann and Bo agree that Cy is lying", {"Ann", "Bo"}),
        ("Ann and Bo provided false testimony, Cy said", set()),
        ("Ann accused Bo and Cy of lying", set()),
    ],
)
def test_b87_joint_testimony(line, want):
    assert joint(line) == want


@pytest.mark.parametrize(
    "line, name",
    [  # a two-word name in capitals was two people
        ("ZAFIRA ISAIAH denies that Lux Sariah is honest.", "ZAFIRA ISAIAH"),  # in a mixed-case line
        ("Witness EVA ARABELLA denied that Lucian Benjamin lied", "EVA ARABELLA"),
        (
            "VALE RHIANNON'S STATEMENT WAS THAT CHRISTIAN ZANA'S TESTIMONY CANNOT BE TRUSTED",
            "VALE RHIANNON",
        ),  # possessive
        ("ACCORDING TO CAMILLE STELLA'S STATEMENT, ISAIAH LYRIC IS A FABULIST", "CAMILLE STELLA"),
        ("NO WEIGHT SHOULD BE GIVEN TO HENRY FREYA'S WORD", "HENRY FREYA"),  # from a regression puzzle
    ],
)
def test_a_name_in_capitals_is_one_run(line, name):
    assert name in [t for _, _, t in people.runs(line, pool=frozenset(pipeline.pool()))]


def test_a_possessive_ends_a_name_in_capitals():
    got = [t for _, _, t in people.runs("VALE RHIANNON'S ISAIAH SAID THAT BO LIED", pool=frozenset(pipeline.pool()))]
    assert "VALE RHIANNON" in got and "ISAIAH" in got


@pytest.mark.parametrize(
    "line, ref",
    [  # role nouns and "She, who ..., said" refer to the speaker before
        ("That informant accuses Alaina of deceiving the court", "That informant"),
        ("This observer testified that Bo lied", "This observer"),
        ("She, who had worked at the depot for years, said that Jovan lied", "She"),
        ("He, however, said that Bo lied", "He"),
        ("The man stated testified that Bo lied", "The man"),  # a generic noun after "The" needs a speech verb
        ("The individual recounted that Bo lied", "The individual"),
        ("The declarant confirmed that Bo lied", "The declarant"),
    ],
)
def test_role_nouns_and_pronoun_commas_are_references(line, ref):
    m = people.REF.match(line)
    assert m and m.group(0) == ref


@pytest.mark.parametrize(
    "line",
    [
        "The witness Collins said that Bo lied",
        "The second witness added that Bo lied",
        "She, Ann and Bo said that Cy lied",
        "The sourcebook says Bo lied",
        # distractor sentences and alias lines, not references
        "The person with the umbrella crossed the street",
        "The man in the red hat left the shop",
        "The individual known as Andrew is referred to as Ando",
        "The individual designated as Camila is documented under the name Cami",
    ],
)
def test_named_or_new_persons_are_no_references(line):
    assert people.REF.match(line) is None
