"""PART_NATPARSE: a line that holds a whole report with its frame after the content ("Bo is a liar, Ann said") ends
its statement, so a following line that opens with a capital or a quotation mark starts a statement of its own. Off,
prepare() glues such a line to the next one ("..., Ann said Cy recalled ..."), and the next line's speaker and its
attacks are lost. Controls: real wraps (an open frame, a dangling word, a lower-case continuation) still join, and
lines that already split stay split."""

import pytest

from monologos import pipeline  # noqa: E402

SPLIT = [  # (first line, next line): two statements; off, they are glued
    ("Shamus is a saboteur, Corri said", "Minnie reckons the food was served cold"),
    ("Nonnah is a swindler, Teresa said", '"I noticed the car had a dent," Pippa recalled'),
    (
        "Chickie has always been a fabricant, Hewet said",
        "In Chadd's words, a boss told him that Casandra is a fabricant",
    ),
    ("Heddi is a sheeny, Kare said", "Carolyn is a fraudster, Octavius said"),
    ("Dante is plainly begecking, Carmela said", '"Charis was begecking," Jordy said'),
    ("Tyler is rickrolling, Otis said", "“A woman was crying,” Sharyl told the inquiry"),
    ("Bo was a liar, the witness Ann Lee insisted", "Cy recalled the rain"),
    ("Bo is a liar, Ann flatly said", "Cy recalled the rain"),
]
ALREADY = [  # split with the switch off as well: must not change
    ('"Heddi is a sheeny," Kare said', "Carolyn is a fraudster, Octavius said"),
    ("Heddi is a sheeny, according to Kare", "Carolyn is a fraudster, Octavius said"),
    ('Kare said: "Heddi is a sheeny"', "Carolyn is a fraudster, Octavius said"),
    ("Heddi is a sheeny, Kare told the court", "Carolyn said that Bo is a fraudster"),
    ("Bo is a liar, Ann said.", "Cy recalled the rain"),
    ("Witness Ann says that Bo is a liar", "Cy recalled the rain"),
]
JOIN = [  # real wraps: joined with the switch on and off
    ("Journey said,", '"Stella is a liar"'),
    ("In court, Ann said", "that Bo lied"),
    ("In court, Ann said", '"Bo is a liar"'),  # a fronted adjunct, no clause: the quotation is its content
    ("Bo is a liar, Ann said", "to the jury"),  # lower-case continuation
    ("Witness Ann says that", "Bo is a liar"),
    ("Witness Ann says that Bo is the", "Liar of the town"),
]


def prep(a: str, b: str, monkeypatch, on: bool) -> list[str]:
    monkeypatch.setattr(pipeline, "NATPARSE", on)
    return pipeline.prepare(a + "\n" + b).split("\n")


@pytest.mark.parametrize("a,b", SPLIT)
def test_on_splits_a_postposed_report(a, b, monkeypatch):
    if "fabricant" in a + b:
        pytest.importorskip("spacy")  # "a fabricant" is read as a noun phrase by spaCy's tagger
    assert prep(a, b, monkeypatch, True) == [a, b]


@pytest.mark.parametrize("a,b", SPLIT)
def test_off_is_the_old_join(a, b, monkeypatch):
    assert len(prep(a, b, monkeypatch, False)) == 1


@pytest.mark.parametrize("a,b", ALREADY + JOIN)
def test_controls_do_not_change(a, b, monkeypatch):
    assert prep(a, b, monkeypatch, True) == prep(a, b, monkeypatch, False)


@pytest.mark.parametrize("a,b", JOIN)
def test_real_wraps_still_join(a, b, monkeypatch):
    assert len(prep(a, b, monkeypatch, True)) == 1


@pytest.mark.parametrize(
    "ln,want",
    [
        ("Bo is a liar, Ann said", True),
        ("Bo has always been a fabricant, Witness Ann Lee stated", True),
        ("Bo lied, Ann said", True),
        ("Bo is a liar, according to Ann", True),
        ('"Bo is a liar," Ann said', True),
        ("In court, Ann said", False),  # no clause before the frame
        ("In fields, Ann said", False),
        ("Bo keeps working the oracle, Ann said", True),
        ("Bo is a, Ann said", False),  # dangling determiner: no complete clause
        ('"Bo is a liar, Ann said', False),  # open quotation
        ("Bo is a liar, ann said", False),  # the speaker slot needs a capitalised name
        ("Bo is a liar, Ann believes him", False),  # the verb has an object: no bare frame
    ],
)
def test_postposed_report(ln, want):
    if "fabricant" in ln:
        pytest.importorskip("spacy")  # "a fabricant" is read as a noun phrase by spaCy's tagger
    assert pipeline.postposed_report(ln) is want


def test_switch_reads_the_environment():
    import os

    assert pipeline.NATPARSE == (os.environ.get("PART_NATPARSE") == "1")
