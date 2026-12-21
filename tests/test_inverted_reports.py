"""Report frames of pipeline.rules_pair: an inverted postposed report ("B took the court in, recalled A"), a line-final
"A put it plainly", a dash frame ("Per A - B has been P", "A - B remains P.") and a closing tag that keeps the claim
(", no question", ", that's what she's saying"). Each reads only a clause that states P of its own target."""

import pytest

from monologos import pipeline


def spans(text, *names):
    return [(text.index(n), text.index(n) + len(n), n) for n in names]


@pytest.mark.parametrize(
    "text,P,names,want",
    [
        ("Mira took the court in, recalled Celia.", "taking us in", ("Mira", "Celia"), ("Celia", "Mira")),
        ("Elsa gipped, Farid put it plainly", "gipping", ("Elsa", "Farid"), ("Farid", "Elsa")),
        ("Cora lies, said Witness Nora", "lie", ("Cora", "Nora"), ("Nora", "Cora")),
        ("Per Silas - Cora has been caffling", "caffling", ("Silas", "Cora"), ("Silas", "Cora")),
        ("Elsa - Viktor remains parping.", "parp", ("Elsa", "Viktor"), ("Elsa", "Viktor")),
        ("Leon said that Quinn was a con woman, no question", "a con woman", ("Leon", "Quinn"), ("Leon", "Quinn")),
        (
            "Cora maintains that Ugo fools him about, that's what she's saying",
            "fooling us about",
            ("Cora", "Ugo"),
            ("Cora", "Ugo"),
        ),
    ],
)
def test_wave_c_reads_the_attack(text, P, names, want):
    got = pipeline.rules_pair(text, spans(text, *names), P)
    assert got == want or got == (None, want[1])


@pytest.mark.parametrize(
    "text,P,names",
    [
        ("Mira never took the court in, recalled Celia.", "taking us in", ("Mira", "Celia")),
        ("Mira will be taking us in, recalled Celia.", "taking us in", ("Mira", "Celia")),
        ("Per Silas - Cora is honest", "caffling", ("Silas", "Cora")),
        ("Per Silas - Cora might be caffling", "caffling", ("Silas", "Cora")),
        ("Elsa - Viktor is not parping.", "parp", ("Elsa", "Viktor")),
        ("Leon denies that Quinn was a con woman, no question", "a con woman", ("Leon", "Quinn")),
        ("Cora lies, recalled the guard", "lie", ("Cora",)),
    ],
)
def test_wave_c_no_attack(text, P, names):
    got = pipeline.rules_pair(text, spans(text, *names), P)
    assert got is None


def test_wave_c_switch_off(monkeypatch):
    monkeypatch.setattr(pipeline, "INVERTED_REPORTS", False)
    t = "Per Silas - Cora has been caffling"
    assert pipeline.rules_pair(t, spans(t, "Silas", "Cora"), "caffling") is None


@pytest.mark.parametrize(
    "line", ["A did aver that B is a liar", "A was quoted as saying that B is a liar", "A did declare: B is a liar"]
)
def test_wave_c_speech_frames(line):
    from monologos import rules_reader

    assert rules_reader.read_rules(line, "a liar", "literal")[:3] == ("A", "attack", "B")


@pytest.mark.parametrize("line", ["A did aver to the court", "A was quoted in the paper"])
def test_wave_c_speech_frames_need_that_or_colon(line):
    from monologos import rules_reader

    assert rules_reader.read_rules(line, "a liar", "literal") is None
