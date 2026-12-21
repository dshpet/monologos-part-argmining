"""PART_SELFPAIR_SECOND: the tagger scores a self-pair only from a second mention of the speaker's name. With one
mention, speaker and target would mark the same span ("[S] [T] X [/T] [/S]"), a form no training pool has."""

import importlib

from monologos import pairs  # noqa: E402

P = "not reliable"
LINE = "Witness Rolf says that Anna is not reliable."
MENTS = [(8, 12, "Rolf"), (23, 27, "Anna")]
TWICE = "Witness Rolf says that Rolf is not reliable."
MENTS2 = [(8, 12, "Rolf"), (23, 27, "Rolf")]


def run(line, ments, on, monkeypatch):
    monkeypatch.setattr(pairs, "SELFPAIR_SECOND", on)
    return pairs.TaggerScorer.examples(P, line, ments)


def test_off_scores_one_mention_self_pairs(monkeypatch):
    exs, ks = run(LINE, MENTS, False, monkeypatch)
    assert ("Rolf", "Rolf") in ks and ("Anna", "Anna") in ks and len(exs) == len(ks) == 6


def test_on_skips_one_mention_self_pairs_only(monkeypatch):
    exs, ks = run(LINE, MENTS, True, monkeypatch)
    assert ks == [("Rolf", None), ("Rolf", "Anna"), ("Anna", None), ("Anna", "Rolf")] and len(exs) == 4


def test_on_keeps_a_self_pair_with_a_second_mention(monkeypatch):
    exs, ks = run(TWICE, MENTS2, True, monkeypatch)
    assert ks == [("Rolf", None), ("Rolf", "Rolf")]
    b = exs[1]["b"]
    assert b.index("[S]") < b.index("[/S]") < b.index("[T]")  # speaker and target on separate spans


def test_on_examples_are_off_examples_minus_skipped(monkeypatch):
    off_exs, off_ks = run(LINE, MENTS, False, monkeypatch)
    off = dict(zip(off_ks, off_exs))
    exs, ks = run(LINE, MENTS, True, monkeypatch)
    assert all(off[k] == e for k, e in zip(ks, exs))


def test_switch_reads_the_environment(monkeypatch):
    monkeypatch.setenv("PART_SELFPAIR_SECOND", "1")
    assert importlib.reload(pairs).SELFPAIR_SECOND is True
    monkeypatch.delenv("PART_SELFPAIR_SECOND")
    assert importlib.reload(pairs).SELFPAIR_SECOND is False


def test_cache_path_differs_with_the_switch(monkeypatch, tmp_path):
    monkeypatch.setattr(pairs, "SELFPAIR_SECOND", False)
    off = pairs.cache_path(tmp_path, str(tmp_path), "cpu")
    monkeypatch.setattr(pairs, "SELFPAIR_SECOND", True)
    assert pairs.cache_path(tmp_path, str(tmp_path), "cpu") != off
