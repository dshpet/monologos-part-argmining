"""Batched tagger scoring must equal line-by-line scoring: TaggerScorer.score_many, Cached.prefetch, and pipeline
reads after Scorer.prefetch."""

import hashlib

from monologos import (
    pairs,  # noqa: E402
    pipeline,  # noqa: E402
)


class FakeModel:
    """Deterministic probabilities from each example's text, independent of batch composition."""

    def __init__(self):
        self.batches = []

    def predict(self, exs, bs=64):
        self.batches.append(len(exs))
        out = []
        for e in exs:
            h = hashlib.sha256((e["a"] + "|" + e["b"]).encode()).digest()
            w = [h[k] + 1 for k in range(len(pairs.LABELS))]
            out.append([x / sum(w) for x in w])
        return out


def tagger():
    t = pairs.TaggerScorer.__new__(pairs.TaggerScorer)
    t.m = FakeModel()
    return t


CALLS = [
    ("not truthful", "Amy says that Bo lies.", [(0, 3, "Amy"), (14, 16, "Bo")]),
    ("not truthful", "Cy says that Amy and Bo lie", [(0, 2, "Cy"), (13, 16, "Amy"), (21, 23, "Bo")]),
    ("a liar", "The car was red.", []),
    ("a liar", "Dee says that Dee is honest.", [(0, 3, "Dee"), (14, 17, "Dee")]),
]


def test_score_many_equals_score():
    t = tagger()
    assert t.score_many(CALLS) == [t.score(*c) for c in CALLS]


def test_score_many_is_one_pass():
    t = tagger()
    t.score_many(CALLS)
    assert t.m.batches == [6 + 12 + 0 + 2]  # per name: its speaker example and one per name, itself included


def test_prefetch_fills_memo_and_reads_hit_it():
    inner = tagger()
    c = pairs.Cached(inner)
    c.prefetch(CALLS + CALLS)
    n = len(inner.m.batches)
    got = [c.score(*x) for x in CALLS]
    assert len(inner.m.batches) == n
    assert got == [tagger().score(*x) for x in CALLS]


HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are not truthful. Now consider the\nfollowing facts:\n\n"
)
FACTS = (
    "Witness Amy says that the car was red\nWitness Bo says that Amy is not truthful\n"
    "He also says that the car was blue\nWitness Cy says that Bo is not truthful\n"
    "Witness Dee says that everyone else here is not truthful\n"
)
QM = '\nFinal question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be believed".'
QB = '\nFinal question: can we believe that the car was red?\nEnd your answer with: "Answer: yes or no".'


def test_v3_reads_equal_with_and_without_prefetch():
    prompts = [(HEAD + FACTS + QB, False), (HEAD + FACTS + QM, True)]
    plain = pipeline.Scorer.__new__(pipeline.Scorer)
    plain.t = pairs.Cached(tagger())
    fast = pipeline.Scorer.__new__(pipeline.Scorer)
    fast.t = pairs.Cached(tagger())
    fast.prefetch(prompts)
    n = len(fast.t.scorer.m.batches)
    for p, multi in prompts:
        assert pipeline.read(p, fast, "R1", multi=multi)[0] == pipeline.read(p, plain, "R1", multi=multi)[0]
    assert n == 1
    # a reference line ("He also says ...") follows the previous line's scored speaker, which the recorder guesses;
    # such a line misses the memo and is scored alone
    assert len(fast.t.scorer.m.batches) <= 2


def test_disk_cache_round_trip(tmp_path):
    a = pairs.Cached(tagger(), tmp_path / "m.pkl")
    want = [a.score(*c) for c in CALLS]
    a.save()
    inner = tagger()
    b = pairs.Cached(inner, tmp_path / "m.pkl")
    assert [b.score(*c) for c in CALLS] == want
    assert inner.m.batches == []  # all from disk


def test_cache_path_follows_model_weights(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"1")
    p1 = pairs.cache_path(tmp_path / "c", str(tmp_path))
    import os

    os.utime(tmp_path / "model.safetensors", ns=(1, 1))
    assert pairs.cache_path(tmp_path / "c", str(tmp_path)) != p1
    assert pairs.cache_path(tmp_path / "c", "ens:" + str(tmp_path)) != pairs.cache_path(tmp_path / "c", str(tmp_path))
