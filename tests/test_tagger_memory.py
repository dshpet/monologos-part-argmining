"""Memory and time budgets of the tagger's scoring on very large puzzles: candidates streamed, budgets applied before
the model and before parsing, failures as visible fallbacks. Built only from a regression set of the parser's
development (floor set)."""

import hashlib
import json
import time
import tracemalloc

import pytest
from paths import FIX

from monologos import (
    driver,  # noqa: E402
    pairs,
    pipeline,
    tagger,
)

FLOOR = FIX / "runs/parser/pf29h/floor-set-fixed.jsonl"
FLOOR_ID = "g3-gptoss-L4-54130-160"  # the floor set's large-shape row


def source_line():
    row = next(r for r in map(json.loads, FLOOR.open()) if r["id"] == FLOOR_ID)
    rec = pipeline.Recorder()
    driver.answer(row["multi_label_prompt"], rec, "LIT", True, 15)
    return max(rec.calls, key=lambda c: len(c[1]) * len({x[2] for x in c[2]}) ** 2)


def test_large_floor_shape_rejected_before_marked_strings():
    P, line, mentions = source_line()
    assert len({x[2] for x in mentions}) > 100
    tracemalloc.start()
    start = time.monotonic()
    try:
        with pytest.raises(pairs.CandidateBudgetExceeded):
            pairs.TaggerScorer.examples(P, line, mentions)
        assert tracemalloc.get_traced_memory()[1] < 2_000_000_000
        assert time.monotonic() - start < 30
    finally:
        tracemalloc.stop()


class Scores:
    def __init__(self):
        self.sizes = []

    def predict(self, exs, bs):
        self.sizes.append(len(exs))
        out = []
        for ex in exs:
            digest = hashlib.sha256((ex["a"] + "|" + ex["b"]).encode()).digest()
            weights = [digest[i] + 1 for i in range(len(tagger.LABELS))]
            out.append([x / sum(weights) for x in weights])
        return out


def test_candidate_stream_matches_original_order_and_values():
    P, line, mentions = source_line()
    # Twenty distinct source mentions yield 400 examples, crossing a chunk and
    # exercising its incomplete final chunk without inventing any text.
    seen = set()
    mentions = [m for m in mentions if not (m[2] in seen or seen.add(m[2]))][:20]
    call = (P, line, mentions)
    scorer = object.__new__(pairs.TaggerScorer)
    scorer.m = Scores()
    exs, keys = pairs.TaggerScorer.examples(*call)
    expected = scorer.m.predict(exs, bs=pairs.BATCH)
    spk, pair_probs = scorer.score_many([call])[0]
    for (s, t), probs in zip(keys, expected):
        if t is None:
            assert spk[s] == probs[tagger.LABELS.index("SPK")]
        else:
            assert pair_probs[s, t] == dict(zip(tagger.LABELS, probs))
    assert max(scorer.m.sizes[1:]) <= pairs.CANDIDATE_CHUNK


def test_prefetch_candidate_budget_applies_before_model():
    P, line, mentions = source_line()
    scorer = object.__new__(pairs.TaggerScorer)
    scorer.m = Scores()
    # Repeat real lines with existing distinct mention subsets; no fabricated prose.
    calls = [(P, line, mentions[k : k + 20]) for k in range(0, 200, 20)] * 20
    with pytest.raises(pairs.CandidateBudgetExceeded):
        scorer.score_many(calls)
    assert not scorer.m.sizes


def test_answer_memory_failure_is_a_visible_fallback():
    row = [json.loads(x) for x in FLOOR.open()][0]

    class Fail:
        def score(self, *args):
            raise MemoryError()

    ans, trace = driver.answer(row["multi_label_prompt"], Fail(), "LIT", True, 1)
    assert ans == [] and "MemoryError" in trace["fallback"]


def test_built_floor_shape_has_bounded_full_answer():
    row = next(r for r in map(json.loads, FLOOR.open()) if r["id"] == FLOOR_ID)
    # Reconstruct the existing floor shape from its source lines; add no distractor text.
    prompt = "\n".join(row["multi_label_prompt"].splitlines())
    inner = object.__new__(pairs.TaggerScorer)
    inner.m = Scores()
    scorer = object.__new__(pipeline.Scorer)
    scorer.t = pairs.Cached(inner)
    tracemalloc.start()
    start = time.monotonic()
    try:
        ans, trace = driver.answer(prompt, scorer, "LIT", True, 25)
        assert ans == [] and "CandidateBudgetExceeded" in trace.get("fallback", "")
        assert time.monotonic() - start < 30
        assert tracemalloc.get_traced_memory()[1] < 2_000_000_000
    finally:
        tracemalloc.stop()


def test_length_probe_is_chunked():
    P, line, mentions = source_line()
    examples, _ = pairs.TaggerScorer.examples(P, line, mentions[:5])

    class Tokenizer:
        def __init__(self):
            self.sizes = []

        def __call__(self, aa, bb, **kw):
            self.sizes.append(len(aa))
            return {"input_ids": [[0] * min(160, len(b)) for b in bb]}

    model = object.__new__(tagger.Model)
    model.tok = Tokenizer()
    inputs = examples * 40
    assert model.lengths(inputs) == [min(160, len(e["b"])) for e in inputs]
    assert max(model.tok.sizes) <= 256


def test_prefetch_inference_respects_its_deadline(monkeypatch):
    P, line, mentions = source_line()
    mentions = mentions[:2]

    class Slow(Scores):
        def predict(self, exs, bs):
            time.sleep(1)
            return super().predict(exs, bs)

    inner = object.__new__(pairs.TaggerScorer)
    inner.m = Slow()
    scorer = object.__new__(pipeline.Scorer)
    scorer.t = pairs.Cached(inner)

    def record(prompt, rec, *args, **kw):
        rec.score(P, line, mentions, {})
        return [], {}

    monkeypatch.setattr(pipeline, "read", record)
    with pytest.raises(TimeoutError):
        scorer.prefetch([(line, True)], "LIT", budget=0.05)


def test_tagger_prompt_size_budget_precedes_parsing(monkeypatch):
    row = [json.loads(x) for x in FLOOR.open()][0]
    prompt = row["multi_label_prompt"]
    prompt *= 1 + (2**20 // len(prompt))
    inner = object.__new__(pairs.TaggerScorer)
    inner.m = Scores()
    scorer = object.__new__(pipeline.Scorer)
    scorer.t = pairs.Cached(inner)

    def parse_must_not_run(*args, **kw):
        raise AssertionError("overlong source buffer reached parsing")

    monkeypatch.setattr(pipeline, "parse", parse_must_not_run)
    ans, trace = driver.answer(prompt, scorer, "LIT", True, 2)
    assert ans == [] and "CandidateBudgetExceeded" in trace.get("fallback", "")
    assert not inner.m.sizes


def test_prefetch_prompt_budget_precedes_recording(monkeypatch):
    row = [json.loads(x) for x in FLOOR.open()][0]
    prompt = row["multi_label_prompt"]
    prompt *= 1 + (2**20 // len(prompt))
    scorer = object.__new__(pipeline.Scorer)
    scorer.t = pairs.Cached(object.__new__(pairs.TaggerScorer))

    def record_must_not_run(*args, **kw):
        raise AssertionError("overlong source buffer reached recording")

    monkeypatch.setattr(pipeline, "read", record_must_not_run)
    with pytest.raises(pairs.CandidateBudgetExceeded):
        scorer.prefetch([(prompt, True)], "LIT")
