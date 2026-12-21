"""Graded labels in tagger training: soft targets equal label smoothing for one-hot labels, and follow label_dist."""

import random

import pytest

from monologos import tagger  # noqa: E402


def test_one_hot_targets_equal_label_smoothing():
    torch = pytest.importorskip("torch")
    exs = [{"y": "SINC"}, {"y": "NONE"}, {"y": "CONTRA"}]
    logits = torch.randn(3, len(tagger.LABELS))
    y = torch.tensor(tagger.targets(exs))
    soft = -(y * torch.log_softmax(logits, -1)).sum(-1).mean()
    ref = torch.nn.CrossEntropyLoss(label_smoothing=0.1)(
        logits, torch.tensor([tagger.LABELS.index(e["y"]) for e in exs])
    )
    assert torch.allclose(soft, ref, atol=1e-6)


def test_label_dist_becomes_the_target():
    t = tagger.soft({"SINC": 0.6, "CONTRA": 0.4, "BOGUS": 1.0})
    assert abs(sum(t) - 1) < 1e-9 and t[tagger.LABELS.index("SINC")] == pytest.approx(0.6)
    with pytest.raises(ValueError):
        tagger.soft({"BOGUS": 1.0})
    tg = tagger.targets([{"y": "SINC", "yd": t}])[0]
    assert tg[tagger.LABELS.index("CONTRA")] == pytest.approx(0.4)  # graded targets are not smoothed again
    assert sum(tg) == pytest.approx(1.0)


def test_examples_carry_yd_only_for_graded_statements():
    text = "Ann says that Bo gave a false statement."
    row = {
        "attack_word": "not truthful",
        "multi_label_prompt": text,
        "statements": [
            {
                "speaker": "Ann",
                "label": "SINC",
                "targets": ["Bo"],
                "text": text,
                "span": [0, len(text)],
                "mentions": [[0, 3, "Ann"], [14, 16, "Bo"]],
                "label_dist": {"SINC": 0.6, "CONTRA": 0.4},
            }
        ],
    }
    exs = tagger.examples([row], random.Random(0), soft_targets=True)
    pair = [e for e in exs if "[T]" in e["b"] and e["y"] != "NONE"]
    assert len(pair) == 1 and pair[0]["yd"][tagger.LABELS.index("CONTRA")] == pytest.approx(0.4)
    assert all("yd" not in e for e in exs if e["y"] in ("NONE", "SPK"))
    row["statements"][0].pop("label_dist")
    assert all("yd" not in e for e in tagger.examples([row], random.Random(0), soft_targets=True))


def test_hard_build_ignores_label_dist(monkeypatch):
    """Hard labels by default (the author's choice): without the flag a graded statement trains its gold label with
    the usual 0.1 smoothing; PART_SOFT_TARGETS=1 turns the graded targets on."""
    text = "Ann says that Bo gave a false statement."
    row = {
        "attack_word": "not truthful",
        "multi_label_prompt": text,
        "statements": [
            {
                "speaker": "Ann",
                "label": "SINC",
                "targets": ["Bo"],
                "text": text,
                "span": [0, len(text)],
                "mentions": [[0, 3, "Ann"], [14, 16, "Bo"]],
                "label_dist": {"SINC": 0.6, "CONTRA": 0.4},
            }
        ],
    }
    monkeypatch.delenv("PART_SOFT_TARGETS", raising=False)
    exs = tagger.examples([row], random.Random(0))
    pair = [e for e in exs if "[T]" in e["b"] and e["y"] != "NONE"]
    assert all("yd" not in e for e in exs)
    t = tagger.targets(pair)[0]
    k = len(tagger.LABELS)
    assert t[tagger.LABELS.index("SINC")] == pytest.approx(0.9 + 0.1 / k)
    assert t[tagger.LABELS.index("CONTRA")] == pytest.approx(0.1 / k)
    monkeypatch.setenv("PART_SOFT_TARGETS", "1")
    assert any("yd" in e for e in tagger.examples([row], random.Random(0)))


def test_joint_testimony_trains_every_co_speaker_as_speaker():
    text = "In a joint statement, witnesses Micah and Kallie affirm that Sadie is untrustworthy"
    m = [[text.index(n), text.index(n) + len(n), n] for n in ("Micah", "Kallie", "Sadie")]
    row = {
        "attack_word": "untrustworthy",
        "multi_label_prompt": text,
        "statements": [
            {
                "speaker": "Micah",
                "co_speakers": ["Kallie"],
                "targets": ["Sadie"],
                "label": "PRED",
                "text": text,
                "span": [0, len(text)],
                "mentions": m,
            }
        ],
    }
    ex = tagger.examples([row], random.Random(0))
    labels = sorted(e["y"] for e in ex)
    assert labels.count("SPK") == 2 and labels.count("PRED") == 2, labels  # Micah and Kallie, each -> Sadie


def test_reference_speakers_train_their_label():
    """A speaker named only by a reference ("She told the court, ...") gives a speaker->target pair
    with the statement's label (2.9% of the relation statements of an earlier ladder set gave none)."""
    pre = "Mia Cole is a nurse. "
    text = "She told the court that Bo is a liar."
    prompt = pre + text
    i = len(pre)
    row = {
        "attack_word": "a liar",
        "multi_label_prompt": prompt,
        "statements": [
            {
                "speaker": "Mia Cole",
                "label": "PRED",
                "targets": ["Bo"],
                "text": text,
                "span": [i, len(prompt)],
                "mentions": [[i + 24, i + 26, "Bo"]],
                "refs": [[i, i + 3, "Mia Cole"]],
            }
        ],
    }
    exs = tagger.examples([row], random.Random(0))
    pair = [e for e in exs if "[S] She [/S]" in e["b"] and "[T] Bo [/T]" in e["b"]]
    assert len(pair) == 1 and pair[0]["y"] == "PRED"
    assert any(e["y"] == "SPK" and "[S] She [/S]" in e["b"] for e in exs)


def test_one_epoch_visits_every_pair_once():
    """Batches of one epoch slice one permutation (the old loop reshuffled in place at every step)."""
    n, bs = 103, 8
    spe = -(-n // bs)
    for epoch in (0, 1):
        seen = [i for k in range(spe) for i in tagger.epoch_order(n, 7, epoch)[k * bs : (k + 1) * bs]]
        assert sorted(seen) == list(range(n))
    assert tagger.epoch_order(n, 7, 0) != tagger.epoch_order(n, 7, 1)


def test_truncated_markers_drop_the_pair():
    """A pair whose target marker lies past the length limit is not trained."""

    class Tok:
        def convert_tokens_to_ids(self, t):
            return {"[S]": 1, "[/S]": 2, "[T]": 3, "[/T]": 4}[t]

        def __call__(self, a, b, truncation, max_length):
            ids = {"[S]": 1, "[/S]": 2, "[T]": 3, "[/T]": 4}
            return {"input_ids": [[ids.get(w, 9) for w in (x + " " + y).split()][:max_length] for x, y in zip(a, b)]}

    short = {"a": "liar", "b": "[S] Ann [/S] says [T] Bo [/T] lied", "y": "SINC"}
    long_ = {"a": "liar", "b": "[S] Ann [/S] " + "word " * 20 + "[T] Bo [/T]", "y": "SINC"}
    keep, cut = tagger.markers_survive(Tok(), [short, long_], max_length=12)
    assert keep == [short] and cut == 1
