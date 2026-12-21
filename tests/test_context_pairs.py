"""The hand-written context minimal pairs (tests/fixtures/claims/context_pairs.jsonl): schema, pairing, gold
recomputed from the statements, and the oracle with the most probable labels (and, for commitment items, the most
probable commitment in place of rules_reader.commits_to) reproducing the gold under R1, R2 and R3."""

import json
from collections import defaultdict

import pytest
from paths import FIX, ROOT  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    generator,  # noqa: E402
    rules_reader,  # noqa: E402
)

SET = FIX / "claims" / "context_pairs.jsonl"
ROWS = [json.loads(x) for x in SET.open()]
GROUPS = {"lie_mistake": {"SINC", "CONTRA"}, "commitment": {"commits", "neither", "denies"}}
SOURCES = {"same_speaker", "accepted_witness", "rejected_witness", "none"}
COMMIT_LAB = {"commits": "CLAIM", "neither": "MENTION", "denies": "DENY"}
POLS = ("R1", "R2", "R3")


def gold_of(stmts: list[dict]) -> dict:
    wit = {s["speaker"] for s in stmts} | {t for s in stmts for t in s["targets"]}
    spk = {s["speaker"] for s in stmts}
    claimers = {s["speaker"] for s in stmts if s["label"] == "CLAIM"}
    out = {}
    for pol, labs in generator.POLICIES.items():
        att = {(s["speaker"], t) for s in stmts for t in s["targets"] if s["label"] in labs}
        bel = rules_reader.grounded(wit, att) & spk
        out[pol] = {"binary": "yes" if bel & claimers else "no", "multi_label": sorted(bel)}
    return out


def target_label(r: dict, reading: str) -> str:
    return reading if r["group"] == "lie_mistake" else COMMIT_LAB[reading]


def test_size_and_ids():
    assert len(ROWS) == 80
    assert len({r["id"] for r in ROWS}) == len(ROWS)
    assert {r["group"] for r in ROWS} == set(GROUPS)


@pytest.mark.parametrize("r", ROWS, ids=lambda r: r["id"])
def test_schema(r):
    assert r["handwritten"] is True and r["author"] == "Claude (test only)" and r["split"] == "test"
    labs = GROUPS[r["group"]]
    assert set(r["reading"]) <= labs and abs(sum(r["reading"].values()) - 1) < 1e-6
    top, alt = sorted(r["reading"], key=lambda k: -r["reading"][k])[:2]
    assert (r["reading_top"], r["reading_alt"]) == (top, alt) and r["reading"][top] > r["reading"][alt]
    assert r["context_source"] in SOURCES and (r["context_source"] == "none") == (not r["context_lines"])
    for p in (r["binary_prompt"], r["multi_label_prompt"]):
        assert (
            "Witnesses should always be believed\nunless there is believable testimony that they are not truthful" in p
        )
        assert r["target_line"] in p and all(c["text"] in p for c in r["context_lines"])
        assert all(s["text"] in p for s in r["statements"])
    assert f"can we believe that {r['claim']}?" in r["binary_prompt"]
    tgt = [s for s in r["statements"] if s["text"] == r["target_line"]]
    assert len(tgt) == 1 and tgt[0]["speaker"] == r["target_speaker"]
    assert tgt[0]["label"] == target_label(r, top)
    if r["group"] == "commitment":
        assert not tgt[0]["targets"]
    else:
        assert tgt[0]["targets"] == [r["target_about"]]
    # the context's source is what the item says it is (the double-counting rule of the entity map): the lines about
    # the person whose reading is at stake come from the target line's speaker, or from a believed or a rejected
    # other witness
    about = r["target_about"] if r["group"] == "lie_mistake" else r["target_speaker"]
    carriers = {c["speaker"] for c in r["context_lines"] if about in c["targets"] or not c["targets"]}
    believed = set(r["gold"]["R1"]["multi_label"])
    assert r["context_attacks_R1"] == any(
        c["label"] in generator.POLICIES["R1"] and about in c["targets"] for c in r["context_lines"]
    )
    if r["context_source"] == "same_speaker":
        assert {c["speaker"] for c in r["context_lines"]} == {r["target_speaker"]}
    elif r["context_source"] == "accepted_witness":
        assert carriers and r["target_speaker"] not in carriers and carriers <= believed
    elif r["context_source"] == "rejected_witness":
        assert carriers and r["target_speaker"] not in carriers and not carriers & believed


def test_gold_from_statements():
    for r in ROWS:
        assert gold_of(r["statements"]) == r["gold"], r["id"]
        assert (r["binary"], r["multi_label"]) == (r["gold"]["R1"]["binary"], r["gold"]["R1"]["multi_label"])
        alt = [dict(s) for s in r["statements"]]
        for s in alt:
            if s["text"] == r["target_line"]:
                s["label"] = target_label(r, r["reading_alt"])
        assert gold_of(alt) == r["alt_gold"], r["id"]
        assert r["answer_sensitive"] == [p for p in POLS if r["gold"][p] != r["alt_gold"][p]], r["id"]


def test_pairs():
    by = defaultdict(list)
    for r in ROWS:
        by[r["pair_id"]].append(r)
    assert len(by) == 40
    assert sum(v[0]["group"] == "lie_mistake" for v in by.values()) == 22
    for pid, (a, b) in ((k, v) for k, v in by.items() if len(v) == 2):
        assert a["group"] == b["group"] and a["target_line"] == b["target_line"] and a["claim"] == b["claim"], pid
        assert a["context_lines"] != b["context_lines"], pid
        key = a["shift_label"]
        d = a["reading"].get(key, 0) - b["reading"].get(key, 0)
        want = ("up", "down") if d > 0.05 else ("down", "up") if d < -0.05 else ("none", "none")
        assert (a["shift"], b["shift"]) == want, pid
        assert a["flips"] == b["flips"] == (a["reading_top"] != b["reading_top"]), pid
        # outside the target and context lines, a pair's puzzles are the same
        rest = [
            [
                s
                for s in x["statements"]
                if s["text"] != x["target_line"] and s["text"] not in {c["text"] for c in x["context_lines"]}
            ]
            for x in (a, b)
        ]
        assert rest[0] == rest[1], pid
    assert all(len(v) == 2 for v in by.values())
    # every pair moves the measured probability, except the controls that should move nothing
    assert sum(v[0]["shift"] == "none" for v in by.values()) <= 3


@pytest.mark.parametrize("r", ROWS, ids=lambda r: r["id"])
def test_oracle_reproduces_gold(r, monkeypatch):
    monkeypatch.chdir(ROOT)
    from monologos import pipeline

    orc = pipeline.Oracle()
    orc.use(r)

    def commits(line: str, claim: str | None) -> bool:  # the item's most probable commitment, not the rule
        st = orc.statement(line)
        return bool(st) and st["label"] == "CLAIM"

    monkeypatch.setattr(pipeline.rules_reader, "commits_to", commits)
    for pol in POLS:
        b, _ = driver.answer(r["binary_prompt"], orc, pol, False, 60)
        m, _ = driver.answer(r["multi_label_prompt"], orc, pol, True, 60)
        assert b == r["gold"][pol]["binary"], pol
        assert sorted(m) == r["gold"][pol]["multi_label"], pol
