"""Neural fallback reader (fallback_reader.py) and its place in the failure chains (item_guard._fail, driver.fail_answer). No model is called: the
reader's HTTP call is replaced by replies built from organiser train rows."""

import json
import re
import sys
import time

import pytest
from paths import FIX, TRAIN

from monologos import (
    driver,  # noqa: E402
    fallback_reader,
    item_guard,
)

FLOOR = FIX / "runs/parser/pf29h/floor-set-fixed.jsonl"


@pytest.fixture(scope="module")
def train():
    return [json.loads(x) for x in TRAIN.open()]


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.setenv("PART_NFB", "1")
    fallback_reader._CACHE.clear()
    fallback_reader._DOWN.clear()
    yield
    fallback_reader._CACHE.clear()
    fallback_reader._DOWN.clear()


def gold_readings(row: dict) -> dict[int, tuple[str, str | None, bool]]:
    """The organiser template read by regex: the readings a perfect reader returns for a train row."""
    head, lines, q = fallback_reader.split_prompt(row["binary_prompt"])
    prop = fallback_reader.rule_property(head)
    claim = fallback_reader.claim_of(q)
    out = {}
    for i, ln in enumerate(lines, 1):
        m = re.match(r"^Witness (.+?) says that (.+?)\.?$", ln)
        assert m, ln
        spk, content = m.groups()
        t = re.match(rf"^(.+?) is {re.escape(prop)}$", content)
        out[i] = (fallback_reader.key(spk), fallback_reader.key(t.group(1)) if t else None, not t and content == claim)
    return out


def fake_post(readings_of):
    """A stand-in for fallback_reader._post: answers each chunk from readings_of(prompt) (numbered lines in the prompt)."""

    def post(model, prompt, seconds):
        nums = [int(n) for n in re.findall(r"(?m)^(\d+)\. ", prompt)]
        r = readings_of(prompt)
        return json.dumps({"lines": [{"n": n, "speaker": r[n][0], "target": r[n][1], "claim": r[n][2]} for n in nums]})

    return post


def test_split_prompt_on_train(train):
    for r in train[:300]:
        for k in ("binary_prompt", "multi_label_prompt"):
            head, lines, q = fallback_reader.split_prompt(r[k])
            assert "following facts" in head.lower()
            assert lines and all(ln.startswith("Witness ") for ln in lines)
            assert q.lower().startswith(("can we believe", "which witnesses"))


def test_solver_reproduces_train_gold(train):
    """Perfect readings through fallback_reader.solve give the organiser's answers on all 3,000 train rows."""
    for r in train:
        rd = gold_readings(r)
        _, _, q = fallback_reader.split_prompt(r["binary_prompt"])
        g = fallback_reader.solve(rd, fallback_reader.about_name(q), r["multi_label_prompt"])
        assert g["binary"] == r["binary"], r["id"]
        assert sorted(g["multi"]) == sorted(r["multi_label"]), r["id"]


def test_answer_with_a_perfect_reader(train, monkeypatch):
    for r in train[:40]:
        rd = gold_readings(r)
        monkeypatch.setattr(fallback_reader, "_post", fake_post(lambda p, rd=rd: rd))
        assert fallback_reader.answer(r, "binary") == r["binary"]
        m = fallback_reader.answer(r, "multi")
        assert sorted(m) == sorted(r["multi_label"])
        assert fallback_reader.LAST["kind"] == "multi" and "reason" not in fallback_reader.LAST


def test_one_reading_serves_both_kinds(train, monkeypatch):
    r = train[0]
    calls = []
    rd = gold_readings(r)
    post = fake_post(lambda p: rd)
    monkeypatch.setattr(fallback_reader, "_post", lambda *a: calls.append(1) or post(*a))
    fallback_reader.answer(r, "multi")
    n = len(calls)
    fallback_reader.answer(r, "binary")
    assert len(calls) == n > 0


def test_invalid_reply_is_asked_again(train, monkeypatch):
    r = train[3]
    rd = gold_readings(r)
    good = fake_post(lambda p: rd)
    seen = []

    def post(model, prompt, seconds):
        seen.append(prompt)
        if len(seen) == 1:
            return json.dumps({"lines": [{"n": 1, "speaker": "Nobody Invented", "target": None, "claim": False}]})
        return good(model, prompt, seconds)

    monkeypatch.setenv("PART_NFB_SAMPLES", "1")
    monkeypatch.setattr(fallback_reader, "_post", post)
    assert fallback_reader.answer(r, "binary") == r["binary"]
    assert "Answer every line number" in seen[1]
    assert fallback_reader.LAST["retries"] >= 1


def test_names_absent_from_the_prompt_are_rejected(train):
    r = train[0]
    _, lines, _ = fallback_reader.split_prompt(r["multi_label_prompt"])
    seen = r["multi_label_prompt"].casefold()
    nums = list(range(1, len(lines) + 1))
    rd = gold_readings(r)
    reply = {"lines": [{"n": n, "speaker": rd[n][0], "target": rd[n][1], "claim": rd[n][2]} for n in nums]}
    assert fallback_reader._valid(json.dumps(reply), nums, seen) == rd
    reply["lines"][0]["speaker"] = "zzqx"  # a single bad line drops that line only
    assert len(fallback_reader._valid(json.dumps(reply), nums, seen)) == len(nums) - 1
    for x in reply["lines"]:
        x["speaker"] = "zzqx"
    assert fallback_reader._valid(json.dumps(reply), nums, seen) is None
    assert fallback_reader._valid("not json", nums, seen) is None
    long = {"lines": [{"n": n, "speaker": lines[n - 1], "target": None, "claim": False} for n in nums]}
    assert fallback_reader._valid(json.dumps(long), nums, seen) is None  # whole lines are not names


def test_off_and_unreachable_defer(train, monkeypatch):
    r = train[0]
    monkeypatch.setenv("PART_NFB", "0")
    assert fallback_reader.answer(r, "multi") is None and fallback_reader.LAST == {"reason": "off"}
    monkeypatch.setenv("PART_NFB", "1")
    monkeypatch.setenv("PART_NFB_URL", "http://127.0.0.1:9")
    t = time.monotonic()
    assert fallback_reader.answer(r, "multi") is None
    assert "reason" in fallback_reader.LAST and time.monotonic() - t < 10
    fallback_reader._CACHE.clear()
    assert fallback_reader.answer(train[1], "multi") is None and fallback_reader.LAST["reason"] == "server unreachable"


def test_caps_defer(train, monkeypatch):
    monkeypatch.setenv("PART_NFB_MAX_LINES", "3")
    assert fallback_reader.answer(train[0], "binary") is None and "PART_NFB_MAX_LINES" in fallback_reader.LAST["reason"]
    fallback_reader._CACHE.clear()
    monkeypatch.setenv("PART_NFB_MAX_LINES", "400")
    monkeypatch.setenv("PART_NFB_SECONDS", "0.5")
    monkeypatch.setattr(fallback_reader, "_post", lambda *a: time.sleep(1) or "{}")
    assert fallback_reader.answer(train[0], "binary") is None and "over" in fallback_reader.LAST["reason"]


def test_bad_inputs_never_raise():
    for item in (
        {},
        {"id": "x"},
        {"id": "x", "multi_label_prompt": None, "binary_prompt": 7},
        {"id": "x", "multi_label_prompt": "", "binary_prompt": ""},
        None,
        "text",
    ):
        assert fallback_reader.answer(item, "multi") is None
        assert fallback_reader.answer(item, "binary") is None


def test_layout_variants_split_alike(train):
    r = train[7]
    _, base, q = fallback_reader.split_prompt(r["binary_prompt"])
    for f in (
        lambda s: s.replace("\n", "\r\n"),
        lambda s: s.replace("\n", "\r"),
        lambda s: s.replace("\n", "\n\n"),
        lambda s: s.replace("Witness ", "Witness \u200b"),
    ):
        _, lines, q2 = fallback_reader.split_prompt(f(r["binary_prompt"]))
        assert lines == base and q2 == q


def _guard_env(monkeypatch, tmp_path, run1_rows):
    from monologos import exact_router

    run1 = tmp_path / "run1.jsonl"
    run1.write_text("".join(json.dumps(x) + "\n" for x in run1_rows))
    monkeypatch.setenv("PART_FAIL_ANSWERS", "1")
    monkeypatch.setenv("PART_PRIOR_ANSWERS", str(run1))
    monkeypatch.delenv("PART_DEADLINE", raising=False)
    monkeypatch.setattr(exact_router, "_RUN1", None)
    item_guard._FAIL.clear()


ROWS = [{"id": f"u{i}", "binary_prompt": "not a puzzle", "multi_label_prompt": "not a puzzle Ann Bo"} for i in range(3)]


def test_guard_chain_is_exact_run1_nfb_default(tmp_path, monkeypatch):
    # prior answers (an earlier run, PART_PRIOR_ANSWERS) outrank nfb (R1 binary 0.901 vs 0.775); nfb answers only an
    # item they have no answer for
    _guard_env(monkeypatch, tmp_path, [{"id": "u0", "binary": "yes", "multi_label": ["Ann"]}])
    calls = []
    monkeypatch.setattr(
        fallback_reader,
        "answer",
        lambda item, kind: (
            calls.append((item["id"], kind)) or (["Bo"] if kind == "multi" else "no" if item["id"] == "u1" else None)
        ),
    )
    got = {r["id"]: item_guard._fail(r) for r in ROWS}
    assert got["u0"] == {"binary": ("yes", "prior"), "multi": (["Ann"], "prior")}
    assert got["u1"] == {"binary": ("no", "nfb"), "multi": (["Bo"], "nfb")}
    assert got["u2"] == {"binary": ("no", "default"), "multi": (["Bo"], "nfb")}  # nfb abstains on u2's binary
    assert all(i != "u0" for i, _ in calls)


def test_guard_nfb_needs_the_switch_and_time(tmp_path, monkeypatch):
    _guard_env(monkeypatch, tmp_path, [])
    monkeypatch.delenv("PART_NFB")
    monkeypatch.setattr(fallback_reader, "answer", lambda *a: pytest.fail("called while PART_NFB is unset"))
    assert item_guard._fail(ROWS[0])["multi"] == ([], "default")
    _guard_env(monkeypatch, tmp_path, [])
    monkeypatch.setenv("PART_NFB", "1")
    monkeypatch.setenv("PART_DEADLINE", str(time.time() - 1))
    monkeypatch.setattr(fallback_reader, "answer", lambda *a: pytest.fail("called past the run deadline"))
    assert item_guard._fail(ROWS[0])["binary"] == ("no", "default")


@pytest.mark.parametrize("chunk", [1, 3])
def test_guard_failed_worker_gets_nfb_after_run1(tmp_path, monkeypatch, chunk):
    _guard_env(monkeypatch, tmp_path, [{"id": "u0", "binary": "yes", "multi_label": ["Ann"]}])
    monkeypatch.setattr(fallback_reader, "answer", lambda item, kind: ["Bo"] if kind == "multi" else "no")
    fail = [sys.executable, "-c", "import sys; sys.exit(3)"]
    out, tr = tmp_path / "p.jsonl", tmp_path / "t.jsonl"
    st = item_guard.run_guard(ROWS, [out], [tr], ["LIT"], tmp_path / "w", fail, [], timeout=30, chunk=chunk)
    assert [s["status"] for s in st] == ["worker-exit"] * 3
    preds = [json.loads(x) for x in out.open()]
    assert preds[0] == {"id": "u0", "binary": "yes", "multi_label": ["Ann"]}
    assert preds[1:] == [{"id": r["id"], "binary": "no", "multi_label": ["Bo"]} for r in ROWS[1:]]
    traces = [json.loads(x) for x in tr.open()]
    assert [t["multi"]["fail_source"] for t in traces] == ["prior", "nfb", "nfb"]
    assert item_guard.fallback_summary([tr])[0]["substituted"] == {"nfb": 2, "prior": 1}


def test_v3_fail_answer_order(monkeypatch, tmp_path):
    from monologos import exact_router, pipeline

    def boom(*a, **k):
        raise TimeoutError("over 5 s")

    monkeypatch.setattr(pipeline, "read", boom)
    monkeypatch.setattr(driver, "FAIL_ANSWERS", True)
    _guard_env(monkeypatch, tmp_path, [{"id": "u0", "binary": "yes", "multi_label": ["Ann"]}])
    monkeypatch.setattr(fallback_reader, "answer", lambda item, kind: ["Bo"] if kind == "multi" else "no")
    m, g = driver.answer(ROWS[0]["multi_label_prompt"], None, "LIT", True, row=ROWS[0])
    assert m == ["Ann"] and g["fail_source"] == "prior"
    m, g = driver.answer(ROWS[1]["multi_label_prompt"], None, "LIT", True, row=ROWS[1])
    assert m == ["Bo"] and g["fail_source"] == "nfb"
    monkeypatch.delenv("PART_NFB")
    monkeypatch.setattr(exact_router, "_RUN1", None)
    m, g = driver.answer(ROWS[1]["multi_label_prompt"], None, "LIT", True, row=ROWS[1])
    assert m == [] and g["fail_source"] == "default"


def test_reader_stops_at_the_run_deadline(train, monkeypatch):
    monkeypatch.setenv("PART_DEADLINE", str(time.time() - 1))
    monkeypatch.setattr(fallback_reader, "_post", lambda *a: pytest.fail("a call past the deadline"))
    assert (
        fallback_reader.answer(train[0], "multi") is None and fallback_reader.LAST["reason"] == "run deadline reached"
    )


def test_timeout_keeps_the_finished_samples(train, monkeypatch):
    r = train[0]
    rd = gold_readings(r)
    good = fake_post(lambda p: rd)
    calls = []

    def post(model, prompt, seconds):
        calls.append(1)
        if prompt.startswith(fallback_reader.VARIANTS[0][:30]):
            return good(model, prompt, seconds)
        time.sleep(seconds + 0.01)  # every later variant runs out the clock
        return "{}"

    monkeypatch.setenv("PART_NFB_SECONDS", "2")
    monkeypatch.setattr(fallback_reader, "_post", post)
    assert sorted(fallback_reader.answer(r, "multi")) == sorted(r["multi_label"])
    assert "timeout" in fallback_reader.LAST and "reason" not in fallback_reader.LAST


def test_final_rejects_unseen_or_empty_names(train):
    r = train[0]
    g = {"multi": ["Zzqx Invented"], "binary": "maybe"}
    assert fallback_reader.final(r, g, "multi") == ([], None)  # no speaker of the item: dropped
    assert fallback_reader.LAST["speaker_filter"]["dropped"] == ["Zzqx Invented"]
    assert fallback_reader.final(r, {"multi": []}, "multi") == (None, "no believed speaker")
    assert fallback_reader.final(r, g, "binary") == (None, "no binary answer")
    g = {"multi": [r["multi_label"][0], r["multi_label"][0].upper()]}
    assert fallback_reader.final(r, g, "multi") == ([r["multi_label"][0].upper()], None)  # one spelling per name


SPEAKER_PROMPT = (
    "## Rule\n\nTestimony from any witness is considered fact unless another credible person says they lie.\n\n"
    "## Testimony\n\nStatement 1: Amari revealed that Abigail is a liar.\n"
    "Statement 2: Audrey pronounces Nora to be perjured\n"
    "Statement 3: She testified that Nora's assertion was false.\n"
    "Statement 4: In court, Daisy declared that the bus left early.\n"
    "Statement 5: According to 'Noah', the train was late.\n"
    "Statement 18: The latter contended that the apology was sincere\n\n"
    "List every witness whose testimony stands.\n"
)


def test_multi_keeps_only_speakers_without_a_roster():
    """A reader's "She", "Statement 18" and a mentioned non-speaker (Abigail, Nora) never reach the answer; speakers in
    any frame stay, edge quotes go (answer_name)."""
    item = {"id": "x", "multi_label_prompt": SPEAKER_PROMPT, "binary_prompt": SPEAKER_PROMPT}
    g = {"multi": ["Amari", "Abigail", "Audrey", "She", "Statement 18", "Daisy", "'Noah'", "Nora"], "binary": "no"}
    ans, why = fallback_reader.final(item, g, "multi")
    assert why is None and ans == ["Amari", "Audrey", "Daisy", "Noah"]
    assert fallback_reader.LAST["speaker_filter"]["by"] == "frames"


def test_multi_with_only_non_speakers_is_empty():
    item = {"id": "x", "multi_label_prompt": SPEAKER_PROMPT}
    assert fallback_reader.final(item, {"multi": ["She", "Statement 18", "Abigail"], "binary": "no"}, "multi") == (
        [],
        None,
    )


def test_a_roster_item_still_needs_speakers():  # a roster is no evidence of speaking
    prompt = (
        "The witnesses are Ann Lee, Bo Diaz and Cy Moss.\nAnn Lee says that Bo Diaz is lying.\n"
        "Cy Moss says that Dee Hart is lying.\nWho can be believed?\n"
    )
    item = {"id": "x", "multi_label_prompt": prompt, "witnesses": ["Ann Lee", "Bo Diaz", "Cy Moss"]}
    ans, _ = fallback_reader.final(item, {"multi": ["Ann Lee", "Cy Moss", "Dee Hart", "She"], "binary": "no"}, "multi")
    assert ans == ["Ann Lee", "Cy Moss"]
    assert fallback_reader.LAST["speaker_filter"]["by"] == "frames"


@pytest.mark.parametrize(
    "name,ok",
    [
        ("She", False),
        ("Statement 18", False),
        ("The latter", False),
        ("Ann Lee", True),
        ("O'Brien", True),
        ("van Kynlee", True),
        ("D’Alessia", True),
        ("Al-Hope", True),
        ("Kïñg", True),
        ("Mr. Melody", True),
        ("Agent 47", False),
        ("they", False),
    ],
)
def test_strict_name(name, ok):
    assert fallback_reader.strict_name(name) is ok
