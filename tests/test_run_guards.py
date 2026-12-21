"""Guards of a whole run: one answer identity key in every validator, names from decoded JSON statements, errors in
the prior-answers file (run 1), no model work in the initial checkpoint, the speaker filter and prompts of the fallback
reader (nfb), and smaller guards (failure count, reader deadline, self-edge). Run from the repository root."""

import json
import time

import pytest

from monologos import (
    driver,  # noqa: E402
    exact_router,  # noqa: E402
    fallback_reader,  # noqa: E402
    item_guard,  # noqa: E402
    people,  # noqa: E402
    pipeline,  # noqa: E402
)

LIG = "Witness Sofia says that the bus was red\nWitness Soﬁa says that the road was wet\n"


def both(prompt: str, names: list[str]) -> tuple[bool, list[str]]:
    """(item_guard accepts, driver.check_format problems) for one prediction."""
    row = {"id": "x", "multi_label_prompt": prompt}
    pred = {"id": "x", "binary": "no", "multi_label": names}
    try:
        item_guard._check_prediction(dict(pred), row)
        ok = True
    except ValueError:
        ok = False
    return ok, driver.check_format([row], [pred])


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setattr(people, "STRICT_SURFACE", True)


def test_ligature_names_are_two_names_in_both_validators(strict):
    assert both(LIG, ["Sofia", "Soﬁa"]) == (True, [])


@pytest.mark.parametrize("names", [["Sofia", "sofia"], ["Sofia", "Sofia "], ["Sofia", "So​fia"], [" "], ["​"]])
def test_case_space_and_invisible_variants_are_one_name_in_both_validators(strict, names):
    ok, bad = both(LIG, names)
    assert not ok and bad


def test_validators_agree_without_strict_surface(monkeypatch):
    monkeypatch.setattr(people, "STRICT_SURFACE", False)
    ok, bad = both(LIG, ["Sofia", "Soﬁa"])
    assert ok is (not bad)


def test_dedupe_names_uses_the_answer_key(strict):
    assert driver.dedupe_names(["Sofia", "SOFIA", "Soﬁa"]) == ["Sofia", "Soﬁa"]


def test_name_decoded_from_a_json_statement_passes_both_validators(strict):
    prompt = (
        '[\n  {"text": "Am\\u00e9lie reported that the bus was red"},\n  {"text": "Bo says that Am\\u00e9lie lies"}\n]'
    )
    assert "Amélie" in pipeline.prepare(prompt)  # prepare decodes it
    assert both(prompt, ["Amélie", "Bo"]) == (True, [])
    ok, bad = both(prompt, ["Zed"])
    assert not ok and bad


def test_a_bad_run1_file_gives_no_answer_instead_of_an_error(tmp_path, monkeypatch):
    f = tmp_path / "run1.jsonl"
    f.write_text(
        '{\n[]\n"x"\n{"id": 5, "binary": "yes", "multi_label": []}\n'
        '{"id": "a", "binary": "yes", "multi_label": ["Ann"]}\n{"id": "b", "binary": "maybe"}\n'
    )
    monkeypatch.setenv("PART_PRIOR_ANSWERS", str(f))
    monkeypatch.setattr(exact_router, "_RUN1", None)
    assert exact_router.prior_answer("a", "binary") == "yes" and exact_router.prior_answer("a", "multi") == ["Ann"]
    assert exact_router.prior_answer("b", "binary") is None and exact_router.prior_answer(5, "binary") is None


def test_initial_checkpoint_solves_and_reads_nothing(tmp_path, monkeypatch):
    f = tmp_path / "run1.jsonl"
    f.write_text('{"id": "a", "binary": "yes", "multi_label": ["Ann"]}\n')
    monkeypatch.setenv("PART_PRIOR_ANSWERS", str(f))
    monkeypatch.setenv("PART_FAIL_ANSWERS", "1")
    monkeypatch.setenv("PART_NFB", "1")
    monkeypatch.setattr(exact_router, "_RUN1", None)
    item_guard._FAIL.clear()

    def boom(*a, **k):
        raise AssertionError("expensive fallback work in the initial checkpoint")

    monkeypatch.setattr(exact_router, "certified_answer", boom)
    monkeypatch.setattr(fallback_reader, "answer", boom)
    a, b = {"id": "a", "multi_label_prompt": "Ann says"}, {"id": "b", "multi_label_prompt": "B says"}
    assert item_guard.fallback(a, tried=False) == {"id": "a", "binary": "yes", "multi_label": ["Ann"]}
    assert item_guard.fallback(b, tried=False) == {"id": "b", "binary": "no", "multi_label": []}
    assert item_guard._trace(b, "guard: item not completed", tried=False)["multi"]["fail_source"] == "default"
    assert not item_guard._FAIL


def test_run_guard_preseeds_without_fallback_work(tmp_path, monkeypatch):
    """The whole guard with a worker that always fails: the first checkpoint takes no expensive step; the failed
    item then takes the full chain (here: the exact step, stubbed)."""
    monkeypatch.setenv("PART_FAIL_ANSWERS", "1")
    monkeypatch.delenv("PART_PRIOR_ANSWERS", raising=False)
    monkeypatch.setattr(exact_router, "_RUN1", None)
    item_guard._FAIL.clear()
    calls = []

    def exact(prompt, multi, bare, seconds):
        calls.append(len(list(tmp_path.glob("*.pred.jsonl"))))  # the files exist before any exact solve
        return (["Ann"], {}) if multi else ("yes", {})

    monkeypatch.setattr(exact_router, "certified_answer", exact)
    rows = [{"id": "a", "binary_prompt": "p", "multi_label_prompt": "p"}]
    out, tr = tmp_path / "o.pred.jsonl", tmp_path / "o.trace.jsonl"
    item_guard.run_guard(rows, [out], [tr], ["R1"], tmp_path / "w", ["/usr/bin/false"], [], timeout=30)
    assert calls and all(c == 1 for c in calls)
    assert json.loads(out.read_text()) == {"id": "a", "binary": "yes", "multi_label": ["Ann"]}


def test_failed_reads_count_each_item_once(tmp_path):
    t = {
        "id": "a",
        "binary": {"failure": "guard: timeout", "fail_source": "prior"},
        "multi": {"fallback": "guard: timeout", "fail_source": "default"},
    }
    p = tmp_path / "t.jsonl"
    p.write_text(json.dumps(t) + "\n" + json.dumps({"id": "b", "binary": {}, "multi": {}}) + "\n")
    run = item_guard.fallback_summary([p])[0]
    assert run["failed_reads"] == 1 and run["failed_share"] == 0.5


QUOTED = (
    "The following facts:\n“Bo is lying,” Ann said.\nBo says that the door is open.\n"
    "Cy is a liar, Dee said\nWho can be believed?\n"
)


def test_speaker_filter_reads_quoted_and_postposed_frames():
    item = {"id": "x", "multi_label_prompt": QUOTED}
    assert fallback_reader.speaker_names(item, ["Ann", "Bo"])[0] == ["Ann", "Bo"]
    assert fallback_reader.speaker_names(item, ["Dee", "Cy"])[0] == ["Dee"]  # Cy is the content, not the speaker


def test_a_roster_is_no_evidence_of_speaking():
    item = {
        "id": "x",
        "multi_label_prompt": "The witnesses are Ann, Bo and Cy.\nAnn says that the bus left.\nWho can be believed?\n",
        "witnesses": ["Ann", "Bo", "Cy"],
    }
    assert fallback_reader.speaker_names(item, ["Ann", "Bo"])[0] == ["Ann"]


def test_reader_prompts_ask_for_the_rule_relation_only():
    for v in fallback_reader.VARIANTS:
        text = v.format(prop="a liar", claim="x", lines="1. Ann says that Bo is unreliable.").lower()
        for w in ("lying", "untrustworthy", "otherwise not believable", "cannot be trusted", "not credible"):
            assert w not in text
    assert "denies" in fallback_reader.NEGATIVE and "reports what someone else said" in fallback_reader.NEGATIVE


def test_a_self_attack_stays_an_edge():
    got = fallback_reader._valid(
        json.dumps({"lines": [{"n": 1, "speaker": "Anna", "target": "Anna", "claim": False}]}),
        [1],
        "anna says that anna is a liar",
    )
    assert got == {1: ("anna", "anna", False)}
    g = fallback_reader.solve(got, None, "Anna says that Anna is a liar")
    assert g["multi"] == []


def test_reader_call_has_a_total_deadline(monkeypatch):
    def slow(req, timeout):
        time.sleep(3)
        raise OSError("late")

    monkeypatch.setattr(fallback_reader.urllib.request, "urlopen", slow)
    t0 = time.monotonic()
    with pytest.raises(TimeoutError):
        fallback_reader._post("qwen3.5:4b", "x", 0.5)
    assert time.monotonic() - t0 < 1.5


# The first submitted run answered look-alike names in their Latin reading ("Anya" for the prompt's Cyrillic
# "Аnya"); a fallback from its answers must still pass the strict format check, or the whole run file is refused.
R1_ROWS = [
    {
        "id": "cyrA",
        "multi_label_prompt": "Witness Аnya says that the door is open\nWitness Lucas says that it rained\n",
    },
    {"id": "greek", "multi_label_prompt": "Witness Νora says that the door is open\nWitness Lucas says it rained\n"},
    {"id": "absent", "multi_label_prompt": "Witness Ann says that the door is open\n"},
    {"id": "both", "multi_label_prompt": "Witness Anya says that Bo lies\nWitness Аnya says that the door is open\n"},
]
R1_ANS = {"cyrA": ["Anya", "Lucas"], "greek": ["Nora", "LUCAS"], "absent": ["Zed"], "both": ["Anya"]}


@pytest.fixture
def run1_file(tmp_path, monkeypatch, strict):
    f = tmp_path / "run1.jsonl"
    f.write_text("".join(json.dumps({"id": i, "binary": "yes", "multi_label": a}) + "\n" for i, a in R1_ANS.items()))
    monkeypatch.setenv("PART_PRIOR_ANSWERS", str(f))
    monkeypatch.setenv("PART_FAIL_ANSWERS", "1")
    monkeypatch.setenv("PART_NFB", "0")
    monkeypatch.setattr(exact_router, "_RUN1", None)
    monkeypatch.setattr(exact_router, "certified_answer", lambda *a, **k: None)
    item_guard._FAIL.clear()
    item_guard._PRIOR_FIX.clear()
    return f


def test_run1_names_take_the_prompt_spelling(run1_file):
    got = {r["id"]: exact_router.prior_checked(r, "multi") for r in R1_ROWS}
    assert got == {"cyrA": ["Аnya", "Lucas"], "greek": ["Νora", "LUCAS"], "absent": [], "both": ["Anya"]}
    assert exact_router.prior_checked(R1_ROWS[0], "binary") == "yes"


@pytest.mark.parametrize("tried", [False, True])
def test_run1_fallbacks_pass_the_strict_format_check(run1_file, tried):
    """_preseed (first checkpoint) and _fail (failed, timed-out, deadline or refused items) both."""
    preds = [item_guard.fallback(r, tried) for r in R1_ROWS]
    assert driver.check_format(R1_ROWS, preds) == []
    tr = item_guard._trace(R1_ROWS[0], "guard: timeout", tried)
    assert tr["multi"]["prior_fix"] == [{"id": "cyrA", "kind": "multi", "from": "Anya", "to": "Аnya"}]


def test_v3_fail_answer_respells_run1_names(run1_file, monkeypatch):
    monkeypatch.setattr(driver, "routed", lambda *a, **k: None)

    def broken(*a, **k):
        raise TimeoutError("read over budget")

    monkeypatch.setattr(driver, "timed_read", broken)
    ans, note = driver.fail_answer(R1_ROWS[0], "multi", 1, error="TimeoutError")
    assert ans == ["Аnya", "Lucas"] and note["fail_source"] == "prior" and note["prior_fix"]
    assert driver.check_format(R1_ROWS[:1], [{"id": "cyrA", "binary": "no", "multi_label": ans}]) == []


class _NoAttacks:
    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in ments))
        return ({n: float(k == 0) for k, n in enumerate(names)}, {}) if names else ({}, {})


def _believed(lines):
    prompt = (
        "The following is a reasoning puzzle. Now consider the following facts:\n\n"
        + "\n".join(lines)
        + "\n\nBelieve each witness, unless there is believable testimony that the witness is a liar."
        "\nWho are the witnesses that are believed?"
    )
    ans = sorted(pipeline.read(prompt, _NoAttacks(), "LIT", multi=True)[0])
    return ans, driver.check_format(
        [{"id": "x", "multi_label_prompt": prompt}], [{"id": "x", "binary": "no", "multi_label": ans}]
    )


def test_a_unicode_hyphen_name_is_answered_as_written(strict):
    """normalize reads U+2010 as "-"; the answer keeps the prompt's own hyphen."""
    ans, bad = _believed(["Witness Anne‐Marie says that the bus was red", "Witness Bo says that the door is open"])
    assert ans == ["Anne‐Marie", "Bo"] and bad == []


def test_a_unicode_hyphen_name_attacked_by_name(strict):
    ans, bad = _believed(
        ["Witness Anne\u2010Marie says that the bus was red", "Witness Bo says that Anne\u2010Marie is a liar"]
    )
    assert ans == ["Bo"] and bad == []


def test_two_hyphen_forms_answer_validly(strict):
    ans, bad = _believed(
        ["Witness Anne‐Marie says that the bus was red", "Witness Anne-Marie says that the road was wet"]
    )
    assert bad == [] and "Anne-Marie" in ans


def test_two_hyphen_forms_are_two_people(strict):
    """Under strict surface U+2010/2011 inside a name stay as written (normalize) and the
    name grammar reads them as hyphens, so two hyphen forms are two people."""
    ans, _ = _believed(
        ["Witness Anne‐Marie says that the bus was red", "Witness Anne-Marie says that the road was wet"]
    )
    assert ans == ["Anne-Marie", "Anne‐Marie"]


def test_exact_recovery_stops_at_the_deadline(run1_file, monkeypatch):
    """The remaining time is taken before each exact solve, which is skipped when none is
    left and never given more than that."""
    clock = {"t": 0.0}
    calls = []

    def exact(prompt, multi, bare, seconds):
        calls.append(seconds)
        clock["t"] += 5  # each solve takes 5 s
        return None

    monkeypatch.setattr(exact_router, "certified_answer", exact)
    monkeypatch.setattr(item_guard.time, "time", lambda: clock["t"])
    monkeypatch.setenv("PART_DEADLINE", "8")
    item_guard._fail(R1_ROWS[0])
    assert calls == [8.0, 3.0]
    clock["t"] = 0.0
    item_guard._FAIL.clear()
    calls.clear()
    monkeypatch.setenv("PART_DEADLINE", "4")
    item_guard._fail(R1_ROWS[1])
    assert calls == [4.0]  # the second prompt starts past the deadline: no solve


def test_a_quoted_name_that_speaks_is_a_speaker():
    """A quoted name that speaks: "'Noah' says that ..." is no quotation followed by its speaker."""
    item = {
        "id": "x",
        "multi_label_prompt": "The facts:\n'Noah' says that the bus left.\n“Bo lies,” said Ann.\n"
        "Who can be believed?\n",
    }
    assert fallback_reader.speaker_names(item, ["'Noah'", "Ann", "Bo"])[0] == ["Noah", "Ann"]


def test_nfb_graph_identity_is_the_answer_key(strict):
    """Sofia and Soﬁa are two people under strict surface, also in the reader's graph."""
    assert fallback_reader.key("Sofia") != fallback_reader.key("Soﬁa")
    assert fallback_reader.key("Witness SOFIA's") == fallback_reader.key("sofia")


def test_preseed_and_spelling_work_once_per_item(run1_file, monkeypatch):
    """Every checkpoint rewrites all untried items: _preseed is memoised per item, and prompt_spelling builds one
    index per prompt, so a checkpoint costs no name search (pre-flight and checkpoints were once quadratic)."""
    item_guard._PRESEED.clear()
    calls = []
    real = exact_router.prior_checked
    monkeypatch.setattr(exact_router, "prior_checked", lambda r, k: calls.append((r["id"], k)) or real(r, k))
    for _ in range(5):
        for r in R1_ROWS:
            item_guard.fallback(r, tried=False)
            item_guard._trace(r, "guard: item not completed", tried=False)
    assert len(calls) == 2 * len(R1_ROWS)
    people._spelling_ctx.cache_clear()
    for n in ("Anya", "Lucas", "Zed", "Anya"):
        people.prompt_spelling(n, R1_ROWS[0]["multi_label_prompt"])
    assert people._spelling_ctx.cache_info().misses == 1
