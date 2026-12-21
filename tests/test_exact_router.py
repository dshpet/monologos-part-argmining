"""The certified router (PART_ROUTER=1), the failure answers (PART_FAIL_ANSWERS=1, fail_answer) and the
people.gender crash on a bare possessive. Prompts come from the organiser train file."""

import json
import sys
import types

import pytest
from paths import TRAIN  # noqa: E402

from monologos import (
    driver,  # noqa: E402
    exact_router,  # noqa: E402
    people,  # noqa: E402
    pipeline,  # noqa: E402
)


@pytest.fixture(scope="module")
def rows():
    with TRAIN.open() as f:
        return [json.loads(next(f)) for _ in range(40)]


@pytest.fixture(scope="module")
def adm(rows):
    """Rows whose both prompts the exact reader answers."""
    return [
        r
        for r in rows
        if exact_router.exact(r["binary_prompt"], False) and exact_router.exact(r["multi_label_prompt"], True)
    ]


def test_gender_of_a_bare_possessive_is_none():
    assert people.core("'s") == ""
    assert people.gender("'s") is None


def test_exact_reader_matches_train_answers(rows):
    admitted = 0
    for r in rows:
        eb, em = exact_router.exact(r["binary_prompt"], False), exact_router.exact(r["multi_label_prompt"], True)
        if eb is None or em is None:  # e.g. a non-speaking target one edit from a speaker: left to pipeline
            continue
        admitted += 1
        (b, _), (m, _) = eb, em
        assert b == r["binary"]
        assert {x.casefold() for x in m} == {x.casefold() for x in r["multi_label"]}
        assert all(x in r["multi_label_prompt"] for x in m)
    assert admitted >= 30


def test_exact_reader_abstains_on_an_unparsed_line(rows):
    p = rows[0]["multi_label_prompt"]
    lines = p.splitlines()
    i = next(k for k, ln in enumerate(lines) if " that " in ln)
    lines[i] = lines[i] + " and so on; or not"
    assert exact_router.exact("\n".join(lines), True) is None
    assert exact_router.exact(None, True) is None


def _boom(*a, **k):
    raise RuntimeError("boom")


def test_default_failure_path_unchanged(monkeypatch, rows):
    monkeypatch.setattr(pipeline, "read", _boom)
    monkeypatch.setattr(driver, "ROUTER", False)
    monkeypatch.setattr(driver, "FAIL_ANSWERS", False)
    p = rows[0]["multi_label_prompt"]
    assert driver.answer(p, None, "LIT", True) == ([], {"fallback": "RuntimeError: boom"})
    assert driver.answer(p, None, "LIT", False) == ("no", {"fallback": "RuntimeError: boom"})


def test_router_answers_without_read(monkeypatch, adm):
    monkeypatch.setattr(pipeline, "read", _boom)
    monkeypatch.setattr(driver, "ROUTER", True)
    monkeypatch.setattr(exact_router, "_GATE", [])  # the reviewed routergate gate
    r = adm[1]
    m, g = driver.answer(r["multi_label_prompt"], None, "LIT", True)
    assert g["source"] == "gate" and "fallback" not in g
    assert {x.casefold() for x in m} == {x.casefold() for x in r["multi_label"]}


def test_fail_answer_exact_first(monkeypatch, adm):
    monkeypatch.setattr(exact_router, "_GATE", [])  # the reviewed routergate gate
    monkeypatch.setattr(pipeline, "read", _boom)
    monkeypatch.setattr(driver, "FAIL_ANSWERS", True)
    r = adm[2]
    b, g = driver.answer(r["binary_prompt"], None, "LIT", False)
    assert b == r["binary"] and g["fail_source"] == "exact" and g["failure"] == "RuntimeError: boom"
    assert "fallback" not in g


def test_fail_answer_retry_with_twice_the_budget(monkeypatch):
    budgets = []

    def flaky(prompt, scorer, policy, multi, budget, **kw):
        budgets.append(budget)
        if len(budgets) == 1:
            raise TimeoutError("over 5 s")
        return ["X"], {"speakers": ["X"]}

    monkeypatch.setattr(driver, "timed_read", flaky)
    monkeypatch.setattr(driver, "FAIL_ANSWERS", True)
    m, g = driver.answer("not a puzzle", None, "LIT", True, budget=5)
    assert budgets == [5, 10]
    assert m == ["X"] and g["fail_source"] == "retry" and g["failure"] == "TimeoutError: over 5 s"


def test_fail_answer_nfb_prior_default(monkeypatch, tmp_path):
    from monologos import exact_router

    monkeypatch.setattr(pipeline, "read", _boom)
    monkeypatch.setattr(driver, "FAIL_ANSWERS", True)
    monkeypatch.setattr(exact_router, "_RUN1", None)
    monkeypatch.delenv("PART_PRIOR_ANSWERS", raising=False)
    row = {"id": "x1", "binary_prompt": "not a puzzle", "multi_label_prompt": "not a puzzle about Zed and Yan"}
    seen = []
    stub = types.ModuleType("monologos.fallback_reader")
    stub.answer = lambda item, kind: seen.append((item["id"], kind)) or (["Yan"] if kind == "multi" else "yes")
    import monologos

    def use_nfb(module):  # `from monologos import fallback_reader` reads the package attribute once it is imported
        monkeypatch.setitem(sys.modules, "monologos.fallback_reader", module)
        if module is None:
            monkeypatch.delattr(monologos, "fallback_reader", raising=False)
        else:
            monkeypatch.setattr(monologos, "fallback_reader", module, raising=False)

    use_nfb(stub)
    monkeypatch.setenv("PART_NFB", "1")
    m, g = driver.answer(row["multi_label_prompt"], None, "LIT", True, row=row)
    assert m == ["Yan"] and g["fail_source"] == "nfb" and "fallback" not in g and seen == [("x1", "multi")]
    stub.answer = lambda item, kind: None  # nfb abstains, no prior answers: the default, counted as a fallback
    b, g = driver.answer(row["binary_prompt"], None, "LIT", False, row=row)
    assert b == "no" and g["fail_source"] == "default" and "fallback" in g and "retry" in g
    run1 = tmp_path / "run1.jsonl"
    run1.write_text(
        json.dumps({"id": "x1", "binary": "yes", "multi_label": ["Zed"]})
        + "\n"
        + json.dumps({"id": "x2", "answer": {"binary": "no", "multi_label": ["Ann"]}})
        + "\n"
    )
    monkeypatch.setenv("PART_PRIOR_ANSWERS", str(run1))
    monkeypatch.setattr(exact_router, "_RUN1", None)
    assert driver.answer(row["binary_prompt"], None, "LIT", False, row=row)[0] == "yes"
    m, g = driver.answer(row["multi_label_prompt"], None, "LIT", True, row=row)
    assert m == ["Zed"] and g["fail_source"] == "prior"
    assert driver.answer("p", None, "LIT", True, row={"id": "x2", "multi_label_prompt": "p Ann"})[0] == ["Ann"]
    # a prior name the prompt does not contain is dropped (exact_router.prior_checked)
    assert driver.answer("p", None, "LIT", True, row={"id": "x2", "multi_label_prompt": "p"})[0] == []
    m, g = driver.answer("p", None, "LIT", True, row={"id": "missing", "multi_label_prompt": "p"})
    assert m == [] and g["fail_source"] == "default"
    use_nfb(None)  # nfb not importable: skipped, prior answers
    assert driver.answer(row["multi_label_prompt"], None, "LIT", True, row=row)[1]["fail_source"] == "prior"
    monkeypatch.delenv("PART_NFB")
    stub.answer = lambda item, kind: ["Yan"]
    use_nfb(stub)
    assert driver.answer(row["multi_label_prompt"], None, "LIT", True, row=row)[1]["fail_source"] == "prior"


def test_failed_items_lists_every_failure():
    trace = [
        {"id": "a", "binary": {"speakers": []}, "multi": {"speakers": []}},
        {"id": "b", "binary": {"failure": "E", "fail_source": "exact"}, "multi": {"speakers": []}},
        {"id": "c", "binary": {"fallback": "E", "retry": "E2", "fail_source": "default"}, "multi": {}},
    ]
    out = driver.failed_items(trace)
    assert [x["id"] for x in out] == ["b", "c"] and [x["fallback"] for x in out] == [False, True]
    assert out[1]["binary"]["fail_source"] == "default"


def test_budget_default_and_switch(monkeypatch):
    import importlib

    monkeypatch.delenv("PART_BUDGET", raising=False)
    assert importlib.reload(driver).BUDGET == 300.0
    monkeypatch.setenv("PART_BUDGET", "1200")
    assert importlib.reload(driver).BUDGET == 300.0  # a quarter of the item budget per prompt
    monkeypatch.setenv("PART_BUDGET", "2000")
    assert importlib.reload(driver).BUDGET == 500.0
    monkeypatch.delenv("PART_BUDGET")
    importlib.reload(driver)


def test_itemguard_fallback_switch(monkeypatch, adm, tmp_path):
    from monologos import exact_router, item_guard

    r = adm[3]
    monkeypatch.delenv("PART_FAIL_ANSWERS", raising=False)
    assert item_guard.fallback(r) == {"id": r["id"], "binary": "no", "multi_label": []}
    assert item_guard._trace(r, "guard: timeout") == {
        "id": r["id"],
        "binary": {"fallback": "guard: timeout"},
        "multi": {"fallback": "guard: timeout"},
    }
    monkeypatch.setenv("PART_FAIL_ANSWERS", "1")
    monkeypatch.setattr(item_guard, "_FAIL", {})
    monkeypatch.setattr(exact_router, "_GATE", [])
    p = item_guard.fallback(r)
    assert p["binary"] == r["binary"] and {x.casefold() for x in p["multi_label"]} == {
        x.casefold() for x in r["multi_label"]
    }
    assert item_guard._trace(r, "guard: timeout")["multi"] == {"failure": "guard: timeout", "fail_source": "exact"}
    junk = {"id": "x", "binary_prompt": "not a puzzle", "multi_label_prompt": "not a puzzle about Zed"}
    monkeypatch.delenv("PART_PRIOR_ANSWERS", raising=False)
    monkeypatch.setattr(exact_router, "_RUN1", None)
    assert item_guard.fallback(junk) == {"id": "x", "binary": "no", "multi_label": []}
    assert item_guard._trace(junk, "oom")["binary"] == {"fallback": "oom", "fail_source": "default"}
    run1 = tmp_path / "run1.jsonl"
    run1.write_text(json.dumps({"id": "x", "binary": "yes", "multi_label": ["Zed"]}) + "\n")
    monkeypatch.setenv("PART_PRIOR_ANSWERS", str(run1))
    monkeypatch.setattr(exact_router, "_RUN1", None)
    monkeypatch.setattr(item_guard, "_FAIL", {})
    assert item_guard.fallback(junk) == {"id": "x", "binary": "yes", "multi_label": ["Zed"]}
    assert item_guard._trace(junk, "oom")["multi"] == {"failure": "oom", "fail_source": "prior"}


def test_router_uses_the_gate_object(monkeypatch):
    class Stub:
        @staticmethod
        def certified(prompt, kind):
            return {"answer": ["G"] if kind == "multi" else "yes", "template": "t1"} if prompt == "ok" else None

    monkeypatch.setattr(exact_router, "_GATE", [Stub])
    monkeypatch.setattr(driver, "ROUTER", True)
    monkeypatch.setattr(driver, "FAIL_ANSWERS", False)
    monkeypatch.setattr(pipeline, "read", _boom)
    assert driver.answer("ok", None, "LIT", True) == (["G"], {"template": "t1", "source": "gate"})
    assert driver.answer("ok", None, "LIT", False)[0] == "yes"
    assert driver.answer("not ok", None, "LIT", True) == ([], {"fallback": "RuntimeError: boom"})


def test_unreviewed_or_missing_gate_does_not_load(monkeypatch, tmp_path, adm):
    import shutil

    src = exact_router.gate_dir()
    for f in exact_router.GATE_FILES:
        shutil.copy(src / f, tmp_path / f)
    monkeypatch.setenv("PART_ROUTERGATE", str(tmp_path))
    monkeypatch.setattr(exact_router, "_GATE", [])
    info = exact_router.gate_info()
    assert info["loaded"] and info["sha256"] == exact_router.GATE_SHA256
    (tmp_path / "gate.py").write_text((src / "gate.py").read_text() + "\n# edited\n")
    monkeypatch.setattr(exact_router, "_GATE", [])
    assert not exact_router.gate_info()["loaded"]
    assert exact_router.certified_answer(adm[0]["multi_label_prompt"], True) is None
    (tmp_path / "check_pc.py").unlink()
    monkeypatch.setattr(exact_router, "_GATE", [])
    info = exact_router.gate_info()
    assert not info["loaded"] and info["sha256"]["check_pc.py"] is None


def test_certified_answer_off_the_main_thread_abstains(monkeypatch, adm):
    import threading

    monkeypatch.setattr(exact_router, "_GATE", [])
    out = {}

    def run():
        try:
            out["r"] = exact_router.certified_answer(adm[0]["multi_label_prompt"], True)
        except Exception as e:  # noqa: BLE001
            out["e"] = repr(e)

    th = threading.Thread(target=run)
    th.start()
    th.join()
    assert out == {"r": None}


def test_answer_off_the_main_thread_raises(monkeypatch):
    """The time limit is a SIGALRM timer: off the main thread answer() refuses instead of failing every read."""
    import threading

    monkeypatch.setattr(pipeline, "read", lambda *a, **k: (["X"], {}))
    out = {}

    def run():
        try:
            out["r"] = driver.answer("p", None, "LIT", True)
        except RuntimeError as e:
            out["e"] = str(e)

    th = threading.Thread(target=run)
    th.start()
    th.join()
    assert "main thread" in out.get("e", ""), out


@pytest.mark.parametrize("which", ["certified_answer", "timed_read"])
def test_an_outer_timer_and_handler_survive(monkeypatch, adm, which):
    import signal

    monkeypatch.setattr(exact_router, "_GATE", [])
    monkeypatch.setattr(pipeline, "read", lambda *a, **k: (["X"], {}))
    handler = lambda *_: None  # noqa: E731
    old = signal.signal(signal.SIGALRM, handler)
    try:
        signal.setitimer(signal.ITIMER_REAL, 50)
        if which == "certified_answer":
            assert exact_router.certified_answer(adm[0]["multi_label_prompt"], True) is not None
        else:
            assert driver.timed_read("p", None, "LIT", True, 300)[0] == ["X"]
        assert 0 < signal.getitimer(signal.ITIMER_REAL)[0] <= 50
        assert signal.getsignal(signal.SIGALRM) is handler
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    assert driver.timed_read("p", None, "LIT", True, 300)[0] == ["X"]
    assert signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0)


def test_colon_and_according_frames_are_not_admitted(adm):
    p = adm[0]["multi_label_prompt"]
    lines = p.splitlines()
    i = next(k for k, ln in enumerate(lines) if " says that " in ln and ln.split(" says that ")[1][:1].islower())
    head = lines[i].split(" says that ")[0].removeprefix("Witness ")
    lines[i] = head + ": " + lines[i].split(" says that ", 1)[1]  # the same testimony in the colon frame
    assert exact_router.exact("\n".join(lines), True) is None
    lines[i] = "According to " + head + ", " + lines[i].split(": ", 1)[1]
    assert exact_router.exact("\n".join(lines), True) is None


def test_non_attack_line_naming_someone_is_not_admitted(adm):
    r = adm[0]
    lines = r["multi_label_prompt"].splitlines()
    i = next(k for k, ln in enumerate(lines) if " says that " in ln and ln.split(" says that ")[1][:1].islower())
    speakers = [ln.split(" says that ")[0].split()[-1] for ln in lines if " says that " in ln]
    other = next(s for s in speakers if s not in lines[i])
    for body in (f"{other} lied", f"do not believe {other}"):
        lines[i] = lines[i].split(" says that ")[0] + " says that " + body
        assert exact_router.exact("\n".join(lines), True) is None


def test_gate_errors_and_timeouts_abstain(monkeypatch, adm):
    import time
    import types

    entered = []

    def certified(prompt, kind):
        entered.append(prompt)
        if prompt == "slow":
            time.sleep(5)
        raise KeyError("boom")

    # a loaded gate (an unpinned file would not load, so the module is set in place)
    monkeypatch.setattr(exact_router, "_GATE", [types.SimpleNamespace(certified=certified)])
    t0 = time.monotonic()
    assert exact_router.certified_answer("slow", True, budget=0.2) is None
    assert time.monotonic() - t0 < 2
    assert exact_router.certified_answer("x", True) is None
    assert entered == ["slow", "x"]  # both calls reached the gate: the timeout and the error were what abstained
    monkeypatch.setattr(driver, "ROUTER", True)
    monkeypatch.setattr(driver, "FAIL_ANSWERS", False)
    monkeypatch.setattr(pipeline, "read", _boom)
    assert driver.answer("x", None, "LIT", True) == ([], {"fallback": "RuntimeError: boom"})  # the item still answers
    monkeypatch.setattr(exact_router, "_GATE", [None])  # gate not loaded: nothing is certified, exact() never answers
    assert exact_router.certified_answer(adm[0]["multi_label_prompt"], True) is None


def test_under_timer_abstains_on_a_bad_budget_or_a_blocked_alarm():
    import signal

    from monologos import exact_router

    assert exact_router.under_timer(lambda: 1, 0) is None
    assert exact_router.under_timer(lambda: 1, float("inf")) is None
    old = signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGALRM])
    try:
        assert exact_router.under_timer(lambda: 1, 5) is None
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old)
    assert exact_router.under_timer(lambda: 1, 5) == 1


def test_the_router_is_skipped_under_the_other_roster_convention(monkeypatch):
    calls = []
    monkeypatch.setattr(driver, "ROUTER", True)
    monkeypatch.setattr(driver, "routed", lambda *a: calls.append(a) or (["G"], {"source": "gate"}))
    monkeypatch.setattr(driver, "timed_read", lambda *a, **kw: (["R"], {}))
    assert driver.answer("p", None, "LIT", True, roster="out")[0] == ["G"]
    assert driver.answer("p", None, "LIT", True, roster="in")[0] == ["R"] and len(calls) == 1
