"""The per-item supervisor (item_guard.py) as processes: run files that survive failed, killed and over-limit workers,
deadlines, chunks and fallback counts. Rows come from a regression set of the parser's development (floor set)."""

import json
import sys
import tracemalloc
from pathlib import Path

import pytest
from paths import FIX

from monologos import item_guard

FLOOR = FIX / "runs/parser/pf29h/floor-set-fixed.jsonl"


@pytest.fixture
def rows():
    with FLOOR.open() as f:
        return [json.loads(next(f)) for _ in range(3)]


def worker(tmp_path, mode):
    """Exercise actual exit, signal and timeout behavior without importing a model."""
    script = tmp_path / "worker.py"
    script.write_text(
        "import argparse,json,os,signal,sys,time\n"
        f"sys.path.insert(0, {str(Path(item_guard.__file__).parent.parent)!r})\n"
        "from monologos.item_guard import fallback\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('cmd'); p.add_argument('data')\n"
        "p.add_argument('--out'); p.add_argument('--trace'); p.add_argument('--policy')\n"
        "a,_=p.parse_known_args()\n"
        "r=json.loads(open(a.data).read())\n"
        f"mode={mode!r}\n"
        "marker=os.path.join(os.path.dirname(__file__),'first')\n"
        "first=not os.path.exists(marker)\n"
        "open(marker,'a').close()\n"
        "if first and mode=='exit': sys.exit(7)\n"
        "if first and mode=='kill': os.kill(os.getpid(),signal.SIGKILL)\n"
        "if first and mode=='timeout': time.sleep(60)\n"
        "if first and mode=='memory': bytearray(512*1024*1024)\n"
        "if first and mode=='rss': held=bytearray(96*1024*1024); time.sleep(2)\n"
        "if mode=='mapping':\n"
        "    import mmap\n"
        "    flags=mmap.MAP_PRIVATE|mmap.MAP_ANONYMOUS|getattr(mmap,'MAP_NORESERVE',0)\n"
        "    held=mmap.mmap(-1,8*2**30,flags=flags); held[0]=1; time.sleep(0.1)\n"  # above the 5,500 MiB RSS ceiling; no reservation, so small hosts allow it
        "if first and mode=='bad':\n"
        "    open(a.out.split(',')[0],'w').write('{}\\n'); sys.exit(0)\n"
        "trace={'id':r['id'],'binary':{},'multi':{}}\n"
        "if mode=='trace-memory':\n"
        "    source=r['multi_label_prompt']\n"
        "    trace['binary']['payload']=source*((8*2**20+len(source)-1)//len(source))\n"
        "for out,tr in zip(a.out.split(','),a.trace.split(',')):\n"
        "    pred={key:r[key] for key in ('id','binary','multi_label')} if mode in ('mapping','trace-memory') else fallback(r)\n"
        "    open(out,'w').write(json.dumps(pred)+'\\n')\n"
        "    open(tr,'w').write(json.dumps(trace)+'\\n')\n"
    )
    return [sys.executable, str(script)]


@pytest.mark.parametrize("mode", ["exit", "kill", "timeout", "bad"])
def test_failure_keeps_complete_files_and_later_items_run(tmp_path, rows, mode):
    outputs = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    traces = [tmp_path / "one.trace.jsonl", tmp_path / "two.trace.jsonl"]
    outcomes = item_guard.run_guard(
        rows,
        outputs,
        traces,
        ["R1", "P0"],
        tmp_path / "work",
        worker(tmp_path, mode),
        [],
        timeout=1.0,
    )
    assert outcomes[0]["status"] != "ok"
    assert all(x["status"] == "ok" for x in outcomes[1:])
    for output, trace in zip(outputs, traces, strict=True):
        predictions = [json.loads(x) for x in output.read_text().splitlines()]
        assert predictions == [item_guard.fallback(r) for r in rows]
        recorded = [json.loads(x) for x in trace.read_text().splitlines()]
        assert "fallback" in recorded[0]["binary"]
        assert recorded[1:] == [{"id": r["id"], "binary": {}, "multi": {}} for r in rows[1:]]


def test_files_exist_before_first_worker_starts(tmp_path, rows):
    out = tmp_path / "pred.jsonl"
    tr = tmp_path / "trace.jsonl"
    script = tmp_path / "check.py"
    script.write_text(
        "import json,sys\n"
        f"rows=[json.loads(x) for x in open({str(out)!r})]\n"
        f"assert len(rows)=={len(rows)}\n"
        "sys.exit(19)\n"
    )
    got = item_guard.run_guard(
        rows, [out], [tr], ["R1"], tmp_path / "work", [sys.executable, str(script)], [], timeout=2
    )
    assert all(x["returncode"] == 19 for x in got)
    assert len(out.read_text().splitlines()) == len(rows)


def test_duplicate_ids_rejected_before_output_overwrite(tmp_path, rows):
    out = tmp_path / "pred.jsonl"
    out.write_text("preserved\n")
    with pytest.raises(ValueError, match="duplicate"):
        item_guard.run_guard(
            [rows[0], rows[0]],
            [out],
            [tmp_path / "trace.jsonl"],
            ["R1"],
            tmp_path / "work",
            [sys.executable],
            [],
            timeout=1,
        )
    assert out.read_text() == "preserved\n"


def test_child_memory_limit_does_not_kill_supervisor(tmp_path, rows):
    out, tr = tmp_path / "pred.jsonl", tmp_path / "trace.jsonl"
    got = item_guard.run_guard(
        rows, [out], [tr], ["R1"], tmp_path / "work", worker(tmp_path, "memory"), [], timeout=2, memory_gb=0.125
    )
    assert got[0]["status"] == "worker-exit"
    assert all(x["status"] == "ok" for x in got[1:])
    assert len(out.read_text().splitlines()) == len(rows)


def test_child_rss_limit_preserves_run_and_continues(tmp_path, rows):
    out, tr = tmp_path / "pred.jsonl", tmp_path / "trace.jsonl"
    got = item_guard.run_guard(
        rows,
        [out],
        [tr],
        ["R1"],
        tmp_path / "work",
        worker(tmp_path, "rss"),
        [],
        timeout=3,
        memory_gb=0,
        max_rss_mib=64,
    )
    assert got[0]["status"] == "rss-limit"
    assert got[0]["returncode"] == -9
    assert got[0]["peak_rss_bytes"] > 64 * 2**20
    assert all(x["status"] == "ok" for x in got[1:])
    assert len(out.read_text().splitlines()) == len(rows)


def test_prediction_rejects_source_name_missing_from_its_prompt(tmp_path, rows):
    row = dict(rows[0])
    source_name = next(w for w in row["multi_label_prompt"].split() if w.isalpha())
    prediction = item_guard.fallback(row)
    prediction["multi_label"] = [source_name]
    path = tmp_path / "prediction.jsonl"
    path.write_text(json.dumps(prediction) + "\n")
    assert item_guard._prediction(path, row) == prediction
    row["multi_label_prompt"] = ""
    with pytest.raises(ValueError, match="prompt"):
        item_guard._prediction(path, row)


def test_successful_answers_survive_later_worker_sigkill(tmp_path, rows):
    """Retain source-derived answers before and after a real middle-worker kill."""
    script = tmp_path / "source_worker.py"
    script.write_text(
        "import argparse,json,os,signal\n"
        "p=argparse.ArgumentParser()\n"
        "p.add_argument('cmd'); p.add_argument('data')\n"
        "p.add_argument('--out'); p.add_argument('--trace'); p.add_argument('--policy')\n"
        "a,_=p.parse_known_args()\n"
        "counter=os.path.join(os.path.dirname(__file__),'invocations')\n"
        "count=int(open(counter).read()) if os.path.exists(counter) else 0\n"
        "open(counter,'w').write(str(count+1))\n"
        "if count==1: os.kill(os.getpid(),signal.SIGKILL)\n"
        "r=json.loads(open(a.data).read())\n"
        "pred={key:r[key] for key in ('id','binary','multi_label')}\n"
        "trace={'id':r['id'],'binary':{},'multi':{}}\n"
        "for out,tr in zip(a.out.split(','),a.trace.split(',')):\n"
        "    open(out,'w').write(json.dumps(pred)+'\\n')\n"
        "    open(tr,'w').write(json.dumps(trace)+'\\n')\n"
    )
    out, tr = tmp_path / "pred.jsonl", tmp_path / "trace.jsonl"
    got = item_guard.run_guard(
        rows, [out], [tr], ["R1"], tmp_path / "work", [sys.executable, str(script)], [], timeout=2
    )
    assert [x["status"] for x in got] == ["ok", "worker-exit", "ok"]
    assert got[1]["returncode"] == -9
    predictions = [json.loads(line) for line in out.read_text().splitlines()]
    for i in (0, 2):
        expected = {key: rows[i][key] for key in ("id", "binary", "multi_label")}
        assert expected != item_guard.fallback(rows[i])
        assert predictions[i] == expected
    assert predictions[1] == item_guard.fallback(rows[1])
    recorded = [json.loads(line) for line in tr.read_text().splitlines()]
    assert "fallback" not in recorded[0]["binary"]
    assert "fallback" in recorded[1]["binary"]
    assert "fallback" not in recorded[2]["binary"]


def test_default_budget_accepts_large_mapping_with_small_resident_memory(tmp_path, rows):
    """Model-style virtual mappings must not consume the resident-memory budget."""
    out, tr = tmp_path / "pred.jsonl", tmp_path / "trace.jsonl"
    got = item_guard.run_guard(
        rows[:1], [out], [tr], ["R1"], tmp_path / "work", worker(tmp_path, "mapping"), [], timeout=2
    )
    assert got[0]["status"] == "ok"
    assert 0 < got[0]["peak_rss_bytes"] < 128 * 2**20
    expected = {key: rows[0][key] for key in ("id", "binary", "multi_label")}
    assert expected != item_guard.fallback(rows[0])
    assert json.loads(out.read_text()) == expected


def test_fallback_summary_counts_each_item_once_per_run(tmp_path, rows):
    paths = [tmp_path / "partial.trace.jsonl", tmp_path / "failed.trace.jsonl"]
    partial = [{"id": r["id"], "binary": {}, "multi": {}} for r in rows]
    partial[1] = item_guard._trace(rows[1], "guard: worker-exit")
    failed = [item_guard._trace(r, "guard: timeout") for r in rows]
    for path, trace in zip(paths, [partial, failed], strict=True):
        path.write_text("".join(json.dumps(r) + "\n" for r in trace))
    got = [
        {k: run[k] for k in ("trace", "items", "fallbacks", "fallback_share")}
        for run in item_guard.fallback_summary(paths)
    ]
    assert got == [
        {"trace": str(paths[0]), "items": 3, "fallbacks": 1, "fallback_share": 1 / 3},
        {"trace": str(paths[1]), "items": 3, "fallbacks": 3, "fallback_share": 1.0},
    ]


def test_run1_substitutions_are_counted_and_listed(tmp_path, rows, monkeypatch):
    # an item that timed out and took both answers from the prior run (run 1) is a failed read
    monkeypatch.setenv("PART_FAIL_ANSWERS", "1")
    monkeypatch.setattr(item_guard, "_fail", lambda r: {"binary": ("yes", "prior"), "multi": (["X"], "prior")})
    path = tmp_path / "t.trace.jsonl"
    path.write_text(
        json.dumps(item_guard._trace(rows[0], "guard: timeout"))
        + "\n"
        + json.dumps({"id": rows[1]["id"], "binary": {}, "multi": {}})
        + "\n"
    )
    run = item_guard.fallback_summary([path])[0]
    assert run["fallbacks"] == 0 and run["substituted"] == {"prior": 1}
    assert run["substituted_ids"] == {"prior": [rows[0]["id"]]} and run["failed_share"] == 0.5


def test_gate_receipts_survive_the_worker_directory(tmp_path, rows):
    # the worker writes <trace>.gate.json in its temporary directory
    script = tmp_path / "w.py"
    script.write_text(
        "import argparse,json,sys\n"
        f"sys.path.insert(0, {str(Path(item_guard.__file__).parent.parent)!r})\n"
        "from monologos.item_guard import fallback\n"
        "p=argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('data')\n"
        "p.add_argument('--out'); p.add_argument('--trace'); p.add_argument('--policy')\n"
        "a,_=p.parse_known_args(); r=json.loads(open(a.data).read())\n"
        "for out,tr in zip(a.out.split(','),a.trace.split(',')):\n"
        "    open(out,'w').write(json.dumps(fallback(r))+'\\n')\n"
        "    open(tr,'w').write(json.dumps({'id':r['id'],'binary':{},'multi':{}})+'\\n')\n"
        "    open(tr+'.gate.json','w').write(json.dumps({'loaded': True}))\n"
    )
    work = tmp_path / "work"
    st = item_guard.run_guard(
        rows,
        [tmp_path / "p.jsonl"],
        [tmp_path / "t.jsonl"],
        ["LIT"],
        work,
        [sys.executable, str(script)],
        [],
        timeout=30,
    )
    assert [s["status"] for s in st] == ["ok"] * 3 and all(s["gate_loaded"] == [True] for s in st)
    kept = sorted((work / "gates").glob("*.gate.json"))
    assert len(kept) == 3 and all(json.loads(k.read_text())["loaded"] is True for k in kept)


def test_deadline_stops_starting_workers_and_answers_every_item(tmp_path, rows):
    # a whole-run deadline; items left get their failure answer, counted as fallbacks
    script = tmp_path / "w.py"
    script.write_text("import sys; sys.exit(9)\n")
    st = item_guard.run_guard(
        rows,
        [tmp_path / "p.jsonl"],
        [tmp_path / "t.jsonl"],
        ["LIT"],
        tmp_path / "work",
        [sys.executable, str(script)],
        [],
        timeout=30,
        deadline=0.0,
    )
    assert [s["status"] for s in st] == ["deadline"] * 3
    preds = [json.loads(x) for x in (tmp_path / "p.jsonl").read_text().splitlines()]
    assert [p["id"] for p in preds] == [r["id"] for r in rows]
    assert item_guard.fallback_summary([tmp_path / "t.jsonl"])[0]["fallbacks"] == 3


def test_parent_spools_large_item_traces_instead_of_retaining_every_trace(tmp_path, rows):
    """Eight source-derived traces must cost the parent about one trace in memory."""
    expanded = [{**rows[i % len(rows)], "id": f"{rows[i % len(rows)]['id']}:{i}"} for i in range(8)]
    command = worker(tmp_path, "trace-memory")
    out, tr = tmp_path / "pred.jsonl", tmp_path / "trace.jsonl"
    tracemalloc.start()
    try:
        got = item_guard.run_guard(expanded, [out], [tr], ["R1"], tmp_path / "work", command, [], timeout=5)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert all(x["status"] == "ok" for x in got)
    assert peak < 64 * 2**20
    assert len(out.read_text().splitlines()) == len(expanded)


def stream_worker(tmp_path, mode):
    """A --stream worker: one prediction and trace line per item; `mode` misbehaves once, on the second item."""
    script = tmp_path / "stream.py"
    script.write_text(
        "import argparse,json,os,signal,sys,time\n"
        f"sys.path.insert(0, {str(Path(item_guard.__file__).parent.parent)!r})\n"
        "from monologos.item_guard import fallback\n"
        "p=argparse.ArgumentParser(); p.add_argument('cmd'); p.add_argument('data')\n"
        "p.add_argument('--out'); p.add_argument('--trace'); p.add_argument('--policy')\n"
        "p.add_argument('--stream', action='store_true')\n"
        "a,_=p.parse_known_args(); assert a.stream and ',' not in a.out\n"
        "rows=[json.loads(x) for x in open(a.data)]\n"
        f"mode={mode!r}; marker=os.path.join(os.path.dirname(__file__),'first')\n"
        "first=not os.path.exists(marker)\n"
        "open(a.trace+'.gate.json','w').write(json.dumps({'loaded': True}))\n"
        "po,to=open(a.out,'w'),open(a.trace,'w')\n"
        "for k,r in enumerate(rows):\n"
        "    if k==1 and first:\n"
        "        open(marker,'a').close()\n"
        "        if mode=='kill': os.kill(os.getpid(),signal.SIGKILL)\n"
        "        if mode=='timeout': time.sleep(60)\n"
        "        if mode=='partial': to.write(json.dumps({'id':r['id'],'binary':{},'multi':{}})+'\\n'); to.flush(); po.write('{\"id\": '); po.flush(); os.kill(os.getpid(),signal.SIGKILL)\n"
        "        if mode=='bad': r={**r,'id':'other'}\n"
        "        if mode=='exit0': sys.exit(0)\n"
        "    to.write(json.dumps({'id':r['id'],'binary':{},'multi':{}})+'\\n'); to.flush()\n"
        "    po.write(json.dumps(fallback(r))+'\\n'); po.flush()\n"
    )
    return [sys.executable, str(script)]


def test_chunk_of_all_items_matches_one_item_per_worker(tmp_path, rows):
    a, b = tmp_path / "a", tmp_path / "b"
    one = item_guard.run_guard(
        rows, [a / "p.jsonl"], [a / "t.jsonl"], ["LIT"], a / "work", worker(tmp_path, "ok"), [], timeout=30
    )
    many = item_guard.run_guard(
        rows,
        [b / "p.jsonl"],
        [b / "t.jsonl"],
        ["LIT"],
        b / "work",
        stream_worker(tmp_path, "ok"),
        [],
        timeout=30,
        chunk=5,
    )
    assert [s["status"] for s in one] == [s["status"] for s in many] == ["ok"] * 3
    assert {s["worker"] for s in many} == {1} and all(s["gate_loaded"] == [True] for s in many)
    assert (a / "p.jsonl").read_text() == (b / "p.jsonl").read_text()
    assert (a / "t.jsonl").read_text() == (b / "t.jsonl").read_text()
    assert [g.name for g in (b / "work" / "gates").glob("*.gate.json")] == ["chunk-000001-0.gate.json"]


@pytest.mark.parametrize(
    "mode,why",
    [
        ("kill", "worker-exit"),
        ("timeout", "timeout"),
        ("partial", "worker-exit"),
        ("exit0", "invalid-output"),
        ("bad", "invalid-output"),
    ],
)
def test_chunk_keeps_finished_items_fails_the_current_one_and_requeues_the_rest(tmp_path, rows, mode, why):
    out, tr = tmp_path / "p.jsonl", tmp_path / "t.jsonl"
    st = item_guard.run_guard(
        rows, [out], [tr], ["LIT"], tmp_path / "work", stream_worker(tmp_path, mode), [], timeout=2, chunk=3
    )
    assert [s["id"] for s in st] == [r["id"] for r in rows]
    assert [s["status"] for s in st] == ["ok", why, "ok"]
    assert [s["worker"] for s in st] == ([1, 1, 1] if mode == "bad" else [1, 1, 2])
    preds = [json.loads(x) for x in out.read_text().splitlines()]
    assert preds == [item_guard.fallback(r) for r in rows]
    traces = [json.loads(x) for x in tr.read_text().splitlines()]
    assert "fallback" in traces[1]["binary"] and traces[0]["binary"] == traces[2]["binary"] == {}


def test_chunk_with_several_policies_runs_one_item_per_worker(tmp_path, rows):
    outs = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    trs = [tmp_path / "one.t.jsonl", tmp_path / "two.t.jsonl"]
    st = item_guard.run_guard(
        rows, outs, trs, ["R1", "P0"], tmp_path / "work", worker(tmp_path, "ok"), [], timeout=30, chunk=4
    )
    assert [s["status"] for s in st] == ["ok"] * 3 and "worker" not in st[0]


def test_chunk_deadline_answers_the_queue(tmp_path, rows):
    st = item_guard.run_guard(
        rows,
        [tmp_path / "p.jsonl"],
        [tmp_path / "t.jsonl"],
        ["LIT"],
        tmp_path / "work",
        stream_worker(tmp_path, "ok"),
        [],
        timeout=30,
        deadline=0.0,
        chunk=3,
    )
    assert [s["status"] for s in st] == ["deadline"] * 3
    assert len((tmp_path / "p.jsonl").read_text().splitlines()) == 3


@pytest.mark.parametrize("prefetch", [False, True])
def test_prefetch_flag_only_drops_no_prefetch(tmp_path, rows, prefetch):
    script = tmp_path / "args.py"
    script.write_text(
        "import json,sys\n"
        f"sys.path.insert(0, {str(Path(item_guard.__file__).parent.parent)!r})\n"
        "from monologos.item_guard import fallback\n"
        "a=sys.argv; out=a[a.index('--out')+1]; tr=a[a.index('--trace')+1]\n"
        "rows=[json.loads(x) for x in open(a[2])]\n"
        "open(tr+'.args','w').write(json.dumps(a))\n"
        "open(out,'w').write(''.join(json.dumps(fallback(r))+'\\n' for r in rows))\n"
        "open(tr,'w').write(''.join(json.dumps({'id':r['id'],'binary':{},'multi':{}})+'\\n' for r in rows))\n"
    )
    work = tmp_path / "work"
    seen = []
    real = item_guard.subprocess.Popen

    def spy(cmd, *a, **k):
        seen.append(cmd)
        return real(cmd, *a, **k)

    import unittest.mock

    with unittest.mock.patch.object(item_guard.subprocess, "Popen", spy):
        for chunk in (1, 3):
            item_guard.run_guard(
                rows,
                [tmp_path / f"p{chunk}.jsonl"],
                [tmp_path / f"t{chunk}.jsonl"],
                ["LIT"],
                work / str(chunk),
                [sys.executable, str(script)],
                [],
                timeout=30,
                chunk=chunk,
                prefetch=prefetch,
            )
    assert seen and all(("--no-prefetch" in c) is not prefetch for c in seen)
    assert all("--allow-fallbacks" in c for c in seen)
