"""Keep a complete prediction file while isolated, sequential workers process items.

Run from the repository root, using the same Python environment as pipeline.py:

    python -m monologos.item_guard DATA --out PRED --trace TRACE --work-dir WORK \
        --policy R1 --item-seconds 300 -- --scorer tagger:MODEL --device cpu

Arguments after ``--`` are forwarded to pipeline.py. The supervisor imports no models.
The default RSS ceiling is 5500 MiB; virtual mappings are unlimited. CUDA workers
can use --max-rss-mib 18432 under a 20 GiB hard cgroup limit. An optional
--memory-gb address-space limit includes mapped model files. RSS is
sampled every 50 ms and cannot prevent allocation spikes between samples.
Each worker reloads its models without an inherited tagger cache. Completed
prediction and trace objects are spooled under WORK and streamed into complete
checkpoints. Rewriting each checkpoint gives quadratic disk I/O in item count.
Fallback frequency remains in the trace and guard-status.jsonl for review.
The CLI exits 2 when the share of items whose read failed (answered by a failure
answer of any kind) exceeds --max-fallback-share (default 0.02); complete
prediction files remain available. A threshold of 1 accepts any fallback share.
Each worker's router gate receipt (<trace>.gate.json) is kept as WORK/gates/item-N-P.gate.json.
--prefetch (PART_PREFETCH=1) drops the worker's --no-prefetch. --chunk K (PART_CHUNK) gives each worker up to K items: pipeline --stream writes a line per finished item, an early
worker end gives the item in progress its failure answer and re-queues the rest (receipts: WORK/gates/chunk-N-0.gate.json).
PART_DEADLINE (epoch seconds, or --deadline): no worker starts after it, a running worker is stopped at it, and
every item left gets its failure answer (the earlier run's under PART_FAIL_ANSWERS), counted in the summary.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import subprocess
import sys
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path


def _deadline() -> float:
    """The whole run's wall-clock end (PART_DEADLINE, epoch seconds); inf when unset."""
    v = os.environ.get("PART_DEADLINE")
    return float(v) if v else math.inf


_FAIL: dict[str, dict] = {}  # row id -> per prompt (answer, step); checkpoints call fallback() repeatedly
_PRIOR_FIX: dict[str, list] = {}  # row id -> names respelled or dropped (exact_router.prior_checked), for the trace


def _fail(row: dict) -> dict:
    """For an item the worker did not complete (killed, timed out, no output), per prompt the answer and the step
    that gave it, as driver.fail_answer without the retry (the item's time is spent): exact, prior, nfb
    (PART_NFB=1, only where the earlier run has no answer), default.
    Without PART_FAIL_ANSWERS=1 every prompt gets the default [] / "no"."""
    if os.environ.get("PART_FAIL_ANSWERS") != "1":
        return {"binary": ("no", "default"), "multi": ([], "default")}
    if row["id"] not in _FAIL:
        from monologos import exact_router

        res = {}
        for kind, multi in (("binary", False), ("multi", True)):
            left = (
                _deadline() - time.time()
            )  # per prompt: no exact solve past the run's end, none longer than what is left
            ex = (
                None
                if left <= 1
                else exact_router.certified_answer(
                    row.get("multi_label_prompt" if multi else "binary_prompt"),
                    multi,
                    os.environ.get("PART_BARE_NAMES") == "1",
                    min(60.0, left),
                )
            )
            ans, step = (ex[0], "exact") if ex else (None, None)
            if ans is None:
                a = exact_router.prior_checked(row, kind)  # names valid under the format check
                if exact_router.LAST_FIX:
                    _PRIOR_FIX[row["id"]] = list(exact_router.LAST_FIX)
                ans, step = (a, "prior") if a is not None else (None, None)
            if ans is None and os.environ.get("PART_NFB") == "1" and time.time() < _deadline():  # only where the
                # earlier run has no answer; the deadline is checked again before each reader call
                try:
                    from monologos import fallback_reader

                    a = fallback_reader.answer(row, kind)
                except Exception:
                    a = None
                if (multi and isinstance(a, list) and all(isinstance(x, str) and x for x in a)) or (
                    not multi and a in ("yes", "no")
                ):
                    ans, step = a, "nfb"
            if ans is None:
                ans, step = ([] if multi else "no"), "default"
            res[kind] = (ans, step)
        _FAIL[row["id"]] = res
    return _FAIL[row["id"]]


def _preseed(row: dict) -> dict:
    """The answers of an item no worker has tried yet: the earlier run's (PART_FAIL_ANSWERS=1), else [] / "no".
    Nothing is solved or read here, so the first complete files exist at once and no model loads before a worker; an
    item that fails or is skipped at the deadline gets _fail's full chain later. Computed once per item: every
    checkpoint writes all untried items again."""
    key = (
        row["id"],
        row.get("multi_label_prompt"),
        os.environ.get("PART_FAIL_ANSWERS"),
        os.environ.get("PART_PRIOR_ANSWERS"),
    )
    if key in _PRESEED:
        return _PRESEED[key]
    res = {}
    for kind, multi in (("binary", False), ("multi", True)):
        a = None
        if os.environ.get("PART_FAIL_ANSWERS") == "1":
            from monologos import exact_router

            a = exact_router.prior_checked(row, kind)  # names valid under the format check
            if exact_router.LAST_FIX:
                _PRIOR_FIX[row["id"]] = list(exact_router.LAST_FIX)
        res[kind] = (a, "prior") if a is not None else (([] if multi else "no"), "default")
    _PRESEED[key] = res
    return res


_PRESEED: dict = {}


def fallback(row: dict, tried: bool = True) -> dict:
    f = _fail(row) if tried else _preseed(row)
    return {"id": row["id"], "binary": f["binary"][0], "multi_label": f["multi"][0]}


def _trace(row: dict, reason: str, tried: bool = True) -> dict:
    if os.environ.get("PART_FAIL_ANSWERS") != "1":
        return {"id": row["id"], "binary": {"fallback": reason}, "multi": {"fallback": reason}}
    f = _fail(row) if tried else _preseed(row)
    out = {
        "id": row["id"],
        **{
            k: (
                {"fallback": reason, "fail_source": step}
                if step == "default"
                else {"failure": reason, "fail_source": step}
            )
            for k, (_, step) in f.items()
        },
    }
    if f["multi"][1] == "prior" and row["id"] in _PRIOR_FIX:
        out["multi"]["prior_fix"] = _PRIOR_FIX[row["id"]]
    return out


def _atomic_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=path.name + ".", suffix=".part", delete=False
        ) as f:
            name = f.name
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        name = None
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)


def _one(path: Path) -> dict:
    with path.open(encoding="utf-8") as f:
        row = json.loads(f.readline())
        extra = f.readline()
    if extra or not isinstance(row, dict):
        raise ValueError("worker must write exactly one object")
    return row


def _prediction(path: Path, row: dict) -> dict:
    return _check_prediction(_one(path), row)


def _check_trace(rec: dict, row: dict) -> dict:
    if (
        not isinstance(rec, dict)
        or rec.get("id") != row["id"]
        or not isinstance(rec.get("binary"), dict)
        or not isinstance(rec.get("multi"), dict)
    ):
        raise ValueError("worker trace fields or id differ")
    return rec


def _check_prediction(pred: dict, row: dict) -> dict:
    if not isinstance(pred, dict):
        raise ValueError("worker must write one object per item")
    if set(pred) != {"id", "binary", "multi_label"} or pred["id"] != row["id"]:
        raise ValueError("worker prediction fields or id differ")
    names = pred["multi_label"]
    if pred["binary"] not in ("yes", "no") or not isinstance(names, list):
        raise ValueError("worker prediction types differ")
    # The same checks and identity key as driver.check_format (people.answer_key, people.name_in_prompt);
    # people/rules_reader use standard-library imports, no model is loaded here.
    from monologos.people import answer_key, name_in_prompt, prompt_text

    if not all(isinstance(x, str) and answer_key(x) for x in names):
        raise ValueError("worker prediction contains invalid names")
    if len({answer_key(x) for x in names}) != len(names):
        raise ValueError("worker prediction contains duplicate names")
    prompt = row.get("multi_label_prompt")
    seen = prompt_text(prompt if isinstance(prompt, str) else "")
    if not all(name_in_prompt(name, seen) for name in names):
        raise ValueError("worker prediction contains a name absent from its prompt")
    return pred


def fallback_summary(trace_paths: list[Path]) -> list[dict]:
    """Count fallback items once per run, reading one trace object at a time."""
    runs = []
    for path in trace_paths:
        items = fallbacks = 0
        substituted: dict[str, list[str]] = {}  # fail_source -> ids (exact, nfb, prior): failed reads answered
        failed_ids: set = set()  # items with a failed read in either prompt, each once
        with Path(path).open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                items += 1
                fb = "fallback" in row.get("binary", {}) or "fallback" in row.get("multi", {})
                fallbacks += fb
                if fb or any("failure" in row.get(k, {}) for k in ("binary", "multi")):
                    failed_ids.add(row.get("id"))
                srcs = {
                    row.get(k, {}).get("fail_source") for k in ("binary", "multi") if "failure" in row.get(k, {})
                } - {None}
                for src in sorted(srcs):
                    substituted.setdefault(src, []).append(row.get("id"))
        runs.append(
            {
                "trace": str(path),
                "items": items,
                "fallbacks": fallbacks,
                "fallback_share": fallbacks / items if items else 0.0,
                "substituted": {k: len(v) for k, v in substituted.items()},
                "substituted_ids": substituted,
                "failed_reads": len(failed_ids),
                "failed_share": len(failed_ids) / items if items else 0.0,
            }
        )
    return runs


def _memory(pid: int) -> tuple[int, int]:
    """Linux resident bytes and the kernel's high-water mark for this exact PID."""
    try:
        with open(f"/proc/{pid}/status", encoding="ascii") as f:
            fields = {
                parts[0]: int(parts[1]) * 1024
                for line in f
                if (parts := line.split()) and parts[0] in ("VmRSS:", "VmHWM:")
            }
    except FileNotFoundError, ProcessLookupError:
        return 0, 0
    return fields.get("VmRSS:", 0), fields.get("VmHWM:", 0)


def _cmdline(pid: int | str) -> bytes | None:
    try:
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return f.read()
    except FileNotFoundError, ProcessLookupError:
        return None


def _started(pid: int) -> bool:
    """True once the worker has replaced the supervisor's image.

    Until exec, a forked child still reports the supervisor's own pages; sampling
    them would charge the supervisor's size to the worker.
    """
    own = _cmdline(pid)
    return own is not None and own != _cmdline("self")


def run_guard(
    rows: list[dict],
    outputs: list[Path],
    traces: list[Path],
    policies: list[str],
    workdir: Path,
    worker: list[str],
    forwarded: list[str],
    *,
    timeout: float = 300,
    memory_gb: float = 0,
    max_rss_mib: float = 5500,
    deadline: float | None = None,
    chunk: int = 1,
    prefetch: bool = False,
) -> list[dict]:
    """Checkpoint successes; preserve a fallback for every failed or unstarted item.

    Only the directly owned worker PID is killed. Worker commands must not detach
    or start subprocesses: the standard pipeline worker runs in this single process.
    """
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be positive and finite")
    if not math.isfinite(memory_gb) or memory_gb < 0:
        raise ValueError("memory_gb must be nonnegative and finite")
    if not math.isfinite(max_rss_mib) or max_rss_mib < 0:
        raise ValueError("max_rss_mib must be nonnegative and finite")
    nopre = [] if prefetch else ["--no-prefetch"]  # prefetch: each item's lines scored in batches, same answers
    if chunk < 1:
        raise ValueError("chunk must be at least 1")
    if not memory_gb and not max_rss_mib:
        raise ValueError("an address-space or RSS limit is required")
    if not policies or len(outputs) != len(policies) or len(traces) != len(policies):
        raise ValueError("one output and trace required per policy")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate input ids")
    paths = [Path(p) for p in outputs + traces]
    if len({p.absolute() for p in paths}) != len(paths):
        raise ValueError("output and trace paths must be distinct")
    reserved = {"--out", "--trace", "--policy"}
    if any(arg.split("=", 1)[0] in reserved for arg in forwarded):
        raise ValueError("forwarded arguments must not override output, trace or policy")
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    spool = Path(tempfile.mkdtemp(prefix="spool-", dir=workdir))
    completed: set[int] = set()
    reasons: dict[int, str] = {}

    def spool_path(policy: int, index: int, kind: str) -> Path:
        return spool / f"{kind}-{policy}-{index}.jsonl"

    done_preds: dict[tuple[int, int], dict] = {}  # a completed item's prediction, read from its spool once

    def objects(policy: int, kind: str) -> Iterable[dict]:
        for index, row in enumerate(rows):
            if index in completed and kind == "pred":
                if (policy, index) not in done_preds:
                    done_preds[policy, index] = _one(spool_path(policy, index, kind))
                yield done_preds[policy, index]
            elif index in completed:
                yield _one(spool_path(policy, index, kind))
            elif kind == "pred":
                yield fallback(row, index in reasons)  # not yet tried: the earlier run's answer or the default only
            else:
                yield _trace(row, reasons.get(index, "guard: item not completed"), index in reasons)

    trace_every = float(os.environ.get("PART_TRACE_EVERY", "300"))  # traces run to ~120 KB an item: rewritten
    last_trace = [-math.inf]  # at most this often (seconds) and at the end, predictions at every checkpoint

    def checkpoint(final: bool = False) -> None:
        traced = final or time.monotonic() - last_trace[0] >= trace_every
        for policy, (output, trace) in enumerate(zip(outputs, traces, strict=True)):
            _atomic_jsonl(Path(output), objects(policy, "pred"))
            if traced:
                _atomic_jsonl(Path(trace), objects(policy, "trace"))
        if traced:
            last_trace[0] = time.monotonic()

    checkpoint()  # complete files exist before the first worker/model is started
    outcomes = []
    limit = int(memory_gb * 2**30)
    rss_limit = int(max_rss_mib * 2**20)
    child_env = os.environ.copy()

    def child_limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))

    end = _deadline() if deadline is None else deadline  # the whole run's wall-clock end (epoch seconds)
    gates = workdir / "gates"
    gates.mkdir(exist_ok=True)

    def run_chunks() -> None:
        """Workers of up to `chunk` items each (pipeline --stream writes one prediction and trace line per finished item).

        A finished line is checked and spooled at once. When a worker ends early (killed, timed out, crashed), the
        item it was reading gets its failure answer and the items after it go back to the queue for a new worker.
        The item limit (timeout) runs from the worker's start for its first item, from the previous line after."""
        queue = list(range(len(rows)))
        number = 0
        while queue:
            if time.time() >= end:
                for index in queue:
                    reasons[index] = "guard: deadline"
                    outcomes.append(
                        {
                            "id": rows[index]["id"],
                            "status": "deadline",
                            "returncode": None,
                            "peak_rss_bytes": 0,
                            "seconds": 0.0,
                        }
                    )
                break
            batch, number = queue[:chunk], number + 1
            worker_info = {"worker": number, "returncode": None, "peak_rss_bytes": 0}
            with tempfile.TemporaryDirectory(prefix=f"chunk-{number:06d}-", dir=workdir) as tmp:
                temp = Path(tmp)
                data = temp / "input.jsonl"
                _atomic_jsonl(data, [rows[i] for i in batch])
                out, tr = temp / "pred-0.jsonl", temp / "trace-0.jsonl"
                command = [
                    *worker,
                    "predict",
                    str(data),
                    *forwarded,
                    "--policy",
                    policies[0],
                    "--out",
                    str(out),
                    "--trace",
                    str(tr),
                    *nopre,
                    "--allow-fallbacks",
                    "--stream",
                ]
                log = workdir / f"chunk-{number:06d}.stderr"
                done = 0  # items of the batch with a line in both streams, checked (ok or invalid)
                read = {"pred": [0, ""], "trace": [0, ""]}  # stream offset, unfinished tail
                lines: dict[str, list[str]] = {"pred": [], "trace": []}
                item_start = time.monotonic()
                why = "worker-exit"

                def harvest() -> None:
                    nonlocal done, item_start
                    for kind, path in (("pred", out), ("trace", tr)):
                        if not path.exists():
                            continue
                        with path.open(encoding="utf-8") as f:
                            f.seek(read[kind][0])
                            new = f.read()
                            read[kind][0] = f.tell()
                        parts = (read[kind][1] + new).split("\n")
                        read[kind][1] = parts.pop()
                        lines[kind].extend(parts)
                    while done < len(batch) and lines["pred"] and lines["trace"]:
                        index = batch[done]
                        p, t = lines["pred"].pop(0), lines["trace"].pop(0)
                        now = time.monotonic()
                        status = {"id": rows[index]["id"], **worker_info, "status": "ok"}
                        try:
                            _check_prediction(json.loads(p), rows[index])
                            _check_trace(json.loads(t), rows[index])
                            for kind, text in (("pred", p), ("trace", t)):
                                tmp_path = spool_path(0, index, kind).with_suffix(".part")
                                tmp_path.write_text(text + "\n", encoding="utf-8")
                                tmp_path.replace(spool_path(0, index, kind))
                            completed.add(index)
                        except (OSError, ValueError) as exc:
                            status["status"] = "invalid-output"
                            status["detail"] = f"{type(exc).__name__}: {exc}"[:300]
                            reasons[index] = "guard: invalid-output"
                        status["seconds"] = round(now - item_start, 3)
                        status["log"] = str(log)
                        item_start = now
                        done += 1
                        outcomes.append(status)
                        print(json.dumps(status), file=sys.stderr, flush=True)
                        checkpoint()
                        _atomic_jsonl(workdir / "guard-status.jsonl", outcomes)

                try:
                    with log.open("wb") as stderr:
                        proc = subprocess.Popen(
                            command,
                            stdin=subprocess.DEVNULL,
                            stdout=stderr,
                            stderr=stderr,
                            env=child_env,
                            preexec_fn=child_limit if limit else None,
                        )
                        worker_info["pid"] = proc.pid
                        try:
                            execed = False
                            while proc.poll() is None:
                                execed = execed or _started(proc.pid)
                                rss, highwater = _memory(proc.pid) if execed else (0, 0)
                                worker_info["peak_rss_bytes"] = max(worker_info["peak_rss_bytes"], rss, highwater)
                                harvest()
                                if rss_limit and rss > rss_limit:
                                    why = "rss-limit"
                                    proc.kill()  # exact owned PID, never a pattern-based kill
                                    break
                                left = min(item_start + timeout - time.monotonic(), end - time.time())
                                if left <= 0:
                                    why = "timeout" if time.time() < end else "deadline"
                                    proc.kill()
                                    break
                                time.sleep(min(0.05, left))
                            worker_info["returncode"] = proc.wait()
                        except BaseException:
                            proc.kill()
                            proc.wait()
                            raise
                    harvest()  # lines finished before the worker ended
                except (OSError, subprocess.SubprocessError) as exc:
                    why = "worker-start"
                    worker_info["detail"] = f"{type(exc).__name__}: {exc}"[:300]
                receipts = []
                g = Path(str(tr) + ".gate.json")  # the worker's router gate receipt outlives the temporary directory
                if g.exists():
                    keep = gates / f"chunk-{number:06d}-0.gate.json"
                    keep.write_bytes(g.read_bytes())
                    try:
                        receipts.append(json.loads(keep.read_text(encoding="utf-8")).get("loaded") is True)
                    except OSError, ValueError:
                        receipts.append(False)
                for status in outcomes[-done:] if done else []:
                    status["gate_loaded"] = receipts
                if done < len(batch):  # the item being read gets its failure answer; the rest go back to the queue
                    if worker_info["returncode"] == 0 and why == "worker-exit":
                        why = "invalid-output"  # a clean exit without every line
                    index = batch[done]
                    reasons[index] = "guard: " + why
                    status = {
                        "id": rows[index]["id"],
                        **worker_info,
                        "status": why,
                        "gate_loaded": receipts,
                        "seconds": round(time.monotonic() - item_start, 3),
                        "log": str(log),
                    }
                    outcomes.append(status)
                    print(json.dumps(status), file=sys.stderr, flush=True)
                    done += 1
                for status in outcomes[-done:]:
                    status.update({k: v for k, v in worker_info.items() if k in ("returncode", "peak_rss_bytes")})
                queue = batch[done:] + queue[len(batch) :]
                checkpoint()
                _atomic_jsonl(workdir / "guard-status.jsonl", outcomes)

    if chunk > 1 and len(policies) == 1:
        run_chunks()
    elif chunk > 1:
        print("item_guard: --chunk needs a single policy; items run one per worker", file=sys.stderr, flush=True)
    for index, row in [] if chunk > 1 and len(policies) == 1 else enumerate(rows):
        started = time.monotonic()
        status = {"id": row["id"], "status": "worker-exit", "returncode": None, "peak_rss_bytes": 0}
        if time.time() >= end:  # past the run's end: no worker; the item keeps its failure answer
            status["status"] = "deadline"
            reasons[index] = "guard: deadline"
            status["seconds"] = 0.0
            outcomes.append(status)
            continue
        with tempfile.TemporaryDirectory(prefix=f"item-{index:06d}-", dir=workdir) as tmp:
            temp = Path(tmp)
            data = temp / "input.jsonl"
            _atomic_jsonl(data, [row])
            out = [temp / f"pred-{i}.jsonl" for i in range(len(policies))]
            tr = [temp / f"trace-{i}.jsonl" for i in range(len(policies))]
            command = [
                *worker,
                "predict",
                str(data),
                *forwarded,
                "--policy",
                ",".join(policies),
                "--out",
                ",".join(map(str, out)),
                "--trace",
                ",".join(map(str, tr)),
                *nopre,
                "--allow-fallbacks",
            ]
            log = workdir / f"item-{index:06d}.stderr"
            try:
                with log.open("wb") as stderr:
                    proc = subprocess.Popen(
                        command,
                        stdin=subprocess.DEVNULL,
                        stdout=stderr,
                        stderr=stderr,
                        env=child_env,
                        preexec_fn=child_limit if limit else None,
                    )
                    status["pid"] = proc.pid
                    try:
                        deadline = min(started + timeout, started + (end - time.time()))
                        execed = False
                        while proc.poll() is None:
                            execed = execed or _started(proc.pid)
                            rss, highwater = _memory(proc.pid) if execed else (0, 0)
                            status["peak_rss_bytes"] = max(status["peak_rss_bytes"], rss, highwater)
                            if rss_limit and rss > rss_limit:
                                status["status"] = "rss-limit"
                                proc.kill()  # exact owned PID, never a pattern-based kill
                                break
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                status["status"] = "timeout" if time.time() < end else "deadline"
                                proc.kill()
                                break
                            time.sleep(min(0.05, remaining))
                        status["returncode"] = proc.wait()
                    except BaseException:
                        # An interrupted supervisor must not leave its owned worker running.
                        proc.kill()
                        proc.wait()
                        raise
                if status["returncode"] == 0:
                    for path in out:
                        _prediction(path, row)
                    for path in tr:
                        _check_trace(_one(path), row)
                    for i in range(len(policies)):
                        out[i].replace(spool_path(i, index, "pred"))
                        tr[i].replace(spool_path(i, index, "trace"))
                    completed.add(index)
                    status["status"] = "ok"
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                status["status"] = "invalid-output" if status["returncode"] == 0 else "worker-start"
                status["detail"] = f"{type(exc).__name__}: {exc}"[:300]
            receipts = []
            for i, path in enumerate(tr):  # the worker's router gate receipt outlives the temporary directory
                g = Path(str(path) + ".gate.json")
                if g.exists():
                    keep = gates / f"item-{index:06d}-{i}.gate.json"
                    keep.write_bytes(g.read_bytes())
                    try:
                        receipts.append(json.loads(keep.read_text(encoding="utf-8")).get("loaded") is True)
                    except OSError, ValueError:
                        receipts.append(False)
            status["gate_loaded"] = receipts
            if status["status"] != "ok":
                reasons[index] = "guard: " + status["status"]
            status["seconds"] = round(time.monotonic() - started, 3)
            status["log"] = str(log)
            outcomes.append(status)
            checkpoint()
            _atomic_jsonl(workdir / "guard-status.jsonl", outcomes)
            print(json.dumps(status), file=sys.stderr, flush=True)
    checkpoint(final=True)  # items skipped at the deadline get their failure answers in the final files
    _atomic_jsonl(workdir / "guard-status.jsonl", outcomes)
    return outcomes


def main() -> None:
    argv = sys.argv[1:]
    split = argv.index("--") if "--" in argv else len(argv)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", required=True)
    parser.add_argument("--trace", required=True)
    parser.add_argument("--policy", default="R1")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--item-seconds", type=float, default=float(os.environ.get("PART_BUDGET") or 300))
    parser.add_argument(
        "--memory-gb",
        type=float,
        default=0,
        help="worker address space in GiB; 0 requires --max-rss-mib and a hard cgroup limit",
    )
    parser.add_argument(
        "--max-rss-mib", type=float, default=5500, help="sampled worker RSS ceiling in MiB (0 disables RSS ceiling)"
    )
    parser.add_argument(
        "--deadline",
        type=float,
        default=None,
        help="epoch seconds: no worker starts after it (default PART_DEADLINE, none)",
    )
    parser.add_argument(
        "--chunk",
        type=int,
        default=int(os.environ.get("PART_CHUNK") or 1),
        help="items per worker (default PART_CHUNK, 1); above 1 the worker streams a line per item "
        "and one model load serves the chunk",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        default=os.environ.get("PART_PREFETCH") == "1",
        help="let the worker batch each item's tagger calls (prefetch; default PART_PREFETCH)",
    )
    parser.add_argument(
        "--max-fallback-share",
        type=float,
        default=0.02,
        help="exit 2 above this fallback fraction while keeping complete output files; 1 accepts all",
    )
    parser.add_argument(
        "--worker-command",
        type=json.loads,
        default=[sys.executable, "-m", "monologos.driver"],
        help="JSON list replacing the default worker command (python -m monologos.driver)",
    )
    args = parser.parse_args(argv[:split])
    if not math.isfinite(args.max_fallback_share) or not 0 <= args.max_fallback_share <= 1:
        parser.error("--max-fallback-share must be between 0 and 1")
    if (
        not isinstance(args.worker_command, list)
        or not args.worker_command
        or not all(isinstance(x, str) and x for x in args.worker_command)
    ):
        parser.error("--worker-command must be a nonempty JSON list of strings")
    with args.data.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    trace_paths = [Path(x) for x in args.trace.split(",")]
    written = [Path(x).resolve() for x in args.out.split(",")] + [x.resolve() for x in trace_paths]
    if args.data.resolve() in written:
        parser.error("--out and --trace must not name the input file")
    run_guard(
        rows,
        [Path(x) for x in args.out.split(",")],
        trace_paths,
        args.policy.split(","),
        args.work_dir,
        args.worker_command,
        argv[split + 1 :],
        timeout=args.item_seconds,
        memory_gb=args.memory_gb,
        max_rss_mib=args.max_rss_mib,
        deadline=args.deadline,
        chunk=args.chunk,
        prefetch=args.prefetch,
    )
    summary = fallback_summary(trace_paths)
    print(
        json.dumps({"guard_summary": summary, "max_fallback_share": args.max_fallback_share}),
        file=sys.stderr,
        flush=True,
    )
    for path in trace_paths:  # every item answered without a completed read, with the step that answered it
        failed = []
        for line in path.open(encoding="utf-8"):
            t = json.loads(line)
            if any("fallback" in t.get(k, {}) or "failure" in t.get(k, {}) for k in ("binary", "multi")):
                failed.append({"id": t.get("id"), "binary": t.get("binary"), "multi": t.get("multi")})
        out = path.with_suffix(".failed.jsonl")
        if failed:
            out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in failed), encoding="utf-8")
        else:
            out.unlink(missing_ok=True)
    if any(run["failed_share"] > args.max_fallback_share for run in summary):
        if os.environ.get("PART_FAIL_ANSWERS") == "1":  # a warning: the files stay, the failed items are listed
            print(
                f"WARNING: failed-read share over {args.max_fallback_share:.0%}; files kept, failed items in "
                "*.failed.jsonl",
                file=sys.stderr,
                flush=True,
            )
        else:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
