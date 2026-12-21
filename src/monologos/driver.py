"""The driver: run the reader over a PART file, with time limits, the certified router and the failure answers.

`main` is `monologos pipeline` (and, with the configuration of the submitted runs, `monologos predict` and `eval`):
it loads the items, answers each prompt with `answer` (the router's certified answer, else `pipeline.read` under a
time limit, else `fail_answer`), checks the answer format and writes the predictions and the trace.

    python -m monologos.driver eval SET.jsonl --scorer oracle|oracle-pairs|tagger:DIR
        [--coref rules|maverick|combo|agree|none] [--ph names|P|canon] [--repair] [--no-fuzzy] [--thr 0.5]
        [--multi-spk P] --out PRED.jsonl [--trace T.jsonl]
    python -m monologos.driver passes SET.jsonl [--coref ...]   # pass-level scores
    python -m monologos.driver predict TEST.jsonl --scorer tagger:DIR
        --policy R1,R2,R3 --out A.jsonl,B.jsonl,C.jsonl   # one run per policy, one model load; format-checked

`monologos pipeline` takes the same arguments.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from monologos import claim_nli, generator, paths, people, pipeline, reference_reader

ROUTER = os.environ.get("PART_ROUTER") == "1"  # certified router: a prompt the exact grammar reads takes its answer
FAIL_ANSWERS = (
    os.environ.get("PART_FAIL_ANSWERS") == "1"
)  # failure answers (fail_answer) and fallbacks warned, not refused
# PART_BUDGET: seconds per item (item_guard's --item-seconds); a prompt gets a quarter of it (default --budget), so
# both prompts and one retry at twice the budget fit in the item's time. Unset: 300 s per prompt.
BUDGET = float(os.environ["PART_BUDGET"]) / 4 if os.environ.get("PART_BUDGET") else 300.0


def timed_read(prompt: object, scorer, policy: str, multi: bool, budget: float, **kw) -> tuple[object, dict]:
    """read() under a time budget (seconds); a timeout raises TimeoutError."""
    import signal

    def stop(*_):
        raise TimeoutError(f"over {budget:g} s")

    # An outer timer and handler are restored on exit, less the time spent (as Scorer.prefetch does); answer() runs
    # this on the main thread only, where signal.signal works.
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    started = time.monotonic()
    old = signal.signal(signal.SIGALRM, stop)
    try:
        signal.setitimer(signal.ITIMER_REAL, min(budget, old_timer[0]) if old_timer[0] else budget)
        if isinstance(scorer, pipeline.Scorer):
            scorer.check_prompt(prompt)
        return pipeline.read(prompt, scorer, policy, multi=multi, **kw)  # type: ignore[arg-type]
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
        if old_timer[0]:
            signal.setitimer(signal.ITIMER_REAL, max(1e-6, old_timer[0] - (time.monotonic() - started)), old_timer[1])


def fail_answer(
    item: dict, kind: str, budget: float, *, error: str, scorer=None, policy: str = "LIT", **kw
) -> tuple[object, dict]:
    """The answer to one prompt of an item (a row: id, binary_prompt, multi_label_prompt) whose read failed; kind is
    "binary" or "multi". Steps, in order:
    1 exact: the strict gate (routergate, via exact_router.certified_answer) when it certifies the prompt;
    2 retry: read() again with twice the budget;
    3 prior: an earlier run's answer to the item (PART_PRIOR_ANSWERS);
    4 nfb: fallback_reader.answer(item, kind) with PART_NFB=1, only where the earlier run has no answer (the earlier
      run's answers scored higher where both were compared: R1 binary macro-F1 0.901 against 0.775);
    5 default: [] or "no".
    The trace keeps the error and names the step in fail_source; only step 5 counts as a fallback."""
    from monologos import exact_router

    multi = kind == "multi"
    prompt = item.get("multi_label_prompt" if multi else "binary_prompt")
    # the router's strict gate, bounded; any error is an abstention; it certifies the training roster convention only
    ex = routed(prompt, multi, budget) if kw.get("roster", "out") == "out" else None
    if ex is not None:
        return ex[0], {**ex[1], "failure": error, "fail_source": "exact"}
    try:
        ans, g = timed_read(prompt, scorer, policy, multi, 2 * budget, **kw)
        return ans, {**g, "failure": error, "fail_source": "retry"}
    except Exception as e:
        retry_error = f"{type(e).__name__}: {e}"[:300]
    note = {"failure": error, "retry": retry_error}
    ans = exact_router.prior_checked(item, kind)  # names valid under the format check (people.prompt_spelling)
    if ans is not None:
        return ans, {
            **note,
            "fail_source": "prior",
            **({"prior_fix": exact_router.LAST_FIX} if exact_router.LAST_FIX else {}),
        }
    if os.environ.get("PART_NFB") == "1":
        try:
            from monologos import fallback_reader  # optional module; absent: the step is skipped
        except ImportError:
            fallback_reader = None
        if fallback_reader is not None:
            try:
                ans = fallback_reader.answer(item, kind)
            except Exception:
                ans = None
            if (multi and isinstance(ans, list) and all(isinstance(x, str) and x for x in ans)) or (
                not multi and ans in ("yes", "no")
            ):
                return ans, {**note, "fail_source": "nfb"}
    return ([] if multi else "no"), {"fallback": error, "retry": retry_error, "fail_source": "default"}


def routed(prompt: object, multi: bool, budget: float = 300) -> tuple[object, dict] | None:
    """The certified answer to a prompt (exact_router.certified_answer: only routergate's hash-checked strict gate; None
    when it does not load) under the budget, or None on abstention, error or timeout."""
    try:  # any escape from the router (e.g. a late alarm while it abstains) is an abstention
        from monologos import exact_router

        return exact_router.certified_answer(prompt, multi, people.BARE_ANSWERS, budget)
    except Exception:
        return None


def answer(
    prompt: object, scorer, policy: str, multi: bool, budget: float = 300, row: dict | None = None, **kw
) -> tuple[object, dict]:
    """read() under a time budget (seconds): on a timeout or an error the answer is "no" or [], and the trace says why.
    PART_ROUTER=1: a prompt the strict gate certifies (exact_router.certified_answer) takes its answer without read().
    PART_FAIL_ANSWERS=1: a failed read is answered by fail_answer() (row: the item, for its id). The time limit is a
    Unix interval timer, so answer() runs on the main thread of a Unix process; elsewhere it raises."""
    if threading.current_thread() is not threading.main_thread():  # signal.signal would fail and every read with it
        raise RuntimeError("pipeline.answer needs the main thread: its time limit is a SIGALRM timer")
    if ROUTER and kw.get("roster", "out") == "out":  # the gate certifies the training convention only
        ex = routed(prompt, multi, budget)
        if ex is not None:
            return ex
    try:
        return timed_read(prompt, scorer, policy, multi, budget, **kw)
    except Exception as e:
        error = f"{type(e).__name__}: {e}"[:300]
    if FAIL_ANSWERS:
        item = row if row is not None else {"multi_label_prompt" if multi else "binary_prompt": prompt}
        return fail_answer(
            item, "multi" if multi else "binary", budget, error=error, scorer=scorer, policy=policy, **kw
        )
    return ([] if multi else "no"), {"fallback": error}


def dedupe_names(names: list) -> list:
    """Each name once by the answer identity key (people.answer_key: case only, no compatibility folding), in
    first-seen order and spelling."""
    seen: set[str] = set()
    out = []
    for x in names:
        k = people.answer_key(x) if isinstance(x, str) else x
        if k not in seen:
            seen.add(k)
            out.append(x)
    return out


def check_format(rows: list[dict], preds: list[dict]) -> list[str]:
    """Problems of a submission file: one prediction per input item in the input's ids, unique ids, binary "yes" or
    "no", multi_label a list of distinct strings (ignoring case) each found in the item's multi-label prompt (ignoring
    case: an all-caps puzzle is answered in a rebuilt spelling). The prompt check is a substring test, a weak guard
    against invented names, not a name match. An empty list means the file is well formed."""
    bad = []
    if len(preds) != len(rows):
        bad.append(f"{len(preds)} predictions for {len(rows)} items")
    ids = [p.get("id") for p in preds]
    if len(set(ids)) != len(ids):
        bad.append(f"{len(ids) - len(set(ids))} duplicate ids")
    if set(ids) != {r["id"] for r in rows}:
        bad.append(f"ids differ from the input: {sorted(set(ids) ^ {r['id'] for r in rows})[:5]}")

    def seen(r: dict) -> str:  # the prompt as written, as people.normalise reads it ("Аnna" in Cyrillic: Anna) and its
        t = r.get("multi_label_prompt")  # JSON strings decoded (people.prompt_text); item_guard checks the same way
        return people.prompt_text(t if isinstance(t, str) else "")

    prompt = {r["id"]: seen(r) for r in rows}
    for p in preds:
        if set(p) != {"id", "binary", "multi_label"}:
            bad.append(f"{p.get('id')}: fields {sorted(p)}")
        if p.get("binary") not in ("yes", "no"):
            bad.append(f"{p.get('id')}: binary {p.get('binary')!r}")
        m = p.get("multi_label")
        if not isinstance(m, list) or not all(isinstance(x, str) and people.answer_key(x) for x in m):
            bad.append(f"{p.get('id')}: multi_label {m!r}")
        else:
            if len({people.answer_key(x) for x in m}) != len(
                m
            ):  # the strict-surface identity key ("Soﬁa" is not Sofia)
                bad.append(f"{p.get('id')}: duplicate names in multi_label {m!r}")
            bad += [
                f"{p.get('id')}: {x!r} not in the prompt"
                for x in m
                if not people.name_in_prompt(x, prompt.get(p.get("id"), ""))
            ]
    return bad


def refusals(
    rows: list[dict],
    preds: list[dict],
    trace: list[dict],
    allow_unseen_names: bool = False,
    max_fallback: float | None = 0.02,
) -> tuple[list[str], list[str]]:
    """(problems, warnings) of a run before it is written: check_format's problems (a name not in its prompt only a
    warning with allow_unseen_names), and more items with a fallback answer than the share max_fallback (None: any)."""
    bad, warn = check_format(rows, preds), []
    if allow_unseen_names:
        warn = [x for x in bad if x.endswith("not in the prompt")]
        bad = [x for x in bad if not x.endswith("not in the prompt")]
    fb = sum("fallback" in t.get("binary", {}) or "fallback" in t.get("multi", {}) for t in trace)
    if max_fallback is not None and fb > max_fallback * max(len(rows), 1):
        bad.append(f"{fb} of {len(rows)} items with a fallback answer (over {max_fallback:.0%})")
    return bad, warn


def failed_items(trace: list[dict]) -> list[dict]:
    """The items whose read failed in either prompt: id, per prompt the error and the fail_source step, and whether
    an answer is a fallback (the default [] / "no")."""
    out = []
    for t in trace:
        parts = {k: t.get(k, {}) for k in ("binary", "multi")}
        if any("fallback" in g or "failure" in g for g in parts.values()):
            out.append(
                {
                    "id": t.get("id"),
                    "fallback": any("fallback" in g for g in parts.values()),
                    **{
                        k: {x: g[x] for x in ("failure", "fallback", "retry", "fail_source") if x in g}
                        for k, g in parts.items()
                    },
                }
            )
    return out


def cli_fuzzy(fuzzy: bool) -> bool:
    """--no-fuzzy (a backstop in the submitted runs) is PART_NO_FUZZY=1 for every path of the process (the router
    builds People too): the one-edit typo merge is off, format noise (edge quotes) still joins one name."""
    if not fuzzy:
        people.NO_FUZZY = True
    return True


def passes(rows: list[dict], coref: str, mav, fuzzy: bool) -> dict:
    """Pass-level scores against row gold: mentions (recall and precision of gold mention spans found in the
    lines), alias clusters (gold witnesses whose forms all land in one entity, and entities holding one witness),
    references (gold refs resolved to the right witness), speakers (lines whose speaker entity is the gold one)."""
    c = Counter()
    orc = pipeline.Oracle()
    for r in rows:
        orc.use(r)
        p = pipeline.parse(r["multi_label_prompt"], True)
        ppl, lines, ments, refs, extra, _ = pipeline.build_people(p, coref, mav, fuzzy)
        gid = {e.eid: orc.gold_id(e) for e in ppl.ents}
        golds = {x for x in orc.gold_ids if x}
        f2i = orc.f2i
        # alias clusters: every gold witness maps to exactly one entity, every entity to at most one witness
        w2e: dict[str, set[int]] = {}
        for e in ppl.ents:
            ids = {f2i.get(f, f) for f in e.forms if f2i.get(f, f) in golds}
            for x in ids:
                w2e.setdefault(x, set()).add(e.eid)
            c["ent"] += 1
            c["ent_pure"] += len(ids) <= 1
        for x in golds:
            c["wit"] += 1
            c["wit_one_entity"] += len(w2e.get(x, ())) == 1
        for ln, ms, rf in zip(lines, ments, refs):
            st = orc.statement(ln)
            if not st:
                c["line_unmatched"] += 1
                continue
            gold_m = Counter(x for _, _, x in st["mentions"])
            found = Counter(gid.get(e) for _, _, e in ms)
            c["m_gold"] += sum(gold_m.values())
            c["m_found"] += sum(found.values())
            c["m_hit"] += sum((gold_m & found).values())
            ours = [r for r in ([rf] if rf else []) + extra[lines.index(ln)]]
            for a, b, x in st.get("refs", []):
                w = r["multi_label_prompt"][a:b].lower()
                hit = any(gid.get(e) == x and ln[s:t].lower() == w for s, t, e in ours)
                c["ref_gold"] += 1
                c["ref_hit"] += hit
                form = st.get("form", "")
                c[f"ref_gold:{form}"] += 1
                c[f"ref_hit:{form}"] += hit
            if st["speaker"]:
                c["spk_gold"] += 1
                names = {gid.get(e) for _, _, e in ms} | ({gid.get(rf[2])} if rf else set())
                c["spk_present"] += st["speaker"] in names

    def ratio(a, b):
        return round(c[a] / c[b], 4) if c[b] else None

    return {
        "mention_recall": ratio("m_hit", "m_gold"),
        "mention_precision": ratio("m_hit", "m_found"),
        "witness_one_entity": ratio("wit_one_entity", "wit"),
        "entity_pure": ratio("ent_pure", "ent"),
        "ref_resolved": ratio("ref_hit", "ref_gold"),
        "speaker_present": ratio("spk_present", "spk_gold"),
        "lines_unmatched": c["line_unmatched"],
        "counts": dict(c),
    }


def band_arg(s: str) -> tuple[float, float]:
    """--band LO,HI: two probabilities, LO below HI."""
    try:
        lo, hi = (float(x) for x in s.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected LO,HI, got {s!r}") from None
    if not 0 <= lo < hi <= 1:
        raise argparse.ArgumentTypeError(f"expected 0 <= LO < HI <= 1, got {s!r}")
    return lo, hi


def progress(policy: str, i: int, n: int, t0: float) -> None:
    """Items done and the time so far, on stderr: rewritten in place on a terminal, every 100 items in a log. No
    estimate of the time left: an item the router answers takes a fraction of one the reader reads."""
    tty = sys.stderr.isatty()
    if not tty and (i % 100 or i == n):  # the summary line follows the last item
        return
    end = "\r" if tty and i < n else "\n"
    print(f"{policy}: {i}/{n} items, {(time.time() - t0) / 60:.0f} min", end=end, file=sys.stderr, flush=True)


def parser() -> argparse.ArgumentParser:
    """The driver's options."""
    # no abbreviations: `monologos predict` adds the run's options after the user's, and an abbreviated user option
    # would lose to them unnoticed
    ap = argparse.ArgumentParser(
        prog="monologos pipeline",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    ap.add_argument("cmd", choices=["eval", "predict", "passes"])
    ap.add_argument("data", type=Path)
    ap.add_argument(
        "--scorer",
        default="oracle",
        help="tagger:DIR (a folder or a Hugging Face id); oracle and oracle-pairs read the gold statements of "
        "generated rows and do not work on PART files (default oracle)",
    )
    ap.add_argument("--policy", default="R1", help="attack policy, or a comma list for predict (default R1)")
    ap.add_argument("--device", default="cpu", help="cpu or cuda (default cpu)")
    ap.add_argument(
        "--coref",
        default="rules",
        choices=["rules", "maverick", "combo", "agree", "none"],
        help="pronoun resolution: rules, the Maverick model, rules then Maverick (combo), rules checked by Maverick"
        " (agree), or none (default rules)",
    )
    ap.add_argument("--mav-device", default="cpu", help="device of the Maverick coreference model")
    ap.add_argument("--ph", default="names", choices=["names", "P", "canon"], help="placeholder names the tagger sees")
    ap.add_argument(
        "--repair", action="store_true", help="drop the least probable edge of each cycle (as the pairs reader does)"
    )
    ap.add_argument(
        "--spk-min", type=float, default=0.0, help="drop speakers whose probability is below this (default 0)"
    )
    ap.add_argument("--thr", type=float, default=0.5, help="attack probability threshold")
    ap.add_argument("--multi-spk", type=float, help="extra speakers of a line at this speaker probability")
    ap.add_argument("--no-fuzzy", dest="fuzzy", action="store_false", help="keep one-edit typos of names apart")
    ap.add_argument(
        "--witnesses-field",
        action="store_true",
        help="read an item's 'witnesses' list (when the file has one) as a roster",
    )
    ap.add_argument(
        "--roster",
        default="out",
        choices=["out", "in"],
        help="listed witnesses who never testify: left out of the answer, or answered when believed",
    )
    ap.add_argument(
        "--budget",
        type=float,
        default=BUDGET,
        help="seconds per prompt before the fallback answer (default a quarter of PART_BUDGET, or 300 when unset)",
    )
    ap.add_argument(
        "--allow-unseen-names",
        action="store_true",
        help="predict: write the file although a listed name is not in its prompt (reported as warnings)",
    )
    ap.add_argument(
        "--allow-fallbacks",
        action="store_true",
        help="predict: write the file although over 2%% of the items have a fallback answer",
    )
    ap.add_argument("--no-prefetch", dest="prefetch", action="store_false", help="tagger: score line by line")
    ap.add_argument(
        "--band",
        type=band_arg,
        default=None,
        help="LO,HI: attack probabilities strictly between are uncertain attacks; the most probable answer "
        "over their readings answers (e.g. 0.2,0.8)",
    )
    ap.add_argument(
        "--claim-nli",
        default=claim_nli.MODEL,
        help="entailment model that names the claimer when no line states the claim word for word "
        "(claim_nli.py); 'off' leaves claimers to the verbatim rule",
    )
    ap.add_argument(
        "--ref-fb",
        default="off",
        help="reference backup (reference_reader.py): a reader where the rules abstain and a cross-check on the "
        "risky kinds; a disagreement is read both ways (reference_reader.configure); 'off' keeps the rules",
    )
    ap.add_argument(
        "--no-identity",
        dest="identity_on",
        action="store_false",
        help="leave look-alike names apart (default: solve them merged and apart with identity.py; the "
        "likelier reading answers)",
    )
    ap.add_argument(
        "--no-guard",
        dest="guard",
        action="store_false",
        help="leave the scorer's reading where polarity.reading disagrees",
    )
    ap.add_argument("--out", type=Path, help="answers, one JSON line per item (predict: a comma list per policy)")
    ap.add_argument("--trace", type=Path, help="each item's reading and graph, one JSON line per item")
    ap.add_argument(
        "--stream",
        action="store_true",
        help="predict: write each item's prediction and trace line to "
        "--out and --trace as soon as it is answered (one policy; item_guard --chunk reads them as they come)",
    )
    return ap


def check_args(a: argparse.Namespace) -> None:
    """Stop before any model loads on arguments a run cannot use: a missing input or training file, values out of
    range, and output files that collide with the input, each other or the reports written beside them. Makes the
    output folders."""
    if a.stream and (a.cmd != "predict" or not a.out or not a.trace or "," in str(a.policy)):
        raise SystemExit("--stream needs predict with one policy, --out and --trace")
    if not paths.TRAIN.is_file():  # the reader takes its pool of placeholder names from the training file
        raise SystemExit(
            f"{paths.TRAIN} not found: run from a source checkout (pip install -e .) or set MONOLOGOS_DATA to its data/"
        )
    if not a.data.is_file():
        raise SystemExit(f"{a.data}: no such file")
    prior = os.environ.get("PART_PRIOR_ANSWERS")
    if prior and not Path(prior).is_file():  # its answers are step 3 of the failure answers: a typo would drop them
        raise SystemExit(f"PART_PRIOR_ANSWERS={prior}: no such file")
    if not (0 < a.budget < float("inf")):  # a zero timer would switch the per-prompt limit off, not on
        raise SystemExit(f"--budget must be a positive number of seconds, not {a.budget}")
    for name, v in (("--thr", a.thr), ("--spk-min", a.spk_min), ("--multi-spk", a.multi_spk)):
        if v is not None and not 0 <= v <= 1:  # NaN fails this too
            raise SystemExit(f"{name} is a probability between 0 and 1, not {v}")
    written = [Path(x) for opt in (a.out, a.trace) if opt for x in str(opt).split(",")]
    every = [a.data.resolve(), *(x.resolve() for x in written)]
    if len(set(every)) != len(every):
        raise SystemExit("--out and --trace must name distinct files, none of them the input")
    sidecars = [x.with_suffix(".failed.jsonl") for x in written] + [x.with_suffix(".rejected.jsonl") for x in written]
    sidecars += [Path(str(x) + ".gate.json") for x in written]  # the router's receipt beside each trace
    reports = {x.resolve() for x in sidecars}
    for x in (a.data, *written):  # a report written (or removed) beside one file must not be another of the run's files
        if x.resolve() in reports:
            raise SystemExit(f"{x} is the name of a report this run writes beside --out or --trace: rename it")
    for x in written:
        if x.is_dir():
            raise SystemExit(f"{x} is a folder: --out and --trace name files")
        x.parent.mkdir(parents=True, exist_ok=True)


def load_items(a: argparse.Namespace) -> list[dict]:
    """The items of the input file, each checked for an id, both prompts and (eval) gold answers."""
    rows: list[dict] = []
    with a.data.open(encoding="utf-8-sig") as f:  # a byte-order mark and blank lines are not items
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise SystemExit(f"{a.data}:{n}: not a JSON line ({e})") from None
            r = rows[-1]
            if not isinstance(r, dict) or "id" not in r:
                raise SystemExit(f"{a.data}:{n}: an item needs an id (and binary_prompt, multi_label_prompt)")
            if not (isinstance(r["id"], (str, int)) and not isinstance(r["id"], bool)):
                raise SystemExit(f"{a.data}:{n}: the id must be a string or an integer, not {r['id']!r}")
            if not all(isinstance(r.get(k), str) for k in ("binary_prompt", "multi_label_prompt")):
                raise SystemExit(f"{a.data}:{n}: binary_prompt and multi_label_prompt must both be text")
            if a.cmd == "eval" and not ("gold" in rows[-1] or {"binary", "multi_label"} <= rows[-1].keys()):
                raise SystemExit(f"{a.data}:{n}: eval needs gold answers (binary and multi_label); use predict")
    if not rows:
        raise SystemExit(f"{a.data}: no items")
    return rows


def main(argv: list[str] | None = None) -> None:
    """The driver's command line; argv without the program name (default: sys.argv[1:])."""
    a = parser().parse_args(argv)
    check_args(a)
    a.fuzzy = cli_fuzzy(a.fuzzy)
    if ROUTER or FAIL_ANSWERS:  # the strict gate is checked once at start-up; its digests go into the run's record
        from monologos import exact_router

        gate = exact_router.gate_info()
        if a.trace:
            for tr in str(a.trace).split(","):
                Path(tr + ".gate.json").write_text(json.dumps(gate, indent=1) + "\n", encoding="utf-8")
        if a.trace and gate["loaded"]:
            print(f"routergate: loaded, digests in {str(a.trace).split(',')[0]}.gate.json", file=sys.stderr, flush=True)
        else:
            print("routergate: " + json.dumps(gate), file=sys.stderr, flush=True)
        if ROUTER and not gate["loaded"]:
            if a.cmd == "predict":  # the submitted configuration routes through the gate: without it answers differ
                raise SystemExit(
                    f"routergate did not load ({gate.get('error', 'unknown')}); its files must match their pinned "
                    "SHA-256 (check out with LF line endings), or unset PART_ROUTER to run without the router"
                )
            print(
                "routergate: NOT LOADED; PART_ROUTER certifies nothing, every prompt goes to the reader",
                file=sys.stderr,
                flush=True,
            )
    rows = load_items(a)
    mav = people.Maverick(a.mav_device) if a.coref in ("maverick", "combo", "agree") else None
    if a.cmd == "passes":
        print(json.dumps(passes(rows, a.coref, mav, a.fuzzy)))
        return
    kind, _, arg = a.scorer.partition(":")
    if kind not in ("oracle", "oracle-pairs", "tagger") or (kind == "tagger") != bool(arg):
        raise SystemExit(f"--scorer {a.scorer}: use tagger:DIR, oracle or oracle-pairs")
    if [x for x in a.policy.split(",") if x not in generator.RUN_POLICIES]:
        raise SystemExit(f"unknown policy in {a.policy!r}; known: {', '.join(generator.RUN_POLICIES)}")
    if a.cmd == "predict" and kind != "tagger":
        raise SystemExit("predict needs --scorer tagger:DIR (the oracle reads gold labels)")
    if kind == "tagger" and a.device.startswith("cuda"):
        import torch

        if not torch.cuda.is_available():
            raise SystemExit(f"--device {a.device}: no GPU is visible to torch; use --device cpu")
    scorer = (
        pipeline.Oracle()
        if kind == "oracle"
        else pipeline.OraclePairs()
        if kind == "oracle-pairs"
        else pipeline.Scorer(arg, a.device)
    )
    claim_nli.configure(a.claim_nli, a.device)
    reference_reader.configure(a.ref_fb)
    policies = a.policy.split(",")
    outs = str(a.out).split(",") if a.out else [None] * len(policies)
    traces = str(a.trace).split(",") if a.trace else [None] * len(policies)
    if len(outs) != len(policies) or len(traces) != len(policies) or (a.cmd != "predict" and len(policies) > 1):
        raise SystemExit("--policy, --out and --trace take one value each (predict: a comma list of equal length)")
    kw = {
        "coref": a.coref,
        "ph_mode": a.ph,
        "repair": a.repair,
        "mav": mav,
        "spk_min": a.spk_min,
        "fuzzy": a.fuzzy,
        "thr": a.thr,
        "multi_spk": a.multi_spk,
        "roster": a.roster,
        "guard": a.guard,
        "identity_on": a.identity_on,
        "band": a.band,
    }
    refused: list[str] = []
    for policy, out, tr in zip(policies, outs, traces):
        t0 = time.time()
        preds, trace = [], []
        with contextlib.ExitStack() as stack:  # the streamed answers and trace, closed however the loop ends
            streams = (
                tuple(stack.enter_context(open(f, "w", encoding="utf-8")) for f in (out, tr)) if a.stream else None
            )
            for i, r in enumerate(rows, 1):
                if kind in ("oracle", "oracle-pairs"):
                    scorer.use(r)
                wk = {
                    **kw,
                    "witnesses": r.get("witnesses")
                    if a.witnesses_field and isinstance(r.get("witnesses"), list)
                    else None,
                }
                if kind == "tagger":
                    if hasattr(scorer, "begin_item"):  # scorer stand-ins without per-item state
                        scorer.begin_item()
                    if a.prefetch:
                        try:
                            # Admission happens before model inference; a rejected prefetch is
                            # read normally so answer() emits the explicit budget fallback.
                            scorer.prefetch(
                                [(r.get("binary_prompt"), False), (r.get("multi_label_prompt"), True)],
                                policy,
                                budget=a.budget,
                                **wk,
                            )
                        except Exception as exc:
                            print(f"prefetch {r['id']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                            if hasattr(scorer, "begin_item"):
                                scorer.begin_item()  # discard speculative admissions after an incomplete recording pass
                b, gb = answer(r.get("binary_prompt"), scorer, policy, False, a.budget, row=r, **wk)
                m, gm = answer(r.get("multi_label_prompt"), scorer, policy, True, a.budget, row=r, **wk)
                if isinstance(m, list):
                    m = dedupe_names(m)
                preds.append({"id": r["id"], "binary": b, "multi_label": m})
                trace.append({"id": r["id"], "binary": gb, "multi": gm})
                if streams:  # the trace line first: the guard counts an item once both lines are there
                    streams[1].write(json.dumps(trace[-1], ensure_ascii=False) + "\n")
                    streams[1].flush()
                    streams[0].write(json.dumps(preds[-1], ensure_ascii=False) + "\n")
                    streams[0].flush()
                progress(policy, i, len(rows), t0)
        fallbacks = sum("fallback" in t["binary"] or "fallback" in t["multi"] for t in trace)
        routed_n = sum(
            isinstance(t[k], dict) and t[k].get("source") == "gate" for t in trace for k in ("binary", "multi")
        )
        vram = ""
        if a.device.startswith("cuda") and "torch" in sys.modules:
            vram = f", peak GPU memory {sys.modules['torch'].cuda.max_memory_reserved() / 1e9:.1f} GB"
        print(
            f"{policy}: {len(rows)} items {time.time() - t0:.0f}s, {fallbacks} with a fallback answer, "
            f"{routed_n} of {2 * len(rows)} prompts answered by the router{vram}",
            file=sys.stderr,
            flush=True,
        )
        if reference_reader.FALLBACK is not None:  # the reference backup's cost: lines read, model calls, cache hits
            print(f"{policy}: reference backup {reference_reader.FALLBACK.stats()}", file=sys.stderr, flush=True)
        if a.cmd == "predict":
            bad, warn = refusals(rows, preds, trace, a.allow_unseen_names, None if a.allow_fallbacks else 0.02)
            if FAIL_ANSWERS:  # over 2% fallbacks: a warning, the file is written, the failed items are listed
                over = [x for x in bad if "with a fallback answer" in x]
                bad = [x for x in bad if x not in over]
                warn += over
                failed = failed_items(trace)
                if out and failed:
                    Path(out).with_suffix(".failed.jsonl").write_text(
                        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in failed), encoding="utf-8"
                    )
                elif out:  # no failures: a report left by an earlier run on this path would describe that run
                    Path(out).with_suffix(".failed.jsonl").unlink(missing_ok=True)
                print(
                    f"{policy}: {len(failed)} items failed a read ({sum(x['fallback'] for x in failed)} with a "
                    "fallback answer)",
                    file=sys.stderr,
                )
            nli_errors = sum(
                "error" in ((t.get("binary") or {}).get("claim_fallback") or {}) for t in trace if isinstance(t, dict)
            )
            if nli_errors:  # the answer stands without the paraphrase check; the trace keeps the error
                warn.append(f"the claim NLI check failed on {nli_errors} items (trace: binary.claim_fallback.error)")
            for x in warn:
                print(f"{policy}: warning: {x}", file=sys.stderr)
            if bad:  # this run is refused; the next policy still runs
                rej = Path(out).with_suffix(".rejected.jsonl") if out else None
                if rej:
                    rej.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds), encoding="utf-8")
                if tr and not a.stream:  # the readings that explain the refusal
                    Path(tr).with_suffix(".rejected.jsonl").write_text(
                        "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in trace), encoding="utf-8"
                    )
                print(
                    f"{policy}: REFUSED, format check failed ({len(bad)}): "
                    + "; ".join(bad[:10])
                    + (f"; predictions in {rej}" if rej else ""),
                    file=sys.stderr,
                    flush=True,
                )
                refused.append(policy)
                continue
            print(f"{policy}: format check passed", file=sys.stderr, flush=True)
        if out and not a.stream:  # streamed files already hold every line
            Path(out).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds), encoding="utf-8")
        if tr and not a.stream:
            Path(tr).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in trace), encoding="utf-8")
    if kind == "tagger":
        scorer.t.save()
    if refused:
        raise SystemExit(f"refused runs: {', '.join(refused)}")
    if a.cmd == "eval":
        from monologos import evaluate

        res = evaluate.metrics(evaluate.item_scores(rows, preds, a.policy, a.roster))
        print(json.dumps(res))


if __name__ == "__main__":
    main()
