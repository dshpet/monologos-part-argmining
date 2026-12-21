"""The certified router (PART_ROUTER=1) and the prior answers of failure answers (PART_FAIL_ANSWERS=1).

The router is the strict gate in assets/routergate (gate.py and check_pc.py, loaded only when every file matches its
pinned SHA-256): `certified_answer` returns its answer when it certifies a prompt, else None and the prompt goes to
pipeline's reader. `prior_answer` and `prior_checked` give an earlier run's answer to an item.

`exact` is the earlier exact reader the gate grew from, kept as the tests' reference: the grammar, parser and
grounded solver of a proof checker (stdlib only; it certifies all 3,000 training puzzles). It answers only when every
testimony line parses; any unsupported language raises Rejected and exact() returns None. Each spelling is one
person: no aliases, titles or typos are merged.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path


class Rejected(ValueError):
    """A stable reason code followed by optional diagnostic context."""


def require(condition: object, reason: str) -> None:
    if not condition:
        raise Rejected(reason)


def norm(text: str) -> str:
    return " ".join(text.split()).casefold()


# Deliberately small grammar: a certificate is allowed to abstain. No fallback
# guesses, lexicon-based relation substitutions, coreference, or learned assets.
RULE = re.compile(
    r"Witnesses should always be believed\s+unless there is believable testimony "
    r"that they are\s+(?P<relation>[^.\n]+)\.",
    re.I,
)
HEADER = re.compile(r"Now consider the\s+following facts:\s*", re.I)
QUESTION = re.compile(r"Final question:\s*(?P<question>.*?)\nEnd your answer with:", re.I | re.S)
SPEECH = (
    r"says|said|claims|claimed|states|stated|testifies|testified|reports|reported|"
    r"asserts|asserted|insists|insisted|argues|argued|declares|declared|alleges|alleged|"
    r"maintains|maintained|contends|contended|notes|noted|affirms|affirmed|swears|swore"
)
FRAMES = (
    re.compile(r"^(?:Witness |The witness )?(?P<speaker>.+?) (?:" + SPEECH + r")\s+that\s+(?P<body>.+)$"),
    re.compile(r"^According to (?P<speaker>[^,]+),\s*(?P<body>.+)$"),
    re.compile(r"^(?P<speaker>[^:]+):\s*(?P<body>.+)$"),
)
NAME_TOKEN = re.compile(r"[^\W\d_][\w'’.-]*\Z", re.UNICODE)
PARTICLES = frozenset(
    "van von de der den da di du del della la le bin ibn al el ten ter dos das zu bint abu ben".split()
)
NON_NAMES = frozenset(
    "he she they it this that the witness someone somebody nobody everyone counsel prosecutor defence defense".split()
)


def name_ok(name: str) -> bool:
    parts = name.split()
    return (
        bool(parts)
        and norm(name) not in NON_NAMES
        and parts[0].casefold() not in NON_NAMES
        and all(NAME_TOKEN.fullmatch(p) and (p[0].isupper() or p in PARTICLES or not p[0].islower()) for p in parts)
    )


def unquote(text: str) -> str:
    text = text.strip()
    for left, right in (('"', '"'), ("“", "”"), ("'", "'"), ("‘", "’")):
        if text.startswith(left) and text.endswith(right):
            return text[1:-1].strip()
    return text


def parse_prompt(prompt: str, multi: bool) -> dict:
    """Reconstruct all supported testimony, speakers and literal edges from text."""
    require(isinstance(prompt, str) and bool(prompt), "prompt_type")
    rules = list(RULE.finditer(prompt))
    require(len(rules) == 1, "rule_unsupported_or_ambiguous")
    rule = rules[0]
    header = HEADER.search(prompt, rule.end())
    question = QUESTION.search(prompt)
    require(header is not None and question is not None, "layout_unsupported")
    assert header is not None and question is not None
    require(rule.end() <= header.start() < header.end() < question.start(), "layout_order")
    # Extra instructions in these regions would need their own semantics.
    require(not prompt[rule.end() : header.start()].strip(), "extra_rule_instruction")
    prefix = norm(prompt[: rule.start()])
    require(prefix in ("", "the following is a reasoning puzzle."), "preamble_unsupported")
    q = norm(question.group("question"))
    trailer = prompt[question.end() :]
    if multi:
        require(q == "which witnesses can be believed?", "multi_question_unsupported")
        require(
            re.fullmatch(
                r'\s*"Answer: list of names that can be believed"\.\s*'
                r"(?:E\.g\. Answer: \['[^'\n]+', '[^'\n]+'\]\.?)?\s*",
                trailer,
            ),
            "trailer_unsupported",
        )
        claim = None
    else:
        match = re.fullmatch(r"can we believe that\s+(.+)\?", q)
        require(match is not None, "binary_question_unsupported")
        assert match is not None
        claim = match.group(1)
        require(re.fullmatch(r'\s*"Answer: yes or no"\.\s*', trailer), "trailer_unsupported")
    relation = rule.group("relation").strip()
    statements, edges, claimers = [], [], set()
    edge_spans = {}
    cursor = 0
    for li, raw in enumerate(prompt.splitlines(keepends=True)):
        line = raw.rstrip("\r\n")
        start, end = cursor, cursor + len(line)
        cursor += len(raw)
        if end <= header.end() or start >= question.start() or not line.strip():
            continue
        # A wrapped physical line or a joined sentence is rejected; no silent
        # discarding of a testimony the independent parser does not understand.
        require(start >= header.end() and end <= question.start(), "testimony_boundary")
        match = next((m for pattern in FRAMES if (m := pattern.fullmatch(line.strip()))), None)
        require(match is not None, "statement_frame_unsupported")
        assert match is not None
        speaker, body = match.group("speaker").strip(), match.group("body").strip()
        require(name_ok(speaker), "speaker_name_unsupported")
        indent = len(line) - len(line.lstrip())
        speaker_start = indent + match.start("speaker")
        source_span = [speaker_start, speaker_start + len(speaker)]
        statement = {"line_index": li, "text": line, "speaker": speaker, "body": body}
        statements.append(statement)
        core = unquote(body).rstrip(".").strip()
        require(not re.search(r"[!?;\n]|(?<!\d)[.:]|[.:](?!\d)", core), "statement_compound_unsupported")
        require(not re.search(r"\b(?:" + SPEECH + r")\b", core, re.I), "statement_nested_speech")
        require(
            not re.search(r"\b(?:and|or|if|unless|whether|because|but)\b", core, re.I), "statement_scope_unsupported"
        )
        # A literal edge must be the whole unqualified assertion. Occurrence of
        # the rule phrase inside a denial, quotation, hedge, or larger clause is
        # insufficient. Refuse rather than deciding those scopes heuristically.
        attack = re.fullmatch(
            r"(?P<target>.+?)\s+(?:is|was|are|were)\s+(?P<relation>" + re.escape(relation) + ")", core, re.I
        )
        if attack:
            target = attack.group("target").strip()
            require(name_ok(target), "attack_target_unsupported")
            edges.append((speaker, target, li))
            body_start = indent + match.start("body")
            core_start = line.index(core, body_start)
            target_start = core_start + attack.start("target")
            edge_spans[(speaker, target, li)] = {
                "source_span": source_span,
                "target_span": [target_start, target_start + len(target)],
                "relation_span": [core_start + attack.start("relation"), core_start + attack.end("relation")],
            }
        elif re.search(r"(?<!\w)" + re.escape(relation) + r"(?!\w)", body, re.I):
            raise Rejected("relation_scope_unsupported")
        if not multi:
            assert isinstance(claim, str)
            if norm(core) == claim:
                claimers.add(speaker)
            elif claim in norm(core):
                raise Rejected("claim_scope_unsupported")
    require(bool(statements), "no_testimony")
    spellings = {s["speaker"] for s in statements} | {b for _, b, _ in edges}
    require(len(spellings) == len({s.casefold() for s in spellings}), "identity_case_collision")
    return {
        "rule": relation,
        "rule_span": list(rule.span("relation")),
        "statements": statements,
        "speakers": {s["speaker"] for s in statements},
        "edges": edges,
        "claimers": claimers,
        "edge_spans": edge_spans,
    }


def grounded(nodes: set[str], edges: set[tuple[str, str]]) -> dict[str, tuple[str, int]]:
    """Iterate from unattacked arguments; never accept an arbitrary fixed point."""
    incoming = {n: {a for a, b in edges if b == n} for n in nodes}
    labels: dict[str, tuple[str, int]] = {}
    for step in range(len(nodes) + 1):
        fresh_in = {n for n in nodes - labels.keys() if all(labels.get(a, (None,))[0] == "OUT" for a in incoming[n])}
        if not fresh_in:
            break
        labels.update({n: ("IN", step) for n in fresh_in})
        fresh_out = {b for a, b in edges if a in fresh_in and b not in labels}
        labels.update({n: ("OUT", step) for n in fresh_out})
    require(labels.keys() == nodes, "grounded_undecided")
    return labels


def claim_of(prompt: str) -> str:
    """The binary question's claim, normalised as parse_prompt matches it."""
    q = QUESTION.search(prompt)
    m = re.fullmatch(r"can we believe that\s+(.+)\?", norm(q.group("question"))) if q else None
    return m.group(1) if m else ""


def edits(a: str, b: str) -> int:
    """Edit distance with adjacent transpositions (optimal string alignment): "Saarh" / "Sarah" is 1."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def garbled(name: str) -> bool:
    """A name whose first word is a misspelt "Witness" (a frame word read as a name), or a word mixing Latin with
    another script (a homoglyph)."""
    import unicodedata

    first = name.split()[0].casefold()
    if first != "witness" and edits(first, "witness") <= 2:
        return True
    for w in name.split():
        scripts = {unicodedata.name(ch, "?").split()[0] for ch in w if ch.isalpha()}
        if "LATIN" in scripts and len(scripts) > 1:
            return True
    return False


FRAMES = FRAMES[:1]  # the organiser frame only ("[Witness] X says that ..."; all 193,444 train lines): "X: body" and
# "According to X, body" are not admitted (a facts-region line "Exception: ..." would make "Exception" a witness)


def exact(prompt: object, multi: bool, bare: bool = False) -> tuple[object, dict] | None:
    """(answer, trace) when the exact grammar reads every line of the prompt, else None. Multi: the believed speakers
    as their speech frames spell them (bare=True: without leading titles, as people.untitled, unless two speakers
    share the bare form). Binary: "yes" iff a believed speaker states the claim word for word."""
    if not isinstance(prompt, str) or not prompt:
        return None
    try:
        p = parse_prompt(prompt, multi)
        nodes = set(p["speakers"])
        graph = {(a, b) for a, b, _ in p["edges"] if b in nodes}
        labels = grounded(nodes, graph)
    except Rejected:
        return None
    # Guards from the organiser train structure (3,000/3,000 items meet all three). Binary: every line that is not a
    # literal attack states the claim word for word (a paraphrased claim would go unseen). No line but a literal
    # attack says what a person of the puzzle is or was (it may attack in other words: "Casper is unreliable" under
    # the rule "lying"). No speaker name is a garbled "Witness" frame or mixes scripts ("Wіtnеss Addison").
    attack_lines = {li for _, _, li in p["edges"]}
    if not multi and (
        not p["claimers"]
        or any(
            norm(unquote(s["body"]).rstrip(".").strip()) != claim_of(prompt)
            for s in p["statements"]
            if s["line_index"] not in attack_lines
        )
    ):
        return None
    people_named = nodes | {b for _, b, _ in p["edges"]}
    # Every non-attack line is a plain claim about no one: no capitalised word (a name; all-capital words such as
    # "DNA" pass), so "Bob lied" or "do not believe Bob" is never read as neutral.
    for s in p["statements"]:
        if s["line_index"] not in attack_lines and any(
            w[:1].isupper() and not w.isupper() for w in re.findall(r"[^\W\d_][\w'’.-]*", unquote(s["body"]))
        ):
            return None
    if any(garbled(n) for n in people_named):
        return None
    # A non-speaking target spelt one edit (or transposition) from a speaker may be that speaker misspelt (the
    # author's typo rule: a one-off form is never a second real person); identity is left to pipeline.
    if any(edits(t.casefold(), n.casefold()) <= 1 for t in people_named - nodes for n in nodes):
        return None
    copula = re.compile(
        r"(?:"
        + "|".join(re.escape(n) for n in sorted(people_named, key=len, reverse=True))
        + r")\s+(?:is|was|are|were)\b"
    )
    for s in p["statements"]:
        if s["line_index"] not in attack_lines and copula.match(unquote(s["body"])):
            return None
    believed = {n for n, (status, _) in labels.items() if status == "IN"}
    trace = {"speakers": sorted(nodes), "attacks": sorted([a, b] for a, b in graph)}
    if not multi:
        trace["claimers"] = sorted(p["claimers"])
        return ("yes" if believed & p["claimers"] else "no"), trace
    order = [s["speaker"] for s in p["statements"]]
    names = [n for i, n in enumerate(order) if n in believed and n not in order[:i]]
    if bare:
        from monologos import people

        stripped = {n: people.untitled(n) for n in nodes}
        owners: dict[str, int] = {}
        for b in stripped.values():
            owners[b.casefold()] = owners.get(b.casefold(), 0) + 1
        names = [stripped[n] if owners[stripped[n].casefold()] == 1 else n for n in names]
    return names, trace


_RUN1: dict | None = None


def prior_answer(item_id: object, kind: str) -> object:
    """An earlier run's answer to the item (PART_PRIOR_ANSWERS: a jsonl of {"id", "binary", "multi_label"} as a
    submission file, or {"id", "answer": {"binary", "multi_label"}}), else None."""
    global _RUN1
    path = os.environ.get("PART_PRIOR_ANSWERS")
    if not path or item_id is None:
        return None
    if _RUN1 is None:
        _RUN1 = {}
        if Path(path).is_file():
            for line in Path(path).open(encoding="utf-8"):
                try:  # a bad line is no answer (driver.main checks that the file exists)
                    r = json.loads(line) if line.strip() else None
                except ValueError:
                    continue
                if isinstance(r, dict):
                    a = r.get("answer") if isinstance(r.get("answer"), dict) else r
                    if isinstance(r.get("id"), str):
                        _RUN1[r["id"]] = a
    rec = _RUN1.get(item_id) if isinstance(item_id, str) else None
    a = rec.get("multi_label" if kind == "multi" else "binary") if isinstance(rec, dict) else None
    if kind == "multi":
        return a if isinstance(a, list) and all(isinstance(x, str) and x for x in a) else None
    return a if a in ("yes", "no") else None


PRIOR_FIXES: list[dict] = []  # names respelled or dropped by prior_checked (id, kind, from, to): for the trace


def prior_checked(row: dict, kind: str) -> object:
    """prior_answer for an item, with a multi answer made valid under the submission format check: each name kept
    when people.name_in_prompt accepts it, else replaced by the prompt's own spelling of it (people.prompt_spelling: the
    earlier run read look-alike letters in Latin, "Anya" for the prompt's Cyrillic "Аnya"), else dropped; each name once
    by people.answer_key. Every change is noted in PRIOR_FIXES and LAST_FIX. None when the earlier run has no
    answer."""
    global LAST_FIX
    LAST_FIX = []
    a = prior_answer(row.get("id"), kind)
    if kind != "multi" or a is None:
        return a
    from monologos import people

    prompt = row.get("multi_label_prompt") if isinstance(row.get("multi_label_prompt"), str) else ""
    out: list[str] = []
    keys: set[str] = set()
    for n in a:
        s = people.prompt_spelling(n, prompt)
        if s is not None and people.answer_key(s) not in keys:
            keys.add(people.answer_key(s))
            out.append(s)
        if s != n:
            LAST_FIX.append({"id": row.get("id"), "kind": kind, "from": n, "to": s})
    PRIOR_FIXES.extend(LAST_FIX)
    return out


LAST_FIX: list[dict] = []


_GATE: list = []  # [module or None]: the strict admission gate, imported once
_GATE_ERROR: list[str] = []  # why it did not load
GATE_FILES = ("gate.py", "template.json", "check_pc.py")
GATE_SHA256 = {  # the reviewed assets/routergate files: any other content, even a changed comment, does not load
    "gate.py": "78987b631fc27bc109d877fb71d4837f6bdd2da26d1a4467743016be7b3141d0",
    "template.json": "c0eede3ab01368900f2a249aaa28078e04663f8d036f9fbbfdb8766f17040a45",
    "check_pc.py": "5abf0ec470470f923bd8a3c2e95126700baf26e5439efa7554b7a097680bbb6a",
}


def gate_dir() -> Path:
    return Path(os.environ.get("PART_ROUTERGATE") or Path(__file__).resolve().parent / "assets" / "routergate")


def gate_info() -> dict:
    """For the run's manifest: the gate folder, the SHA-256 of each gate file (None when missing), and whether the
    gate loaded (it loads only when every file has its reviewed digest)."""
    import hashlib

    d = gate_dir()
    sha = {f: (hashlib.sha256((d / f).read_bytes()).hexdigest() if (d / f).is_file() else None) for f in GATE_FILES}
    info = {"dir": str(d), "sha256": sha, "loaded": gate_module() is not None}
    return info | ({"error": _GATE_ERROR[0]} if _GATE_ERROR else {})


def gate_module():
    """routergate's gate.py (certified(prompt, kind) -> dict with "answer", or None) from PART_ROUTERGATE or
    the package's assets/routergate; None when a file is missing, differs from its reviewed
    digest, or the module fails to load. Without the gate nothing is certified (exact() never answers alone)."""
    if not _GATE:
        gate = None
        _GATE_ERROR.clear()
        try:
            import hashlib

            d = gate_dir()
            changed = [f for f in GATE_FILES if hashlib.sha256((d / f).read_bytes()).hexdigest() != GATE_SHA256[f]]
            if changed:  # a line-ending conversion (a CRLF checkout) is enough to change a digest
                _GATE_ERROR.append(f"digest differs from the pinned one: {', '.join(changed)}")
            else:
                import importlib.util

                spec = importlib.util.spec_from_file_location("routergate_gate", d / "gate.py")
                gate = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
                spec.loader.exec_module(gate)  # type: ignore[union-attr]
        except Exception as e:
            gate = None
            _GATE_ERROR.append(f"{type(e).__name__}: {e}"[:300])
        _GATE.append(gate)
    return _GATE[0]


def under_timer(fn, budget: float):
    """fn() under a SIGALRM budget (seconds); None on a timeout or any error. Off the main thread (where signals
    cannot be set) None. An outer timer and handler are restored, with the time spent taken off the timer."""
    import signal
    import threading
    import time

    if threading.current_thread() is not threading.main_thread():
        return None
    if not (isinstance(budget, (int, float)) and 0 < budget < float("inf")):
        return None  # setitimer(0) would disable the timer, an outer one included
    if signal.SIGALRM in signal.pthread_sigmask(signal.SIG_BLOCK, []):
        return None  # a blocked alarm would stay pending and fire after the call
    old_handler, old_timer, started = None, (0.0, 0.0), time.monotonic()

    done = [False]  # once set, a late alarm is ignored so the restore below always runs

    def stop(*_):
        if not done[0]:
            raise TimeoutError(f"over {budget:g} s")

    try:
        old_handler = signal.getsignal(signal.SIGALRM)
        old_timer = signal.getitimer(signal.ITIMER_REAL)
        signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, min(budget, old_timer[0]) if old_timer[0] else budget)
        return fn()
    except Exception:
        return None
    finally:
        done[0] = True
        try:
            signal.setitimer(signal.ITIMER_REAL, 0)
            if old_handler is not None:
                signal.signal(signal.SIGALRM, old_handler)
            if old_timer[0]:
                signal.setitimer(
                    signal.ITIMER_REAL, max(1e-6, old_timer[0] - (time.monotonic() - started)), old_timer[1]
                )
        except Exception:
            pass


def certified_answer(prompt: object, multi: bool, bare: bool = False, budget: float = 300) -> tuple | None:
    """(answer, trace) when the strict gate (routergate) certifies the prompt, trace source "gate"; None when the
    gate is absent or does not load, abstains, raises, runs over the budget (seconds), or is called off the main
    thread. bare is kept for callers; the gate answers in the prompt's spelling."""

    def run():
        gate = gate_module()
        if gate is None:
            return None
        res = gate.certified(prompt, "multi" if multi else "binary")
        if not isinstance(res, dict) or "answer" not in res:
            return None
        return res["answer"], {**{k: v for k, v in res.items() if k != "answer"}, "source": "gate"}

    return under_timer(run, budget)
