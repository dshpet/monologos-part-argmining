"""Neural fallback reader for broken items.

Used only when the exact path has no answer for an item (exception, time or memory budget, invalid output). A small
open-weight model served by a local Ollama reads the testimony lines in numbered chunks and returns, per line, the
speaker, the witness the line attacks (if any) and whether the line asserts the binary question's claim, as JSON
constrained by a schema. Readings are validated (names must occur in the prompt, every line answered), a failed
chunk is asked once more, and several prompt variants vote per line. The attack graph then goes through the same
exact solver as the main path (grounded extension), so the model never answers the question itself.

Interface (step nfb of driver.fail_answer):

    answer(item, kind) -> list[str] | "yes" | "no" | None

item is the raw row dict ("binary_prompt", "multi_label_prompt", optional "witnesses"); kind is "binary" or
"multi". None means no validated answer: the caller's next step answers ([] / "no"). A multi
answer is a nonempty list of distinct names, each found in the prompt. LAST holds the trace of the last call
(reader, lines, samples, calls, seconds; reason when None). One reading per item serves both kinds.

Environment: PART_NFB ("1" turns the reader on in a run: driver.fail_answer and item_guard
call it only then; off by default), PART_NFB_MODEL (default qwen3.5:4b on a local
Ollama; "hf:PATH" generates in process with a local checkpoint, e.g. the context reader's Qwen3-4B-Instruct-2507
base), PART_NFB_URL (default http://127.0.0.1:11434), PART_NFB_SAMPLES (prompt variants that vote, default 3; at
most PART_NFB_LINE_SAMPLES // lines, default 240, so long items take fewer), PART_NFB_SECONDS (wall-clock cap per
item, default 150, never past PART_DEADLINE; samples finished by then still answer), PART_NFB_MAX_LINES (default 400; longer items defer).
Decoding is greedy with a fixed seed, so a rerun gives the same answer.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter

LAST: dict = {}
_CACHE: dict[str, dict] = {}
_DOWN: list[float] = []  # time the server was found unreachable: later items defer at once for a while

CHUNK = 20
ZW = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad\u200e\u200f\u202a-\u202e\u2066-\u2069]")
BREAKS = re.compile("\r\n|[\r\u2028\u2029\u0085\x0b\x0c]")
QUESTION = re.compile(r"(?i)^\s*(?:final\s+question|question|query)\b\s*[:.-]?\s*(.*)$")
INSTR = re.compile(r"(?i)^\s*(?:end your answer|e\.g\.|answer\s*:|give your answer|respond with|format\s*:)")
RULE = re.compile(
    r"(?is)unless\s+there\s+is\s+(?:believable|credible)\s+testimony\s+that\s+(?:they|he|she)\s+"
    r"(?:are|is)\s+(.+?)\.\s"
)
FACTS = re.compile(r"(?is)following\s+facts\s*:\s*")
SENT = re.compile(r"(?<=[.!?])\s+(?=[\"“‘'(]?[A-Z])")


def enabled() -> bool:
    return os.environ.get("PART_NFB") == "1"  # off unless set, as in driver.fail_answer and item_guard


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


def clean(text: str) -> str:
    text = ZW.sub("", BREAKS.sub("\n", text)).replace("\t", " ").replace("\u00a0", " ")
    return "\n".join(re.sub(r" {2,}", " ", ln).strip() for ln in text.split("\n"))


def split_prompt(prompt: str) -> tuple[str, list[str], str]:
    """(header with the rule, testimony lines, question) of a prompt, by layout only."""
    text = clean(prompt)
    m = FACTS.search(text)
    head, body = (text[: m.end()], text[m.end() :]) if m else ("", text)
    lines = [ln for ln in body.split("\n") if ln.strip()]
    question = ""
    while lines and (INSTR.match(lines[-1]) or re.match(r"(?i)^\s*\[?['\"]", lines[-1])):
        lines.pop()
    for i in range(len(lines) - 1, -1, -1):
        q = QUESTION.match(lines[i])
        if q or lines[i].rstrip().endswith("?"):
            question = (q.group(1) if q else lines[i]).strip()
            lines = lines[:i]
            break
    if not m:  # no "following facts:" line: the rule sentence(s) open the text
        while lines and re.search(r"(?i)\b(?:puzzle|unless there is|should always be believed|following)\b", lines[0]):
            head += lines.pop(0) + "\n"
    if len(lines) == 1 or (lines and max(map(len, lines)) > 600):  # testimony run together: split into sentences
        lines = [s.strip() for ln in lines for s in SENT.split(ln) if s.strip()]
    return head, lines, question


def rule_property(head: str) -> str:
    m = RULE.search(head + " ")
    return " ".join(m.group(1).split()) if m else "not to be believed"


def about_name(question: str) -> str | None:
    try:
        from monologos import rules_reader

        return rules_reader.about_name(question)
    except Exception:
        m = re.match(
            r"(?i)^(?:can|could|should) (?:we )?(?:believe|trust) (?:witness )?([A-Z][\w'’. -]*?)\s*\??$", question
        )
        return m.group(1) if m and " that " not in question else None


def claim_of(question: str) -> str:
    q = question.strip().rstrip("?").strip()
    m = re.search(r"(?i)\b(?:believe|accept|trust|true|credible|believable)\s+that\s+(.+)$", q)
    return m.group(1).strip() if m else q


SCHEMA = {
    "type": "object",
    "properties": {
        "lines": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "speaker": {"type": ["string", "null"]},
                    "target": {"type": ["string", "null"]},
                    "claim": {"type": "boolean"},
                },
                "required": ["n", "speaker", "target", "claim"],
            },
        }
    },
    "required": ["lines"],
}

NEGATIVE = (
    "\n\nA line that denies the accusation, or only reports what someone else said, attacks nobody; a line "
    "that accuses several witnesses gives the first of them."
)
VARIANTS = [
    "You are reading testimony in a logic puzzle. The rule: witnesses are believed unless there is believable "
    "testimony that they are {prop}.\n\nFor each numbered line give:\n"
    '- speaker: the NAME ONLY of the witness who makes this statement (e.g. "Anna Kowalski"), spelled as in the line; '
    "null if the line is not a witness's statement;\n"
    "- target: if the statement says that a witness is {prop} (these words, or these words in another "
    "grammatical form such as another tense or number; not other words of similar meaning), the NAME ONLY of that "
    "witness; otherwise null;\n"
    "- claim: true if the statement asserts that {claim}; otherwise false.\n\n"
    'Lines:\n{lines}\n\nReturn JSON {{"lines": [{{"n": ..., "speaker": ..., "target": ..., "claim": ...}}]}}'
    " with exactly one entry per numbered line.",
    "Extract who says what. Each numbered line is one witness statement.\n"
    "A statement ATTACKS a witness when it says that witness is {prop} (these words, or these words in another "
    'grammatical form; other words of similar meaning do not count). Statement to check: "{claim}".\n\n{lines}\n\n'
    "For every line n output: speaker (the speaker's name only, no other words; null if no witness speaks), target (the attacked witness's name as written, or null "
    "if the line attacks nobody), claim (true only if the line states the statement to check). JSON only: "
    '{{"lines": [...]}}.',
    "Puzzle rule: a witness can be believed unless believable testimony says they are {prop}.\n"
    "Below are testimony lines. For each line n, identify (1) the speaker's name only (just the name; null if the line is no witness statement), (2) the "
    "witness the speaker says is {prop} (these words or a grammatical variant of them only), if any (else null), "
    "and (3) whether the line "
    'asserts: {claim} (true/false).\n\n{lines}\n\nAnswer as JSON {{"lines": [{{"n", "speaker", "target", '
    '"claim"}}]}}, one entry for each n.',
]


_HF: dict = {}


def _hf_many(model: str, prompts: list[str], seconds: float) -> list[str]:
    """Greedy generation with a local Hugging Face checkpoint ("hf:PATH", e.g. the context reader's base
    Qwen3-4B-Instruct-2507, so the system holds no extra weights), HF_BATCH prompts at a time, left-padded. Needs
    torch and transformers. Prompts not reached before the deadline get an empty reply."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.monotonic()
    path = model[3:]
    if path not in _HF:
        tok = AutoTokenizer.from_pretrained(path, padding_side="left")
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        lm = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16 if dev == "cuda" else torch.float32)
        _HF.clear()
        _HF[path] = (tok, lm.to(dev).eval(), dev)
    tok, lm, dev = _HF[path]
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    out: list[str] = []
    bs = int(_env("PART_NFB_HF_BATCH", 8))
    for i in range(0, len(prompts), bs):
        left = seconds - (time.monotonic() - t0)
        if left <= 1:
            out += [""] * (len(prompts) - len(out))
            break
        texts = [
            tok.apply_chat_template(
                [{"role": "user", "content": p + "\n\nReply with the JSON object only."}],
                add_generation_prompt=True,
                tokenize=False,
            )
            for p in prompts[i : i + bs]
        ]
        enc = tok(texts, return_tensors="pt", padding=True).to(dev)
        with torch.inference_mode():
            gen = lm.generate(**enc, max_new_tokens=2400, do_sample=False, max_time=left, pad_token_id=tok.pad_token_id)
        for row in gen[:, enc["input_ids"].shape[1] :]:
            text = tok.decode(row, skip_special_tokens=True)
            m = re.search(r"\{.*\}", text, re.DOTALL)
            out.append(m.group(0) if m else text)
    return out


def _post(model: str, prompt: str, seconds: float) -> str:
    if model.startswith("hf:"):
        return _hf_many(model, [prompt], seconds)[0]
    url = os.environ.get("PART_NFB_URL", "http://127.0.0.1:11434").rstrip("/") + "/api/generate"
    ctx = 8192 if len(prompt) < 12000 else 16384
    body = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "think": False,
        "format": SCHEMA,
        "keep_alive": "2m",
        "options": {"temperature": 0, "seed": 7, "num_ctx": ctx, "num_predict": 2400},
    }
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    box: dict = {}

    def call() -> None:  # in a thread: the timeout below is the call's whole wall-clock time, not socket inactivity
        try:
            with urllib.request.urlopen(req, timeout=max(1.0, seconds)) as r:
                box["reply"] = json.loads(r.read())["response"]
        except BaseException as e:
            box["error"] = e

    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(max(0.0, seconds))
    if t.is_alive():
        raise TimeoutError(f"reader call over {seconds:g} s")
    if "error" in box:
        raise box["error"]
    return box["reply"]


def key(name: object) -> str:
    """A name's graph identity: people.answer_key (the one identity key of the format check), so names the check keeps
    apart ("Sofia", "Soﬁa" under strict surface) stay two nodes."""
    s = str(name or "").strip().strip(".,;:!?\"“”'’()[]")
    s = re.sub(r"['’]s$", "", s)
    s = re.sub(r"(?i)^(?:witness|the witness)\s+", "", s)
    s = " ".join(s.split())
    try:
        from monologos import people

        return people.answer_key(s)
    except Exception:
        return s.casefold()


NULL = frozenset(("", "null", "none", "nobody", "n/a", "unknown", "narrator"))


def _valid(reply: str, nums: list[int], seen: str) -> dict[int, tuple[str, str | None, bool]] | None:
    """Readings by line number, or None when the reply is unusable (bad JSON, names absent from the prompt,
    fewer than 90% of the lines answered). A line that is no witness statement reads ("", None, False)."""
    try:
        rows = json.loads(reply)["lines"]
    except ValueError, KeyError, TypeError:
        return None
    out: dict[int, tuple[str, str | None, bool]] = {}
    for r in rows if isinstance(rows, list) else []:
        if not isinstance(r, dict) or r.get("n") not in nums:
            continue
        spk, tgt = key(r.get("speaker")), key(r.get("target"))
        tgt = None if tgt in NULL else tgt
        if spk in NULL:  # not a witness statement (narration, a fragment): read, with no speaker
            out[r["n"]] = ("", None, False)
            continue
        if spk not in seen or (tgt and tgt not in seen) or len(spk.split()) > 5 or (tgt and len(tgt.split()) > 5):
            continue
        out[r["n"]] = (spk, tgt, bool(r.get("claim")))  # a self-attack stays an edge (as in pipeline)
    return out if len(out) >= 0.9 * len(nums) else None


def read(item: dict) -> dict:
    """One reading of the item's testimony (both kinds), cached by its text."""
    bp = item.get("binary_prompt") if isinstance(item.get("binary_prompt"), str) else ""
    mp = item.get("multi_label_prompt") if isinstance(item.get("multi_label_prompt"), str) else ""
    base = mp or bp
    head, lines, _ = split_prompt(base)
    _, _, bq = split_prompt(bp) if bp else ("", [], "")
    k = hashlib.sha256(json.dumps([head, lines, bq]).encode()).hexdigest()
    if k in _CACHE:
        return _CACHE[k]
    t0 = time.monotonic()
    cap = _env("PART_NFB_SECONDS", 150)
    end = _env("PART_DEADLINE", 0)  # the run's wall-clock end (epoch seconds): no reading runs past it
    run_left = end - time.time() if end else float("inf")
    cap = min(cap, run_left)
    model = os.environ.get("PART_NFB_MODEL", "qwen3.5:4b")
    samples = max(1, min(len(VARIANTS), int(_env("PART_NFB_SAMPLES", 3))))
    samples = min(samples, max(1, int(_env("PART_NFB_LINE_SAMPLES", 240)) // max(1, len(lines))))  # long: fewer
    res: dict = {"reader": model, "lines": len(lines), "samples": samples, "calls": 0, "retries": 0}
    if run_left <= 1:
        res["reason"] = "run deadline reached"
    elif not lines:
        res["reason"] = "no testimony lines"
    elif len(lines) > _env("PART_NFB_MAX_LINES", 400):
        res["reason"] = f"{len(lines)} lines over PART_NFB_MAX_LINES"
    elif _DOWN and time.monotonic() - _DOWN[-1] < 300:
        res["reason"] = "server unreachable"
    if "reason" in res:
        _CACHE[k] = res
        return res
    prop = rule_property(head)
    about = about_name(bq) if bq else None
    claim = claim_of(bq) if bq and not about else "(no statement to check; answer false)"
    seen = (base + "\n" + bp).casefold()
    try:  # names as the parser normalises them (homoglyphs), when available
        from monologos import people

        seen += "\n" + people.normalise(base).casefold()
        seen += "\n" + people.prompt_text(base) + "\n" + people.prompt_text(bp)  # the forms key() gives (answer_key)
    except Exception:
        pass
    seen = clean(seen)
    votes: dict[int, Counter] = {i: Counter() for i in range(1, len(lines) + 1)}
    first: dict[int, tuple] = {}  # the first variant's reading alone (the one-sample answer, for the report)
    jobs = []  # (variant, line numbers, prompt), the first variant first: a timeout keeps the earlier samples
    for v in range(samples):
        for c0 in range(0, len(lines), CHUNK):
            nums = list(range(c0 + 1, min(c0 + CHUNK, len(lines)) + 1))
            text = "\n".join(f"{n}. {lines[n - 1]}" for n in nums)
            jobs.append((v, nums, VARIANTS[v].format(prop=prop, claim=claim, lines=text) + NEGATIVE))

    def ask(prompts: list[str]) -> list[str]:
        left = cap - (time.monotonic() - t0)
        if left <= 1:
            raise TimeoutError(f"over {cap:g} s")
        res["calls"] += len(prompts)
        return _hf_many(model, prompts, left) if model.startswith("hf:") else [_post(model, prompts[0], left)]

    def vote(v: int, g: dict | None) -> None:
        for n, r in (g or {}).items():
            votes[n][r] += 1
            if v == 0:
                first[n] = r

    retry = "\n\nAnswer every line number, with names copied exactly."
    try:
        if model.startswith("hf:"):  # one batched pass, then one batched retry of the invalid chunks
            got = [_valid(x, nums, seen) for x, (_, nums, _) in zip(ask([p for _, _, p in jobs]), jobs)]
            bad = [i for i, g in enumerate(got) if g is None]
            for i, g in enumerate(got):
                vote(jobs[i][0], g)
            if bad:
                res["retries"] += len(bad)
                for i, x in zip(bad, ask([jobs[i][2] + retry for i in bad])):
                    vote(jobs[i][0], _valid(x, jobs[i][1], seen))
        else:
            for v, nums, prompt in jobs:
                g = _valid(ask([prompt])[0], nums, seen)
                if g is None:
                    res["retries"] += 1
                    g = _valid(ask([prompt + retry])[0], nums, seen)
                vote(v, g)
    except TimeoutError as e:  # the samples read so far still answer when they cover the lines
        res["timeout"] = str(e)
    except (urllib.error.URLError, ConnectionError, OSError) as e:
        if isinstance(e, urllib.error.URLError) and not isinstance(e, urllib.error.HTTPError):
            _DOWN.append(time.monotonic())
        res["reason"] = f"{type(e).__name__}: {e}"[:200]
    res["seconds"] = round(time.monotonic() - t0, 2)
    if "reason" in res:
        _CACHE[k] = res
        return res
    read_lines = {n: c.most_common(1)[0][0] for n, c in votes.items() if c}
    if len(read_lines) < 0.9 * len(lines):
        res["reason"] = res.pop("timeout", None) or f"{len(read_lines)} of {len(lines)} lines read"
        _CACHE[k] = res
        return res
    res["agree"] = round(
        sum(c.most_common(1)[0][1] for c in votes.values() if c) / max(1, sum(sum(c.values()) for c in votes.values())),
        3,
    )
    res["graph"] = solve(read_lines, about, base, item.get("witnesses"))
    if samples > 1 and len(first) >= 0.9 * len(lines):
        res["graph_first"] = solve(first, about, base, item.get("witnesses"))
    _CACHE[k] = res
    return res


def grounded(args: set[str], attacks: set[tuple[str, str]]) -> set[str]:
    try:
        from monologos import rules_reader

        return rules_reader.grounded(args, attacks)
    except ImportError:
        acc: set[str] = set()
        rej: set[str] = set()
        changed = True
        while changed:
            changed = False
            for a in args - acc - rej:
                atk = {x for x, y in attacks if y == a}
                if atk <= rej:
                    acc.add(a)
                    changed = True
                elif atk & acc:
                    rej.add(a)
                    changed = True
        return acc


def spelled(k: str, text: str) -> str:
    m = re.search(r"(?<![\w'’-])" + re.escape(k) + r"(?![\w-])", text, re.IGNORECASE)
    return m.group(0) if m else k


def solve(
    read_lines: dict[int, tuple[str, str | None, bool]], about: str | None, text: str, witnesses: object = None
) -> dict:
    read_lines = {n: x for n, x in read_lines.items() if x[0]}
    speakers = {s for s, _, _ in read_lines.values()}

    def resolve(t: str) -> str:  # a target named by part of a speaker's name ("Roman" for "Roman Diaz")
        if t in speakers:
            return t
        hit = [s for s in speakers if set(t.split()) <= set(s.split())]
        return hit[0] if len(hit) == 1 else t

    attacks = {(s, resolve(t)) for s, t, _ in read_lines.values() if t}
    claimers = {s for s, t, c in read_lines.values() if c and not t}
    bel = grounded(speakers | {b for _, b in attacks}, attacks)
    believed = sorted(spelled(s, text) for s in bel & speakers)
    out = {
        "speakers": len(speakers),
        "attacks": sorted(map(list, attacks)),
        "claimers": sorted(claimers),
        "multi": believed,
    }
    if about:
        a = resolve(key(about))
        out["binary"] = "yes" if a in bel else "no"
        out["about"] = a
    else:
        out["binary"] = "yes" if claimers & bel else "no"
    return out


def answer(item: dict, kind: str):
    """The fallback answer for one kind ("binary" or "multi"), or None to keep the fixed answer."""
    global LAST
    if not enabled() or not isinstance(item, dict):
        LAST = {"reason": "off"}
        return None
    try:
        res = read(item)
    except Exception as e:
        res = {"reason": f"{type(e).__name__}: {e}"[:200]}
    LAST = {k: v for k, v in res.items() if not k.startswith("graph")} | {"kind": kind}
    g = res.get("graph")
    if not g:
        return None
    LAST["attacks"] = len(g["attacks"])
    ans, why = final(item, g, kind)
    if why:
        LAST["reason"] = why
    return ans


NOT_NAME = frozenset(
    (  # pronouns and label words a reader may return as a speaker ("She", "Statement 18")
        "i",
        "me",
        "you",
        "he",
        "him",
        "she",
        "her",
        "it",
        "we",
        "us",
        "they",
        "them",
        "his",
        "hers",
        "its",
        "their",
        "theirs",
        "one",
        "someone",
        "somebody",
        "anyone",
        "everyone",
        "everybody",
        "nobody",
        "none",
        "no",
        "all",
        "both",
        "each",
        "either",
        "neither",
        "other",
        "others",
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "latter",
        "former",
        "witness",
        "witnesses",
        "statement",
        "testimony",
        "fact",
        "item",
        "line",
        "speaker",
        "person",
        "people",
        "defendant",
        "question",
        "answer",
    )
)
NAME_WORD = re.compile(r"[^\W\d_]+(?:['’.-][^\W\d_]*)*")
LINE_LABEL = re.compile(r"(?i)^\W*(?:(?:statement|testimony|fact|item|line)\s*#?\d+|\d+)\s*[:.)-]\s*")
CONTENT = re.compile(r"(?i)\s(?:that|thta|taht|tht)\b|[:\"“”«»]")
QUOTE_FIRST = re.compile(r"^\W*?[\"“”«»‘’'](?:[^\"“”«»]|(?<=\w)['’](?=\w))*?[,.!?]?[\"“”«»’'](?=\s|,)")
SOURCE_COMMA = re.compile(r"(?i)^\W*(?:according\s+to|accoridng\s+to|by|as|per|in\s+the\s+words\s+of)\b[^,]*,")


def strict_name(x: str) -> bool:
    """A person's name by its form: one to five words of letters (inner apostrophes, hyphens, dots), no digit, no
    pronoun or label word, a capital letter in some word."""
    words = x.split()
    return (
        0 < len(words) <= 5
        and all(NAME_WORD.fullmatch(w) for w in words)
        and not any(w.casefold().strip(".") in NOT_NAME for w in words)
        and any(w[:1].isupper() for w in words)
    )


def _fold(x: str) -> str:
    try:
        from monologos import people

        return people.space_fold(people.normalise(x)).casefold()
    except Exception:
        return " ".join(x.split()).casefold()


def speaker_frames(prompt: str) -> list[str]:
    """Per testimony line, the part before its content (before "that", a colon or a quotation; "According to X,";
    else up to the first verb of saying; else the leading capitalised words): where a speaker's name stands."""
    try:
        from monologos import rules_reader

        verbs = rules_reader.SPEECH
    except Exception:
        verbs = r"says|said|states|stated|claims|claimed|testified|declared|asserted|swore"
    speech = re.compile(rf"(?i)\b(?:{verbs})\b")
    try:
        from monologos import people

        prompt = people.normalise(prompt)
    except Exception:
        pass
    _, lines, _ = split_prompt(prompt)
    out = []
    for ln in lines:
        ln = LINE_LABEL.sub("", ln)
        q = QUOTE_FIRST.match(ln)
        if q and re.match(rf"\s*,?\s*(?:(?:[A-Z][\w'’.-]*\s+){{1,4}}(?:{verbs})\b|(?:{verbs})\s+[A-Z])", ln[q.end() :]):
            # "“Bo is lying,” Ann said." / "…,” said Ann": the speaker follows the quotation; a quoted name that
            # speaks ("'Noah' says that …") is no quotation
            out.append(ln[q.end() :])
            continue
        post = re.search(r",\s*([^,\"“”]+?\s+(?:" + verbs + r"))(?:\s+[\w'’-]+){0,3}\s*[.!]?\s*$", ln, re.I)
        if post:  # "Bo is a liar, Ann said": a postposed report frame (NATPARSE)
            out.append(post.group(1))
            continue
        m = CONTENT.search(ln) or SOURCE_COMMA.match(ln)
        if m:
            out.append(ln[: m.end() if m.re is SOURCE_COMMA else m.start()])
            continue
        v = speech.search(ln)
        if v:
            out.append(ln[: v.end()])
            continue
        words = re.sub(r"(?i)^\W*(?:the\s+)?witness\s+", "", ln).split()
        k = next((i for i, w in enumerate(words) if not w[:1].isupper()), len(words))
        out.append(" ".join(words[:k]))  # the leading capitalised words ("Audrey pronounces A, B and C ...")
    return [" ".join(f.split()).casefold() for f in out]


def speaker_names(item: dict, names: list[str]) -> tuple[list[str], str]:
    """(the names kept, "frames"): a multi answer keeps only the item's speakers: a name must pass strict_name and
    stand where a speaker's name stands in some testimony line (speaker_frames). A roster lists witnesses, not who
    speaks, so it is no evidence. Edge quotation marks go, as people.People.answer_name strips them."""
    try:
        from monologos import people

        edge = people.People.EDGE_QUOTES
    except Exception:
        edge = "'\"\u2018\u2019\u201c\u201d\u201a\u201e`\u00b4"
    mp = item.get("multi_label_prompt") if isinstance(item.get("multi_label_prompt"), str) else ""
    spelt = {(x.strip(edge + " ") or x): x for x in names}  # bare -> as read
    frames = speaker_frames(mp)

    def in_frame(x: str) -> bool:  # bare or as read ("'Noah'" in "According to 'Noah', ...")
        pats = [re.compile(r"(?<![\w'’-])" + re.escape(_fold(y)) + r"(?![\w-])") for y in {x, spelt[x]}]
        return any(p.search(f) for p in pats for f in frames)

    return [x for x in spelt if strict_name(x) and in_frame(x)], "frames"


def final(item: dict, g: dict, kind: str):
    """(answer or None, reason when None) from a solved reading."""
    if kind == "multi":  # each name once and found in the prompt (driver.check_format), else no answer
        from monologos import (
            people,  # the answer identity key and name check of the validators (item_guard, driver.check_format)
        )

        names = list({people.answer_key(x): x for x in g["multi"]}.values())
        mp = item.get("multi_label_prompt") if isinstance(item.get("multi_label_prompt"), str) else ""
        seen = people.prompt_text(mp)
        if not names:
            return None, "no believed speaker"
        kept, how = speaker_names(item, names)  # the item's speakers only; none left: []
        LAST["speaker_filter"] = {"by": how, "dropped": [x for x in names if x not in kept]}
        kept = list({people.answer_key(x): x for x in kept}.values())  # 'Noah' and Noah: one name
        if not all(people.name_in_prompt(x, seen) for x in kept):
            return None, "a name not in the prompt"
        return kept, None
    return (g["binary"], None) if g["binary"] in ("yes", "no") else (None, "no binary answer")
