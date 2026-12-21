"""Reference backup: a small local open model reads who a reference in a testimony line points to ("She", "They", "The
latter", "That informant", "..., he adds") where the rules abstain, and cross-checks the rules on the kinds they get
wrong more often; when the two disagree, pipeline reads the line both ways and answers over both readings.

pipeline.read resolves a reference by rules (people.REF and the branches of read(): the speaker decoded before, "in turn",
gender, the former/the latter of an intro line, ", he adds"). FALLBACK.consult sees each line after the rules. When
`trigger` names a kind in TRIGGERS, the reader picks the referent among the candidates (`candidates`) in K readings,
each with the candidates in another order (lettered options; P(option) from the model's next-token probabilities),
averaged. The rules' side is the rules' referent, or the convention (`convention`) where the rules have none or are
known wrong (WIDE openings, appositions). Agreement leaves the line as the rules read it. Disagreement makes the
reference uncertain: two readings, the rules' with prior PRIOR[kind] (the rules' accuracy on that kind in the
challenge set, Laplace-smoothed) and the reader's, each weighted by the reader's probability
shrunk toward one half by RELIABILITY; consult returns the more probable reading as the line's reference and the
other as `alt` with P(primary). pipeline then solves every combination of the uncertain lines' readings (`readings`) and
answers with the most probable answer, as identity.decide does for look-alike names.

Kinds (`trigger`): wide (a reference REF does not match: "She, speaking in the side room, warned ..."), none (REF
matched, no referent), apposition (a listed name right after the reference word: "THE WITNESS JULIET CLAIMED"),
latter / former, fn (people.references' answer: nobody decoded before), role (role-noun references: "That
informant", "The same witness"), also (the gender branch of "She also says"), gap (the line before has no name),
adds (", he adds" in the middle of a line).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import threading
import time
from pathlib import Path

from monologos import people

MODEL = "qwen3.5:4b"
K = 3
WINDOW = 6
MAX_CANDS = 7  # with "no one", at most eight lettered options
TRIGGERS = ("wide", "none", "apposition", "latter", "former", "fn", "role", "also", "gap", "adds")
NONE_TRIGGERS = ("wide", "none")  # the phrase may be no reference: the reader may answer "no one"
# (hits, n) of the rules' side on each kind in the challenge set (wide and apposition: the
# convention); the prior shrinks each kind toward the pooled accuracy of the rules (needed references resolved) with
# the weight of STRENGTH items (beta-binomial): a kind seen on three items stays near the pooled rate
POOLED = 0.987  # 4,111 / 4,165 needed references in the challenge set
STRENGTH = 50
COUNTS = {
    "wide": (27, 27),
    "none": (0, 0),
    "apposition": (0, 0),
    "latter": (270, 277),
    "former": (149, 149),
    "fn": (0, 0),
    "role": (533, 538),
    "also": (230, 231),
    "gap": (2, 4),
    "adds": (20, 20),
}
RELIABILITY = 0.5  # weight of the reader's own probability, the rest one half (first trial: right 11/26 at p >= 0.9)
CERTAIN = 0.995  # a reading this probable is taken alone
MAX_UNCERTAIN = 8  # at most 2^8 combinations of readings per puzzle; further uncertain lines keep their primary reading
OLLAMA_URL = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
if "://" not in OLLAMA_URL:  # Ollama's own OLLAMA_HOST is host:port
    OLLAMA_URL = "http://" + OLLAMA_URL
CACHE = Path(os.environ.get("PART_REFFB_CACHE") or Path.home() / ".cache/monologos/reffb")

PROMPT = """Below is part of a court record in which witnesses testify about each other, one statement per line.

{context}
Last statement: {line}

In the last statement, who does "{ref}" refer to?
{options}
Answer with the letter of the right option only."""

PROMPT_B = """Witness statements, in order:
{context}
>> {line}

The words "{ref}" in the statement marked >> refer to one of these people:
{options}
Reply with the letter of the right person, nothing else."""
PROMPT_N = """Below is part of a court record in which witnesses testify about each other, one statement per line.

{context}
Last statement: {line}

In the last statement, who does "{ref}" refer to? Choose one of: {options}.
Answer in JSON: {{"referent": NAME}}."""

PROMPT_H = """Below is part of a court record in which witnesses testify about each other, one statement per line. A
statement that opens with a pronoun or with a phrase such as "the witness" usually continues with the witness who
spoke the statement before it; the wording can say otherwise ("in turn" answers the one just accused, "the former" and
"the latter" point back to a pair, a name right after the phrase is that witness).

{context}
Last statement: {line}

In the last statement, who does "{ref}" refer to? Choose one of: {options}.
Answer in JSON: {{"referent": NAME}}."""
LETTERS = "ABCDEFGH"

STYLES = {"a": PROMPT, "b": PROMPT_B, "n": PROMPT_N, "h": PROMPT_H}
NAMED = ("n", "h")  # styles answered by name (JSON), the others by option letter


def window(lines: list[str], k: int, n: int = WINDOW) -> list[str]:
    return lines[max(0, k - n) : k]


def render(prev: list[str], line: str, a: int, b: int, cands: list[str], style: str = "a") -> str:
    """The reader's prompt: earlier lines, the line with the reference in brackets, numbered candidates."""
    ref = line[a:b]
    marked = line[:a] + "[" + ref + "]" + line[b:]
    if style == "b":
        context = "".join(f"- {x}\n" for x in prev)
    else:
        context = ("Earlier statements:\n" + "".join(f"{x}\n" for x in prev)) if prev else ""
    if style in NAMED:
        options = "; ".join(cands)
    else:
        options = "".join(f"{LETTERS[j]}. {c}\n" for j, c in enumerate(cands)).rstrip("\n")
    return STYLES[style].format(context=context, line=marked, ref="[" + ref + "]", options=options)


def orders(n: int, k: int, seed: str) -> list[list[int]]:
    """k candidate orders: as given, reversed, then seeded shuffles."""
    base = list(range(n))
    out = [base, base[::-1]]
    rng = random.Random(seed)
    while len(out) < k:
        x = base[:]
        rng.shuffle(x)
        out.append(x)
    return out[:k]


def cache_path(cache: Path | None, model: str, prompt: str) -> Path | None:
    if cache is None:
        return None
    h = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()
    return cache / model.removesuffix("+think").replace("/", "_").replace(":", "_") / h[:2] / f"{h}.json"


class Reader:
    """Numbered-option reading by a local Ollama model: P(option) from the log-probabilities of the first answer
    token, cached on disk by (model, prompt)."""

    def __init__(self, model: str = MODEL, cache: Path | None = CACHE, timeout: int = 120, think: bool = False):
        self.model, self.cache, self.timeout, self.think = model, cache, timeout, think
        self.lock = threading.Lock()
        self.calls = self.hits = 0
        self.seconds = 0.0

    def _path(self, prompt: str) -> Path | None:
        return cache_path(self.cache, self.model + ("+think" if self.think else ""), prompt)

    def options(self, prompt: str, opts: list[str], named: bool = False) -> list[float]:
        """Probabilities of the options (normalised over them; uniform if the model gives none). Lettered options: the
        log-probabilities of the first answer token; named options: the JSON answer constrained to the names (one-hot,
        greedy)."""
        n = len(opts)
        p = self._path(prompt)
        if p is not None and p.exists():
            try:
                got = json.loads(p.read_text(encoding="utf-8"))["p"][:n]
                self.hits += 1
                return got
            except ValueError, KeyError:
                p.unlink(missing_ok=True)
        import requests

        t0 = time.time()

        opt = {"num_ctx": 4096, "temperature": 0, "num_predict": 1024 if self.think else 80 if named else 3}
        body: dict = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "think": self.think,
            "logprobs": not named,
            "top_logprobs": 20,
            "options": opt,
        }
        if named:
            body["format"] = {
                "type": "object",
                "properties": {"referent": {"type": "string", "enum": opts}},
                "required": ["referent"],
            }
        r = requests.post(f"{OLLAMA_URL}/api/generate", json=body, timeout=self.timeout)
        r.raise_for_status()
        js = r.json()
        with self.lock:
            self.calls += 1
            self.seconds += time.time() - t0
        if named:
            try:
                got = json.loads(js.get("response", ""))["referent"]
            except ValueError, KeyError, TypeError:
                got = None
            probs = [float(o == got) for o in opts] if got in opts else [1.0 / n] * n
        else:
            probs = letter_probs(js.get("logprobs") or [], n)
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
            tmp.write_text(
                json.dumps({"model": self.model, "p": probs, "response": js.get("response", "")[:40]}), encoding="utf-8"
            )
            tmp.replace(p)
        return probs


class HFReader:
    """Lettered-option reading by a local Hugging Face causal model (transformers, ROCm or CPU): P(option) from the
    next-token distribution after the chat prompt, cached on disk like Reader."""

    def __init__(self, model: str, cache: Path | None = CACHE, device: str | None = None):
        self.model, self.cache, self.device = model, cache, device
        self.lock = threading.Lock()
        self.calls = self.hits = 0
        self.seconds = 0.0
        self._net = None
        self.think = False

    def _path(self, prompt: str) -> Path | None:
        return cache_path(self.cache, self.model, prompt)

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dev = self.device or os.environ.get("PART_REFFB_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        self.torch, self.dev = torch, dev
        self.tok = AutoTokenizer.from_pretrained(self.model)
        self._net = AutoModelForCausalLM.from_pretrained(self.model, dtype=torch.bfloat16).to(dev).eval()
        self.letter_ids = [self.tok.encode(x, add_special_tokens=False)[0] for x in LETTERS]

    def options(self, prompt: str, opts: list[str], named: bool = False) -> list[float]:
        n = len(opts)
        p = self._path(prompt)
        if p is not None and p.exists():
            try:
                got = json.loads(p.read_text(encoding="utf-8"))["p"][:n]
                self.hits += 1
                return got
            except ValueError, KeyError:
                p.unlink(missing_ok=True)
        t0 = time.time()
        with self.lock:
            if self._net is None:
                self._load()
            torch = self.torch
            text = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
            )
            enc = self.tok(text, return_tensors="pt").to(self.dev)
            net = self._net
            assert net is not None
            with torch.no_grad():
                logits = net(**enc).logits[0, -1].float()
            pr = torch.softmax(logits, -1)[self.letter_ids[:n]]
            probs = (pr / pr.sum()).tolist()
            self.calls += 1
            self.seconds += time.time() - t0
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(f".{os.getpid()}.{threading.get_ident()}.part")
            tmp.write_text(json.dumps({"model": self.model, "p": probs}), encoding="utf-8")
            tmp.replace(p)
        return probs


def letter_probs(logprobs: list[dict], n: int) -> list[float]:
    """Option probabilities from the first generated token whose alternatives include an option letter."""
    for tok in logprobs:
        alts = tok.get("top_logprobs") or [tok]
        mass = [0.0] * n
        for x in alts:
            t = x.get("token", "").strip().rstrip(".):")
            if len(t) == 1 and t in LETTERS[:n]:
                mass[LETTERS.index(t)] += math.exp(x.get("logprob", -99.0))
        if sum(mass) > 0:
            z = sum(mass)
            return [m / z for m in mass]
    return [1.0 / n] * n


NONE = "no one of these (not a person)"


def read_ref(
    reader: Reader | HFReader,
    prev: list[str],
    line: str,
    a: int,
    b: int,
    cands: list[str],
    k: int = K,
    styles: tuple[str, ...] = ("a",),
    none: bool = False,
) -> dict[str | None, float]:
    """P(referent) over the candidates (and None for "no one of these" when none=True, always the last option): the
    mean over k candidate orders (and styles) of the reader's option probabilities."""
    if not cands:
        return {}
    if len(cands) == 1 and not none:
        return {cands[0]: 1.0}
    tot: dict[str | None, float] = dict.fromkeys(cands, 0.0) | ({None: 0.0} if none else {})
    n = 0
    for style in styles:
        for order in orders(len(cands), k, line):
            cs = [cands[i] for i in order]
            opts = cs + ([NONE] if none else [])
            ps = reader.options(render(prev, line, a, b, opts, style), opts, style in NAMED)
            for c, p in zip(cs + ([None] if none else []), ps, strict=True):
                tot[c] += p
            n += 1
    return {c: v / n for c, v in tot.items()}


# a line-initial phrase that may refer to a person, where people.REF does not match: "She, speaking in the side room
# at 15:20, warned that ...", "They, by way of defence, said ...", "The contributor clarified denies that ...",
# "That consultant inferred said ..." (a pronoun anywhere before a speech verb; a determiner and noun right before one)
SPEECH = (
    r"(?:said|says|told|tells|swore|swears|warn\w*|dismiss\w*|disput\w*|den(?:y|ies|ied)|reject\w*|"
    r"(?:stat|claim|testifi|testif|insist|maintain|declar|assert|report|alleg|argu|contend|remark|observ|confirm|"
    r"suggest|admit|acknowledg|accus|describ|emphasi[sz]|stress|add|not|explain|answer|respond|continu|recount)"
    r"(?:e[sd]|ed|es|s|y|ies|d|ing))\b"
)
NOT_WITNESS = (
    r"(?:court|defendant|accused|prosecution|prosecutor|defen[cs]e|record|transcript|document|report|police|"
    r"jury|judge|magistrate|clerk|evidence|statement|testimony|deposition|affidavit|article|newspaper|letter|"
    r"video|footage|investigation|government|state|committee|panel|study|analysis|expert|file|log|"
    r"minutes|memo|note|email|message|photo|exhibit|story|stories|tale|narrative|version|account|claim|"
    r"assertion|allegation|word|remark|comment|description|explanation|answer|response|idea|notion)s?\b"
)
# the line opens with the phrase (markdown bullets allowed): a pronoun inside an opening quotation is the quoted
# speaker's ("\"He was on the take,\" Ms. Melina testified, pointing at Grace"), as people.REF has it
WIDE = re.compile(
    r"^[\s*•-]*(?:(?:he|she|they)\b(?!['’])(?=.*?\b" + SPEECH + r")"
    r"|(?:the|this|that)\s+(?:same\s+)?(?!" + NOT_WITNESS + r")[^\W\d_]+"
    r"(?=\s+(?:[^\W\d_]+(?:ed|ly)\s+)?" + SPEECH + r"(?!\s+by\b)))",
    re.I | re.S,
)  # not "told by"

APP_NEXT = re.compile(r"\s*(?:[,;:]|$|(?:[^\W\d_]+ly\s+)?" + SPEECH + ")", re.I)


def line_ref(line: str, ms: list) -> re.Match | None:
    """people.REF's match as pipeline.read keeps it: none when a name or role starts right after the reference word ("The
    witness the arresting officer reported")."""
    m = people.REF.match(line)
    if m and any(m.end() <= a <= m.end() + 1 for a, _, _ in ms):
        return None
    return m


def ref_span(line: str, ms: list) -> tuple[int, int, bool] | None:
    """(start, end, wide) of a line-initial reference: people.REF's match, else a WIDE phrase followed by a speech
    verb whose span no name touches (wide=True); None when the line opens with neither."""
    m = people.REF.match(line)
    if m:
        return m.start(), m.end(), False
    w = WIDE.match(line)
    if not w:
        return None
    if any(a < w.end() + 2 and w.start() < b for a, b, _ in ms) or appositive(line, w.end(), ms):
        return None
    return w.start(), w.end(), True


def appositive(line: str, end: int, ms: list) -> bool:
    """A name right after the reference word ("The witness Ἀθηνᾶ claimed", "The witness, Cálliopé, asserted")."""
    return any(a >= end and re.fullmatch(r"[\s,]*", line[end:a]) for a, _, _ in ms)


def apposition_name(line: str, end: int, ms: list, ppl) -> int | None:
    """The witness named right after the reference word, when it reads as an apposition: the puzzle lists its witnesses
    and this is one of them (else a typo or a verb read as a name: "THE LATTER SADI THAT ..."), and a comma or a speech
    verb follows the name ("The same witness refuted the statement" is no apposition)."""
    hit = next(((e, z) for a, z, e in ms if a >= end and re.fullmatch(r"[\s,]*", line[end:a])), None)
    if hit is None:
        return None
    app, z = hit
    listed = [x for x in ppl.ents if x.roster]
    if listed and not ppl.ents[app].roster or not APP_NEXT.match(line, z):
        return None
    return app


def trigger(
    line: str,
    m: re.Match | None,
    rf: tuple | None,
    ms: list,
    branch: str | None,
    ppl,
    gap: bool = False,
    adds: tuple | None = None,
) -> str | None:
    """The kind of this line's reference when the backup reads it, or None (the rules stand alone)."""
    if m is None:
        sp = ref_span(line, ms)
        if sp and sp[2]:
            return "wide"
        return "adds" if adds else None
    if rf is None:
        return "none"
    if apposition_name(line, m.end(), ms, ppl) is not None:
        return "apposition"
    if m.group(2) or m.group(3):
        return "latter" if m.group(2) else "former"
    if branch == "fn":  # people.references' answer: nobody decoded before
        return "fn"
    if not m.group(1):  # "That informant", "The same witness", "The man stated"
        return "role"
    if branch in ("also_gender", "also_title"):
        return "also"
    if gap:
        return "gap"
    return "adds" if adds else None


def candidates(
    line: str,
    end: int,
    ms: list,
    win_ments: list[list],
    recent: list[int],
    prev_targets: list[int] | None = None,
    rule: int | None = None,
) -> list[int]:
    """Entity ids a reference may point to: a name right after it ("The witness, Ann, said"), the rules' referent,
    the last three distinct speakers decoded (latest first), the two accused just before ("She in turn says"), the
    names of the last line with names (the former and the latter); the window's other names only while fewer than two
    are found; at most MAX_CANDS."""
    ids = [e for a, _, e in ms if a >= end and re.fullmatch(r"[\s,]*", line[end:a])][:1]
    ids += [rule] if rule is not None else []
    ids += list(dict.fromkeys(reversed(recent)))[:3]
    ids += (prev_targets or [])[:2]
    last = next((mm for mm in reversed(win_ments) if mm), [])
    ids += [e for _, _, e in sorted(last, key=lambda x: x[0])]
    ids = list(dict.fromkeys(ids))
    if len(ids) < 2:
        for mm in reversed(win_ments):
            ids += [e for _, _, e in sorted(mm, key=lambda x: -x[0])]
    return list(dict.fromkeys(ids))[:MAX_CANDS]


def convention(
    line: str, end: int, ms: list, prev_se: int | None, prev_targets: list[int] | None, ppl=None
) -> int | None:
    """The rules' convention for a reference they do not read: a listed name right after it, else the one just
    accused after "in turn", else the speaker decoded before."""
    app = (
        apposition_name(line, end, ms, ppl)
        if ppl is not None
        else next((e for a, _, e in ms if a >= end and re.fullmatch(r"[\s,]*", line[end:a])), None)
    )
    if app is not None:
        return app
    if re.search(r"\bin\s+turn\b", line[:60], re.I) and prev_targets:
        return prev_targets[0]
    return prev_se


def prior(kind: str) -> float:
    """The rules' side's accuracy on a kind, shrunk toward POOLED with the weight of STRENGTH items."""
    h, n = COUNTS.get(kind, (0, 0))
    return (h + POOLED * STRENGTH) / (n + STRENGTH)


def combine(kind: str, rule_p: float, reader_p: float) -> float:
    """P(the rules' referent) when the reader prefers another one: the rules' prior on the kind times the reader's
    probability of each of the two (normalised over them and shrunk toward one half by RELIABILITY)."""
    z = rule_p + reader_p
    r = RELIABILITY * (rule_p / z if z > 0 else 0.5) + (1 - RELIABILITY) * 0.5
    pr = prior(kind)
    return pr * r / (pr * r + (1 - pr) * (1 - r))


def readings(ps: list[float], max_n: int = MAX_UNCERTAIN) -> list[tuple[tuple[int, ...], float]]:
    """Every combination of readings of independent uncertain references: (choice per reference, 0 primary or 1 the
    other; probability). Beyond max_n references, the surest keep their primary reading."""
    order = sorted(range(len(ps)), key=lambda i: ps[i])[:max_n]  # the least sure are enumerated
    out = []
    for bits in range(2 ** len(order)):
        ch = [0] * len(ps)
        pr = 1.0
        for j, i in enumerate(order):
            ch[i] = (bits >> j) & 1
            pr *= (1 - ps[i]) if ch[i] else ps[i]
        out.append((tuple(ch), pr))
    return out


class Fallback:
    """The backup: reader None reads every triggered reference by the convention (no model, no uncertainty); else
    the reader cross-checks and a disagreement becomes two readings (consult)."""

    def __init__(
        self,
        reader: Reader | HFReader | None,
        k: int = K,
        triggers: tuple[str, ...] = TRIGGERS,
        styles: tuple[str, ...] = ("a",),
    ):
        self.reader, self.k, self.triggers, self.styles = reader, k, triggers, styles
        self.consults = 0

    def stats(self) -> dict:
        """Lines read so far, model calls made and answered from the cache, seconds in the model."""
        r = self.reader
        return {
            "lines": self.consults,
            "calls": getattr(r, "calls", 0),
            "cached": getattr(r, "hits", 0),
            "model_s": round(getattr(r, "seconds", 0.0), 1),
        }

    def consult(
        self,
        lines: list[str],
        k: int,
        ms: list,
        rf: tuple | None,
        ex: list,
        branch: str | None,
        ppl,
        recent: list[int],
        prev_se: int | None = None,
        prev_targets: list[int] | None = None,
        adds: tuple | None = None,
        m: re.Match | None | bool = False,
    ) -> tuple[tuple | None, list, dict | None]:
        """(rf, ex, record) for this line. The record names the kind, the rules' and the reader's referents and, when
        they disagree, "alt" (the other reading: {"rf", "ex"}), "p_primary" and both names. m: read()'s own REF match
        (False: computed here, as line_ref)."""
        line = lines[k]
        if m is False:
            m = line_ref(line, ms)
        gap = k > 0 and not ppl.mentions(lines[k - 1])
        why = trigger(line, m, rf, ms, branch, ppl, gap, adds)
        if why is None or why not in self.triggers:
            return rf, ex, None
        if why == "adds" and adds is not None:
            a, b, rule = adds[0], adds[1], adds[2]
        else:
            sp = ref_span(line, ms)
            if not sp:
                return rf, ex, None
            a, b, _ = sp
            rule = rf[2] if rf else None
        side = rule  # the rules' side: their referent, or the convention where they have none or are known wrong
        if why in ("wide", "none", "apposition"):
            side = convention(line, b, ms, prev_se, prev_targets, ppl)
            if why == "apposition" and side is not None and side == apposition_name(line, b, ms, ppl):
                side = -1  # the name after the reference word speaks: the line keeps the name alone

        def reading(eid: int | None) -> tuple[tuple | None, list]:
            if why == "adds":
                return rf, [x for x in ex if x != adds] + ([(a, b, eid)] if eid is not None else [])
            if eid == -1 or eid is None:
                return None, ex
            return (a, b, eid), ex

        app = apposition_name(line, b, ms, ppl) if why == "apposition" else None
        side_name = ppl.name(app if side == -1 else side) if side is not None else None
        rec: dict = {"why": why, "rule": ppl.name(rule) if rule is not None else None, "side": side_name}
        self.consults += 1
        if self.reader is None:  # the convention alone
            new_rf, new_ex = reading(side)
            rec["changed"] = (new_rf, new_ex) != (rf, ex)
            return new_rf, new_ex, rec
        prev = window(lines, k)
        cand = candidates(
            line, b, ms, [ppl.mentions(x) for x in prev], recent, prev_targets, app if side == -1 else side
        )
        names = [ppl.name(e) for e in cand]
        try:
            dist = read_ref(self.reader, prev, line, a, b, names, self.k, self.styles, none=why in NONE_TRIGGERS)
        except Exception as e:
            new_rf, new_ex = reading(side)
            rec |= {"error": f"{type(e).__name__}: {e}"[:200], "changed": (new_rf, new_ex) != (rf, ex)}
            return new_rf, new_ex, rec
        best = max(dist, key=lambda c: dist[c]) if dist else None
        pick = None if best is None else cand[names.index(best)]
        if pick is not None and side == -1 and pick == app:
            pick = -1  # the reader names the appositive witness: the same reading as the rules' side
        rec |= {"pick": best, "p": round(dist.get(best, 0.0), 4) if dist else 0.0}
        side_key = side_name if side != -1 else ppl.name(app)
        if pick == side or (best is None and side is None):
            new_rf, new_ex = reading(side)
            rec |= {"agree": True, "changed": (new_rf, new_ex) != (rf, ex)}
            return new_rf, new_ex, rec
        p_side = combine(why, dist.get(side_key, 0.0) if side is not None else dist.get(None, 0.0), dist.get(best, 0.0))
        first, second = (side, pick) if p_side >= 0.5 else (pick, side)
        p1 = max(p_side, 1 - p_side)
        new_rf, new_ex = reading(first)
        rec |= {"agree": False, "p_rules": round(p_side, 4), "changed": (new_rf, new_ex) != (rf, ex)}
        if p1 < CERTAIN:
            alt_rf, alt_ex = reading(second)
            rec |= {
                "alt": {"rf": alt_rf, "ex": alt_ex},
                "p_primary": round(p1, 4),
                "pick_primary": side_name if first == side else best,
                "pick_alt": best if first == side else side_name,
            }
        return new_rf, new_ex, rec


FALLBACK: Fallback | None = None  # set by driver.main (--ref-fb); None leaves references to the rules


def configure(spec: str | None) -> None:
    """spec: "off"; "rules[,,TRIGGER+...]" (the convention, no model); or MODEL[,K[,TRIGGER+...[,STYLE+...]]] with
    MODEL an Ollama name or hf:PATH (a transformers model)."""
    global FALLBACK
    if not spec or spec == "off":
        FALLBACK = None
        return
    parts = spec.split(",")
    model = parts[0] or MODEL
    k = int(parts[1]) if len(parts) > 1 and parts[1] else K
    trig = tuple(parts[2].split("+")) if len(parts) > 2 and parts[2] else TRIGGERS
    styles = tuple(parts[3].split("+")) if len(parts) > 3 and parts[3] else ("a",)
    reader = None if model == "rules" else HFReader(model[3:]) if model.startswith("hf:") else Reader(model)
    FALLBACK = Fallback(reader, k, trig, styles)
