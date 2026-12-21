"""The pair reader: pair scores for every testimony sentence, puzzle-level decoding, grounded solver.

The layout parser of rules_reader.py splits the puzzle into testimony sentences and finds the names in each. A scorer gives,
for each sentence, the probability that each named witness made it (SPK) and a label distribution for each ordered
pair (speaker, other witness) over the label scheme of docs/architecture.md (tagger.LABELS). Decoding takes the
most probable speaker, keeps a pair as an attack when the probability mass of the policy's attack labels exceeds one
half, repairs cycles by dropping the least probable edge on each, and marks as claimers the speakers whose sentence
states the claim.

Scorers: `tagger:DIR` (the fine-tuned DeBERTa), `nli[:MODEL]` (a zero-shot NLI model on CPU, hypotheses built from
the preamble's attack word; training-free), `oracle` (gold labels of a generator set; tests the decoding).

    python -m monologos.pairs eval SET.jsonl --scorer nli --policy R1 \
        --out PRED.jsonl --trace TRACE.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from monologos import (
    generator,
    rules_reader,
    tagger,
)

LABELS = tagger.LABELS


def mentions(line: str, known: set[str], keep: frozenset[str]) -> list[tuple[int, int, str]]:
    """Character spans of the witness names rules_reader.slot finds in the line, in order."""
    _, names = rules_reader.slot(line, known, keep)
    out = []
    for n in names:
        for m in re.finditer(rf"(?<![\w’-])(?<!\w'){re.escape(n)}(?![\w-])", line):
            out.append((m.start(), m.end(), n))
    return sorted(out)


BATCH = 64  # tagger examples per forward pass (every pass is filled to this many rows)
CANDIDATE_CHUNK = 256  # bound marked strings and tokenizer Python objects per inference call
MAX_LINE_CANDIDATES = 4096
MAX_CANDIDATES = 32768
MAX_CANDIDATE_CHARS = 32 * 2**20


class CandidateBudgetExceeded(RuntimeError):
    """The complete candidate set cannot fit the reader's allocation budget."""


def candidate_cost(P: str, line: str, ments: list) -> tuple[int, int]:
    """(candidates, characters) a line is charged against the budgets: n * n for its n named people. The examples it
    makes (TaggerScorer.examples) are the n * n pairs plus n speaker examples, so the real count can exceed the
    charge by n (at most 64 at MAX_LINE_CANDIDATES); the charge is kept as the submitted runs had it, since changing
    it would change which lines are refused."""
    n = len({m[2] for m in ments})
    count = n * n
    chars = count * (len(P) + len(line) + 32)
    if count > MAX_LINE_CANDIDATES or chars > MAX_CANDIDATE_CHARS:
        raise CandidateBudgetExceeded(f"line requires {count} candidates / {chars} characters")
    return count, chars


SELFPAIR_SECOND = os.environ.get("PART_SELFPAIR_SECOND") == "1"  # score a self-pair only from a second mention


class TaggerScorer:
    def __init__(self, path: str, device: str = "cuda"):
        self.m = tagger.Model(path, device, inference=True)

    @staticmethod
    def examples(P: str, line: str, ments: list[tuple[int, int, str]]) -> tuple[list[dict], list[tuple]]:
        candidate_cost(P, line, ments)  # reject before copying any marked text
        if not re.search(r"[.!?…][\"”’')\]]*\s*$", line):  # training sentences end with a stop; parsed lines lose it,
            line = line.rstrip() + "."  # and without it the tagger reads neutral statements as attacks (OTHER -> WORD)
        first = {}
        for a, b, n in ments:  # one span per name: its first mention
            first.setdefault(n, (a, b))
        names = list(first)
        exs, keys = [], []
        for s in names:
            exs.append({"a": P, "b": tagger.mark(line, first[s], None)})
            keys.append((s, None))
            for t in names:
                # Repeated mentions let a self-pair mark speaker and target separately.
                target = (
                    next(((a, b) for a, b, n in ments if n == t and (a, b) != first[s]), first[t])
                    if t == s
                    else first[t]
                )
                if SELFPAIR_SECOND and t == s and target == first[s]:
                    continue  # one mention: no second mention to mark as the target, so no self-pair (PART_SELFPAIR_SECOND)
                exs.append({"a": P, "b": tagger.mark(line, first[s], target)})
                keys.append((s, t))
        return exs, keys

    def score_many(self, calls: list[tuple]) -> list[tuple[dict, dict]]:
        """Admit the complete set, then tokenize bounded chunks with the fixed batch shapes.

        A chunk changes batching order only; Model.predict pads each bucket to BATCH,
        so an example keeps the same inference shape and every admitted pair is retained.
        """
        costs = [candidate_cost(*c) for c in calls]
        count, chars = sum(c[0] for c in costs), sum(c[1] for c in costs)
        if count > MAX_CANDIDATES or chars > MAX_CANDIDATE_CHARS:
            raise CandidateBudgetExceeded(f"batch requires {count} candidates / {chars} characters")
        out = [({}, {}) for _ in calls]
        batch, destinations = [], []

        def flush():
            if not batch:
                return
            probs = self.m.predict(batch, bs=BATCH)
            for (index, s, t), p in zip(destinations, probs, strict=True):
                spk, pair = out[index]
                d = dict(zip(LABELS, p))
                if t is None:
                    spk[s] = d["SPK"]
                else:
                    pair[(s, t)] = d
            batch.clear()
            destinations.clear()

        for index, call in enumerate(calls):
            exs, keys = self.examples(*call)
            for ex, (s, t) in zip(exs, keys, strict=True):
                batch.append(ex)
                destinations.append((index, s, t))
                if len(batch) == CANDIDATE_CHUNK:
                    flush()
        flush()
        return out

    def score(self, P: str, line: str, ments: list[tuple[int, int, str]]) -> tuple[dict, dict]:
        return self.score_many([(P, line, ments)])[0]


class NLIScorer:
    """Zero-shot: entailment of label hypotheses about (speaker, target); the speaker from rules_reader.py's frames when they
    match, else the entailment of '{s} made this statement'."""

    HYP = {
        "PRED": "{s} says that {t} is {P}.",
        "SINC": "{s} says that {t} is lying.",
        "CRED": "{s} says that {t} cannot be believed.",
        "BIAS": "{s} says that {t} is biased.",
        "INCONS": "{s} says that {t} contradicted themselves.",
        "COMP": "{s} says that {t} was not in a position to know.",
        "CONTRA": "{s} says that what {t} said is false.",
        "WEAK": "{s} says that {t}'s account is not corroborated.",
        "SUPPORT": "{s} says that {t} is honest.",
        "NEG": "{s} says that {t} is not lying.",
    }

    def __init__(self, model: str = "MoritzLaurer/deberta-v3-large-zeroshot-v2.0", device: str = "cpu"):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch, self.device = torch, device
        self.tok = AutoTokenizer.from_pretrained(model)
        self.net = AutoModelForSequenceClassification.from_pretrained(model).to(device).eval()
        self.ent = next(i for i, x in self.net.config.id2label.items() if x.lower().startswith("entail"))

    def entail(self, prem: str, hyps: list[str]) -> list[float]:
        torch = self.torch
        with torch.no_grad():
            enc = self.tok([prem] * len(hyps), hyps, return_tensors="pt", padding=True, truncation=True).to(self.device)
            return torch.softmax(self.net(**enc).logits.float(), -1)[:, self.ent].tolist()

    def score(self, P: str, line: str, ments: list[tuple[int, int, str]]) -> tuple[dict, dict]:
        names = list(dict.fromkeys(n for _, _, n in ments))
        framed = rules_reader.speaker_of(line, frozenset())
        if framed in names:
            spk = {n: float(n == framed) for n in names}
        elif len(names) == 1:
            spk = {names[0]: 1.0}
        else:
            spk = dict(zip(names, self.entail(line, [f"{n} made this statement." for n in names])))
        s = max(spk, key=spk.__getitem__)
        pair = {}
        for t in names:
            if t == s:
                continue
            labs = list(self.HYP)
            e = self.entail(line, [self.HYP[k].format(s=s, t=t, P=P) for k in labs])
            d = dict.fromkeys(LABELS, 0.0)
            best = max(range(len(labs)), key=e.__getitem__)
            if e[best] > 0.5:
                d[labs[best]] = e[best]
                d["NONE"] = 1 - e[best]
            else:
                d["NONE"] = 1.0
            pair[(s, t)] = d
        return spk, pair


class OracleScorer:
    """Gold labels of a generator set, looked up by sentence text: a test of layout parsing and decoding alone."""

    def __init__(self, rows: list[dict]):
        self.by = {}
        for r in rows:
            for st in r["statements"]:
                self.by[st["text"].rstrip(".")] = st

    def score(self, P: str, line: str, ments: list[tuple[int, int, str]]) -> tuple[dict, dict]:
        st = self.by.get(line.rstrip(".")) or next(
            (v for k, v in self.by.items() if rules_reader.norm(line) in rules_reader.norm(k)), None
        )  # a cleaned or split line
        names = list(dict.fromkeys(n for _, _, n in ments))
        if not st:
            return dict.fromkeys(names, 0.0), {}
        spk = {n: float(n == st["speaker"]) for n in names}
        pair = {}
        for t in names:
            if t != st["speaker"]:
                lab = st["label"] if t in st["targets"] else "NONE"
                pair[(st["speaker"], t)] = {x: float(x == lab) for x in LABELS}
        return spk, pair


class Cached:
    """The binary and multi-label prompts share their testimony: score each sentence once. With `disk` (a .pkl path)
    the memo is loaded from it and saved back by `save`, so runs of the same model share their scores."""

    def __init__(self, scorer, disk: str | Path | None = None):
        self.scorer, self.memo, self.disk = scorer, {}, Path(disk) if disk else None
        if self.disk and self.disk.exists():
            import pickle

            self.memo = pickle.loads(self.disk.read_bytes())

    def save(self) -> None:
        if self.disk:
            import pickle

            self.disk.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.disk.with_suffix(".tmp")
            tmp.write_bytes(pickle.dumps(self.memo, protocol=pickle.HIGHEST_PROTOCOL))
            tmp.replace(self.disk)

    def score(self, P: str, line: str, ments: list[tuple[int, int, str]]) -> tuple[dict, dict]:
        key = (P, line, tuple(ments))
        if key not in self.memo:
            self.memo[key] = self.scorer.score(P, line, ments)
        return self.memo[key]

    def prefetch(self, calls: list[tuple]) -> None:
        """Score the calls not yet in the memo together (score_many when the scorer has it)."""
        todo = list(dict.fromkeys((P, line, tuple(m)) for P, line, m in calls if (P, line, tuple(m)) not in self.memo))
        if not todo:
            return
        many = getattr(self.scorer, "score_many", None)
        outs = (
            many([(P, line, list(m)) for P, line, m in todo])
            if many
            else [self.scorer.score(P, line, list(m)) for P, line, m in todo]
        )
        self.memo.update(zip(todo, outs))


def cache_path(root: str | Path, model: str, device: str = "cuda") -> Path:
    """Where a model's scores live: keyed by the model spec, the device and its precision (bf16 autocast on a GPU,
    fp32 on the CPU) and the code that builds its inputs, so a change to any starts a fresh cache."""
    import hashlib
    import inspect

    code = inspect.getsource(TaggerScorer.examples) + inspect.getsource(tagger.mark) + str(tagger.MARKERS)
    code += inspect.getsource(tagger.Model.predict) + inspect.getsource(tagger.Model.batch) + str(tagger.BUCKET)
    if SELFPAIR_SECOND:  # the switch changes which pairs are scored, so its scores live apart
        code += "PART_SELFPAIR_SECOND=1"
    for p in re.split(r"[,:]", model):  # a model retrained in the same folder gets a new cache
        code += "".join(f"{w.name}{w.stat().st_mtime_ns}" for w in sorted(Path(p).glob("*.safetensors")))
    kind = device.split(":")[0]
    prec = f"{kind}:{'fp32' if kind == 'cpu' else 'bf16'}"  # tagger.Model.predict autocasts off the CPU
    return Path(root) / (hashlib.sha1((model + "\n" + prec + "\n" + code).encode()).hexdigest()[:16] + ".pkl")


RERANK = """A sentence of testimony from a court case:

"{line}"

What does {s} say about {t}? Choose one.
A. {t} is {P}, lying, untrustworthy, biased or inconsistent, so {t} should not be believed
B. {t} was not in a position to know (not present, could not see)
C. what {t} stated is false
D. {t}'s account is not confirmed by anyone, without saying {t} is wrong or dishonest
E. {t} is honest, reliable or not lying
F. something else, or nothing about whether {t} can be believed
Return JSON {{"choice": one letter}}."""
CHOICE = {"A": "CRED", "B": "COMP", "C": "CONTRA", "D": "WEAK", "E": "SUPPORT", "F": "OTHER"}


def ask_reader(model: str, line: str, s: str, t: str, P: str) -> str:
    from monologos import llm

    schema = {
        "type": "object",
        "required": ["choice"],
        "properties": {"choice": {"type": "string", "enum": list(CHOICE)}},
    }
    a = llm.ask_json(
        "ollama",
        RERANK.format(line=line, s=s, t=t, P=P or "not truthful"),
        "argpart-v2-rerank",
        schema=schema,
        model=model,
        timeout=900,
    )
    return CHOICE.get(a.get("choice", "F"), "OTHER")


def is_roster(line: str, ments: list[tuple[int, int, str]], P: str, claim: str | None) -> bool:
    """A line that only lists witnesses ("The witnesses are A, B and C", "Witnesses: A, B, C"): at least three names
    joined by commas or "and", no name outside that list, and no "that", quotation, attack word or claim around it."""
    if len(ments) < 3:
        return False
    runs, cur = [], [ments[0]]  # maximal runs of names joined by list separators
    for a, b in zip(ments, ments[1:]):
        if re.fullmatch(r",?\s*(?:,|and|&)?\s*", line[a[1] : b[0]]):
            cur.append(b)
        else:
            runs.append(cur)
            cur = [b]
    runs.append(cur)
    run = max(runs, key=len)
    outside = [m for m in ments if m not in run]
    if len(run) < 3 or any(m[0] > 0 for m in outside):  # a line-initial capital ("Listed below …") may be misread
        return False
    before, after = line[: run[0][0]], line[run[-1][1] :]
    rest = f" {before} {after} "
    if len(after.split()) > 4 or re.search(
        r"\bthat\b|[\"“”]|\baccording to\b|\b(?:says?|said|claims?|claimed|states?|"
        r"stated|accuses?|accused)\b",
        rest,
        re.I,
    ):
        return False
    if P and f" {rules_reader.norm(P)} " in f" {rules_reader.norm(rest)} ":
        return False
    return not (
        claim and rules_reader.norm(claim) and f" {rules_reader.norm(claim)} " in f" {rules_reader.norm(line)} "
    )


def solve(speakers: list[str], att: set[tuple[str, str]], claimers: set[str], multi: bool) -> object:
    believed = rules_reader.grounded(set(speakers) | {x for e in att for x in e}, att) & set(speakers)
    return sorted(believed) if multi else ("yes" if claimers & believed else "no")


def read(
    prompt: str,
    scorer,
    policy: str,
    reader: str | None = None,
    band: float = 0.35,
    max_asks: int = 6,
    other: list | None = None,
    multi: bool | None = None,
) -> tuple[object, dict]:
    """`other`: the attack edges another system read in this puzzle; edges where the two disagree are the first
    candidates for the reader. `multi`: the answer type of the prompt field (None: inferred from the question)."""
    p = rules_reader.parse(prompt, multi)
    labs = generator.RUN_POLICIES[policy]
    keep = frozenset(w for w in re.findall(rules_reader.NAME, p.claim or "") if rules_reader.is_cap(w))
    known: set[str] = set()
    for ln in p.lines:
        s = rules_reader.speaker_of(ln, keep)
        if s:
            known.add(s)
    keep = keep - known
    P = p.attack or ""
    speakers: list[str] = []
    edges: dict[tuple[str, str], float] = {}
    claimers: set[str] = set()
    sentences = []
    cands: list[tuple[float, str, str, float, str]] = []
    for ln in p.lines:
        ments = mentions(ln, known, keep)
        if not ments:
            continue
        if is_roster(ln, ments, P, p.claim):
            known |= {n for _, _, n in ments}
            continue
        spk, pair = scorer.score(P, ln, ments)
        if not spk:
            continue
        s = max(spk, key=spk.__getitem__)
        known.add(s)
        if s not in speakers:
            speakers.append(s)
        rec = {"line": ln, "speaker": s, "p_speaker": round(spk[s], 3), "pairs": {}}
        for (a, t), d in pair.items():
            if a != s:
                continue
            pa = sum(v for k, v in d.items() if k in labs)
            rec["pairs"][t] = {"p_attack": round(pa, 3), "label": max(d, key=d.__getitem__)}
            cands.append((abs(pa - 0.5), s, t, pa, ln))
            if pa > 0.5:
                edges[(s, t)] = max(edges.get((s, t), 0.0), pa)
        if p.claim and rules_reader.norm(p.claim) and f" {rules_reader.norm(p.claim)} " in f" {rules_reader.norm(ln)} ":
            claimers.add(s)
        sentences.append(rec)
    edges = acyclic(edges)
    if other is not None:
        line_of = {}
        for rec in sentences:
            for t in rec["pairs"]:
                line_of.setdefault((rec["speaker"], t), rec["line"])
        for s, t in {tuple(e) for e in other} ^ set(edges):
            ln = line_of.get((s, t)) or next((x for x in p.lines if s in x and t in x), None)
            if ln:
                cands.append((-1.0, s, t, 0.5, ln))  # disagreements first
    asked = []
    if reader:  # solver-aware rerank: ask about uncertain pairs whose flip changes the answer
        for _, s, t, pa, ln in sorted(cands):
            if abs(pa - 0.5) > band or len(asked) >= max_asks:
                break
            att = set(edges)
            now = solve(speakers, att, claimers, p.multi)
            flip = att ^ {(s, t)}
            if solve(speakers, flip, claimers, p.multi) == now or find_cycle(flip):
                continue
            lab = ask_reader(reader, ln, s, t, P)
            asked.append({"pair": [s, t], "p_attack": pa, "reader": lab})
            if lab in generator.RUN_POLICIES[policy]:
                edges[(s, t)] = max(edges.get((s, t), 0.0), 0.5)
            else:
                edges.pop((s, t), None)
    att = set(edges)
    g = {
        "speakers": sorted(speakers),
        "attacks": sorted(att),
        "claimers": sorted(claimers),
        "sentences": sentences,
        "asked": asked,
    }
    return solve(speakers, att, claimers, p.multi), g


def acyclic(edges: dict[tuple[str, str], float]) -> dict[tuple[str, str], float]:
    """Drop the least probable edge of each cycle until none is left (PART graphs are acyclic)."""
    edges = dict(edges)
    while cyc := find_cycle(set(edges)):
        del edges[min(cyc, key=lambda e: (edges[e], e))]  # ties by name: no dependence on hash order
    return edges


def find_cycle(es: set[tuple[str, str]]) -> list[tuple[str, str]] | None:
    succ: dict[str, list[str]] = {}
    for a, b in sorted(es):
        succ.setdefault(a, []).append(b)
    state: dict[str, int] = {}
    path: list[str] = []

    def dfs(u: str) -> list[tuple[str, str]] | None:
        state[u] = 1
        path.append(u)
        for v in succ.get(u, []):
            if state.get(v) == 1:
                cyc = path[path.index(v) :] + [v]
                return list(zip(cyc, cyc[1:]))
            if v not in state and (c := dfs(v)):
                return c
        state[u] = 2
        path.pop()
        return None

    for u in list(succ):
        if u not in state and (c := dfs(u)):
            return c
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["eval", "predict"])
    ap.add_argument("data", type=Path)
    ap.add_argument("--scorer", default="nli")
    ap.add_argument("--policy", default="R1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--trace", type=Path)
    ap.add_argument("--reader", help="Ollama model for the solver-aware rerank of uncertain pairs")
    ap.add_argument("--band", type=float, default=0.35, help="rerank pairs with |p_attack - 0.5| up to this")
    ap.add_argument(
        "--other", type=Path, help="trace of another system (pipeline --trace): disagreements go to the reader"
    )
    a = ap.parse_args()
    rows = [json.loads(line) for line in a.data.open(encoding="utf-8")]
    kind, _, arg = a.scorer.partition(":")
    scorer = (
        OracleScorer(rows)
        if kind == "oracle"
        else TaggerScorer(arg, a.device)
        if kind == "tagger"
        else NLIScorer(arg or "MoritzLaurer/deberta-v3-large-zeroshot-v2.0", a.device)
    )
    scorer = Cached(scorer)
    preds, trace = [], []
    other = {t["id"]: t for t in map(json.loads, a.other.open(encoding="utf-8"))} if a.other else {}
    for r in rows:
        o = other.get(r["id"], {})
        b, gb = read(
            r["binary_prompt"],
            scorer,
            a.policy,
            a.reader,
            a.band,
            other=o["binary"]["attacks"] if o else None,
            multi=False,
        )
        m, gm = read(
            r["multi_label_prompt"],
            scorer,
            a.policy,
            a.reader,
            a.band,
            other=o["multi"]["attacks"] if o else None,
            multi=True,
        )
        preds.append({"id": r["id"], "binary": b, "multi_label": m})
        trace.append({"id": r["id"], "binary": gb, "multi": gm})
    if a.out:
        a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in preds), encoding="utf-8")
    if a.trace:
        a.trace.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in trace), encoding="utf-8")
    if a.cmd == "eval":
        from monologos import evaluate

        print(json.dumps(evaluate.metrics(evaluate.item_scores(rows, preds, a.policy))))


if __name__ == "__main__":
    main()
