"""Probabilistic decoding of PART puzzles: sample attack graphs from the tagger's probabilities and solve each one.

The decode of the pair reader (pairs.py) keeps an edge when its attack probability exceeds one half, takes the most
probable speaker of each sentence and repairs cycles. Here the same parse (the pair reader's layout, mentions and roster
rule) is scored once into a rich trace that keeps every speaker probability and every pair's full label distribution;
decoders then read that trace:

- `thr`: the pair reader's decode (argmax speaker, p_attack > 0.5, cycle repair), as the reference;
- `map`: Monte Carlo over graphs (speaker ~ its normalised SPK probability, each edge ~ Bernoulli(p_attack)), the
  most frequent full answer (the multi-label list, or yes/no);
- `marg`: the same samples, each witness listed when its acceptance probability exceeds one half;
- `exact`: enumeration of every subset of the uncertain edges (speakers fixed), the constellation approach, for
  puzzles with few uncertain edges; a check of the sampler.

Options: temperature T on the 14-way label distribution (fitted by `calib`), speaker mode `cat` (one speaker per
sentence) or `ind` (each name independently, so a sentence may have none or several), cycle handling `drop` (the pair
reader's repair inside each sample) or `none` (grounded semantics leaves cycles undecided), and a soft prior that
down-weights samples in which nobody states the claim. `sim` corrupts gold graphs with known noise and compares the
decoders.

    python tests/fixtures/probsolve.py score SET.jsonl --tagger DIR --out RICH.jsonl
    python tests/fixtures/probsolve.py decode SET.jsonl RICH.jsonl --out-dir DIR
    python tests/fixtures/probsolve.py calib FIT.rich:FIT.set [...] --apply R:S [...]
    python tests/fixtures/probsolve.py exact SET.jsonl RICH.jsonl
    python tests/fixtures/probsolve.py sim SET.jsonl [...]
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from monologos import evaluate  # noqa: E402
from monologos import generator  # noqa: E402
from monologos import rules_reader  # noqa: E402
from monologos import tagger  # noqa: E402
from monologos import pairs  # noqa: E402

LABELS = tagger.LABELS


# ---- rich traces -------------------------------------------------------------------------------------------------

def rich(prompt: str, scorer) -> dict:
    """pairs.read up to the scores: every sentence with all speaker probabilities and all pair label distributions."""
    p = rules_reader.parse(prompt)
    keep = frozenset(w for w in re.findall(rules_reader.NAME, p.claim or "") if rules_reader.is_cap(w))
    known: set[str] = set()
    for ln in p.lines:
        s = rules_reader.speaker_of(ln, keep)
        if s:
            known.add(s)
    keep = keep - known
    P = p.attack or ""
    sents = []
    for ln in p.lines:
        ments = pairs.mentions(ln, known, keep)
        if not ments:
            continue
        if pairs.is_roster(ln, ments, P, p.claim):
            known |= {n for _, _, n in ments}
            continue
        spk, pair = scorer.score(P, ln, ments)
        if not spk:
            continue
        known.add(max(spk, key=spk.__getitem__))
        claim = bool(p.claim and rules_reader.norm(p.claim) and f" {rules_reader.norm(p.claim)} " in f" {rules_reader.norm(ln)} ")
        sents.append({"line": ln, "spk": {k: round(v, 6) for k, v in spk.items()},
                      "pair": {f"{a}\t{t}": [round(d[x], 6) for x in LABELS] for (a, t), d in pair.items()},
                      "claim": claim})
    return {"multi": p.multi, "sents": sents}


def score_cmd(a: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in open(a.set)]
    sc = pairs.Cached(pairs.TaggerScorer(a.tagger, a.device))
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps({"id": r["id"], "binary": rich(r["binary_prompt"], sc),
                                "multi": rich(r["multi_label_prompt"], sc)}, ensure_ascii=False) + "\n")


# ---- solving -------------------------------------------------------------------------------------------------------

def grounded(nodes: set[str], att: set[tuple[str, str]]) -> set[str]:
    """Grounded extension in linear time (same result as part.grounded, cycles left undecided)."""
    succ: dict[str, list[str]] = defaultdict(list)
    live = dict.fromkeys(nodes, 0)  # attackers not yet rejected
    for x, y in att:
        succ[x].append(y)
        live[y] = live.get(y, 0) + 1
        live.setdefault(x, 0)
    acc: set[str] = set()
    rej: set[str] = set()
    todo = [n for n, k in live.items() if k == 0]
    while todo:
        x = todo.pop()
        if x in acc or x in rej:
            continue
        acc.add(x)
        for y in succ[x]:
            if y in rej:
                continue
            rej.add(y)
            for z in succ[y]:
                live[z] -= 1
                if live[z] == 0 and z not in rej:
                    todo.append(z)
    return acc


def solve(speakers: set[str], att: set[tuple[str, str]], claimers: set[str], multi: bool):
    believed = grounded(speakers | {x for e in att for x in e}, att) & speakers
    return tuple(sorted(believed)) if multi else ("yes" if claimers & believed else "no")


CAL = None  # an isotonic map of p_attack fitted on seen families (`--iso`), applied after the temperature


def pattack(dist: list[float], labs: set[str], T: float) -> float:
    if T == 1.0:
        p = sum(q for x, q in zip(LABELS, dist) if x in labs)
    else:
        w = [max(q, 1e-12) ** (1.0 / T) for q in dist]
        p = sum(v for x, v in zip(LABELS, w) if x in labs) / sum(w)
    return float(CAL.predict([p])[0]) if CAL is not None else p


def fit_iso(specs: list[str], policy: str):
    """Isotonic regression of gold attack on p_attack over the gold-speaker pairs of RICH:SET specs, clipped to
    [0.005, 0.995] so that no sampled edge is certain."""
    from sklearn.isotonic import IsotonicRegression

    labs = generator.POLICIES[policy]
    data = []
    for spec in specs:
        rp, sp = spec.split(":")
        data += gold_pairs([json.loads(line) for line in open(sp)], rp, policy)
    ps = [sum(q for x, q in zip(LABELS, d) if x in labs) for d, _ in data]
    return IsotonicRegression(y_min=0.005, y_max=0.995, out_of_bounds="clip").fit(ps, [y for _, y in data])


def repair(edges: dict[tuple[str, str], float]) -> set[tuple[str, str]]:
    return set(pairs.acyclic(edges))


def threshold(rp: dict, labs: set[str], T: float = 1.0, multi_spk: bool = False):
    """The pair reader's decode; with multi_spk, every name with SPK > 0.5 is a speaker of the sentence (none, one or
    several)."""
    speakers, claimers, edges = set(), set(), {}
    for st in rp["sents"]:
        ss = ({k for k, v in st["spk"].items() if v > 0.5} if multi_spk
              else {max(st["spk"], key=st["spk"].__getitem__)})
        speakers |= ss
        if st["claim"]:
            claimers |= ss
        for k, d in st["pair"].items():
            a, t = k.split("\t")
            if a in ss and (pa := pattack(d, labs, T)) > 0.5:
                edges[(a, t)] = max(edges.get((a, t), 0.0), pa)
    return solve(speakers, repair(edges), claimers, rp["multi"])


def prepared(rp: dict, labs: set[str], T: float):
    """Per sentence: speaker distribution and, per candidate speaker, its (target, p_attack) list."""
    out = []
    for st in rp["sents"]:
        z = sum(st["spk"].values()) or 1.0
        spk = {k: v / z for k, v in st["spk"].items()}
        by: dict[str, list[tuple[str, float]]] = defaultdict(list)
        for k, d in st["pair"].items():
            a, t = k.split("\t")
            by[a].append((t, pattack(d, labs, T)))
        out.append((spk, st["spk"], by, st["claim"]))
    return out


def sample_answers(rp: dict, labs: set[str], T: float = 1.0, n: int = 400, mode: str = "cat", cycles: str = "drop",
                   claim_prior: float = 1.0, seed: int = 0) -> tuple[Counter, Counter, float]:
    """Weighted answer counts, witness acceptance weights and total weight over n sampled graphs."""
    rng = random.Random(seed)
    prep = prepared(rp, labs, T)
    answers: Counter = Counter()
    accept: Counter = Counter()
    total = 0.0
    for _ in range(n):
        speakers, claimers, edges = set(), set(), {}
        for spk, raw, by, claim in prep:
            if mode == "cat":
                u, acc_p, chosen = rng.random(), 0.0, None
                for k, v in spk.items():
                    acc_p += v
                    if u <= acc_p:
                        chosen = k
                        break
                ss = [chosen or max(spk, key=spk.__getitem__)]
            else:
                ss = [k for k, v in raw.items() if rng.random() < v]
            for s in ss:
                speakers.add(s)
                if claim:
                    claimers.add(s)
                for t, pa in by.get(s, ()):
                    if rng.random() < pa:
                        edges[(s, t)] = max(edges.get((s, t), 0.0), pa)
        att = repair(edges) if cycles == "drop" else set(edges)
        w = 1.0 if claimers or claim_prior == 1.0 else claim_prior
        ans = solve(speakers, att, claimers, rp["multi"])
        answers[ans] += w
        if rp["multi"]:
            for x in ans:
                accept[x] += w
        total += w
    return answers, accept, total


def decide(answers: Counter, accept: Counter, total: float, multi: bool) -> tuple:
    mp = max(answers, key=answers.__getitem__)
    if not multi:
        return mp, mp
    marg = tuple(sorted(x for x, w in accept.items() if w / total > 0.5))
    return mp, marg


def fmt(ans) -> object:
    return list(ans) if isinstance(ans, tuple) else ans


# ---- decode command --------------------------------------------------------------------------------------------------

CONFIGS = {  # name: (mode, cycles, claim_prior)
    "cat-drop": ("cat", "drop", 1.0),
    "cat-none": ("cat", "none", 1.0),
    "ind-drop": ("ind", "drop", 1.0),
    "ind-drop-claim": ("ind", "drop", 0.1),
}


def decode_cmd(a: argparse.Namespace) -> None:
    global CAL
    if a.iso:
        CAL = fit_iso(a.iso, a.policy)
    rows = [json.loads(line) for line in open(a.set)]
    rich_by = {t["id"]: t for t in map(json.loads, open(a.rich))}
    labs = generator.POLICIES[a.policy]
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    preds: dict[str, list[dict]] = defaultdict(list)
    differ = Counter()
    for r in rows:
        t = rich_by[r["id"]]
        tb, tm = threshold(t["binary"], labs, a.T), threshold(t["multi"], labs, a.T)
        preds["thr"].append({"id": r["id"], "binary": tb, "multi_label": fmt(tm)})
        preds["thr-multi"].append({"id": r["id"], "binary": threshold(t["binary"], labs, a.T, True),
                                   "multi_label": fmt(threshold(t["multi"], labs, a.T, True))})
        for name in filter(None, a.configs.split(",")):
            mode, cyc, cp = CONFIGS[name]
            sb = sample_answers(t["binary"], labs, a.T, a.n, mode, cyc, cp, seed=1)
            sm = sample_answers(t["multi"], labs, a.T, a.n, mode, cyc, cp, seed=2)
            bmap, _ = decide(*sb, False)
            mmap, mmarg = decide(*sm, True)
            preds[f"map-{name}"].append({"id": r["id"], "binary": bmap, "multi_label": fmt(mmap)})
            preds[f"marg-{name}"].append({"id": r["id"], "binary": bmap, "multi_label": fmt(mmarg)})
            differ[f"map-{name} multi"] += mmap != tm
            differ[f"map-{name} binary"] += bmap != tb
    tag = f"T{a.T:g}" + ("-iso" if a.iso else "")
    for k, v in preds.items():
        p = out / f"{Path(a.set).stem}.{k}.{tag}.pred.jsonl"
        p.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in v))
        m = evaluate.metrics(evaluate.item_scores(rows, v, a.policy))
        f1 = item_f1(rows, v, a.policy)
        print(json.dumps({"set": Path(a.set).stem, "decoder": k, "T": a.T, "iso": bool(a.iso)} | m | {"item_f1": f1}), flush=True)
    print(json.dumps({"set": Path(a.set).stem, "T": a.T, "answers differing from thr": dict(differ)}), flush=True)


def item_f1(rows: list[dict], preds: list[dict], policy: str) -> float:
    by = {p["id"]: p for p in preds}
    f = []
    for r in rows:
        g = {x.lower() for x in evaluate.gold(r, policy)[1]}
        q = {x.lower() for x in by[r["id"]]["multi_label"]}
        f.append(2 * len(g & q) / (len(g) + len(q)) if g or q else 1.0)
    return round(sum(f) / len(f), 4)


# ---- exact enumeration ---------------------------------------------------------------------------------------------

def exact_cmd(a: argparse.Namespace) -> None:
    """Fixed argmax speakers; enumerate subsets of edges with eps < p < 1 - eps; compare marginals with MC."""
    labs = generator.POLICIES[a.policy]
    diffs, agree, n_puz, skipped = [], 0, 0, 0
    for t in map(json.loads, open(a.rich)):
        rp = t["multi"]
        speakers, claimers, sure, unc = set(), set(), {}, {}
        fixed = {"multi": True, "sents": []}
        for st in rp["sents"]:
            s = max(st["spk"], key=st["spk"].__getitem__)
            speakers.add(s)
            fixed["sents"].append(st | {"spk": {s: 1.0}})
            for k, d in st["pair"].items():
                x, y = k.split("\t")
                if x != s:
                    continue
                pa = pattack(d, labs, 1.0)
                if pa >= 1 - a.eps:
                    sure[(x, y)] = max(sure.get((x, y), 0.0), pa)
                elif pa > a.eps:
                    unc[(x, y)] = max(unc.get((x, y), 0.0), pa)
        unc = {e: p for e, p in unc.items() if e not in sure}
        if not unc or len(unc) > a.max_unc:
            skipped += bool(unc)
            continue
        n_puz += 1
        es = list(unc)
        marg: Counter = Counter()
        ans_p: Counter = Counter()
        for bits in itertools.product((0, 1), repeat=len(es)):
            pr = math.prod(unc[e] if b else 1 - unc[e] for e, b in zip(es, bits))
            edges = dict(sure) | {e: unc[e] for e, b in zip(es, bits) if b}
            ans = solve(speakers, repair(edges), claimers, True)
            ans_p[ans] += pr
            for x in ans:
                marg[x] += pr
        # MC with the same fixed speakers, uncertain edges only (sure edges have p >= 1 - eps)
        mc_ans, mc_acc, tot = sample_answers(fixed, labs, 1.0, a.n, "cat", "drop", 1.0, seed=3)
        names = set(marg) | set(mc_acc)
        diffs.append(max(abs(marg[x] - mc_acc[x] / tot) for x in names) if names else 0.0)
        agree += max(ans_p, key=ans_p.__getitem__) == max(mc_ans, key=mc_ans.__getitem__)
    diffs.sort()
    print(json.dumps({"puzzles_enumerated": n_puz, "skipped_too_many_uncertain": skipped, "max_unc": a.max_unc,
                      "mc_samples": a.n, "map_agree": agree,
                      "marginal_absdiff_median": round(diffs[len(diffs) // 2], 4) if diffs else None,
                      "marginal_absdiff_max": round(diffs[-1], 4) if diffs else None}))


# ---- calibration ---------------------------------------------------------------------------------------------------

def gold_pairs(rows: list[dict], rich_path: str, policy: str) -> list[tuple[list[float], int]]:
    """(label distribution, gold attack 0/1) for every scored pair whose speaker is the sentence's gold speaker."""
    labs = generator.POLICIES[policy]
    by_text = {}
    for r in rows:
        for st in r["statements"]:
            by_text[(r["id"], rules_reader.norm(st["text"]))] = st
    rich_by = {t["id"]: t for t in map(json.loads, open(rich_path))}
    out = []
    for r in rows:
        keys = [k for k in by_text if k[0] == r["id"]]
        for st in rich_by[r["id"]]["multi"]["sents"]:
            ln = rules_reader.norm(st["line"])
            g = by_text.get((r["id"], ln)) or next((by_text[k] for k in keys if ln in k[1]), None)
            if not g:
                continue
            for k, d in st["pair"].items():
                x, y = k.split("\t")
                if x == g["speaker"]:
                    out.append((d, int(y in g["targets"] and g["label"] in labs)))
    return out


def ece(ps: list[float], ys: list[int], bins: int = 10) -> tuple[float, list]:
    b: dict[int, list] = defaultdict(list)
    for p, y in zip(ps, ys):
        b[min(int(p * bins), bins - 1)].append((p, y))
    e, table = 0.0, []
    for k in sorted(b):
        v = b[k]
        conf, acc = sum(p for p, _ in v) / len(v), sum(y for _, y in v) / len(v)
        e += len(v) / len(ps) * abs(conf - acc)
        table.append((k, len(v), round(conf, 3), round(acc, 3)))
    return round(e, 4), table


def nll(ps: list[float], ys: list[int]) -> float:
    return -sum(math.log(min(max(p if y else 1 - p, 1e-9), 1.0)) for p, y in zip(ps, ys)) / len(ps)


def calib_cmd(a: argparse.Namespace) -> None:
    labs = generator.POLICIES[a.policy]

    def load(specs):
        data = []
        for spec in specs:
            rp, sp = spec.split(":")
            data += gold_pairs([json.loads(line) for line in open(sp)], rp, a.policy)
        return data

    fit = load(a.fit)
    grid = [0.25, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.25, 1.5, 2, 2.5, 3, 4, 5]
    best = min(grid, key=lambda T: nll([pattack(d, labs, T) for d, _ in fit], [y for _, y in fit]))
    for name, data in [("fit", fit)] + [(s, load([s])) for s in a.apply]:
        ys = [y for _, y in data]
        for T in sorted({1.0, best}):
            ps = [pattack(d, labs, T) for d, _ in data]
            e, table = ece(ps, ys)
            print(json.dumps({"data": name, "pairs": len(data), "positives": sum(ys), "T": T, "nll": round(nll(ps, ys), 4),
                              "brier": round(sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps), 5), "ece": e,
                              "errors_at_0.5": sum((p > 0.5) != y for p, y in zip(ps, ys)),
                              "bins (bin, n, conf, acc)": table}))
    print(json.dumps({"fitted_T": best}))


# ---- simulation ------------------------------------------------------------------------------------------------------

def sim_cmd(a: argparse.Namespace) -> None:
    """Gold graphs with synthetic scores: z ~ N(+mu, 1) for attacks, N(-mu, 1) otherwise, plus a shared per-sentence
    term (rho) and a label bias (beta, added to CONTRA and NEG pairs: a systematic confusion). Calibrated
    probabilities are the Gaussian posterior sigmoid(2 mu z) (exact without rho and beta); `over` uses sigmoid(3 z)."""
    labs = generator.POLICIES[a.policy]
    rows = [json.loads(line) for p in a.sets for line in open(p)]
    rng = random.Random(a.seed)
    puzzles = []
    for r in rows:
        speakers = {st["speaker"] for st in r["statements"]}
        claimers = set(r.get("claimers") or [])
        cand: dict[tuple[str, str], tuple[int, str, int]] = {}
        for i, st in enumerate(r["statements"]):
            names = {n for _, _, n in st["mentions"]}
            for t in names - {st["speaker"]}:
                lab = st["label"] if t in st["targets"] else "NONE"
                y = int(lab in labs)
                key = (st["speaker"], t)
                if key not in cand or y:
                    cand[key] = (y, lab, i)
        gold_att = {e for e, (y, _, _) in cand.items() if y}
        g = solve(speakers, gold_att, claimers, True)
        if [x.lower() for x in g] != sorted(x.lower() for x in evaluate.gold(r, a.policy)[1]):
            continue  # gold not reproducible from the recorded statements (e.g. a claim-only witness parse)
        puzzles.append((speakers, claimers, cand, g))
    print(json.dumps({"puzzles": len(puzzles), "of": len(rows)}), flush=True)
    sig = lambda x: 1 / (1 + math.exp(-max(min(x, 40), -40)))  # noqa: E731
    for mu, rho, beta, cal in [(m, 0, 0, c) for m in a.mus for c in ("cal", "over")] + \
            [(1.5, 0.75, 0, "cal"), (1.5, 0, 1.5, "cal"), (1.0, 0.75, 0, "cal"), (1.0, 0, 1.5, "cal")]:
        res = Counter()
        flips = 0
        for speakers, claimers, cand, g in [q for q in puzzles for _ in range(a.reps)]:
            eta: dict[int, float] = defaultdict(lambda: rng.gauss(0, rho) if rho else 0.0)
            probs = {}
            for e, (y, lab, i) in cand.items():
                z = rng.gauss(mu if y else -mu, 1.0) + eta[i] + (beta if lab in ("CONTRA", "NEG") else 0.0)
                probs[e] = sig(2 * mu * z) if cal == "cal" else sig(3 * z)
            thr = solve(speakers, repair({e: p for e, p in probs.items() if p > 0.5}), claimers, True)
            ans: Counter = Counter()
            acc: Counter = Counter()
            for _ in range(a.n):
                edges = {e: p for e, p in probs.items() if rng.random() < p}
                s = solve(speakers, repair(edges), claimers, True)
                ans[s] += 1
                for x in s:
                    acc[x] += 1
            mp = max(ans, key=ans.__getitem__)
            marg = tuple(sorted(x for x, w in acc.items() if w / a.n > 0.5))
            res["thr"] += thr == g
            res["map"] += mp == g
            res["map_wins"] += mp == g != thr
            res["map_losses"] += thr == g != mp
            res["marg"] += marg == g
            flips += mp != thr
            res["edge_err"] += sum((probs[e] > 0.5) != bool(y) for e, (y, _, _) in cand.items())
            res["edges"] += len(cand)
        n = len(puzzles) * a.reps
        print(json.dumps({"n": n, "mu": mu, "rho": rho, "beta": beta, "probs": cal,
                          "edge_error_rate": round(res["edge_err"] / res["edges"], 4),
                          "exact_thr": round(res["thr"] / n, 3), "exact_map": round(res["map"] / n, 3),
                          "exact_marg": round(res["marg"] / n, 3), "map_differs": flips,
                          "map_wins": res["map_wins"], "map_losses": res["map_losses"]}), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("set")
    s.add_argument("--tagger", required=True)
    s.add_argument("--device", default="cpu")
    s.add_argument("--out", required=True)
    d = sub.add_parser("decode")
    d.add_argument("set")
    d.add_argument("rich")
    d.add_argument("--out-dir", required=True)
    d.add_argument("--T", type=float, default=1.0)
    d.add_argument("--n", type=int, default=400)
    d.add_argument("--configs", default="cat-drop,cat-none,ind-drop,ind-drop-claim")
    d.add_argument("--iso", nargs="*", help="RICH:SET specs of seen families to fit an isotonic map of p_attack")
    e = sub.add_parser("exact")
    e.add_argument("set")
    e.add_argument("rich")
    e.add_argument("--eps", type=float, default=0.01)
    e.add_argument("--max-unc", type=int, default=14)
    e.add_argument("--n", type=int, default=2000)
    c = sub.add_parser("calib")
    c.add_argument("fit", nargs="+", help="RICH.jsonl:SET.jsonl")
    c.add_argument("--apply", nargs="*", default=[])
    m = sub.add_parser("sim")
    m.add_argument("sets", nargs="+")
    m.add_argument("--mus", type=float, nargs="+", default=[3.0, 2.0, 1.5, 1.0, 0.75])
    m.add_argument("--n", type=int, default=300)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--reps", type=int, default=1, help="independent noise draws per puzzle")
    for p in (d, e, c, m):
        p.add_argument("--policy", default="R1")
    a = ap.parse_args()
    {"score": score_cmd, "decode": decode_cmd, "exact": exact_cmd, "calib": calib_cmd, "sim": sim_cmd}[a.cmd](a)


if __name__ == "__main__":
    main()
