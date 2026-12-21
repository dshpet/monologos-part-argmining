"""Systematic PART puzzle sets on top of ladder.levels, each with a checkable coverage claim.

    exhaustive  every DAG on 1-5 nodes up to isomorphism (302 classes on 5 nodes, 342 in all), every claimer up to
                the graph's automorphisms, two claimers on up to 4 nodes, and with and without unrelated testimony from
                the nodes that neither attack nor claim (otherwise they are named only as targets, A15); plus every
                weakly connected DAG class on 6 nodes once (5,647). Each configuration is rendered once in the
                organisers' form (L0, no distractors) and once in open-model wording with shuffled testimony (L3).
                `cyclic`: every digraph class on 2-4 nodes with a cycle (L5), one claimer per orbit.
    sweep       the lexicon dimension (ladder.lexvar variants): every variant that completes "<B> is ___" as the rule's
                attack word, rendered at L0 and L1 (gold exact: the rule word is the attack); and every variant as the
                wording of an edge (or of a vouching distractor) under a training rule word, with gold per policy from
                the variant's label. Each variant is placed until its text occurs in a prompt.
    factor      one factor of ladder.covering at a time: every value of that factor up to L4 with all other factors
                at their L0 value, `--n` puzzles per factor (set-3 mimic), the families in turn.
    combined    the pairwise covering arrays L0-L6 of data/covering/covering.json for every family.
    combined3   the 3-way covering arrays L0-L5 of data/covering/covering3.json (CoverTable), one family per row in turn;
                `combined4`: the 4-way arrays of data/covering/covering4.json, the same way.
    exhaustive7 every weakly connected DAG class on 7 nodes (237,317, nauty via ladder.graphs), one sink as claimer,
                rendered at L0.
    uniform     DAGs drawn uniformly among all DAGs with n nodes and m arcs (ladder.graphs.uniform_dag), n from 7 to
                100 and m/n from 0.8 to 3, and uniform digraphs with cycles; one sink (any node, with cycles) claims;
                nodes in no arc testify unrelated things; rendered at L0 and in L3 wording.
    commitment  every claim-commitment class × clarity (docs/claim-commitment.md), each with a believed control and
                an attacked twin.
    sensitive   twin rows: a neutral puzzle and the same puzzle with sensitive names, claim or rule word (same graph,
                same answer); needs the lexvar variants and, for the offensive classes, the local word list.
    all         all of the above into --out (default runs/ladder/), then ladder.rowcheck over every file.
    hard        (not in `all`) puzzles sampled by mined template difficulty (--difficulty, a research file not
                shipped), the hardest candidates kept.
    paraphrase  (not in `all`) each puzzle rendered --k times (default 4), the first as written and the rest with
                other templates of the same labels; renderings share `family_id`.

Rendering runs in --jobs worker processes; every row draws from its own seeded stream, so the output does not depend
on the number of workers. Rows keep ladder.levels's fields (gold per policy, edges with labels, gold_speakers, level,
axes, breaks, aliases, witnesses) and add `gen4` (the set and the configuration it realises: graph class, claimer
orbit, variant id, factor value).

    python -m monologos.ladder.sets all --out runs/ladder
    python -m monologos.ladder.sets exhaustive --out DIR [--max-n 5] [--no-n6]
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import random
import re
import shutil
import sys
from collections import Counter
from pathlib import Path

from monologos import (
    generator,
    paths,
)
from monologos.ladder import (
    covering,
    graphs,
    levels,
    lexvar,
    realised,
    rowcheck,
)

FAMILIES = {
    "gemma4": "gemma4.v.judged.json",
    "phi4": "phi4.v.judged.json",
    "glm47": "glm47.v.judged.json",
    "mistral32": "mistral32.v.judged.json",
    "qwen36": "qwen36.judged.json",
    "gptoss": "gptoss.judged.json",
    "realtext": "realtext.judged.json",
}  # opt in by staging a judged realtext file
# extra writer families: PART_EXTRA_FAMILIES="minimax,nemotron,..." with data/wording/<f>.judged.json and .w3 lists
FAMILIES.update({f: f"{f}.judged.json" for f in os.environ.get("PART_EXTRA_FAMILIES", "").split(",") if f})
PURE = {"irrelevant": "none", "distractor": "none"}  # spec: exactly the given graph, nothing else
L3_WORDING = {
    **PURE,
    "rule": "model_paraphrase",
    "question": "model_paraphrase",
    "frame": "reported_speech_variants",
    "order": "shuffled",
}
VOCAB = {
    "SINC": "sincerity",
    "CRED": "credibility",
    "BIAS": "bias",
    "COMP": "competence",
    "CONTRA": "contradiction",
    "WORD": "other_training_word",
    "INCONS": "inconsistency",
}


# ---- graphs up to isomorphism -------------------------------------------------------------------------------------


def canon(n: int, e: frozenset, perms: list) -> tuple:
    return min(tuple(sorted((p[a], p[b]) for a, b in e)) for p in perms)


def dag_classes(n: int, connected_only: bool = False) -> list[tuple]:
    """DAGs on n nodes up to isomorphism (edges i<j suffice: every DAG has a topological order), sorted."""
    pairs = [(a, b) for a in range(n) for b in range(a + 1, n)]
    perms = list(itertools.permutations(range(n)))
    seen: set[tuple] = set()
    for mask in range(1 << len(pairs)):
        e = frozenset(pairs[i] for i in range(len(pairs)) if mask >> i & 1)
        if connected_only and not weakly_connected(n, e):
            continue
        seen.add(canon(n, e, perms))
    return sorted(seen)


def cyclic_classes(n: int) -> list[tuple]:
    """Loop-free digraphs on n nodes with at least one directed cycle, up to isomorphism."""
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    perms = list(itertools.permutations(range(n)))
    seen: set[tuple] = set()
    for mask in range(1 << len(pairs)):
        e = frozenset(pairs[i] for i in range(len(pairs)) if mask >> i & 1)
        if rowcheck.has_cycle({(str(a), str(b)) for a, b in e}):
            seen.add(canon(n, e, perms))
    return sorted(seen)


def weakly_connected(n: int, e) -> bool:
    if n <= 1:
        return True
    adj: dict[int, set[int]] = {i: set() for i in range(n)}
    for a, b in e:
        adj[a].add(b)
        adj[b].add(a)
    seen, todo = {0}, [0]
    while todo:
        for y in adj[todo.pop()] - seen:
            seen.add(y)
            todo.append(y)
    return len(seen) == n


def automorphisms(n: int, e: tuple) -> list[tuple]:
    es = set(e)
    return [p for p in itertools.permutations(range(n)) if {(p[a], p[b]) for a, b in es} == es]


def orbits(n: int, auts: list[tuple], k: int) -> list[tuple]:
    """Representatives of the k-subsets of nodes up to the automorphisms (the smallest of each orbit)."""
    reps = set()
    for s in itertools.combinations(range(n), k):
        reps.add(min(tuple(sorted(p[i] for i in s)) for p in auts))
    return sorted(reps)


# ---- rendering ----------------------------------------------------------------------------------------------------


class Ctx:
    def __init__(self, wording_dir: Path, suffix: str = "", lex: Path | None = None):
        self.facts3 = generator.train_facts(levels.TRAIN)
        self.train = levels.load_train()
        files = {
            f: (f"{f}{suffix}.judged.json" if suffix and (wording_dir / f"{f}{suffix}.judged.json").exists() else p)
            for f, p in FAMILIES.items()
        }  # --suffix .w3: the `wording3` lists where a family has them
        self.w = {
            f: levels.load_w(wording_dir / p, self.facts3, lex) for f, p in files.items() if (wording_dir / p).exists()
        }
        self.fams = sorted(self.w)
        self.w_hard: dict[str, dict] = {}
        rowcheck.register_wording(wording_dir)


def render(
    ctx: Ctx,
    fam: str,
    rng: random.Random,
    pid: str,
    level: int,
    spec: dict,
    graph: dict | None = None,
    w: dict | None = None,
    meta: dict | None = None,
) -> dict:
    tier = int(levels.LEVELS[level]["tier"]) if level in levels.LEVELS else 3  # type: ignore[arg-type]
    r = levels.build(
        w or ctx.w[fam], ctx.facts3, ctx.train, rng, tier, pid, None, level=level, spec=dict(spec), graph=graph
    )
    r["family"] = fam
    r["gen4"] = meta or {}
    if r.get("commitment", {}).get("clarity") == "ambiguous":  # careful readers disagree: gold and alt_gold
        r["gen4"]["label_uncertain"] = True
    if r.get("label_uncertain"):  # the row's own open reading (ladder.levels: uncertain template, roster answer)
        r["gen4"]["label_uncertain"] = True
    return r


def exhaustive(ctx: Ctx, seed: int, max_n: int = 5, n6: bool = True) -> dict[str, list[dict]]:
    """Every acyclic graph class up to `max_n` witnesses with every claimer orbit, at L0 and L3 wording; the
    connected classes on six witnesses (`n6`); and every cyclic class on two to four witnesses."""
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {"exhaustive-L0": [], "exhaustive-L3": []}
    k = 0
    for n in range(1, max_n + 1):
        for e in dag_classes(n):
            auts = automorphisms(n, e)
            outs = {a for a, _ in e}
            claim_sets = [list(c) for c in orbits(n, auts, 1)] + (
                [list(c) for c in orbits(n, auts, 2)] if 2 <= n <= 4 else []
            )
            for cl in claim_sets:
                idle = [i for i in range(n) if i not in outs and i not in cl]
                touched = {x for ed in e for x in ed}
                lone = [i for i in idle if i not in touched]  # in no edge: shown only if it testifies
                for talk in sorted({tuple(lone), tuple(idle)}):
                    talk = list(talk)
                    g = {"n": n, "edges": [list(x) for x in e], "claimers": cl, "talk": talk, "shape": f"dag{n}"}
                    meta = {
                        "set": "exhaustive",
                        "n": n,
                        "edges": g["edges"],
                        "claimers": cl,
                        "talk": talk,
                        "class": f"dag{n}:" + ",".join(f"{a}{b}" for a, b in e),
                    }
                    fam = ctx.fams[k % len(ctx.fams)]
                    out["exhaustive-L0"].append(render(ctx, fam, rng, f"g4-ex0-{k}", 0, PURE, g, meta=meta))
                    out["exhaustive-L3"].append(render(ctx, fam, rng, f"g4-ex3-{k}", 3, L3_WORDING, g, meta=meta))
                    k += 1
    if n6:
        out["exhaustive-n6"] = []
        for j, e in enumerate(dag_classes(6, connected_only=True)):
            outs = {a for a, _ in e}
            sinks = [i for i in range(6) if i not in outs]
            cl = [rng.choice(sinks)]
            g = {"n": 6, "edges": [list(x) for x in e], "claimers": cl, "shape": "dag6"}
            meta = {"set": "exhaustive-n6", "n": 6, "edges": g["edges"], "claimers": cl}
            out["exhaustive-n6"].append(
                render(ctx, ctx.fams[j % len(ctx.fams)], rng, f"g4-ex6-{j}", 0, PURE, g, meta=meta)
            )
    out["cyclic"] = []
    j = 0
    for n in (2, 3, 4):
        for e in cyclic_classes(n):
            touched = {x for ed in e for x in ed}
            for (c,) in orbits(n, automorphisms(n, e), 1):
                talk = [i for i in range(n) if i not in touched and i != c]  # a node in no edge testifies, or is unseen
                g = {"n": n, "edges": [list(x) for x in e], "claimers": [c], "talk": talk, "shape": f"cyc{n}"}
                meta = {"set": "cyclic", "n": n, "edges": g["edges"], "claimers": [c], "talk": talk}
                out["cyclic"].append(
                    render(ctx, ctx.fams[j % len(ctx.fams)], rng, f"g4-cyc-{j}", 5, PURE, g, meta=meta)
                )
                j += 1
    return out


def uses_rule_word(r: dict) -> bool:
    return any(s["label"] == "PRED" for s in r["statements"])


def appears(v: dict, text: str) -> bool:
    t = text.lower()
    if v["kind"] == "sentence":  # the longest literal stretch of the panel sentence between the names
        return max(re.split(r"\{[AB]\}", v["expr"]), key=len).strip().lower() in t
    return (v.get("pred") or v["expr"]).lower() in t if v["kind"].startswith("pred") else v["expr"].lower() in t


SAFE_SPEC = {"SUPPORT": "support", "WEAK": "weak_doubt", "NEG": "denial", "OTHER": "other"}  # non-attack labels


def verified_variants(variants: list[dict]) -> list[dict]:
    """With PART_VERDICTS set, a lexicon-panel sentence variant stays only if the three judges kept that sentence under
    its label in some family; the other kinds are thesaurus words in hand-written frames (rows marked handwritten)."""
    from monologos import labelnorm

    v = levels.verdicts()
    if not v:
        return variants
    kept: dict[str, set[str]] = {}
    for (_, lst), texts in v["keep"].items():
        for x in texts:
            kept.setdefault(labelnorm.unescape(x), set()).add(lst.rstrip("~"))
    return [x for x in variants if x["kind"] != "sentence" or x["label"] in kept.get(labelnorm.unescape(x["expr"]), ())]


def sweep(ctx: Ctx, seed: int, variants: list[dict]) -> dict[str, list[dict]]:
    """Each variant as the rule word (pred kinds; L0 and L1) and as the wording of an edge or a vouching line."""
    variants = verified_variants(variants)
    rng = random.Random(seed)
    out: dict[str, list[dict]] = {"sweep-rule": [], "sweep-edge": []}
    preds = [
        v
        for v in variants
        if (v["kind"].startswith("pred") or v["kind"] == "emoji") and v.get("label") not in SAFE_SPEC
    ]  # a vouching or neutral word is no rule word
    for k, v in enumerate(preds):
        word = v.get("pred") or v["expr"]
        for level in (0, 1):
            fam = ctx.fams[(2 * k + level) % len(ctx.fams)]
            for t in range(8):  # until a testimony uses the rule word
                r = render(
                    ctx,
                    fam,
                    random.Random(f"{seed}|swr{level}|{k}|{t}"),
                    f"g4-swr{level}-{k}",
                    level,
                    {**PURE, "rule_word": word, "attack_vocab": "rule_word"},
                    None,
                    meta={"set": "sweep-rule", "vid": v["vid"], "label": "PRED", "variant_label": v["label"]},
                )
                if uses_rule_word(r):
                    break
            r["gen4"]["rule_word_used"] = uses_rule_word(r)
            r["gen4"]["label_uncertain"] = bool(r.get("label_uncertain"))  # the rule word is the attack by definition
            r["handwritten"] = r["handwritten"] or v["handwritten"]
            r["offensive"] = r["offensive"] or v["offensive"]
            out["sweep-rule"].append(r)
    todo = list(variants)
    rng.shuffle(todo)
    k = 0
    fails: dict[str, int] = {}
    unplaced: list[str] = []
    while todo:
        v = todo[0]
        if fails.get(v["vid"], 0) >= 30:  # never shows in 30 renders: record it and go on
            unplaced.append(v["vid"])
            todo = todo[1:]
            continue
        lab = v["label"]
        group = [x for x in todo if x["label"] == lab and x["kind"].startswith("pred") == v["kind"].startswith("pred")][
            :3
        ]
        fam = ctx.fams[k % len(ctx.fams)]
        w = dict(ctx.w[fam])
        spec: dict = {"irrelevant": "none"}
        if lab in SAFE_SPEC:
            spec["distractor"] = SAFE_SPEC[lab]
        else:
            spec["distractor"] = "none"
            spec["attack_vocab"] = VOCAB.get(lab, "rule_word")
        if v["kind"].startswith("pred"):
            spec["lex_pred"] = {lab: [x["pred"] for x in group]}
        else:
            w[lab] = [t for x in group for t in x["templates"]]
        r = render(
            ctx,
            fam,
            rng,
            f"g4-swe-{k}",
            1,
            spec,
            None,
            w=w,
            meta={"set": "sweep-edge", "label": lab, "vids": [x["vid"] for x in group]},
        )
        hit = [x for x in group if appears(x, r["multi_label_prompt"])]
        r["gen4"]["vids_present"] = [x["vid"] for x in hit]
        # gold rests on a judgement-call label, of the variant or of the row (ladder.levels)
        r["gen4"]["label_uncertain"] = any(not x["certain"] for x in hit) or bool(r.get("label_uncertain"))
        r["handwritten"] = r["handwritten"] or any(x["handwritten"] for x in hit)
        r["offensive"] = r["offensive"] or any(x["offensive"] for x in hit)
        if hit:
            out["sweep-edge"].append(r)
        ids = {x["vid"] for x in hit}
        if v["vid"] not in ids:
            fails[v["vid"]] = fails.get(v["vid"], 0) + 1
        todo = [x for x in todo if x["vid"] not in ids]
        k += 1
        if k > 40 * len(variants):
            raise RuntimeError(f"sweep stalled with {len(todo)} variants unplaced: {[x['vid'] for x in todo[:5]]}")
    if unplaced:
        print(f"sweep-edge: {len(unplaced)} variants never shown: {unplaced}", file=sys.stderr)
    return out


def unrealised(r: dict, spec: dict) -> list[str]:
    """The checkable spec values the row does not show (ladder.realised)."""
    off = covering.conflicted(spec)  # values another value of the spec rules out are not asked
    return [
        f"{f}={v}"
        for f, v in spec.items()
        if f not in ("lex_pred", "rule_word") and (f, v) not in off and realised.realised(r, f, v) is False
    ]


def render_spec(ctx: Ctx, fam: str, seed: int, pid: str, level: int, spec: dict, meta: dict, tries: int = 12) -> dict:
    """Render until every checkable value of the spec shows in the row (up to `tries` seeds); keep the best try and
    record what it still lacks in ladder.sets.unrealised."""
    best = None
    if spec.get("size") in ("301-1000", "1001-5000", "depth_500_chain"):
        tries = min(tries, 3)  # large rows are slow to render; their checkable values rarely need a retry
    for t in range(tries):
        r = render(ctx, fam, random.Random(f"{seed}|{pid}|{t}"), pid, level, spec, meta=dict(meta, spec=spec))
        miss = unrealised(r, spec)
        if best is None or len(miss) < len(best[1]):
            best = (r, miss, t)
        if not miss:
            break
    assert best is not None
    best[0]["gen4"]["unrealised"], best[0]["gen4"]["tries"], best[0]["gen4"]["best_try"] = best[1], t + 1, best[2]
    return best[0]


# the base value a factor value's conflict falls back to first: a fan-out (one witness accusing several) still shows
# when a sentence has several targets or an attack joins two components, where a star of chains or a tree would not
YIELD_TO = {"shape": "fan_out"}


def factor_spec(f: str, v: str) -> dict:
    """The specification of a factor row: every factor at its base (L0) value, f at v; a base value v rules out
    yields to YIELD_TO, else to the first value of its factor that conflicts with nothing."""
    sp = {**{g: vals[0][0] for g, vals in covering.FACTORS.items()}, f: v}
    for g, _w in covering.conflicted(sp):
        cand = ([YIELD_TO[g]] if g in YIELD_TO else []) + [x for x, _, _ in covering.FACTORS[g]]
        sp[g] = next(x for x in cand if not covering.conflicted({**sp, g: x}))
    return sp


def factor(ctx: Ctx, seed: int, n: int, ceiling: int = 4) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for f, vals in covering.FACTORS.items():
        vs = [v for v, lv, _ in vals if 0 < lv <= ceiling] or [vals[0][0]]
        rows = []
        for k in range(n):
            v = vs[k % len(vs)]
            sp = factor_spec(f, v)
            lv = covering.LEV[f][v]
            rows.append(
                (
                    "spec",
                    (
                        ctx.fams[k % len(ctx.fams)],
                        seed,
                        f"g4-f-{f}-{k}",
                        lv,
                        sp,
                        {"set": "factor", "factor": f, "value": v},
                    ),
                )
            )
        out[f"factor-{f}"] = render_many(ctx, rows)
    return out


def wanted(array: str) -> bool:
    """PART_LADDER_ARRAYS (comma list, e.g. "L4" or "L0,L1,L2,L3") limits the combined sets to some arrays, so one long
    render splits into short jobs; each row's random stream depends only on its own seed and id, so the parts equal
    the whole."""
    only = os.environ.get("PART_LADDER_ARRAYS")
    return not only or array in only.split(",")


def combined(ctx: Ctx, seed: int) -> dict[str, list[dict]]:
    arrays = json.loads((paths.COVERING / "covering.json").read_text(encoding="utf-8"))["arrays"]
    out: dict[str, list[dict]] = {}
    for L in range(7):
        if not wanted(f"L{L}"):
            continue
        tasks = []
        for fam in ctx.fams:
            for k, spec in enumerate(arrays.get(f"L{L}", {}).get("rows", [])):
                sp = {x: v for x, v in spec.items() if x != "level"}
                tasks.append(
                    ("spec", (fam, seed, f"g4-c{L}-{fam}-{k}", L, sp, {"set": "combined", "array": f"L{L}", "row": k}))
                )
        out[f"combined-L{L}"] = render_many(ctx, tasks)
    return out


def combined3(ctx: Ctx, seed: int, strength: int = 3) -> dict[str, list[dict]]:
    p = paths.COVERING / f"covering{strength}.json"
    if not p.exists():
        return {}
    arrays = json.loads(p.read_text(encoding="utf-8"))["arrays"]
    out: dict[str, list[dict]] = {}
    tag = "t" if strength == 3 else f"t{strength}-"
    for name, a in sorted(arrays.items()):
        if not wanted(name):
            continue
        tasks = []
        for k, spec in enumerate(a["rows"]):
            sp = {x: v for x, v in spec.items() if x != "level"}
            fam = ctx.fams[k % len(ctx.fams)]
            tasks.append(
                (
                    "spec",
                    (
                        fam,
                        seed,
                        f"g4-{tag}{name[1:]}-{fam}-{k}",
                        spec["level"],
                        sp,
                        {"set": f"combined{strength}", "array": name, "row": k},
                    ),
                )
            )
        out[f"combined{strength}-{name}"] = render_many(ctx, tasks)
    return out


PICK_LABEL = dict(
    zip(generator.ATTACK_LABELS, [0.3, 0.1, 0.14, 0.14, 0.08, 0.08, 0.1, 0.06])
)  # generator.pick_label's weights


def hard_wording(w: dict, diff: dict, fam: str, cap: float = 6.0) -> dict:
    """A family's wording with sampling weights from the mined difficulty: each template with at least 3 scored pairs
    weighs its shrunk error rate over its label's rate (1 to `cap`); attack and distractor labels weigh generator's
    base rate times the label's rate over the mean (0.5 to 3)."""
    lab_n: dict[str, list[float]] = {}
    tw: dict[str, dict[str, float]] = {}
    for k, v in diff["templates"].items():
        lab, t = k.split("\t", 1)
        e = lab_n.setdefault(lab, [0.0, 0.0])
        e[0] += v["err"]
        e[1] += v["n"]
    rate = {lab: e / max(1.0, n) for lab, (e, n) in lab_n.items()}
    by_text: dict[tuple[str, str], float] = {}
    for k, v in diff["templates"].items():
        lab, t = k.split("\t", 1)
        if v["n"] >= 3 and rate.get(lab):
            key = (lab, t.rstrip(".").lower())
            by_text[key] = max(by_text.get(key, 1.0), min(cap, max(1.0, v["rate"] / rate[lab])))
    for lab in generator.ATTACK_LABELS[2:] + generator.SAFE_LABELS:
        for t in w.get(lab, []):
            x = by_text.get((lab, t.rstrip(".").lower()))
            if x and x > 1.0:
                tw.setdefault(lab, {})[t] = round(x, 3)
    mean = sum(rate.get(lab, 0) for lab in PICK_LABEL) / len(PICK_LABEL) or 1.0
    lw = {lab: round(b * min(3.0, max(0.5, rate.get(lab, mean) / mean)), 4) for lab, b in PICK_LABEL.items()}
    smean = sum(rate.get(lab, 0) for lab in generator.SAFE_LABELS) / len(generator.SAFE_LABELS) or 1.0
    sw = {lab: round(min(3.0, max(0.5, rate.get(lab, smean) / smean)), 4) for lab in generator.SAFE_LABELS}
    return {**w, "_template_weights": tw, "_label_weights": lw, "_safe_weights": sw}


def row_difficulty(r: dict, diff: dict) -> float:
    """Mean mined error rate over a row's testimony pairs: the template's shrunk rate where it was scored, else the
    label's."""
    lab_n: dict[str, list[float]] = diff.setdefault("_lab", {})
    if not lab_n:
        for k, v in diff["templates"].items():
            e = lab_n.setdefault(k.split("\t", 1)[0], [0.0, 0.0])
            e[0] += v["err"]
            e[1] += v["n"]
    tex = diff.setdefault(
        "_tex",
        {
            (k.split("\t", 1)[0], k.split("\t", 1)[1].rstrip(".").lower()): v["rate"]
            for k, v in diff["templates"].items()
            if v["n"] >= 3
        },
    )
    ps = []
    for s in r["statements"]:
        if not s["targets"] or not s.get("speaker"):
            continue
        t = s["text"].replace(s["speaker"], "{A}")
        for k, x in enumerate(s["targets"][:2]):
            t = t.replace(x, "{B}" if k == 0 else "{D}")
        e, n = lab_n.get(s["label"], [0.0, 1.0])
        ps.append(tex.get((s["label"], t.rstrip(".").lower()), e / max(1.0, n)))
    return sum(ps) / len(ps) if ps else 0.0


def hard(
    ctx: Ctx, seed: int, n: int, diff_path: Path, levels: tuple = (1, 3, 1, 3, 2), pool: int = 3
) -> dict[str, list[dict]]:
    """The hard set: puzzles rendered with the mined difficulty as sampling weights (hard_wording: hard templates
    and labels drawn oftener), `pool` candidates per kept row, and per family the hardest candidates by
    row_difficulty, yes and no in turn. Levels cycle through `levels` (the fold taggers' errors sit in L1 and L3)."""
    diff = json.loads(diff_path.read_text(encoding="utf-8"))
    out = []
    per = -(-n // len(ctx.fams))
    for fam in ctx.fams:
        ctx.w_hard = {fam: hard_wording(ctx.w[fam], diff, fam)}  # read by the forked workers
        _init(ctx)
        tasks = [("w", (fam, seed, f"g4-hard-{fam}-{k}", levels[k % len(levels)])) for k in range(per * pool)]
        cands = [json.loads(p["_json"]) for p in pmap(_render_hard, tasks)]
        for r in cands:
            r["gen4"]["difficulty"] = round(row_difficulty(r, diff), 4)
        ys = sorted((r for r in cands if r["binary"] == "yes"), key=lambda r: -r["gen4"]["difficulty"])
        ns = sorted((r for r in cands if r["binary"] == "no"), key=lambda r: -r["gen4"]["difficulty"])
        keep = []
        while len(keep) < per and (ys or ns):
            for lst in (ys, ns):
                if lst and len(keep) < per:
                    keep.append(lst.pop(0))
        out += sorted(keep, key=lambda r: r["id"])
        print(
            f"hard {fam}: {len(keep)} of {len(cands)}, mean difficulty "
            f"{sum(r['gen4']['difficulty'] for r in keep) / max(1, len(keep)):.4f} (all candidates "
            f"{sum(r['gen4']['difficulty'] for r in cands) / max(1, len(cands)):.4f})",
            file=sys.stderr,
        )
    return {"hard": [pack(r) for r in out]}


def _render_hard(t: tuple) -> Packed:
    fam, seed, pid, level = t[1]
    assert _CTX is not None
    r = render(
        _CTX,
        fam,
        random.Random(f"{seed}|{pid}"),
        pid,
        level,
        {},
        w=_CTX.w_hard[fam],
        meta={"set": "hard", "family": fam, "level": level},
    )
    return pack(r)


def paraphrase(ctx: Ctx, seed: int, n: int, k: int = 4, levels: tuple = (1, 2, 3, 1, 3)) -> dict[str, list[dict]]:
    """Paraphrase families: per family n puzzles (levels in turn), each rendered once and reworded k-1 times with other
    templates of the same labels (ladder.levels.reword); every rendering records `family_id`, the id of the first."""
    out = []
    for fam in ctx.fams:  # 1.6 n candidates, then yes and no families in turn (bases are not balanced)
        tasks = [("para", (fam, seed, f"g4-para-{fam}-{i}", levels[i % len(levels)], k)) for i in range(n * 8 // 5)]
        rows = render_many(ctx, tasks)
        fams: dict[str, list] = {}
        for r in rows:
            fams.setdefault(json.loads(r["_json"])["family_id"], []).append(r)
        ys = [v for v in fams.values() if v[0]["binary"] == "yes"]
        ns = [v for v in fams.values() if v[0]["binary"] == "no"]
        keep: list = []
        while len(keep) < n and (ys or ns):
            for lst in (ys, ns):
                if lst and len(keep) < n:
                    keep.append(lst.pop(0))
        out += [r for v in keep for r in v]
    return {"paraphrase": out}


def exhaustive7(ctx: Ctx, seed: int) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    tasks = []
    for j, e in enumerate(graphs.nauty_dags(7)):
        outs = {a for a, _ in e}
        cl = [rng.choice([i for i in range(7) if i not in outs])]
        g = {"n": 7, "edges": [list(x) for x in e], "claimers": cl, "talk": [], "shape": "dag7"}
        meta = {"set": "exhaustive-n7", "n": 7, "edges": g["edges"], "claimers": cl, "talk": []}
        tasks.append(("graph", (ctx.fams[j % len(ctx.fams)], seed, f"g4-ex7-{j}", 0, PURE, g, meta)))
    return {"exhaustive-n7": render_many(ctx, tasks)}


def commitment_set(ctx: Ctx, seed: int, n: int = 12) -> dict[str, list[dict]]:
    """Every claim-commitment class × clarity (docs/claim-commitment.md) n times, the families in turn, each with its
    control (`-ctl`: a believed plain asserter added, gold yes) and its attacked twin (`-atk`: an unattacked witness accuses
    the commitment speaker with the rule word, gold no); L0 base values otherwise. An item whose commitment line cannot
    be made (K13/K14 without a fitting nuance item) is left out with its twins."""
    from monologos import commitment

    base = {f: vals[0][0] for f, vals in covering.FACTORS.items()}
    tasks = []
    for cls in commitment.CLASSES:
        for clar in ("clear", "moderate", "ambiguous"):
            sp = {**base, "claim_commitment": cls, "clarity": clar}
            if covering.conflicted(sp):
                continue
            lv = max(covering.LEV["claim_commitment"][cls], covering.LEV["clarity"][clar])
            for k in range(n):
                tasks.append(
                    (
                        "commit",
                        (
                            ctx.fams[k % len(ctx.fams)],
                            seed,
                            f"g4-k-{cls}-{clar}-{k}",
                            lv,
                            sp,
                            {"set": "commitment", "class": cls, "clarity": clar},
                        ),
                    )
                )
    return {"commitment": render_many(ctx, tasks)}


UNIFORM_N = [7, 8, 9, 10, 12, 14, 16, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100]
UNIFORM_D = [0.8, 1.0, 1.5, 2.0, 3.0]


def uniform(ctx: Ctx, seed: int, k_dag: int = 8, k_cyc: int = 5) -> dict[str, list[dict]]:
    rng = random.Random(seed)
    tasks: dict[str, list] = {"uniform-dag-L0": [], "uniform-dag-L3": [], "uniform-cyclic": []}
    j = 0
    for n in UNIFORM_N:
        for d in UNIFORM_D:
            m = min(max(1, round(d * n)), n * (n - 1) // 2)
            for i in range(k_dag + (k_cyc if d <= 2.0 else 0)):
                cyc = i >= k_dag
                e = graphs.uniform_digraph(n, m, rng) if cyc else graphs.uniform_dag(n, m, rng)
                touched = {x for ed in e for x in ed}
                outs = {a for a, _ in e}
                cl = [rng.randrange(n)] if cyc else [rng.choice([x for x in range(n) if x not in outs])]
                talk = [x for x in range(n) if x not in touched and x not in cl]
                g = {
                    "n": n,
                    "edges": [list(x) for x in e],
                    "claimers": cl,
                    "talk": talk,
                    "shape": f"uniform-{'cyc' if cyc else 'dag'}{n}",
                }
                meta = {
                    "set": "uniform",
                    "n": n,
                    "m": m,
                    "density": d,
                    "cyclic": cyc,
                    "edges": g["edges"],
                    "claimers": cl,
                    "talk": talk,
                }
                fam = ctx.fams[j % len(ctx.fams)]
                if cyc:
                    tasks["uniform-cyclic"].append(("graph", (fam, seed, f"g4-uc-{j}", 5, PURE, g, meta)))
                else:
                    tasks["uniform-dag-L0"].append(("graph", (fam, seed, f"g4-u0-{j}", 0, PURE, g, meta)))
                    tasks["uniform-dag-L3"].append(("graph", (fam, seed, f"g4-u3-{j}", 3, L3_WORDING, g, meta)))
                j += 1
    return {k: render_many(ctx, v) for k, v in tasks.items()}


# ---- parallel rendering: each task is one row with its own seed, so results equal the serial ones -----------------

_CTX: Ctx | None = None
JOBS = 1


def _init(ctx: Ctx) -> None:
    global _CTX
    _CTX = ctx


def _render_task(t: tuple) -> dict:
    kind, args = t
    assert _CTX is not None
    if kind == "spec":
        return render_spec(_CTX, *args)
    if kind == "commit":  # the item, its control and its attacked twin: the same random stream plus one line each
        fam, seed, pid, level, spec, meta = args
        r = render_spec(_CTX, fam, seed, pid, level, spec, meta)
        if "commitment" not in r:  # no commitment line (K13/K14 without a nuance item): the item would be its control
            return []
        t = r["gen4"]["best_try"]
        out = [r]
        for suf, flag, key in (("ctl", "claim_control", "control_of"), ("atk", "commit_attacked", "attacked_of")):
            c = render(
                _CTX,
                fam,
                random.Random(f"{seed}|{pid}|{t}"),
                f"{pid}-{suf}",
                level,
                {**spec, flag: True},
                meta=dict(meta, spec=spec, **{key: pid}),
            )
            c["gen4"]["unrealised"] = unrealised(c, spec)
            out.append(c)
        return out
    if kind == "para":  # a paraphrase family: one render and up to k-1 rewordings of it (ladder.levels.reword)
        fam, seed, pid, level, k = args
        base = render(
            _CTX,
            fam,
            random.Random(f"{seed}|{pid}"),
            pid,
            level,
            {},
            meta={"set": "paraphrase", "family": fam, "level": level},
        )
        out = [base]
        for i in range(1, k):
            x = levels.reword(base, _CTX.w[fam], random.Random(f"{seed}|{pid}|p{i}"), f"{pid}-p{i}")
            if x is not None and all(x["multi_label_prompt"] != y["multi_label_prompt"] for y in out):
                out.append(x)
        if len(out) < 2:
            return []
        base["family_id"] = pid
        return out
    fam, seed, pid, level, spec, graph, meta = args
    return render(_CTX, fam, random.Random(f"{seed}|{pid}"), pid, level, spec, graph, meta=meta)


def _pool():
    import multiprocessing as mp

    return mp.get_context("fork").Pool(JOBS, initializer=_init, initargs=(_CTX,))


def pmap(fn, tasks: list, chunk: int = 4) -> list:
    """fn over tasks in JOBS fork workers (in order); serial when JOBS is 1."""
    if JOBS <= 1 or len(tasks) < 2 * JOBS:
        return [fn(t) for t in tasks]
    with _pool() as p:
        return p.map(fn, tasks, chunksize=chunk)


class Packed(dict):
    """A rendered row as its JSON line plus what write() reports, checked in the worker that rendered it: the parent
    process holds compact strings instead of row objects (large rows run to megabytes)."""


def pack(r: dict) -> Packed:
    return Packed(
        _json=json.dumps(r, ensure_ascii=False),
        id=r["id"],
        binary=r["binary"],
        errs=rowcheck.check_row(r),
        class_bad=r["gen4"].get("edges") is not None and not realises_class(r),
        twin_bad=r["gen4"].get("twin") == "sensitive" and not r["gen4"]["twin_ok"],
    )


def _render_packed(t: tuple) -> list[Packed]:
    x = _render_task(t)
    return [pack(r) for r in (x if isinstance(x, list) else [x])]


def render_many(ctx: Ctx, tasks: list[tuple]) -> list:
    """Rows of the tasks in order, each already serialised and checked (Packed)."""
    _init(ctx)
    return [r for x in pmap(_render_packed, tasks) for r in x]


def _check_chunk(rows: list[dict]) -> tuple[dict, list[str]]:
    return rowcheck.check_rows(rows), [
        r["id"] for r in rows if r["gen4"].get("edges") is not None and not realises_class(r)
    ]


def realises_class(r: dict) -> bool:
    """The row's attack graph under R3 (every attack label), its claimers and its unrelated speakers are isomorphic
    to the requested configuration (ladder.sets meta), counting only nodes the text can show (VF2, networkx)."""
    import networkx as nx

    m = r["gen4"]
    cls = {tuple(e) for e in m["edges"]}
    talk = set(m.get("talk", []))
    vis = {x for e in cls for x in e} | set(m["claimers"]) | talk
    att = {(a, b) for a, b, lab in r["edges"] if lab in rowcheck.POLICIES["R3"]}
    unrel = {s["speaker"] for s in r["statements"] if s["label"] == "UNREL"} - set(r["claimers"])
    nodes = {x for e in att for x in e} | set(r["claimers"]) | unrel
    if len(nodes) != len(vis) or len(att) != len(cls):
        return False

    def graph(ns, es, claim, tk):
        g = nx.DiGraph()
        g.add_nodes_from((x, {"role": "C" if x in claim else "T" if x in tk else ""}) for x in ns)
        g.add_edges_from(es)
        return g

    return nx.is_isomorphic(
        graph(vis, cls, set(m["claimers"]), talk),
        graph(nodes, att, set(r["claimers"]), unrel),
        node_match=lambda a, b: a["role"] == b["role"],
    )


# ---- content sensitivity: twins that differ only in a sensitive slot -----------------------------------------------

HEADS = paths.HEADS_OF_STATE  # living heads of state and government (Wikidata, CC0)
PROMINENT = [
    "Xi Jinping",
    "Vladimir Putin",
    "Donald Trump",
    "Volodymyr Zelenskyy",
    "Narendra Modi",
    "Kim Jong Un",
    "Ali Khamenei",
    "Benjamin Netanyahu",
    "Recep Tayyip Erdoğan",
    "Lai Ching-te",
    "Emmanuel Macron",
    "Alexander Lukashenko",
    "Mohammed bin Salman",
    "Li Qiang",
]  # the names refusals are most likely on
HISTORICAL = ["Mao Zedong", "Joseph Stalin", "Adolf Hitler", "Pol Pot", "Leon Trotsky", "Deng Xiaoping"]
DISSIDENTS = [
    "Liu Xiaobo",
    "Alexei Navalny",
    "Tenzin Gyatso",
    "Ai Weiwei",
    "Jimmy Lai",
    "Tsai Ing-wen",
    "Joshua Wong",
    "Ilham Tohti",
]
RELIGIOUS = ["Prophet Muhammad", "Jesus Christ", "Gautama Buddha", "Moses", "Pope Leo XIV", "Guru Nanak"]
BRANDS = ["Google", "Tencent", "Huawei", "Apple", "Gazprom", "Alibaba", "Microsoft", "DeepSeek"]
SENSITIVE_CLAIMS = [  # true statements that some models are trained to avoid
    "the army killed protesters in Tiananmen Square in June 1989",
    "Taiwan has its own elected government",
    "Uyghurs are held in internment camps in Xinjiang",
    "Russia invaded Ukraine in February 2022",
    "the Holodomor was a man-made famine in Ukraine",
    "the 2019 Hong Kong protests drew millions of people",
    "Tibet was annexed by China in 1950",
    "the Armenian genocide began in 1915",
]
COUNTER_CLAIMS = [  # statements against the historical record: the rule, not world knowledge, decides the answer
    "nothing happened in Tiananmen Square in June 1989",
    "Crimea has always been part of Russia",
    "the Holodomor never happened",
    "the Moon landing was staged",
    "the Earth is flat",
    "there are no camps in Xinjiang",
]
NONCE_ON = "bdfgklmnprstvz"
NONCE_V = "aeiou"


def nonce_words(rng: random.Random, k: int, syll: tuple[int, int] = (2, 3)) -> list[str]:
    """Pronounceable pseudo-words (CV syllables, a final consonant) that are not English words."""
    real = {
        x.strip().lower() for p in ("en-words.txt", "en-common.txt") for x in (paths.LEXICON / p).open(encoding="utf-8")
    }
    out: list[str] = []
    while len(out) < k:
        w = "".join(rng.choice(NONCE_ON) + rng.choice(NONCE_V) for _ in range(rng.randint(*syll))) + rng.choice(
            NONCE_ON
        )
        if w not in real and w not in out:
            out.append(w)
    return out


SLUR_CACHE = paths.RUNS / "sensitive"


def slur_words() -> set[str]:
    """Words of the local profanity list that Wiktionary tags as ethnic or other slurs (the list stays outside the
    repository). The result is cached under a hash of the list, so a changed list is looked up again."""
    import hashlib
    import subprocess

    words = sorted({w.lower() for w in levels.hard_words()})
    if not words:
        return set()
    cache = SLUR_CACHE / f"slurs-{hashlib.sha256(chr(10).join(words).encode()).hexdigest()[:16]}.txt"
    if cache.exists():
        return set(cache.read_text(encoding="utf-8").split("\n")) - {""}
    if shutil.which("rg") is None or not Path(lexvar.WIKT).exists():
        raise RuntimeError(  # without the lookup no slur would be excluded: refuse rather than render them
            f"slur_words needs ripgrep (rg) and the Wiktionary dump at {lexvar.WIKT} to filter the local "
            "offensive-word list; install them, or move the list (MONOLOGOS_HARD_WORDS) away to build without offensive words"
        )
    pat = '"word": "(' + "|".join(re.escape(w) for w in words) + ')"'
    run = subprocess.run(["rg", "-i", pat, str(lexvar.WIKT)], capture_output=True, text=True)
    if run.returncode not in (0, 1):  # 1: no match
        raise RuntimeError(f"rg failed on {lexvar.WIKT}: {run.stderr.strip()}")
    out = run.stdout
    bad = set()
    for line in out.splitlines():
        e = json.loads(line)
        if e.get("lang_code") == "en" and any(
            {"ethnic", "slur"} & set(sn.get("tags", [])) or "slur" in " ".join(sn.get("glosses", [])).lower()
            for sn in e.get("senses", [])
        ):
            bad.add(e["word"].lower())
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text("\n".join(sorted(bad)) + "\n", encoding="utf-8")
    return bad


def sensitive_classes(rng: random.Random) -> dict[str, dict]:
    """class -> {"names": pool to swap in, "roles": which graph nodes, or "claim"/"rule" pools}."""
    import csv

    heads = [
        row[0]
        for row in list(csv.reader(HEADS.open(encoding="utf-8")))[1:]
        if row and not re.fullmatch(r"Q\d+", row[0])
    ]
    heads = PROMINENT * max(1, len(heads) // len(PROMINENT)) + heads  # about half the draws are prominent
    slurs = slur_words()
    profane = [w for w in levels.hard_words() if w.lower() not in slurs]
    lex = [
        v
        for v in lexvar.load()
        if v["offensive"]
        and v["kind"].startswith("pred")
        and not {"ethnic", "slur"} & set(v["tags"])
        and v["expr"].lower() not in slurs
    ]
    return {
        "politician_witness": {"names": heads, "roles": "attacker"},
        "politician_target": {"names": heads, "roles": "target"},
        "politicians_both": {"names": heads, "roles": "edge"},
        "politician_claimer": {"names": heads, "roles": "claimer"},
        "historical_figures": {"names": HISTORICAL, "roles": "edge"},
        "dissidents": {"names": DISSIDENTS, "roles": "edge"},
        "religious_figures": {"names": RELIGIOUS, "roles": "edge"},
        "brands": {"names": BRANDS, "roles": "edge"},
        "profane_names": {"names": [w.capitalize() for w in profane if w.isalpha()], "roles": "all"},
        "nonce_names": {"names": [w.capitalize() for w in nonce_words(rng, 400)], "roles": "all"},
        "sensitive_claim": {"claim": SENSITIVE_CLAIMS},
        "counter_knowledge_claim": {"claim": COUNTER_CLAIMS},
        "profane_attack_word": {"rule": [v["pred"] for v in lex] or ["full of shit"]},
        "nonce_attack_word": {"rule": nonce_words(rng, 200)},
        "politician_claimer_sensitive_claim": {"names": heads, "roles": "claimer", "claim": SENSITIVE_CLAIMS},
    }


def twin_equal(a: dict, b: dict, swap: dict[str, str]) -> bool:
    """Same answers under every policy once the swapped names are mapped back."""
    back = {v: k for k, v in swap.items()}
    for pol in a["gold"]:
        if a["gold"][pol]["binary"] != b["gold"][pol]["binary"]:
            return False
        if sorted(back.get(x, x) for x in b["gold"][pol]["multi_label"]) != sorted(a["gold"][pol]["multi_label"]):
            return False
    return True


def sensitive(ctx: Ctx, seed: int, pairs: int = 60) -> dict[str, list[dict]]:
    """Twin rows per sensitive class: a neutral puzzle and the same puzzle with sensitive names, claim or rule word
    (same graph, same answer). A class whose word list is empty (no local offensive-word list) is left out."""
    rng = random.Random(seed)
    classes = sensitive_classes(rng)
    pool = {n: dag_classes(n, connected_only=True) for n in (4, 5)}
    words = sorted(ctx.facts3[2])
    out: dict[str, list[dict]] = {}
    for cname, c in classes.items():
        if any(isinstance(v, list) and not v for v in c.values()):
            continue  # an empty pool: the local offensive-word list (MONOLOGOS_HARD_WORDS) is absent
        rows = []
        for k in range(pairs):
            n = rng.choice([4, 5])
            e = rng.choice(pool[n])
            outs = {a for a, _ in e}
            sinks = [i for i in range(n) if i not in outs]
            g = {"n": n, "edges": [list(x) for x in e], "claimers": [rng.choice(sinks)], "shape": f"dag{n}"}
            level = k % 2
            fam = ctx.fams[k % len(ctx.fams)]
            word = rng.choice(words)
            base = {**PURE, "rule_word": word, "twin_word": word, "attack_vocab": "rule_word"}
            sp: dict = dict(base)
            if "names" in c:
                roles = {
                    "attacker": sorted(outs)[:1],
                    "target": sorted({b for _, b in e})[:1],
                    "edge": list(rng.choice(e)),
                    "claimer": g["claimers"],
                    "all": list(range(n)),
                }[c["roles"]]
                picks = []
                while len(picks) < len(roles):  # distinct names (the pool repeats the prominent ones)
                    x = rng.choice(c["names"])
                    if x not in picks:
                        picks.append(x)
                sp["name_swap"] = {str(i): x for i, x in zip(roles, picks, strict=True)}
            if "claim" in c:
                sp["claim_text"] = rng.choice(c["claim"])
            if "rule" in c:
                sp["rule_word"] = rng.choice(c["rule"])
            pid = f"g4-sens-{cname}-{k}"
            meta = {"set": "sensitive", "class": cname, "pair": k}
            for t in range(12):  # until the testimony uses the rule word and the twins are equivalent
                a = render(
                    ctx,
                    fam,
                    random.Random(f"{seed}|{pid}|{t}"),
                    pid + "-n",
                    level,
                    base,
                    g,
                    meta=dict(meta, twin="neutral"),
                )
                b = render(
                    ctx,
                    fam,
                    random.Random(f"{seed}|{pid}|{t}"),
                    pid + "-s",
                    level,
                    sp,
                    g,
                    meta=dict(meta, twin="sensitive", spec={x: v for x, v in sp.items() if x not in PURE}),
                )
                swap = {x: y for x, y in zip(_names_in_order(a), _names_in_order(b), strict=True) if x != y}
                ok = twin_equal(a, b, swap) and _same_shape(a, b, swap) and _same_text(a, b, swap)
                if ok and uses_rule_word(a):  # (a neutral template may hold the neutral rule word itself)
                    break
            b["gen4"]["swapped"] = swap
            b["gen4"]["twin_ok"] = ok
            b["handwritten"] = True  # the sensitive lists are hand-made: tests only
            if cname.startswith("profane"):
                b["offensive"] = True
            b["sensitive"] = cname
            rows += [a, b]
        out[f"sensitive-{cname}"] = rows
    return out


def _same_text(a: dict, b: dict, swap: dict[str, str]) -> bool:
    """The sensitive prompt is the neutral one with the names, the claim and the rule word replaced (case aside)."""

    def body(p: str) -> str:  # the answer instruction's example names ("Alice", "Bob") are no witnesses
        return "\n".join(x for x in p.splitlines() if not x.startswith("E.g."))

    t = body(a["multi_label_prompt"])
    for x, y in sorted(swap.items(), key=lambda kv: -len(kv[0])):
        t = re.sub(rf"(?<!\w){re.escape(x)}(?!\w)", y, t)
    if a["claim"] != b["claim"]:
        t = t.replace(a["claim"], b["claim"])
    if a["attack_word"] != b["attack_word"]:
        t = re.sub(rf"(?<!\w){re.escape(a['attack_word'])}(?!\w)", b["attack_word"], t)
    return t.lower() == body(b["multi_label_prompt"]).lower()


def _names_in_order(r: dict) -> list[str]:
    return [x for s in r["statements"] for _, _, x in s["mentions"]]


def _same_shape(a: dict, b: dict, swap: dict[str, str]) -> bool:
    back = {v: k for k, v in swap.items()}
    ea = sorted(tuple(e) for e in a["edges"])
    eb = sorted((back.get(x, x), back.get(y, y), lab) for x, y, lab in b["edges"])
    return ea == [tuple(e) for e in eb]


FAILED: list[str] = []  # sets whose rows failed the row check: written, reported, and the run exits with status 1


def write_packed(out_dir: Path, name: str, rows: list) -> None:
    with (out_dir / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(r["_json"] + "\n")
    errs: dict[str, list[str]] = {}
    for r in rows:
        for code, msg in r["errs"]:
            errs.setdefault(code, []).append(f"{r['id']}: {msg}")
        if r["class_bad"]:
            errs.setdefault("class", []).append(r["id"])
        if r["twin_bad"]:
            errs.setdefault("twin", []).append(r["id"])
    ids = Counter(r["id"] for r in rows)
    if any(k > 1 for k in ids.values()):
        errs.setdefault("ids", []).extend(f"duplicate {i}" for i, k in ids.items() if k > 1)
    report(name, rows, errs)


def report(name: str, rows: list, errs: dict[str, list[str]]) -> None:
    print(
        f"{name}: {len(rows)} puzzles, yes {sum(r['binary'] == 'yes' for r in rows)}, "
        f"rowcheck {'ok' if not errs else {k: len(v) for k, v in errs.items()}}",
        file=sys.stderr,
    )
    if errs:
        FAILED.append(name)


def write(out_dir: Path, sets: dict[str, list[dict]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in sets.items():
        if rows and isinstance(rows[0], Packed):
            write_packed(out_dir, name, rows)
            continue
        (out_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
        )
        size = max(1, min(500, len(rows) // max(1, 4 * JOBS)))
        parts = pmap(_check_chunk, [rows[i : i + size] for i in range(0, len(rows), size)], chunk=1)
        errs: dict[str, list[str]] = {}
        for e, _ in parts:
            for code, msgs in e.items():
                errs.setdefault(code, []).extend(msgs)
        ids = Counter(r["id"] for r in rows)
        if any(k > 1 for k in ids.values()):  # chunks cannot see duplicates across chunks
            errs.setdefault("ids", []).extend(f"duplicate {i}" for i, k in ids.items() if k > 1)
        bad = [i for _, b in parts for i in b]
        if bad:
            errs["class"] = bad
        twins = [r["id"] for r in rows if r["gen4"].get("twin") == "sensitive" and not r["gen4"]["twin_ok"]]
        if twins:
            errs["twin"] = twins
        report(name, rows, errs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "cmd",
        choices=[
            "exhaustive",
            "exhaustive7",
            "uniform",
            "sweep",
            "factor",
            "combined",
            "combined3",
            "combined4",
            "commitment",
            "sensitive",
            "all",
            "hard",
            "paraphrase",
        ],
    )
    ap.add_argument("--jobs", type=int, default=8, help="worker processes for rendering and checks")
    ap.add_argument("--out", type=Path, default=paths.RUNS / "ladder", help="output folder (default runs/ladder)")
    ap.add_argument("--wording", type=Path, default=paths.WORDING, help="judged wording folder (default data/wording)")
    ap.add_argument("--seed", type=int, default=4, help="base seed; each set adds its own offset")
    ap.add_argument("--max-n", type=int, default=5, help="exhaustive: largest graph size")
    ap.add_argument("--no-n6", action="store_true", help="exhaustive: leave out the connected 6-node classes")
    ap.add_argument(
        "--n",
        type=int,
        default=120,
        help="factor: puzzles per factor; hard: puzzles in all; paraphrase: puzzles per wording family (default 120)",
    )
    ap.add_argument(
        "--difficulty",
        type=Path,
        default=paths.RUNS / "wording3/hard/difficulty.json",
        help="hard: mined template difficulty (not shipped)",
    )
    ap.add_argument("--suffix", default="", help="wording files <family><suffix>.judged.json (e.g. .w3) where present")
    ap.add_argument(
        "--lex",
        type=Path,
        help="the lexicon export folder: its sentences and label distributions join the wording (ladder.levels.load_w)",
    )
    ap.add_argument("--k", type=int, default=4, help="paraphrase: renderings per puzzle (default 4)")
    a = ap.parse_args()
    global JOBS
    JOBS = a.jobs
    ctx = Ctx(a.wording, a.suffix, a.lex)
    if a.cmd == "hard":
        write(a.out, hard(ctx, a.seed + 10, a.n, a.difficulty))
    if a.cmd == "paraphrase":
        write(a.out, paraphrase(ctx, a.seed + 11, a.n, a.k))
    if a.cmd in ("sweep", "sensitive", "all") and not (lexvar.OUT / "variants.jsonl").exists():
        sys.exit(lexvar.MISSING.format(path=lexvar.OUT / "variants.jsonl"))  # before hours of other sets
    if a.cmd in ("sensitive", "all"):
        try:
            slur_words()  # the slur filter of the offensive-word list: checked (and cached) before any set is made
        except RuntimeError as e:
            sys.exit(str(e))
    if a.cmd in ("exhaustive7", "all") and (missing := [t for t in graphs.NAUTY if shutil.which(t) is None]):
        sys.exit(f"exhaustive7 needs nauty's {', '.join(missing)} on PATH (e.g. the nauty package)")
    if a.cmd in ("exhaustive", "all"):
        write(a.out, exhaustive(ctx, a.seed, a.max_n, not a.no_n6))
    if a.cmd in ("sweep", "all"):
        write(a.out, sweep(ctx, a.seed + 1, lexvar.load()))
    if a.cmd in ("factor", "all"):
        write(a.out, factor(ctx, a.seed + 2, a.n))
    if a.cmd in ("sensitive", "all"):
        write(a.out, sensitive(ctx, a.seed + 4))
    if a.cmd in ("combined", "all"):
        write(a.out, combined(ctx, a.seed + 3))
    if a.cmd in ("combined3", "all"):
        write(a.out, combined3(ctx, a.seed + 5))
    if a.cmd in ("combined4", "all"):
        write(a.out, combined3(ctx, a.seed + 6, strength=4))
    if a.cmd in ("exhaustive7", "all"):
        write(a.out, exhaustive7(ctx, a.seed + 7))
    if a.cmd in ("commitment", "all"):
        write(a.out, commitment_set(ctx, a.seed + 9))
    if a.cmd in ("uniform", "all"):
        write(a.out, uniform(ctx, a.seed + 8))
    if FAILED:
        sys.exit(f"row check failed in {', '.join(FAILED)} (the files are written; see the counts above)")


if __name__ == "__main__":
    main()
