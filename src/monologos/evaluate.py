"""Evaluation harness for PART systems: scores by group, edge errors by label, paired comparison, fold summary.

    python -m monologos.evaluate score SET.jsonl PRED.jsonl [--trace TRACE.jsonl] [--policy R1]
    python -m monologos.evaluate compare SET.jsonl A.pred.jsonl B.pred.jsonl [--policy R1]
    python -m monologos.evaluate folds SET1.jsonl:PRED1.jsonl SET2.jsonl:PRED2.jsonl ...
    python -m monologos.evaluate agree A.pred.jsonl B.pred.jsonl    # two runs' answers, no gold needed

Sets from generator.py carry gold per attack policy, shape, generator and labelled edges; other sets score on their
`binary` and `multi_label` fields, grouped by `features.graph` shape when present. With a trace (RUN.trace.jsonl of
`monologos predict`), edge errors are counted per gold label: a missed edge of each attack label, and a false edge from
each distractor label (SUPPORT, NEG, OTHER, WEAK, and CONTRA or COMP where the policy does not count them).

Decision rule: keep a change only if it raises the mean and the worst fold, improves at least 4 of 5
folds, and the paired bootstrap interval of the mean difference lies above zero.

`compare` writes JSON for binary macro-F1 and case-insensitive, duplicate-free multi-label exact match. Its paired
95% percentile intervals resample graph clusters through monologos.stats, with B minus A as the difference. Rows
need labelled `edges` for graph clustering; organiser files without graph metadata cannot use this comparison.
Rows without trusted gold for the selected run policy are skipped for both systems and counted in `skipped`.
`--roster in` uses `gold_alt_roster[policy]` for the multi-label answer where available; binary gold stays the
same. A row declaring alternate-roster gold but lacking it for a nonstandard run policy is skipped, rather than
silently scored against the out-roster convention. Rows without alternate-roster metadata keep ordinary gold.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

from monologos import generator


def load(p: Path) -> list[dict]:
    """A JSONL file of rows with ids; blank lines are skipped. Raises ValueError naming the line at fault."""
    if not p.is_file():
        raise ValueError(f"{p}: no such file")
    rows = []
    with p.open(encoding="utf-8-sig") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{p}:{n}: not a JSON line ({e})") from None
            if not isinstance(rows[-1], dict) or "id" not in rows[-1]:
                raise ValueError(f"{p}:{n}: a row needs an id")
    return rows


def gold_set(p: Path) -> list[dict]:
    """A labelled set: every row has gold answers (`gold` per policy, or `binary` and `multi_label`)."""
    rows = load(p)
    if not rows:
        raise ValueError(f"{p}: no rows")
    for r in rows:
        if "gold" not in r and not {"binary", "multi_label"} <= r.keys():
            raise ValueError(
                f"{p}: row {r['id']!r} has no gold answers (binary and multi_label); is it the labelled set?"
            )
        g = r.get("gold", {})
        if not isinstance(g, dict) or not all(
            isinstance(x, dict) and {"binary", "multi_label"} <= x.keys() for x in g.values()
        ):
            raise ValueError(f"{p}: row {r['id']!r}: gold maps each policy to its binary and multi_label")
    return rows


def usable(rows: list[dict], preds: list[dict]) -> str | None:
    """A warning when predictions are missing or not in `monologos predict` form (binary yes or no, multi_label a
    list), since such items score as wrong; None when every item has a usable prediction."""
    by = {p["id"]: p for p in preds}
    missing = sum(r["id"] not in by for r in rows)
    bad = sum(p.get("binary") not in ("yes", "no") or not isinstance(p.get("multi_label"), list) for p in preds)
    parts = [f"{missing} of {len(rows)} items have no prediction"] if missing else []
    parts += [f"{bad} of {len(preds)} predictions lack a yes/no binary or a multi_label list"] if bad else []
    return " and ".join(parts) + "; they score as wrong" if parts else None


def gold(r: dict, policy: str) -> tuple[str, list[str]] | None:
    """A row's answers under the policy: its stored gold, derived from its edges for a run policy outside
    generator.POLICIES (generator.derived_gold; None when the edges do not reproduce the stored gold, and the row is not
    scored), else the row's top-level answers (organiser rows carry no edges)."""
    g = r.get("gold", {}).get(policy)
    if g is None and policy not in generator.POLICIES and "edges" in r:
        g = generator.derived_gold(r, policy)
        if g is None:
            return None
    if g:
        return g["binary"], g["multi_label"]
    if not {"binary", "multi_label"} <= r.keys():
        raise ValueError(f"row {r['id']!r} has no gold answers under policy {policy}")
    return r["binary"], r["multi_label"]


def item_scores(rows: list[dict], preds: list[dict], policy: str, roster: str = "out") -> list[dict]:
    """One score record per gold row with trusted gold under `policy`; a row without a prediction scores as wrong.
    Prediction ids must be unique and belong to the gold set."""
    if roster not in ("out", "in"):
        raise ValueError(f"unknown roster convention: {roster}")
    if policy not in generator.RUN_POLICIES:  # a misspelt policy would score every organiser row by its top-level gold
        raise ValueError(f"unknown policy {policy!r}; known: {', '.join(generator.RUN_POLICIES)}")
    by = {p["id"]: p for p in preds}
    if len(by) != len(preds):
        raise ValueError("duplicate prediction ids")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate item ids in the gold set")
    if unknown := set(by) - set(ids):  # predictions for another set: scoring this one would hide the mismatch
        raise ValueError(f"{len(unknown)} prediction ids are not in the gold set, e.g. {sorted(unknown)[0]!r}")
    out = []
    for r in rows:
        p = by.get(r["id"], {})
        g = gold(r, policy)
        if g is None:  # no trusted gold under this run policy
            continue
        gb, gm = g
        alt = r.get("gold_alt_roster") or {}
        if roster == "in" and policy in alt:
            gm = alt[policy]
        elif roster == "in" and alt and policy not in generator.POLICIES:
            continue  # no alternate-roster gold for this run policy; do not substitute the other convention
        pm = p.get("multi_label")
        valid_multi = isinstance(pm, list) and all(isinstance(x, str) and x for x in pm)
        pm = pm if valid_multi else []
        gold_names = {x.casefold() for x in gm}
        pred_names = {x.casefold() for x in pm}
        out.append(
            {
                "id": r["id"],
                "gb": gb,
                "pb": p.get("binary"),
                "exact": valid_multi and gold_names == pred_names,
                "strict": valid_multi and gold_names == pred_names and len(pm) == len(pred_names),
                "group": r.get("shape") or shape_of(r),
                "generator": r.get("generator", ""),
            }
        )
    return out


def shape_of(r: dict) -> str:
    g = (r.get("features") or {}).get("graph")
    if not g:
        return "?"
    indeg, outdeg = Counter(b for _, b in g["attacks"]), Counter(a for a, _ in g["attacks"])
    if any(v > 1 for v in indeg.values()) and any(v > 1 for v in outdeg.values()):
        return "mixed"
    if any(v > 1 for v in indeg.values()):
        return "fanin"
    if any(v > 1 for v in outdeg.values()):
        return "fanout"
    return "chain"


def metrics(items: list[dict]) -> dict:
    n = len(items)
    if not n:
        return {}
    f = []
    for c in ("yes", "no"):
        t = sum(i["gb"] == c and i["pb"] == c for i in items)
        fp = sum(i["pb"] == c and i["gb"] != c for i in items)
        fn = sum(i["gb"] == c and i["pb"] != c for i in items)
        f.append(2 * t / (2 * t + fp + fn) if t else 0.0)
    return {
        "n": n,
        "binary_f1": round(sum(f) / 2, 3),
        "binary_acc": round(sum(i["gb"] == i["pb"] for i in items) / n, 3),
        "multi_exact": round(sum(i["exact"] for i in items) / n, 3),
        "multi_strict": round(sum(i.get("strict", i["exact"]) for i in items) / n, 3),
    }


def edge_errors(rows: list[dict], trace: list[dict], policy: str) -> dict:
    """Per gold label: edges of that label found, missed, or (for non-attack labels) wrongly read as attacks."""
    labs = generator.RUN_POLICIES[policy]
    tr = {t["id"]: t for t in trace}
    found, missed, false = Counter(), Counter(), Counter()
    spurious = 0
    for r in rows:
        if "edges" not in r or r["id"] not in tr:
            continue
        m = tr[r["id"]].get("multi", {})
        graph = m.get("graph") or m  # the exact router nests its graph; a fallback item has none
        pred = {tuple(e) for e in graph.get("attacks", [])}
        lab = {}
        for a, b, x in sorted(r["edges"], key=lambda e: e[2] in labs):  # an attack label wins over a distractor
            lab[(a, b)] = x
        for (a, b), x in lab.items():
            if x in labs:
                (found if (a, b) in pred else missed)[x] += 1
            elif (a, b) in pred:
                false[x] += 1
        spurious += len(pred - set(lab))
    return {"found": dict(found), "missed": dict(missed), "false_from": dict(false), "spurious_unlabelled": spurious}


def compare(
    rows: list[dict], a: list[dict], b: list[dict], policy: str, n: int = 2000, seed: int = 0, roster: str = "out"
) -> dict:
    """Paired ranked-metric differences, resampling whole graph clusters with monologos.stats sufficient statistics.

    Every input id must occur once in each system's items. Graph identity follows monologos.stats.graph_cluster (the
    labelled-graph WL hash, invariant to names and order); it is a grouping device, not an independence guarantee.
    """
    from monologos import stats

    if not rows:
        raise ValueError("comparison needs at least one row")
    if policy not in generator.RUN_POLICIES:
        raise ValueError(f"unknown run policy: {policy}")
    if n < 1:
        raise ValueError("bootstrap replicate count must be positive")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate input ids")
    for label, preds in (("A", a), ("B", b)):
        pids = [p["id"] for p in preds]
        if len(set(pids)) != len(pids) or set(pids) != set(ids):
            raise ValueError(f"{label}: prediction ids must match the input exactly, without duplicates")
    ia, ib = item_scores(rows, a, policy, roster), item_scores(rows, b, policy, roster)
    if not ia:
        raise ValueError(f"no trusted rows under {policy}")
    by_id = {r["id"]: r for r in rows}
    selected = [by_id[i["id"]] for i in ia]
    if any("edges" not in r for r in selected):
        raise ValueError("graph-clustered comparison requires labelled edges for every scored row")
    clusters = [stats.graph_cluster(r) for r in selected]
    out = {}
    for key, metric in (("binary_f1", "f1"), ("multi_strict", "acc")):
        arms = [[{"gold": i["gb"], "pred": i["pb"], "correct": i["strict"]} for i in items] for items in (ia, ib)]
        result = stats.cluster_bootstrap(arms[0], arms[1], clusters, metric=metric, n=n, seed=seed)
        points = [
            stats.macro_f1((r["gold"] for r in arm), (r["pred"] for r in arm))
            if metric == "f1"
            else sum(r["correct"] for r in arm) / len(arm)
            for arm in arms
        ]
        out[key] = {
            "a": points[0],
            "b": points[1],
            "delta": result["est"],
            "lo": result["lo"],
            "hi": result["hi"],
            "clusters": result["clusters"],
            "items": result["items"],
            "skipped": len(rows) - len(ia),
            "roster": roster,
        }
    return out


def agree(a: list[dict], b: list[dict]) -> dict:
    """How often two runs on the same items give the same answers: binary equal, multi-label equal as a set of names
    ignoring case. Both files must hold the same ids, each once."""
    ia, ib = {p["id"]: p for p in a}, {p["id"]: p for p in b}
    if len(ia) != len(a) or len(ib) != len(b):
        raise ValueError("duplicate prediction ids")
    if set(ia) != set(ib):
        raise ValueError(f"the files hold different items ({len(set(ia) ^ set(ib))} ids in one only)")

    for i, p in [*ia.items(), *ib.items()]:  # an answer missing on both sides would otherwise count as agreement
        m = p.get("multi_label")
        if p.get("binary") not in ("yes", "no") or not (isinstance(m, list) and all(isinstance(x, str) for x in m)):
            raise ValueError(f"item {i!r}: binary must be yes or no and multi_label a list of names")

    def names(p: dict) -> frozenset:
        return frozenset(x.casefold() for x in p["multi_label"])

    same_b = [i for i in ia if ia[i].get("binary") == ib[i].get("binary")]
    same_m = [i for i in ia if names(ia[i]) == names(ib[i])]
    differ = sorted(set(ia) - (set(same_b) & set(same_m)))
    n = len(ia)
    return {
        "items": n,
        "binary_same": round(len(same_b) / n, 4) if n else None,
        "multi_same": round(len(same_m) / n, 4) if n else None,
        "differ": differ[:20],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["score", "compare", "folds", "agree"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--trace", type=Path, help="score: the run's trace, for edge errors per gold label")
    ap.add_argument(
        "--policy", default="R1", help="the attack policy whose gold is scored (default R1; predict runs LIT)"
    )
    ap.add_argument(
        "--roster",
        choices=["out", "in"],
        default="out",
        help="gold convention: testifiers only, or include listed non-testifiers",
    )
    ap.add_argument("--bootstrap", type=int, default=2000, help="compare: graph-cluster bootstrap replicates")
    ap.add_argument("--seed", type=int, default=0, help="compare: bootstrap seed")
    a = ap.parse_args()
    if a.policy not in generator.RUN_POLICIES:
        ap.error(f"unknown policy {a.policy!r}; known: {', '.join(generator.RUN_POLICIES)}")
    try:
        run(ap, a)
    except (ValueError, OSError) as e:
        ap.error(str(e))


def run(ap: argparse.ArgumentParser, a: argparse.Namespace) -> None:
    if a.cmd == "score":
        if len(a.files) != 2:
            ap.error("score needs SET.jsonl PRED.jsonl")
        rows, preds = gold_set(Path(a.files[0])), load(Path(a.files[1]))
        if warning := usable(rows, preds):
            if len(preds) == sum(p.get("binary") not in ("yes", "no") for p in preds):
                ap.error(warning.replace("; they score as wrong", ": is it `monologos predict` output?"))
            print(f"warning: {warning}", file=sys.stderr)
        items = item_scores(rows, preds, a.policy, a.roster)
        groups = defaultdict(list)
        for i in items:
            groups[i["group"]].append(i)
        out = {"all": metrics(items)} | {g: metrics(v) for g, v in sorted(groups.items())}
        out["all"].update(skipped=len(rows) - len(items), roster=a.roster)
        if a.trace:
            out["edges"] = edge_errors(rows, load(a.trace), a.policy)
        print(json.dumps(out, indent=1))
    elif a.cmd == "compare":
        if len(a.files) != 3:
            ap.error("compare needs SET.jsonl A.pred.jsonl B.pred.jsonl")
        rows = gold_set(Path(a.files[0]))
        result = compare(rows, load(Path(a.files[1])), load(Path(a.files[2])), a.policy, a.bootstrap, a.seed, a.roster)
        print(json.dumps(result, indent=1))
    elif a.cmd == "agree":
        if len(a.files) != 2:
            ap.error("agree needs A.pred.jsonl B.pred.jsonl")
        res = agree(load(Path(a.files[0])), load(Path(a.files[1])))
        if not res["items"]:
            ap.error("no items to compare")
        print(json.dumps(res, indent=1))
    else:
        res = []
        for spec in a.files:
            if spec.count(":") != 1:
                ap.error(f"folds takes SET.jsonl:PRED.jsonl pairs, not {spec!r}")
            s, p = spec.split(":")
            m = metrics(item_scores(gold_set(Path(s)), load(Path(p)), a.policy, a.roster))
            if not m:
                ap.error(f"no item of {s} has a gold answer under {a.policy}")
            res.append(m)
            print(Path(s).stem, m)
        for k in ("binary_f1", "multi_exact"):
            v = [m[k] for m in res]
            print(k, "mean", round(sum(v) / len(v), 3), "worst", min(v))


if __name__ == "__main__":
    main()
