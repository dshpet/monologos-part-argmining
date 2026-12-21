"""Paired statistics for evaluate.compare: macro-F1, and the bootstrap over graph clusters of a metric difference
between two systems on the same items.

A cluster is the rows whose graphs share a Weisfeiler-Lehman hash, with each edge marked as an R1 attack or another
relation and the claimers marked, for rows of every set alike. Isomorphic graphs always share a hash; a rare collision
of non-isomorphic graphs merges two clusters, which can move the interval either way (usually slightly). The marks are
the same under every run policy."""

from __future__ import annotations

import warnings
from collections.abc import Iterable

import networkx as nx
import numpy as np

from monologos import generator

ATTACK = generator.POLICIES["R1"]


def graph_cluster(r: dict) -> str:
    """Isomorphism-invariant id of the row's graph (WL hash of R1 attacks, other relations and claimers; names, order
    and wording ignored)."""
    # one representation for every source: an exhaustive-set row's class id would put its graph in a cluster apart
    # from the same graph in another set
    g = nx.DiGraph()
    claimers = set(r.get("claimers") or [])
    nodes = {a for a, _, _ in r.get("edges", [])} | {b for _, b, _ in r.get("edges", [])}
    nodes |= claimers | set(r.get("gold_speakers") or [])
    for n in nodes:
        g.add_node(n, c="C" if n in claimers else "-")
    for a, b, lab in r.get("edges", []):
        old = g.edges[a, b]["l"] if g.has_edge(a, b) else ""
        g.add_edge(
            a,
            b,
            l="+".join(sorted(set(filter(None, [old, "A" if lab in ATTACK else "d"])))),
        )
    with warnings.catch_warnings():  # networkx notes that directed hashes changed in 3.5; ids are compared within a run
        warnings.simplefilter("ignore", UserWarning)
        return "wl:" + nx.weisfeiler_lehman_graph_hash(g, node_attr="c", edge_attr="l", iterations=4)


def macro_f1(gold: Iterable[str | None], pred: Iterable[str | None]) -> float:
    """Binary macro-F1 over yes/no exactly as rules_reader.score computes it (a class with no true positive scores 0)."""
    g, p = list(gold), list(pred)
    f = []
    for c in ("yes", "no"):
        t = sum(a == c and b == c for a, b in zip(g, p, strict=True))
        fp = sum(b == c and a != c for a, b in zip(g, p, strict=True))
        fn = sum(a == c and b != c for a, b in zip(g, p, strict=True))
        f.append(2 * t / (2 * t + fp + fn) if t else 0.0)
    return sum(f) / 2


def _suff_acc(r: dict) -> list[float]:
    return [1.0, float(r["correct"])]


def _stat_acc(s: np.ndarray) -> np.ndarray:
    return s[..., 1] / np.maximum(s[..., 0], 1)


def _suff_f1(r: dict) -> list[float]:
    g, p = r["gold"], r["pred"]
    return (
        [float(g == c and p == c) for c in ("yes", "no")]
        + [float(p == c and g != c) for c in ("yes", "no")]
        + [float(g == c and p != c) for c in ("yes", "no")]
    )


def _stat_f1(s: np.ndarray) -> np.ndarray:
    tp, fp, fn = s[..., 0:2], s[..., 2:4], s[..., 4:6]
    den = 2 * tp + fp + fn
    f = np.where(tp > 0, 2 * tp / np.maximum(den, 1e-12), 0.0)
    return f.mean(axis=-1)


METRICS = {"acc": (_suff_acc, _stat_acc), "f1": (_suff_f1, _stat_f1)}


def cluster_bootstrap(
    a: list[dict],
    b: list[dict] | None,
    clusters: list[str],
    metric: str = "acc",
    n: int = 2000,
    seed: int = 0,
) -> dict:
    """Metric of b minus metric of a (or of a alone when b is None) with a 95% percentile interval, resampling clusters.

    a, b: aligned item records (same items in the same order); clusters: the cluster id of each item."""
    suff, stat = METRICS[metric]
    ids = sorted(set(clusters))
    ix = {c: i for i, c in enumerate(ids)}
    k = len(ids)

    def agg(rs: list[dict]) -> np.ndarray:
        rows = [suff(r) for r in rs]
        s = np.zeros((k, len(rows[0])))
        for c, v in zip(clusters, rows, strict=True):
            s[ix[c]] += v
        return s

    sa = agg(a)
    sb = agg(b) if b is not None else None
    point = float(stat(sa.sum(0)) if sb is None else stat(sb.sum(0)) - stat(sa.sum(0)))
    rng = np.random.default_rng(seed)
    w = rng.multinomial(k, np.full(k, 1 / k), size=n).astype(float)  # resampled cluster counts per replicate
    dist = stat(w @ sa) if sb is None else stat(w @ sb) - stat(w @ sa)
    lo, hi = np.percentile(dist, [2.5, 97.5])
    out = {
        "est": point,
        "lo": float(lo),
        "hi": float(hi),
        "clusters": k,
        "items": len(a),
        "dist": dist,
    }
    if sb is not None:
        out["p"] = float(min(1.0, 2 * min((dist <= 0).mean(), (dist >= 0).mean())))
    return out
