"""Attack graphs beyond hand-made shapes: every class by nauty, and random samples up to 100 nodes.

nauty_dags(n)     every acyclic digraph class on n nodes up to isomorphism (nauty: `geng -c n | directg -a`),
                  connected only by default; 237,317 classes on 7 nodes (OEIS A101228).
uniform_dag       a DAG drawn approximately uniformly from all labelled DAGs with n nodes and m arcs: a Markov chain
                  whose move removes a uniform arc and adds a uniform non-arc when the result stays acyclic (a
                  symmetric proposal on a fixed-size state space, so its stationary law is uniform; Melançon, Dutour
                  and Bousquet-Mélou 2001 use the same chain without the fixed size). Started from a random order's
                  subgraph and run `mix` × max(m, n) moves, with no proven mixing bound. The law is over labelled
                  DAGs, not classes: a class with automorphisms (sparse draws with isolated nodes have many) is drawn
                  less often. `check_uniform` tests the chain against nauty's exact class weights (n! / |Aut|) on
                  small n.
uniform_digraph   m distinct arcs without loops, uniformly (cycles allowed).

    python -m monologos.ladder.graphs count 7          # classes on 7 nodes (nauty)
    python -m monologos.ladder.graphs check 5 5        # chi-square of uniform_dag(5, 5) against nauty
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import subprocess
from collections import Counter
from collections.abc import Iterator

NAUTY = ("geng", "directg", "labelg")


def nauty(args: str) -> Iterator[str]:
    """The lines a nauty pipeline prints (geng, directg, labelg from nauty must be on PATH)."""
    missing = [t for t in NAUTY if t in args.split() and shutil.which(t) is None]
    if missing:
        raise RuntimeError(f"nauty tools not on PATH: {', '.join(missing)} (install nauty, e.g. the nauty package)")
    p = subprocess.Popen(
        ["bash", "-o", "pipefail", "-c", args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert p.stdout is not None and p.stderr is not None
    yield from p.stdout
    err = p.stderr.read()
    if p.wait():
        raise RuntimeError(f"nauty pipeline failed ({p.returncode}): {args}\n{err.strip()}")


def parse_t(line: str) -> tuple[int, list[tuple[int, int]], int]:
    """directg -T / -G line: n m [group size] a1 b1 a2 b2 ...; returns (n, arcs, group size or 0)."""
    xs = [int(x) for x in line.split()]
    n, m = xs[0], xs[1]
    rest = xs[2:]
    grp = 0
    if len(rest) == 2 * m + 1:
        grp, rest = rest[0], rest[1:]
    return n, [(rest[2 * i], rest[2 * i + 1]) for i in range(m)], grp


def nauty_dags(n: int, connected: bool = True, arcs: int | None = None) -> Iterator[list[tuple[int, int]]]:
    e = f" -e{arcs}" if arcs is not None else ""
    for line in nauty(f"geng -q{'c' if connected else ''} {n} | directg -q -a -T{e}"):
        yield parse_t(line)[1]


def reaches(succ: list[set[int]], a: int, b: int) -> bool:
    if a == b:
        return True
    seen, todo = {a}, [a]
    while todo:
        x = todo.pop()
        for y in succ[x]:
            if y == b:
                return True
            if y not in seen:
                seen.add(y)
                todo.append(y)
    return False


def uniform_dag(n: int, m: int, rng: random.Random, mix: int = 30) -> list[tuple[int, int]]:
    assert 0 <= m <= n * (n - 1) // 2
    order = list(range(n))
    rng.shuffle(order)
    pairs = [(order[i], order[j]) for i in range(n) for j in range(i + 1, n)]
    arcs = rng.sample(pairs, m)
    succ: list[set[int]] = [set() for _ in range(n)]
    for a, b in arcs:
        succ[a].add(b)
    arcset = set(arcs)
    if m == 0:
        return []
    for _ in range(mix * max(m, n)):
        i = rng.randrange(m)
        a, b = arcs[i]
        c, d = rng.randrange(n), rng.randrange(n)
        if c == d or (c, d) in arcset:
            continue  # the proposal draws an ordered pair; non-arcs only (a rejected draw keeps the state: symmetric)
        succ[a].discard(b)
        if reaches(succ, d, c):  # c -> d would close a cycle
            succ[a].add(b)
            continue
        succ[c].add(d)
        arcset.discard((a, b))
        arcset.add((c, d))
        arcs[i] = (c, d)
    return sorted(arcs)


def uniform_digraph(n: int, m: int, rng: random.Random) -> list[tuple[int, int]]:
    pairs = [(a, b) for a in range(n) for b in range(n) if a != b]
    return sorted(rng.sample(pairs, m))


def canon(n: int, arcs: list[tuple[int, int]]) -> str:
    """nauty canonical form (labelg on the digraph6 string) of a digraph, as a class id."""
    line = d6(n, arcs)
    out = subprocess.run(["labelg", "-q"], input=line + "\n", capture_output=True, text=True, check=True).stdout
    return out.strip()


def d6(n: int, arcs: list[tuple[int, int]]) -> str:
    """digraph6 encoding (n < 63)."""
    bits = [0] * (n * n)
    for a, b in arcs:
        bits[a * n + b] = 1
    bits += [0] * (-len(bits) % 6)
    return (
        "&"
        + chr(n + 63)
        + "".join(chr(63 + int("".join(map(str, bits[i : i + 6])), 2)) for i in range(0, len(bits), 6))
    )


def check_uniform(n: int, m: int, samples: int = 20000, seed: int = 1) -> tuple[float, int, float]:
    """Chi-square of uniform_dag(n, m) class frequencies against nauty's labelled weights n!/|Aut| of every DAG class
    with n nodes and m arcs (not only connected ones). Returns (statistic, degrees of freedom, p-value)."""
    from scipy.stats import chi2

    weights = {}
    for line in nauty(f"geng -q {n} | directg -q -a -G -e{m}"):
        k, arcs, grp = parse_t(line)
        weights[canon(k, arcs)] = math.factorial(n) / grp
    total = sum(weights.values())
    rng = random.Random(seed)
    seen = Counter(canon(n, uniform_dag(n, m, rng)) for _ in range(samples))
    assert set(seen) <= set(weights), "sampled a class nauty does not list"
    stat = sum((seen[c] - samples * w / total) ** 2 / (samples * w / total) for c, w in weights.items())
    df = len(weights) - 1
    return stat, df, float(chi2.sf(stat, df))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["count", "check"])
    ap.add_argument("n", type=int)
    ap.add_argument("m", type=int, nargs="?")
    a = ap.parse_args()
    if a.cmd == "count":
        print(sum(1 for _ in nauty_dags(a.n)))
    else:
        stat, df, p = check_uniform(a.n, a.m)
        print(f"chi2 {stat:.1f} on {df} df, p = {p:.3f}")


if __name__ == "__main__":
    main()
