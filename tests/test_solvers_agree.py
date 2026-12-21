"""Every grounded solver in the code against a brute force (the least complete extension, by testing every subset), on
every digraph with self-attacks up to three nodes and every loop-free digraph on four. The router's solvers (the
earlier exact reader and the gate's check_pc) refuse a graph with undecided arguments instead of answering it."""

import importlib.util
import itertools

import pytest
from paths import SRC

from monologos import exact_router, fallback_reader, pairs, rules_reader
from monologos.ladder import levels, rowcheck


def _check_pc():
    path = SRC / "assets/routergate/check_pc.py"
    spec = importlib.util.spec_from_file_location("routergate_check_pc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CHECK_PC = _check_pc()


def graphs():
    for n in (1, 2, 3):
        pairs_ = [(str(a), str(b)) for a in range(n) for b in range(n)]
        for k in range(len(pairs_) + 1):
            for att in itertools.combinations(pairs_, k):
                yield {str(i) for i in range(n)}, set(att)
    pairs_ = [(str(a), str(b)) for a in range(4) for b in range(4) if a != b]
    for mask in range(1 << len(pairs_)):
        yield {str(i) for i in range(4)}, {p for j, p in enumerate(pairs_) if mask >> j & 1}


@pytest.mark.parametrize("label", ["sets", "router"])
def test_every_solver_agrees_with_brute_force(label):
    for nodes, att in graphs():
        best = rowcheck.grounded_brute(nodes, att)
        if label == "sets":
            assert rules_reader.grounded(nodes, att) == best, (nodes, att)
            assert levels.grounded(nodes, att) == best, (nodes, att)
            assert fallback_reader.grounded(nodes, att) == best, (nodes, att)
            assert rowcheck.grounded_iter(nodes, att) == best, (nodes, att)
            speakers = sorted(nodes)
            assert pairs.solve(speakers, att, set(), True) == sorted(best), (nodes, att)
            continue
        undecided = nodes - best - {b for a, b in att if a in best}
        for solve, rejected in ((exact_router.grounded, exact_router.Rejected), (CHECK_PC.grounded, CHECK_PC.Rejected)):
            if undecided:
                with pytest.raises(rejected):
                    solve(nodes, att)
            else:
                labels = solve(nodes, att)
                assert {x for x, (s, _) in labels.items() if s == "IN"} == best, (nodes, att)
