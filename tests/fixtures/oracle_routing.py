"""Offline value of perfect edge review conditional on cached PART parses.

Uses four named development sets, never the sealed sets. Routing sees only model
probabilities and single-edge-flip effects; gold is revealed after selecting edges.
Budgets apply independently to the binary and multi-label prompt. These are oracle
review curves, not achievable council gains or an upper bound on the full system.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

from monologos import evaluate
from monologos import generator
import probsolve as ps

HERE = Path(__file__).resolve().parent
FAMILIES = ("gemma4", "phi4", "glm47", "mistral32")
ARMS = ("entropy", "impact_binary", "impact_extension", "random")


def graph(trace: dict) -> tuple[set, set, dict]:
    speakers, claimers, edges = set(), set(), {}
    for statement in trace["sents"]:
        speaker = max(statement["spk"], key=statement["spk"].__getitem__)
        speakers.add(speaker)
        if statement["claim"]:
            claimers.add(speaker)
        for key, dist in statement["pair"].items():
            source, target = key.split("\t")
            if source == speaker:
                edge = (source, target)
                edges[edge] = max(edges.get(edge, 0), ps.pattack(dist, generator.POLICIES["R1"], 1))
    return speakers, claimers, edges


def decode(speakers: set, claimers: set, edges: dict, multi: bool):
    attacks = ps.repair({edge: p for edge, p in edges.items() if p > 0.5})
    return ps.solve(speakers, attacks, claimers, multi)


def extension(speakers: set, edges: dict) -> set:
    nodes = speakers | {name for edge in edges for name in edge}
    return ps.grounded(nodes, ps.repair({edge: p for edge, p in edges.items() if p > 0.5}))


def ranked(speakers: set, claimers: set, edges: dict, arm: str, seed: int) -> list[tuple]:
    candidates = sorted(edges)
    if arm == "random":
        random.Random(seed).shuffle(candidates)
        return candidates
    binary = decode(speakers, claimers, edges, False)
    accepted = extension(speakers, edges)
    scores = {}
    for edge, value in edges.items():
        p = min(1 - 1e-12, max(1e-12, value))
        entropy = -p * math.log(p) - (1 - p) * math.log(1 - p)
        flipped = {**edges, edge: float(value <= 0.5)}
        impact = 1.0
        if arm == "impact_binary":
            impact = float(decode(speakers, claimers, flipped, False) != binary)
        elif arm == "impact_extension":
            alternate = extension(speakers, flipped)
            impact = len(accepted ^ alternate) / max(1, len(speakers | {x for e in edges for x in e}))
        scores[edge] = (entropy * impact, entropy)
    return sorted(candidates, key=lambda edge: scores[edge], reverse=True)


def review(edges: dict, ordered: list[tuple], gold: set[tuple], budget: int) -> dict:
    """Gold is accessed only for the selected, already proposed candidate edges."""
    return {**edges, **{edge: float(edge in gold) for edge in ordered[:budget]}}


def run(a) -> dict:
    output = Path(a.out)
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "scope": "perfect aggregate-edge review conditional on cached development parses; no council gain claim",
        "policy": "R1",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "budgets_per_prompt": a.budgets,
        "seeds": a.seeds,
        "ranking": "static before oracle answers; entropy times single-edge-flip binary/full-extension impact",
        "limitations": [
            "Parsed speakers and claimers stay fixed.",
            "Missing candidate edges cannot be reviewed.",
            "No model is called or trained; a real reviewer may be wrong.",
            "The two prompt budgets are separate; puzzle cost can be twice the listed budget.",
        ],
        "families": {},
    }
    all_items: dict[str, list] = {}
    for family in a.families:
        dataset = HERE / "runs/gen2" / f"{family}-dev150.jsonl"
        richfile = HERE / "runs/prob" / f"{family}-dev150.rich.jsonl"
        rows = [json.loads(line) for line in dataset.open()]
        rich = {row["id"]: row for row in map(json.loads, richfile.open())}
        items: dict[str, list] = {}
        skipped, missing_candidates, candidates = 0, 0, 0
        for row in rows:
            trusted = generator.derived_gold(row, "R1")
            stored = evaluate.gold(row, "R1")
            if trusted is None or stored != (trusted["binary"], trusted["multi_label"]) or row["id"] not in rich:
                skipped += 1
                continue
            gold_edges = {(s, t) for s, t, label in row["edges"] if label in generator.POLICIES["R1"]}
            graphs = [graph(rich[row["id"]][kind]) for kind in ("binary", "multi")]
            missing_candidates += sum(len(gold_edges - set(edges)) for _, _, edges in graphs)
            candidates += sum(len(edges) for _, _, edges in graphs)
            for arm in ARMS:
                for seed in a.seeds:
                    orders = [ranked(*g, arm, seed) for g in graphs]
                    for budget in a.budgets:
                        answers = [
                            decode(s, c, review(e, order, gold_edges, budget), bool(i))
                            for i, ((s, c, e), order) in enumerate(zip(graphs, orders, strict=True))
                        ]
                        key = f"{arm}_budget{budget}_seed{seed}"
                        item = {
                            "gb": stored[0],
                            "pb": answers[0],
                            "exact": set(stored[1]) == set(answers[1]),
                            "strict": set(stored[1]) == set(answers[1]),
                        }
                        items.setdefault(key, []).append(item)
                        all_items.setdefault(key, []).append(item)
        result["families"][family] = {
            "trusted_rows": len(rows) - skipped,
            "skipped_rows": skipped,
            "candidate_edges_across_both_prompts": candidates,
            "gold_edges_missing_from_candidates_across_both_prompts": missing_candidates,
            "inputs_sha256": {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (dataset, richfile)},
            "arms": {key: evaluate.metrics(value) for key, value in items.items()},
        }
    result["pooled_development_metrics"] = {key: evaluate.metrics(value) for key, value in all_items.items()}
    target = output / "REPORT.json"
    temp = target.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2) + "\n")
    temp.replace(target)
    print(json.dumps({"out": str(target), "families": list(result["families"])}), flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=list(FAMILIES))
    parser.add_argument("--budgets", nargs="+", type=int, default=[0, 1, 2, 4])
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 17, 27])
    args = parser.parse_args()
    if min(args.budgets) < 0:
        parser.error("budgets must be nonnegative")
    run(args)


if __name__ == "__main__":
    main()
