"""Oracle review is budgeted, deterministic and restricted to the parsed candidates."""

import oracle_routing as routing
import probsolve

from monologos import tagger


def trace(speaker="A"):
    dist = [0.0] * len(tagger.LABELS)
    dist[tagger.LABELS.index("SINC")] = 0.3
    dist[tagger.LABELS.index("NONE")] = 0.7
    return {"multi": False, "sents": [{"spk": {speaker: 1.0}, "claim": True, "pair": {f"{speaker}\tB": dist}}]}


def test_zero_budget_equals_existing_threshold_decoder():
    rp = trace()
    speakers, claimers, edges = routing.graph(rp)
    reviewed = routing.review(edges, list(edges), {("A", "B")}, 0)
    assert reviewed == edges
    assert routing.decode(speakers, claimers, reviewed, False) == probsolve.threshold(
        rp, routing.generator.POLICIES["R1"]
    )


def test_only_selected_candidates_receive_oracle_answers():
    edges = {("A", "B"): 0.3, ("B", "A"): 0.8}
    corrected = routing.review(edges, [("A", "B"), ("B", "A")], {("A", "B"), ("C", "A")}, 1)
    assert corrected == {("A", "B"): 1.0, ("B", "A"): 0.8}
    assert ("C", "A") not in corrected
    assert edges[("A", "B")] == 0.3


def test_random_order_is_reproducible_without_global_rng():
    edges = {(str(i), "target"): 0.3 for i in range(20)}
    one = routing.ranked(set(), set(), edges, "random", 7)
    assert one == routing.ranked(set(), set(), edges, "random", 7)
    assert one != routing.ranked(set(), set(), edges, "random", 17)
    assert set(one) == set(edges)


def test_perfect_edge_review_does_not_repair_a_wrong_speaker():
    speakers, claimers, edges = routing.graph(trace("wrong"))
    corrected = routing.review(edges, list(edges), {("A", "B")}, 100)
    assert speakers == claimers == {"wrong"}
    assert ("A", "B") not in corrected
    assert routing.decode(speakers, claimers, corrected, True) == ("wrong",)


def test_impact_rank_uses_predicted_graph_not_reference_answers():
    speakers, claimers = {"A", "B", "C"}, {"B"}
    edges = {("A", "B"): 0.3, ("A", "C"): 0.49}
    assert routing.ranked(speakers, claimers, edges, "entropy", 7)[0] == ("A", "C")
    assert routing.ranked(speakers, claimers, edges, "impact_binary", 7)[0] == ("A", "B")
