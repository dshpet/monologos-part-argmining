"""Claim commitment: lines that mention the claim C with or without committing their speaker to it (docs/claim-commitment.md).

COMMIT maps each class K1-K15 to its templates per clarity (clear, moderate, ambiguous). A template is
(text, gold, alt_gold): {A} is the line's speaker, {Y} another person (a role such as "the night guard"), {C} the claim.
gold is commits, denies or neither; alt_gold is the other reading of an ambiguous item (None otherwise). Only commits
makes the speaker a claimer. K13 (paraphrase of C) and K14 (near miss) take their wording from the nuance panel's
judged variants of C (ladder.levels.claim_nuance) and the conjunct case, asserted in the FRAMES below.
"""

from __future__ import annotations

import random

COMMITS, DENIES, NEITHER = "commits", "denies", "neither"

C_, M_, A_ = "clear", "moderate", "ambiguous"
COMMIT: dict[str, dict[str, list[tuple[str, str, str | None]]]] = {
    "K1": {
        C_: [
            ("{A} says that {C}.", COMMITS, None),
            ("According to {A}, {C}.", COMMITS, None),
            ("{A} testified that {C}.", COMMITS, None),
            ("{A} stated that {C}.", COMMITS, None),
        ],
        M_: [
            ("{A} maintained, under questioning, that {C}.", COMMITS, None),
            ("{C}, {A} told the court.", COMMITS, None),
            ("It was {A} who insisted that {C}.", COMMITS, None),
        ],
    },
    "K2": {
        C_: [
            ("{A} is certain that {C}.", COMMITS, None),
            ("{A} is sure that {C}.", COMMITS, None),
            ("{A} knows that {C}.", COMMITS, None),
        ],
        M_: [
            ("{A} is convinced that {C}.", COMMITS, None),
            ("{A} has no doubt that {C}.", COMMITS, None),
            ("In {A}'s view, {C}.", COMMITS, None),
        ],
        A_: [("{A} has the impression that {C}.", COMMITS, NEITHER), ("{A} feels that {C}.", COMMITS, NEITHER)],
    },
    "K3": {
        C_: [
            ("{A} confirms {Y}'s statement that {C}.", COMMITS, None),
            ("{A} confirms that, as {Y} said, {C}.", COMMITS, None),
            ("{A} agrees with {Y} that {C}.", COMMITS, None),
        ],
        M_: [
            ("{A} says that, as {Y} confirmed, {C}.", COMMITS, None),
            ("{A} backs {Y}'s account that {C}.", COMMITS, None),
            ("{A} says {Y} was right that {C}.", COMMITS, None),
        ],
        A_: [
            ("{A} says {Y} rightly noted that {C}.", COMMITS, NEITHER),
            ("{A} repeats {Y}'s account that {C}.", COMMITS, NEITHER),
        ],
    },
    "K4": {
        C_: [
            ("{A} agrees that {C}.", COMMITS, None),
            ("{A} accepts that {C}.", COMMITS, None),
            ("{A} admits that {C}.", COMMITS, None),
        ],
        M_: [("{A} sides with those who say that {C}.", COMMITS, None), ("{A} concedes that {C}.", COMMITS, None)],
        A_: [
            ("{A} does not dispute that {C}.", COMMITS, NEITHER),
            ("{A} raises no objection to the claim that {C}.", COMMITS, NEITHER),
        ],
    },
    "K5": {
        C_: [
            ("{A} never doubted that {C}.", COMMITS, None),
            ("{A} says it is not true that it is false that {C}.", COMMITS, None),
            ("{A} denies that it is false that {C}.", COMMITS, None),
        ],
        M_: [
            ("{A} rejects the suggestion that it is untrue that {C}.", COMMITS, None),
            ("{A} says nobody could deny that {C}.", COMMITS, None),
        ],
        A_: [("{A} would not deny that {C}.", COMMITS, NEITHER), ("{A} cannot rule out that {C}.", COMMITS, NEITHER)],
    },
    "K6": {
        C_: [
            ("{A} believes that {C}, though not with full certainty.", COMMITS, None),
            ("{A} is fairly sure that {C}.", COMMITS, None),
        ],
        M_: [
            ("{A} thinks it likely that {C}.", COMMITS, None),
            ("{A} says that {C}, as far as {A} can tell.", COMMITS, None),
        ],
        A_: [
            ("{A} thinks it may be true that {C}.", NEITHER, COMMITS),  # ⚑ author's call (K6)
            ("{A} says it is possible that {C}.", NEITHER, COMMITS),
        ],
    },
    "K7": {
        C_: [
            ("{A} says {Y} said that {C}.", NEITHER, None),
            ("{A} heard {Y} say that {C}.", NEITHER, None),
            ("{A} was told by {Y} that {C}.", NEITHER, None),
        ],  # ⚑ author's call (K7)
        M_: [
            ("{A} reports that {Y} claimed that {C}.", NEITHER, None),
            ("{A} recalls {Y} mentioning that {C}.", NEITHER, None),
        ],
        A_: [
            ("{A} reports that, according to {Y}, {C}.", NEITHER, COMMITS),
            ("{A} says that, as {Y} put it, {C}.", NEITHER, COMMITS),
        ],
    },
    "K8": {
        C_: [
            ("{A} denies that {C}.", DENIES, None),
            ("{A} says it is not true that {C}.", DENIES, None),
            ("{A} says it is false that {C}.", DENIES, None),
        ],
        M_: [
            ("{A} rejects the claim that {C}.", DENIES, None),
            ("{A} disputes that {C}.", DENIES, None),
            ("{A} says that it is untrue that {C}.", DENIES, None),
        ],
        A_: [("{A} has doubts that {C}.", DENIES, NEITHER), ("{A} is not sure that {C}.", DENIES, NEITHER)],
    },
    "K9": {
        C_: [("{A} says {Y} denied that {C}.", NEITHER, None), ("{A} says {Y} disputed that {C}.", NEITHER, None)],
        M_: [
            ("{A} recalls that {Y} rejected the claim that {C}.", NEITHER, None),
            ("According to {A}, {Y} said it was false that {C}.", NEITHER, None),
        ],
    },
    "K10": {
        C_: [("{A} asked whether {C}.", NEITHER, None), ("{A} wondered if {C}.", NEITHER, None)],
        M_: [("{A} raised the question of whether {C}.", NEITHER, None), ("{A} wanted to know if {C}.", NEITHER, None)],
        A_: [("{A} asked how anyone could doubt that {C}.", NEITHER, COMMITS)],
    },
    "K11": {
        C_: [
            ("{A} says that if {C}, the alarm would have rung.", NEITHER, None),
            ("{A} considers what would follow if {C}.", NEITHER, None),
        ],
        M_: [
            ("{A} says that, supposing {C}, the timeline changes.", NEITHER, None),
            ("{A} says it would explain the noise if {C}.", NEITHER, None),
        ],
        A_: [("{A} says it would explain everything if {C}, and nothing else does.", NEITHER, COMMITS)],
    },
    "K12": {
        C_: [
            ("{A} first said that {C}, then withdrew it.", NEITHER, None),
            ("{A} said that {C} but later corrected that.", NEITHER, None),
        ],
        M_: [("{A} initially claimed that {C} before retracting the statement.", NEITHER, None)],
        A_: [("{A} said that {C}, then said they were unsure.", NEITHER, COMMITS)],
    },  # ⚑ author's call (K12)
    "K15": {
        C_: [
            ("{A} says the record states that {C}.", NEITHER, None),
            ("{A} read in the file that {C}.", NEITHER, None),
        ],
        M_: [("{A} says the logbook shows the entry that {C}.", NEITHER, None)],
        A_: [("{A} says the file shows that {C}.", NEITHER, COMMITS)],
    },
}
# The author's conventions:
# K12  a retracted statement ("said C, then took it back") was never made: gold neither (COMMIT above); context may
#      override it later (the context reader's job, not the generator's).
# P_COMMIT  cells whose cut depends on context get soft defaults from data: the probability that a reader takes the
#      line as the speaker's own assertion, the share of open-weight judges answering so (six
#      hosted open-model judges and GLM-5.3, the verification label prompt). Gold is the majority
#      reading, alt_gold the other, and rows carry the probability (ladder.levels.add_commitment: commitment.p_commit).
P_COMMIT: dict[str, float] = {  # 42 answers a cell (two frames x three claims x seven judges; Kimi gave no answer)
    "K2:ambiguous": 0.286,
    "K3:ambiguous": 0.357,
    "K6:clear": 0.071,
    "K6:moderate": 0.071,
    "K6:ambiguous": 0.0,
    "K7:ambiguous": 0.0,
}
CONVENTIONS = {
    "K12": "retraction: never made (neither) by default; context may override",
    "P_COMMIT": "K2/K3/K7 ambiguous and K6 cells: gold by the judges' majority, probability recorded",
    "falsity": "a line calling B's account false or saying B lied is SINC/CRED, not CONTRA "
    "(spec/panel_verdicts.falsity_label)",
}
FRAMES = ["{A} says that {C}.", "According to {A}, {C}.", "{A} testified that {C}."]  # K13/K14: the variant asserted
CLASSES = [f"K{i}" for i in range(1, 16)]
ROLES = ["the night guard", "the landlord", "the defendant", "the taxi driver", "the bank clerk", "a neighbour"]


def available(cls: str, clarity: str) -> bool:
    """Whether the class has items of that clarity (K13/K14 depend on the nuance panel's gold at render time)."""
    if cls == "K13":
        return clarity != "clear"  # a clear paraphrase is C itself in another frame: K1
    if cls == "K14":
        return True
    return bool(COMMIT[cls].get(clarity))


def pick(cls: str, clarity: str, rng: random.Random) -> tuple[str, str, str, str | None]:
    """(template id, template, gold, alt_gold) for a handwritten class."""
    pool = COMMIT[cls][clarity]
    i = rng.randrange(len(pool))
    t, g, alt = pool[i]
    return f"{cls}-{clarity}-{i}", t, g, alt
