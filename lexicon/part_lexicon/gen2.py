# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""The label scheme of the PART puzzle generator (gen2.py of the PART system) that the lexicon uses: the attack and
safe labels, the attack policies, the label definitions shown to the judges, and the placeholder check of written
sentences. Copied verbatim from gen2.py; nothing else of the generator is needed here."""

from __future__ import annotations

ATTACK_LABELS = ["PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA"]
SAFE_LABELS = ["WEAK", "SUPPORT", "NEG", "OTHER"]
POLICIES = {  # which labels are attack edges (design.md, runs R1-R3); P0 is the literal reading
    "R1": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP"},
    "R2": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS"},
    "R3": {"PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA"},
    "P0": {"PRED", "WORD"},
}
DEFS = {  # what each label means, for the wording model and the judge (from the testimony-defeater literature)
    "SINC": "witness {A} says that {B} is lying, is insincere or deliberately deceives (an accusation about {B}'s "
            "honesty)",
    "CRED": "witness {A} says that {B}, or {B}'s testimony, cannot be trusted or relied on, or should not be believed "
            "(an accusation about {B}'s credibility, without saying why)",
    "BIAS": "witness {A} says that {B} has a motive, interest or relationship that makes {B}'s testimony partial (for "
            "example {B} was paid, is the defendant's friend, wants revenge)",
    "INCONS": "witness {A} says that {B} contradicted themselves or changed their story",
    "COMP": "witness {A} says that {B} was not in a position to know what {B} reports (was not there, could not see, "
            "was drunk, has poor eyesight)",
    "CONTRA": "witness {A} says that what {B} stated is false or that the opposite of {B}'s statement is true",
    "WEAK": "witness {A} says that {B}'s account is not confirmed or corroborated by anyone else, without saying it is "
            "false or that {B} is dishonest",
    "SUPPORT": "witness {A} vouches for {B}: {B} is honest, reliable or telling the truth",
    "NEG": "witness {A} denies an accusation against {B}: {B} is not lying, {B} did not deceive anyone",
    "OTHER": "witness {A} says something neutral about {B} that has nothing to do with {B}'s honesty, reliability or "
             "testimony (for example where {B} lives or what {B} did that day)",
}


def valid(item: str, need: tuple[str, ...]) -> bool:
    rest = item
    for ph in need:
        rest = rest.replace(ph, "", 1)
    return all(item.count(ph) == 1 for ph in need) and "{" not in rest and "}" not in rest
