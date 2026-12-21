"""Joint testimony: every name of a joint subject speaks the line, so a joint claim makes each of
them a claimer and a joint accusation makes each of them an attacker."""

import re

import pytest

from monologos import pipeline  # noqa: E402


def ments(line, names):
    return [(m.start(), m.end(), k) for k, n in enumerate(names) for m in re.finditer(re.escape(n), line)]


@pytest.mark.parametrize(
    "line,names,joint",
    [
        ("Ms. Ivanov and Zaylee agree that the suspect touched the weapon", ["Ms. Ivanov", "Zaylee"], [0, 1]),
        ("Amy, Bo and Cy both say that Dee is lying", ["Amy", "Bo", "Cy", "Dee"], [0, 1, 2]),
        ("Witnesses Amy and Bo testified that the car was red", ["Amy", "Bo"], [0, 1]),
        ("Amy says that Bo and Cy are lying", ["Amy", "Bo", "Cy"], []),
        ("Amy, who knows Bo, says that the car was red", ["Amy", "Bo"], []),
        ("Amy's friend Bo says that the car was red", ["Amy", "Bo"], []),
        ("According to Amy, Bo is lying", ["Amy", "Bo"], []),
        ("Deposition, Isaiah stated that the suspect knew the schedule", ["Deposition", "Isaiah"], []),  # a frame word
    ],
)
def test_joint_subject(line, names, joint):
    ms = ments(line, names)
    assert sorted(pipeline.joint_subject(line, ms)) == joint


HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are lying. Now consider the\nfollowing facts:\n\n"
)


class Lie:
    def score(self, P, line, ments, ctx=None):
        names = list(dict.fromkeys(n for _, _, n in ments))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        pair = {}
        for s in names:
            for t in names:
                if s != t:
                    att = re.search(rf"{re.escape(t)} (?:is|are) lying", line) is not None and line.index(
                        t
                    ) > line.index(s)
                    pair[(s, t)] = {x: float(x == ("PRED" if att else "NONE")) for x in pipeline.LABELS}
        return spk, pair


def test_joint_claim_counts_both_claimers():
    facts = (
        "Witness Amy and Witness Bo agree that the car was red\nWitness Cy says that Amy is lying\n"
        "Witness Dee says that Cy is lying\nWitness Eve says that Dee is lying\n"
    )
    q = '\nFinal question: can we believe that the car was red?\nEnd your answer with: "Answer: yes or no".'
    # Amy is attacked by a believed Cy?  Cy <- Dee <- Eve: Eve in, Dee out, Cy in, Amy out; Bo is unattacked: yes
    got, trace = pipeline.read(
        HEAD + facts.replace("Witness Amy and Witness Bo", "Amy and Bo") + q, Lie(), "R1", multi=False
    )
    assert got == "yes", trace.get("claimers")
