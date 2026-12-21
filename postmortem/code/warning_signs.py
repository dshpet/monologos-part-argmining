# SPDX-License-Identifier: Apache-2.0
"""Label-free warning signs (post-deadline): checks that need only the test inputs and our own outputs, computable
before sending. For each, how many items it flags and how many of the flagged items were wrong.

  roster: a name in a "Witness W says" / "says witness W" slot is missing from our graph's speakers
  joined: one trace sentence holds two fact lines
  dark:   under half of the lines shaped "X is <phrase>" became attack edges
  split:  the run's answers and an R1 decode of the same items disagree (for run 2: the run-3 code's R1 rerun)
The checks use no labels, but the default frames include the test's quoted form (", says witness W"); --train-frames
keeps only the forward frame of the organisers' training data, which a team had before the test. Wrong = against the
official answers.

    python warning_signs.py [--train-frames]"""

import json
import re
import sys

import paths

L = paths.load_jsonl
T = paths.load_test()
K = paths.load_key()
SLOT = re.compile(r"^Witness (\S+) says|, says witness (\S+)$")
ISX = re.compile(r'(?:says that |^")(\S+) is (.+?)(?:"|$)')
JOIN = re.compile(r"(?:^|\s)Witness \S+ says|says witness \S")
if "--train-frames" in sys.argv:  # only the frames of the organisers' training data (released before the test)
    SLOT = re.compile(r"^Witness (\S+) says")
    ISX = re.compile(r"says that (\S+) is (.+?)$")
    JOIN = re.compile(r"(?:^|\s)Witness \S+ says")


ID = re.compile(r'"id"\s*:\s*"([^"]+)"')


def traces(p, ids):
    out = {}
    for line in paths.lines(p):
        m = ID.search(line[:200])
        i = m.group(1) if m else None
        if i in ids:
            out[i] = json.loads(line)
    return out


def flags(tr, prompt_key):
    f = {}
    for kind, pk in (("multi", "multi_label_prompt"), ("binary", "binary_prompt")):
        m = tr.get(kind) or {}
        if "sentences" not in m:
            continue
        lines = [
            l.strip()
            for l in T[tr["id"]][pk].split("following facts:")[1].split("Final question")[0].split("\n")
            if l.strip()
        ]
        slots = {g for l in lines for mm in [SLOT.search(l)] if mm for g in mm.groups() if g}
        spk = set(m["speakers"])
        f["roster"] = f.get("roster") or bool(slots - spk)
        f["joined"] = f.get("joined") or any(len(JOIN.findall(s["line"])) > 1 for s in m["sentences"])
        isx = sum(bool(ISX.search(l)) for l in lines)
        f["dark"] = f.get("dark") or (isx >= 10 and len(m["attacks"]) < 0.5 * isx)
    return f


RUNS = {
    "run 2 (LIT)": (paths.RUN2, paths.RUN2_TRACE, None),
    "run-3 code, R1": (paths.R1_SET3, paths.R1_SET3_TRACE, paths.R1_SET3),
}
other = {"run 2 (LIT)": L(paths.R1_SET3), "run-3 code, R1": L(paths.RUN2)}
for name, (pp, tp, _) in RUNS.items():
    P = L(pp)
    for s in ("test2", "test3"):
        ids = {i for i in P if f"-{s}-" in i}
        if not ids:
            continue
        TR = traces(tp, ids)
        wrong = {
            i for i in ids if P[i]["binary"] != K[i]["binary"] or set(P[i]["multi_label"]) != set(K[i]["multi_label"])
        }
        F = {i: flags(TR[i], None) for i in ids if i in TR}
        if s == "test3":
            for i in ids:  # the LIT/R1 split; available for set 3 only here
                o = other[name][i]
                F.setdefault(i, {})["split"] = o["binary"] != P[i]["binary"] or set(o["multi_label"]) != set(
                    P[i]["multi_label"]
                )
        print(f"{name}, {s}: {len(wrong)} wrong of {len(ids)}")
        anyf = set()
        for k in ("roster", "joined", "dark", "split"):
            fl = {i for i in ids if F.get(i, {}).get(k)}
            if not fl:
                continue
            anyf |= fl
            print(
                f"  {k:7} flags {len(fl):4}, of them wrong {len(fl & wrong):4} (precision {len(fl & wrong) / len(fl):.2f}); catches {len(fl & wrong)}/{len(wrong)} wrong"
            )
        print(
            f"  any     flags {len(anyf):4}, of them wrong {len(anyf & wrong):4}; catches {len(anyf & wrong)}/{len(wrong)}; wrong and unflagged {len(wrong - anyf)}"
        )
