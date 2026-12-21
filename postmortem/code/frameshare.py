# SPDX-License-Identifier: Apache-2.0
"""Share of testimony lines written in the organisers' two frames ("Witness W says that/they trust ..." and
'"...", says witness W'), in test sets 2-3 and per ladder level (ANALYSES section 6). Testimony lines are the lines of
the facts block; in a ladder prompt with another layout, every line but those of the preamble, the rule, the headings,
the nickname lines and the question. A frame line counts as "new name" when its witness is not one of the training data's
names: the cell "organiser frame x unseen name" that the test is made of.

    python frameshare.py        (reads data/ablation/test23.jsonl, data/ablation/ladder.jsonl, data/train/train.jsonl)"""

import collections
import re

import paths
import solve

FRAMES = [re.compile(r"^Witness (?P<n>.+?) says (?:that|they trust)"), re.compile(r'^".+",\s*says witness (?P<n>.+)$')]
SKIP = ("The following", "Witnesses should", "Now consider", "Which", "Should", "Can ", "Is it", "Answer")
OTHER = re.compile(
    r"unless there is|following facts:|^Final question|^End your|^E\.g\.|^Question|also known as|^#|^Case file|^Rule|"
    r"names? of|believable witnesses|^Name|^List|^\W*$|believed\b.*\?$",
    re.IGNORECASE,
)


def train_names():
    names = set()
    for row in paths.jsonl(paths.TRAIN):
        names |= set(re.findall(r"^Witness (\S+) says", row["multi_label_prompt"], re.MULTILINE))
    return names


def frame(line):
    return next((m for f in FRAMES if (m := f.search(line))), None)


def testimony(prompt):
    """The prompt's testimony lines (see the module docstring)."""
    block = solve.FACTS_RE.search(prompt)
    lines = [ln.strip() for ln in (block.group(1) if block else prompt).splitlines()]
    return [ln for ln in lines if ln and (block or frame(ln) or not (ln.startswith(SKIP) or OTHER.search(ln)))]


def share(path, by_level=False, known=frozenset()):
    hit, tot, new = collections.Counter(), collections.Counter(), collections.Counter()
    for row in paths.jsonl(path):
        key = str(row.get("level")) if by_level else "all"
        for ln in testimony(row["multi_label_prompt"]):
            tot[key] += 1
            m = frame(ln)
            hit[key] += m is not None
            new[key] += m is not None and m["n"].strip() not in known
    return {k: (hit[k], tot[k], new[k]) for k in sorted(tot)}


if __name__ == "__main__":
    known = train_names()
    print(f"training names: {len(known)}")
    for name, res in (
        ("test sets 2-3", share(paths.TEST23, known=known)),
        ("ladder sample, by level", share(paths.LADDER, True, known)),
    ):
        print(name)
        for k, (h, t, n) in res.items():
            print(
                f"  {k:4s} {h:7d} / {t:7d} lines in the organisers' frames ({h / t:.1%}); {n:6d} of them with a name outside training"
            )
        h, t, n = (sum(v[i] for v in res.values()) for i in range(3))
        print(f"  all  {h:7d} / {t:7d} ({h / t:.1%}); {n} with a name outside training")
