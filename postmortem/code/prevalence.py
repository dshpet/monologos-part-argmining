# SPDX-License-Identifier: Apache-2.0
"""How often each construction that broke the test runs occurs in the test sets and in our ladder sample (the
1,260-puzzle L0-L6 sample of the ablation): the ladder can only catch a failure it contains.

    python prevalence.py        (reads data/test/, data/train/ and data/ablation/ladder.jsonl)"""

import collections
import re

import paths
import solve

# attack relations of the broad reading R1 other than the rule phrase itself (CONTRA, SUPPORT, OTHER etc. are not attacks)
R1_OTHER = {"WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP"}

DET = {"a", "an", "the", "is", "my", "his", "her", "its", "our", "their", "your", "this", "that"}
LISTED = "dishonest, unreliable or not to be believed"  # the ladder's one rule wording that lists several phrases
# fmt: off
FW = {
    "is", "you", "a", "an", "even", "in", "on", "ah", "ok", "okay", "e", "oh", "one", "the", "this", "that", "so",
    "to", "do", "de", "can", "his", "per", "way", "n", "it", "he", "she", "we", "they", "i", "me", "no", "yes", "of",
    "or", "and", "be", "go", "if", "as", "at", "by", "my", "up", "us", "not", "all"
}
# fmt: on


def near(a, b):  # one edit or one transposition
    if a == b:
        return False
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
    s, l = sorted((a, b), key=len)
    return any(l[:i] + l[i + 1 :] == s for i in range(len(l)))


def feats(prompt, names, cross):
    rule = solve.RULE_RE.search(prompt)
    rule = rule.group(1) if rule else ""
    body = prompt.split("following facts:")[1] if "following facts:" in prompt else prompt.split("\n", 3)[-1]
    facts = re.split(r"\n\s*(?:Final question|Question)", body)[0].strip().split("\n")
    facts = [f for f in facts if f.strip()]
    tail = lambda l: l.split()[-1].split("-")[-1].casefold().strip('".,') if l.split() else ""
    return {
        "line ends in a determiner-like word (join trigger)": any(tail(l) in DET for l in facts[:-1]),
        "function-word name": any(n.casefold() in FW for n in names),
        "name one edit from 'said'/'this'": any(near(n.casefold(), w) for n in names for w in ("said", "this")),
        "comma list in the rule": "," in rule or LISTED in prompt,
        "attack phrase not the rule's own": cross,
        "quote frame line": any(solve.QUOTE_RE.match(l) for l in facts),
        "capitalised word in the rule phrase": bool(re.search(r"\b[A-Z][a-z]", rule)),
        "'says they trust' line": any(solve.TRUST_RE.match(l) for l in facts),
        "over 100 fact lines": len(facts) > 100,
    }


UNI = solve.universe_phrases([*paths.test_files(), paths.TRAIN])
groups = collections.defaultdict(list)
for d in paths.load_test().values():
    own, st, q = solve.parse_prompt(d["multi_label_prompt"])
    # a target counts only when an attack phrase follows: "Y is ..." may be a plain fact
    names = {s for s, *_ in st} | {t for _, k, t, p, _ in st if k == "attack?" and p in UNI}
    cross = any(k == "attack?" and p not in own and p in UNI for _, k, _, p, _ in st)
    g = d["id"].split("-")[1]
    groups[g.replace("test", "set ")].append(feats(d["multi_label_prompt"], names, cross))
    if g == "test3":
        groups[f"set 3 block {(int(d['id'][-4:]) - 1) // 200 * 200 + 1}"].append(groups["set 3"][-1])
for d in paths.jsonl(paths.LADDER):
    names = set(d.get("gold_speakers") or []) | {x for e in d["edges"] for x in e[:2]}
    f = feats(d["multi_label_prompt"], names, any(e[2] in R1_OTHER for e in d["edges"]))
    groups["ladder all"].append(f)
    groups[f"ladder L{d['level']}"].append(f)
order = (
    ["set 1", "set 2", "set 3"]
    + [f"set 3 block {b}" for b in (1, 201, 401, 601, 801)]
    + ["ladder all"]
    + [f"ladder L{l}" for l in range(7)]
)
keys = list(groups["set 1"][0])
print("| share of items with | " + " | ".join(o for o in order if groups[o]) + " |")
print("|---|" + "---|" * sum(bool(groups[o]) for o in order))
for k in keys:
    print(
        f"| {k} | "
        + " | ".join(f"{100 * sum(x[k] for x in groups[o]) / len(groups[o]):.1f}%" for o in order if groups[o])
        + " |"
    )
print("| n | " + " | ".join(str(len(groups[o])) for o in order if groups[o]) + " |")
