# SPDX-License-Identifier: Apache-2.0
"""Name each wrong item's defects from residual.py output. An item gets every class that applies; 'only' counts items
whose defects are all of one class (fixing that class alone could fix them).

usage: classify.py RESIDUAL_OUT.jsonl      (the OUT file of residual.py)"""

import collections
import sys

import paths


def classes(x):
    c = set()
    if x.get("joined_lines"):
        c.add("lines joined")
    for n, w in x.get("missing_why", {}).items():  # noqa: B007
        if w != "in a joined line":
            c.add(
                {
                    "function-word name": "function-word name lost",
                    "not detected as a name": "name not detected",
                    "detected, not a speaker": "name detected, speaker wrong",
                }[w]
            )
    for n in x.get("extra_speakers", []):
        if " Witness " not in n and " witness " not in n:
            c.add("phrase taken as a witness" if " " in n else "extra name (other)")
    if not c and x.get("stage") == "edges":
        c.add("edges only")
    return c or {x.get("stage", "?")}


rows = list(paths.jsonl(sys.argv[1]))
for kind in ("multi", "binary"):
    cnt = collections.Counter()
    alone = collections.Counter()
    ex = collections.defaultdict(list)
    blk = collections.defaultdict(collections.Counter)
    for r in rows:
        if kind not in r:
            continue
        c = classes(r[kind])
        for k in c:
            cnt[k] += 1
            blk[k][r["block"]] += 1
            if len(ex[k]) < 3:
                ex[k].append(
                    r["id"][-4:]
                    + ":"
                    + ",".join(list(r[kind].get("missing_why", {}))[:3] + r[kind].get("extra_speakers", [])[:1])
                )
        if len(c) == 1:
            alone[next(iter(c))] += 1
    print(f"{kind}: {sum(kind in r for r in rows)} wrong items; per class: items (only this class) [by block]")
    for k, n in cnt.most_common():
        print(f"  {k}: {n} ({alone[k]}) {dict(blk[k])}  e.g. {ex[k]}")
