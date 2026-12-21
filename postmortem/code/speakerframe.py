# SPDX-License-Identifier: Apache-2.0
"""Attack edges whose speaker contradicts the line's own frame (ANALYSES section 10).

For every attack edge s->t in the base arm's LIT traces on test sets 2-3, the emitting sentence (speaker s, pair t with
p_attack above 0.5; names compared case-insensitively) is read in its original form (`line`). When the line is in an organiser frame, its frame speaker is
compared with s. An edge whose speaker differs from the frame speaker was not read from the frame: the speaker came
from elsewhere, typically the fallback that assigns a rule match without a speaker to the highest-scoring candidate.

    python speakerframe.py        (reads data/ablation/test23/base-LIT.trace.jsonl)"""

import collections
import re

import paths

FRAMES = [
    re.compile(r"^\s*Witness (?P<s>.+?) says (?:that|they trust) "),
    re.compile(r'^\s*".+",\s*says witness (?P<s>.+?)\s*$'),
]


def frame_speaker(line: str) -> str | None:
    for f in FRAMES:
        m = f.search(line)
        if m:
            return m["s"].strip()
    return None


if __name__ == "__main__":
    c, items = collections.Counter(), collections.defaultdict(set)
    for row in paths.jsonl(paths.ABL_TEST23 / "base-LIT.trace.jsonl"):
        for task in ("binary", "multi"):
            tr = row.get(task) or {}
            emit = collections.defaultdict(list)
            for x in tr.get("sentences", []):
                for t, v in (x.get("pairs") or {}).items():
                    if float(v.get("p_attack", 0)) > 0.5:
                        emit[(str(x.get("speaker")).casefold(), t.casefold())].append(x["line"])
            for s, t in tr.get("attacks") or []:
                lines = emit.get((s.casefold(), t.casefold()), [])
                fs = [frame_speaker(ln) for ln in lines]
                if not lines:
                    k = "no emitting sentence found"
                elif any(f is not None and f.casefold() == s.casefold() for f in fs):
                    k = "speaker as the frame says"
                elif any(f is not None for f in fs):
                    k = "frame names another speaker" + (" (self-attack)" if s == t else "")
                else:
                    k = "no organiser frame"
                c[(task, k)] += 1
                items[k].add(row["id"])
    for (task, k), v in sorted(c.items()):
        print(f"{task:6s} {k:40s} {v:7d} edges")
    for k, v in sorted(items.items()):
        print(f"items with any edge '{k}': {len(v)}")
