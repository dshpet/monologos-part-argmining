# SPDX-License-Identifier: Apache-2.0
"""White-box collisions: how often does a word from the reader's own word lists fill a witness-name slot, in the test
and in the ladder? (ANALYSES section 12) A static scan: it lists candidate collision tests, not demonstrated parser
failures, and it does not read regex alternatives, short lists, dictionaries, external lexicons or collections built at
run time; a list word acts only where its predicate looks at that position.

Word lists: every list, set or tuple of five or more short string literals, and every "a b c ...".split(), in the
system's source (src/monologos/*.py of the system release; generator.py and stress.py are skipped, they are not on
the answer path). Name slots: "Witness W says ..." and "..., says witness W" in test sets 2-3; the labelled speakers of
the ladder sample.

    python listcollide.py PATH/TO/monologos-part-argmining/src/monologos"""

import ast
import collections
import glob
import re
import sys
from pathlib import Path

import paths

SKIP = {"generator.py", "stress.py"}
FRAMES = [re.compile(r"^Witness (?P<n>.+?) says (?:that|they trust)"), re.compile(r"says witness (?P<n>.+?)\s*$")]


def count_regexes(src: Path) -> int:
    n = 0
    for f in sorted(glob.glob(str(src / "*.py"))):
        if Path(f).name in SKIP:
            continue
        for c in ast.walk(ast.parse(Path(f).read_text(encoding="utf-8"))):
            n += (
                isinstance(c, ast.Call)
                and getattr(c.func, "attr", "") == "compile"
                and getattr(c.func.value, "id", "") == "re"
            )
    return n


def list_words(src: Path) -> set[str]:
    words = set()
    for f in sorted(glob.glob(str(src / "*.py"))):
        if Path(f).name in SKIP:
            continue
        for n in ast.walk(ast.parse(Path(f).read_text(encoding="utf-8"))):
            el = n.elts if isinstance(n, (ast.Set, ast.List, ast.Tuple)) else None
            if (
                el
                and len(el) >= 5
                and all(isinstance(e, ast.Constant) and isinstance(e.value, str) and len(e.value) < 25 for e in el)
            ):
                words |= {w.lower() for e in el for w in e.value.split()}
            if (
                isinstance(n, ast.Call)
                and getattr(n.func, "attr", "") == "split"
                and isinstance(n.func.value, ast.Constant)
                and isinstance(n.func.value.value, str)
                and len(n.func.value.value.split()) >= 5
            ):
                words |= {w.lower() for w in n.func.value.value.split()}
    return words


def test_slot_names() -> dict[str, set[str]]:
    items = collections.defaultdict(set)
    for row in paths.jsonl(paths.TEST23):
        for ln in row["multi_label_prompt"].splitlines():
            for f in FRAMES:
                m = f.search(ln.strip())
                if m:
                    items[m["n"].strip()].add(row["id"])
                    break
    return items


def ladder_names() -> dict[str, set[str]]:
    items = collections.defaultdict(set)
    for row in paths.jsonl(paths.LADDER):
        gs = row["gold_speakers"] if isinstance(row["gold_speakers"], list) else ast.literal_eval(row["gold_speakers"])
        for n in gs:
            items[n].add(row["id"])
    return items


if __name__ == "__main__":
    words = list_words(Path(sys.argv[1]))
    tn, ln = test_slot_names(), ladder_names()
    has = lambda n: any(t.lower() in words for t in n.split())
    th = {n for n in tn if has(n)}
    lh = {n for n in ln if has(n)}
    ltok = {t.lower() for n in ln for t in n.split()}
    new = {n for n in th if not any(t.lower() in ltok for t in n.split())}
    print(f"re.compile calls on the answer path: {count_regexes(Path(sys.argv[1]))}")
    print(f"distinct whitespace tokens in the scanned string collections: {len(words)}")
    print(
        f"test 2-3: {len(th)} distinct slot names contain a list word, in {len(set().union(*(tn[n] for n in th)))} of 2,000 items"
    )
    print(
        f"ladder: {len(lh)} distinct speakers contain a list word, in {len(set().union(*(ln[n] for n in lh)))} of 1,260 puzzles"
    )
    print(
        f"test names whose words never occur in a ladder name: {len(new)}, in {len(set().union(*(tn[n] for n in new)))} items"
    )
    print("  ", ", ".join(sorted(new, key=lambda n: (-len(tn[n]), n))))
