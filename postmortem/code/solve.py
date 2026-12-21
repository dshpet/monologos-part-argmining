# SPDX-License-Identifier: Apache-2.0
"""Independent solver for the released PART test puzzles.

Each prompt: a rule sentence ("... unless there is believable testimony that
they are <phrases>."), a facts block of witness statements, and a final
question. Statements come in three surface forms:

  Witness X says that Y is <phrase>        (attack if <phrase> is active)
  Witness X says that <proposition>        (content statement)
  "<claim>", says witness X                (quote form; claim may be
                                            "Y is <phrase>" or a proposition)
  Witness X says they trust Y              (content statement, never an attack)

Semantics (decided from train gold only): attack graph speaker -> target;
grounded extension = least fixed point of Dung's characteristic function.
multi_label = believed witnesses that actually speak (sorted).
binary = "yes" iff some believed witness asserted the questioned proposition.

--attacks own: a line attacks only if its phrase is literally named in the
  item's own rule.  --attacks any: a line attacks if its phrase is any phrase
  used as an attack relation in some rule of the universe files (train+test).

    python solve.py --input TEST.jsonl --output KEY.jsonl --attacks own|any
"""

import argparse
import json
import re
import sys
from collections import defaultdict

from paths import TRAIN, test_files

RULE_RE = re.compile(r"unless there is believable testimony that they are (.+?)\.")
FACTS_RE = re.compile(r"following facts:\n\n(.*?)\n\nFinal question:", re.DOTALL)
Q_RE = re.compile(r"Final question: (.+?)\nEnd your answer")
SAYS_RE = re.compile(r"^Witness (\S+) says that (.+)$")
TRUST_RE = re.compile(r"^Witness (\S+) says they trust (\S+)$")
QUOTE_RE = re.compile(r'^"(.+)", says witness (\S+)$')
BIN_Q_RE = re.compile(r"^can (?:we|it) (?:believe|be believed) that (.+?)\?$")
MULTI_Q = "which witnesses can be believed?"

DEFAULT_TRAIN = str(TRAIN)
DEFAULT_TESTS = [str(p) for p in test_files()]


def load_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def rule_phrases(rule):
    return {p.strip() for p in rule.split(",") if p.strip()}


def universe_phrases(paths):
    """Every phrase used as an attack relation in some rule of the given files."""
    uni = set()
    for path in paths:
        for item in load_jsonl(path):
            for key in ("binary_prompt", "multi_label_prompt"):
                m = RULE_RE.search(item[key])
                if m:
                    uni |= rule_phrases(m.group(1))
    return uni


def parse_prompt(prompt):
    """Return (own_rule_phrases, statements, question) or raise ValueError."""
    m = RULE_RE.search(prompt)
    if not m:
        raise ValueError("no rule sentence")
    own = rule_phrases(m.group(1))
    m = FACTS_RE.search(prompt)
    if not m:
        raise ValueError("no facts block")
    facts = m.group(1)
    m = Q_RE.search(prompt)
    if not m:
        raise ValueError("no final question")
    question = m.group(1)
    statements = []  # (speaker, kind, target_or_None, phrase_or_None, proposition)
    for line in facts.split("\n"):
        if not line.strip():
            continue
        ms = SAYS_RE.match(line)
        if ms:
            speaker, obj = ms.group(1), ms.group(2)
            mm = re.match(r"^(\S+) is (.+)$", obj)
            if mm:
                statements.append((speaker, "attack?", mm.group(1), mm.group(2), None))
            else:
                statements.append((speaker, "prop", None, None, obj))
            continue
        mt = TRUST_RE.match(line)
        if mt:
            statements.append((mt.group(1), "prop", None, None, "they trust " + mt.group(2)))
            continue
        mq = QUOTE_RE.match(line)
        if mq:
            claim, speaker = mq.group(1), mq.group(2)
            mm = re.match(r"^(\S+) is (.+)$", claim)
            if mm:
                statements.append((speaker, "attack?", mm.group(1), mm.group(2), None))
            else:
                statements.append((speaker, "prop", None, None, claim))
            continue
        raise ValueError(f"unreadable fact line: {line!r}")
    return own, statements, question


def build_graph(statements, active_phrases):
    """Return (attacks: target -> {speakers}, speakers: set, prop_speakers: prop -> {speakers})."""
    attacks = defaultdict(set)
    speakers = set()
    prop_speakers = defaultdict(set)
    for speaker, kind, target, phrase, prop in statements:
        speakers.add(speaker)
        if kind == "attack?":
            if phrase in active_phrases:
                attacks[target].add(speaker)
        else:
            prop_speakers[prop].add(speaker)
    return attacks, speakers, prop_speakers


def grounded_extension(attacks, nodes):
    """Least fixed point of the characteristic function (Dung grounded semantics)."""
    attackers_of = {a: set(attacks.get(a, ())) for a in nodes}
    believed = set()
    while True:
        nxt = {a for a in nodes if all(any(c in believed for c in attackers_of[b]) for b in attackers_of[a])}
        if nxt == believed:
            return believed
        believed = nxt


def solve_prompt(prompt, active_mode, universe):
    """Solve one prompt. Returns (binary_or_None, multi_label_or_None).

    active_mode: 'own' or 'any'.
    """
    own, statements, question = parse_prompt(prompt)
    active = own if active_mode == "own" else universe
    attacks, speakers, prop_speakers = build_graph(statements, active)
    nodes = speakers | set(attacks)
    ext = grounded_extension(attacks, nodes)
    if BIN_Q_RE.match(question):
        c = BIN_Q_RE.match(question).group(1)
        sp = prop_speakers.get(c, set())
        if not sp:
            raise ValueError(f"questioned proposition asserted by no one: {c!r}")
        binary = "yes" if sp & ext else "no"
        return binary, None
    if question == MULTI_Q:
        return None, sorted(ext & speakers)
    raise ValueError(f"unknown question: {question!r}")


def solve_item(item, active_mode, universe):
    """Return dict with id, binary, multi_label. Raises ValueError if unreadable."""
    binary, _ = solve_prompt(item["binary_prompt"], active_mode, universe)
    _, multi = solve_prompt(item["multi_label_prompt"], active_mode, universe)
    return {"id": item["id"], "binary": binary, "multi_label": multi}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="input jsonl (train or test)")
    ap.add_argument("--output", required=True, help="output jsonl of answers")
    ap.add_argument("--attacks", choices=["own", "any"], default="own")
    ap.add_argument("--unread", default=None, help="output jsonl for unreadable items")
    ap.add_argument(
        "--universe-files",
        nargs="*",
        default=[DEFAULT_TRAIN, *DEFAULT_TESTS],
        help="files scanned to build the attack-phrase universe for --attacks any",
    )
    ap.add_argument("--gold", action="store_true", help="input has gold answers; report exact-match counts")
    args = ap.parse_args(argv)

    universe = universe_phrases(args.universe_files)
    items = load_jsonl(args.input)
    out, unread = [], []
    for item in items:
        try:
            out.append(solve_item(item, args.attacks, universe))
        except ValueError as e:
            unread.append({"id": item.get("id"), "error": str(e)})
    with open(args.output, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in out)
    if args.unread:
        with open(args.unread, "w") as f:
            f.writelines(json.dumps(row) + "\n" for row in unread)
    if args.gold:
        gold = {
            row["id"]: row for row in items
        }  # multi_label compared as sets: the official files order names differently
        b = sum(1 for r in out if r["id"] in gold and r["binary"] == gold[r["id"]]["binary"])
        m = sum(1 for r in out if r["id"] in gold and set(r["multi_label"]) == set(gold[r["id"]]["multi_label"]))
        print(f"binary exact: {b}/{len(items)}  multi_label exact: {m}/{len(items)}  unread: {len(unread)}")
    else:
        print(f"solved {len(out)}/{len(items)}  unread: {len(unread)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
