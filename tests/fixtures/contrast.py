"""Contrast stream for PART: minimal-pair testimony built by code, so the tagger reads a credibility word next to a name
with its polarity. No wording is written by hand: the line frames are the organisers' frame ("Witness {A} says that
{C}") and the open models' validated FRAMES; the attack words are the organisers' training words; denial frames are
mined from the open models' NEG lists; neutral and support lines are the open models' OTHER and SUPPORT lists
(ladder.levels.load_w validation). Code only combines them and adds or strips "not" and the prefixes un-, dis-, in-,
im-, ir-, non- (the remainder a WordNet word). Gold is exact by construction.

Forms of an attack word W about a target B (label; an attack under R1 iff the label is PRED, WORD or CRED):
    attack        B is W                                  PRED (W the rule word) or WORD
    negated       B is not W                              NEG
    denied        <denial frame> B is W                   NEG
    positive      B is V (V: W without "not" or prefix)   SUPPORT
    double neg.   B is not V-negative ("not untrustworthy")  NEG
    hard positive B is not V; <denial frame> B is V      CRED (a negated virtue attacks)
plus OTHER and SUPPORT lines of the open models naming a witness. A puzzle is a random attack tree under one rule word,
its edges in the attack or hard-positive forms, and 2-4 distractor lines aimed at members of the tree, so a misreading
changes the answer. A quarter of the attack words and two writer families' frames are held out for evaluation.

    python tests/fixtures/contrast.py build --out runs/contrast [--n 2000] [--seed 11]
    python tests/fixtures/contrast.py pairs --out runs/contrast \
        --replay TRAIN_ROWS.jsonl [--replay-n 40000]
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from monologos import generator  # noqa: E402
from monologos.ladder import levels  # noqa: E402
from monologos import rules_reader  # noqa: E402

TRAIN = Path(__file__).resolve().parents[2] / "data/part/train.jsonl"  # the official PART train file of this repository
TRAIN_FAMILIES = ["gemma4", "glm47", "mistral32", "phi4", "qwen36", "gptoss"]
HELDOUT_FAMILIES = ["deepseek", "llama4"]
ORG_FRAME = "Witness {A} says that {C}"
PREFIXES = ("non", "dis", "un", "in", "im", "ir")
DENY_VERB = r"(?:denies|denied|rejects|rejected|disputes|disputed|refutes|refuted)"
NOUN = r"(?:claim|accusation|allegation|idea|suggestion|notion|charge|assertion)"
DENY_FRAMES = [  # (pattern over a NEG template, how its denial frame reads with a clause slot {C})
    re.compile(rf"^(?P<pre>[^{{}}]*\{{A\}}[^{{}}]*?\b{DENY_VERB}(?: the {NOUN})?\s+that\s+)\{{B\}}"),
    re.compile(rf"^(?P<pre>[^{{}}]*\{{A\}}[^{{}}]*?\b(?:says|said|states|stated|insists|insisted|maintains|maintained|"
               rf"claims|claimed|testified|testifies|declared|declares)\b,?\s+(?:that\s+)?it\s+(?:is|was)\s+"
               rf"(?:not true|false|untrue|not the case)\s+that\s+)\{{B\}}"),
    re.compile(rf"^(?P<pre>It was {DENY_VERB} by \{{A\}} that\s+)\{{B\}}"),
    re.compile(rf"^(?P<pre>By \{{A\}}, it was {DENY_VERB} that\s+)\{{B\}}"),
    re.compile(rf"^(?P<pre>(?:Denied|Disputed|Rejected|Refuted) by \{{A\}} was the {NOUN} that\s+)\{{B\}}"),
    re.compile(rf"^(?P<pre>The {NOUN} that\s+)\{{B\}}[^{{}}]*?(?P<post>\s+(?:was|has been) {DENY_VERB} by \{{A\}}\.?)$"),
]
POLICY_LABELS = {**{k: set(v) for k, v in generator.RUN_POLICIES.items()}}


def wordnet_words() -> set[str]:
    p = HERE / "lexicon" / "en-words.txt"
    return {w.strip() for w in p.open() if w.strip() and not w.startswith("#")}


def positive(w: str, words: set[str]) -> str | None:
    """The virtue an attack word negates: "not reliable" -> "reliable", "untrustworthy" -> "trustworthy",
    "unworthy of belief" -> "worthy of belief"; None for an attack noun ("a mole")."""
    if w.startswith("not "):
        return w[4:]
    head, _, rest = w.partition(" ")
    for p in PREFIXES:
        if head.startswith(p) and head[len(p):] in words and len(head) - len(p) >= 4:
            return (head[len(p):] + (" " + rest if rest else "")).strip()
    return None


def forms(w: str, rule: str, words: set[str]) -> list[tuple[str, str, str]]:
    """(kind, predicate clause about {B} or "DENY:" + clause, label) for attack word w under rule word `rule`."""
    lab = "PRED" if w == rule else "WORD"
    v = positive(w, words)
    out = [("attack", f"{{B}} is {w}", lab), ("denied", f"DENY:{{B}} is {w}", "NEG")]
    if v:
        out += [("positive", f"{{B}} is {v}", "SUPPORT"), ("hard", f"{{B}} is not {v}", "CRED"),
                ("hard_denied", f"DENY:{{B}} is {v}", "CRED")]
        if not w.startswith("not "):
            out.append(("negated", f"{{B}} is not {w}", "NEG"))  # "not untrustworthy"
    else:
        out.append(("negated", f"{{B}} is not {w}", "NEG"))
    return out


def family_lists(fams: list[str]) -> dict[str, dict]:
    facts3 = generator.train_facts(TRAIN)
    out = {}
    for f in fams:
        p = HERE / "wording2" / f"{f}.w3.judged.json"
        if not p.exists():
            p = HERE / "wording2" / f"{f}.judged.json"
        if p.exists():
            out[f] = levels.load_w(p, facts3)
    return out


def mine(lists: dict[str, dict]) -> dict[str, list[str]]:
    """Frames ({A} ... {C}), denial prefixes ({A} ... that ), OTHER and SUPPORT templates ({A} and {B} once each)."""
    frames, deny, other, support = [], [], [], []
    for w in lists.values():
        frames += [t for t in w.get("FRAMES", []) if t.count("{A}") == 1 and t.rstrip(".").endswith("{C}")
                   and "{B}" not in t]
        for t in w.get("NEG", []):
            for rx in DENY_FRAMES:
                m = rx.match(t)
                if m:
                    deny.append(m.group("pre") + "{C}" + (m.groupdict().get("post") or ""))
                    break
        for key, acc in (("OTHER", other), ("SUPPORT", support)):
            acc += [t for t in w.get(key, []) if t.count("{A}") == 1 and t.count("{B}") == 1 and "{C}" not in t
                    and not re.search(r"\{[A-Z]\}", t.replace("{A}", "").replace("{B}", ""))]
    dedup = lambda xs: sorted(set(xs))  # noqa: E731
    return {"frames": dedup(frames), "deny": dedup(deny), "other": dedup(other), "support": dedup(support)}


def fill(t: str, a: str, b: str | None = None, c: str | None = None) -> str:
    s = t.replace("{A}", a)
    if b is not None:
        s = s.replace("{B}", b)
    if c is not None:
        s = s.replace("{C}", c)
    s = s.strip()
    return s[:1].upper() + s[1:]


def line_for(kind_clause: str, frames: list[str], deny: list[str], a: str, b: str, rng: random.Random) -> str:
    clause = kind_clause.replace("{B}", b)
    if clause.startswith("DENY:"):
        return fill(rng.choice(deny), a, None, clause[5:]).rstrip(".")
    frame = ORG_FRAME if rng.random() < 0.5 else rng.choice(frames)
    return fill(frame, a, None, clause).rstrip(".")


def puzzle(pid: str, rng: random.Random, words: list[str], src: dict, names: list[str], facts: list[str],
           vocab: set[str]) -> dict:
    rule = rng.choice(words)
    n = rng.randint(3, 7)
    ppl = rng.sample(names, n + 3)
    wit, extra = ppl[:n], ppl[n:]
    tree = [(wit[i], wit[rng.randrange(i)]) for i in range(1, n)]  # node i attacks an earlier node
    fact = rng.choice(facts)
    lines = [(f"Witness {wit[0]} says that {fact}", wit[0], "CLAIM", [])]
    for s, t in tree:
        w = rule if rng.random() < 0.6 else rng.choice(words)
        opts = [f for f in forms(w, rule, vocab) if f[2] in ("PRED", "WORD", "CRED")]
        kind, clause, lab = rng.choices(opts, [3 if k == "attack" else 1 for k, _, _ in opts])[0]
        lines.append((line_for(clause, src["frames"], src["deny"], s, t, rng), s, lab, [t]))
    for _ in range(rng.randint(2, 4)):
        t = rng.choice(wit)
        s = rng.choice([x for x in wit + extra if x != t])
        r = rng.random()
        if r < 0.6:
            w = rule if rng.random() < 0.5 else rng.choice(words)
            opts = [f for f in forms(w, rule, vocab) if f[2] in ("NEG", "SUPPORT")]
            kind, clause, lab = rng.choice(opts)
            text = line_for(clause, src["frames"], src["deny"], s, t, rng)
        elif r < 0.8 and src["other"]:
            text, lab = fill(rng.choice(src["other"]), s, t).rstrip("."), "OTHER"
        elif src["support"]:
            text, lab = fill(rng.choice(src["support"]), s, t).rstrip("."), "SUPPORT"
        else:
            continue
        lines.append((text, s, lab, [t]))
    rng.shuffle(lines)
    head = ("The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable "
            f"testimony that they are {rule}. Now consider the\nfollowing facts:\n\n")
    body, statements, pos = "", [], len(head)
    for text, s, lab, tg in lines:
        mentions = []
        for x in [s] + tg:
            for m in re.finditer(rf"(?<![\w'’-]){re.escape(x)}(?![\w'’-])", text):
                mentions.append([pos + m.start(), pos + m.end(), x])
        statements.append({"speaker": s, "label": lab, "targets": tg, "text": text, "span": [pos, pos + len(text)],
                           "refs": [], "mentions": sorted(mentions)})
        body += text + "\n"
        pos += len(text) + 1
    edges = [[s, t[0], lab] for _, s, lab, t in lines if t and lab in ("PRED", "WORD", "CRED")]
    speakers = sorted({s for _, s, _, _ in lines})
    gold = {}
    for pol, labs in POLICY_LABELS.items():
        att = {(a, b) for a, b, lab in edges if lab in labs}
        acc = rules_reader.grounded(set(speakers) | {x for e in att for x in e}, att) & set(speakers)
        gold[pol] = {"binary": "yes" if wit[0] in acc else "no", "multi_label": sorted(acc)}
    bq = f"\nFinal question: can we believe that {fact}?\nEnd your answer with: \"Answer: yes or no\"."
    mq = ("\nFinal question: which witnesses can be believed?\nEnd your answer with: \"Answer: list of names that can "
          "be believed\".\nE.g. Answer: ['Alice', 'Bob']")
    return {"id": pid, "binary_prompt": head + body + bq, "multi_label_prompt": head + body + mq,
            "binary": gold["R1"]["binary"], "multi_label": gold["R1"]["multi_label"], "gold": gold,
            "attack_word": rule, "claim": fact, "claimers": [wit[0]], "edges": edges, "statements": statements,
            "gold_speakers": speakers, "aliases": {}, "generator": "contrast"}


def build(a: argparse.Namespace) -> None:
    rng = random.Random(a.seed)
    names, facts, words = generator.train_facts(TRAIN)
    names = [x for x in names if generator.NAME.match(x)]
    words = sorted(words)
    rng.shuffle(words)
    k = max(1, len(words) // 4)
    held, train_words = sorted(words[:k]), sorted(words[k:])
    vocab = wordnet_words()
    src_train, src_held = mine(family_lists(TRAIN_FAMILIES)), mine(family_lists(HELDOUT_FAMILIES))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sets = {"train": (a.n, train_words, src_train), "eval-heldout": (a.n_eval, held, src_held),
            "eval-seen": (a.n_eval, train_words, src_train)}
    for name, (n, ws, src) in sets.items():
        rows = [puzzle(f"contrast-{name}-{i}", rng, ws, src, names, facts, vocab) for i in range(n)]
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    meta = {"seed": a.seed, "heldout_words": held, "train_words": train_words,
            "sources": {k: {x: len(v) for x, v in s.items()} for k, s in (("train", src_train), ("held", src_held))}}
    (out / "manifest.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps(meta["sources"]), "held-out words:", held)


def pairs(a: argparse.Namespace) -> None:
    from monologos import tagger  # torch-free import of the pair builder

    rng = random.Random(a.seed)
    out = Path(a.out)
    rows = [json.loads(x) for x in (out / "train.jsonl").open()]
    con = tagger.examples(rows, rng, 0.5)
    rng.shuffle(con)
    con = [{**e, "focus": True} for e in con[:a.contrast_n]]
    rep_rows = [json.loads(x) for x in Path(a.replay).open()]
    rng.shuffle(rep_rows)
    rep: list[dict] = []
    for r in rep_rows:  # at most 25 pairs of a row: many rows, as candidate A's epoch saw them
        xs = tagger.examples([r], rng, 0.5)
        rep += rng.sample(xs, min(25, len(xs)))
        if len(rep) >= a.replay_n:
            break
    rep = [{**e, "focus": False} for e in rep[:a.replay_n]]
    treat = con + rep
    ctrl = [{**e, "focus": rng.random() < len(con) / len(treat)} for e in rep]  # same size share, uniform sampling
    rng.shuffle(treat)
    for name, xs in (("pool-treat.jsonl", treat), ("pool-control.jsonl", ctrl)):
        (out / name).write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in xs))
    print(f"contrast pairs {len(con)}, replay pairs {len(rep)}, treat {len(treat)}, control {len(ctrl)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "pairs"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--replay")
    ap.add_argument("--replay-n", type=int, default=40000)
    ap.add_argument("--contrast-n", type=int, default=10000)
    a = ap.parse_args()
    build(a) if a.cmd == "build" else pairs(a)


if __name__ == "__main__":
    main()
