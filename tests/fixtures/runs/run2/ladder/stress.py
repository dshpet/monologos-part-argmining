"""stress — six generated stress families for the run-2 reader (order, wrap, denial, groups, names, scale).

Every row is genx-format (v3.py eval reads it). Names come from genx's pools (and the few word-names
listed below), statement frames from genx's pools plus the family's own construction frames; the gold is
computed by refsolve.recompute from the row's statements/edges, and every gold name is checked to appear
verbatim in both prompts.

    order   the same puzzle with statement lines, roster lists, committee lists and "both X and Y" permuted
    wrap    the same puzzle hard-wrapped (width 30-120), line breaks forced before word-names and modals
    denial  minimal pairs: an attack frame and its denial/defence twin (deny, possessive, passive, quoted
            question, "it is false that", double negation)
    groups  committees: group nouns sharing a prefix ('committee' / 'committee panel'), prefix-sharing
            first names, capitalised group nouns, negated and nested membership, members defined after use
    names   title+surname variants, undeclared nicknames (separate), declared aliases (joined), near-twins,
            one-letter homoglyphs (answer keeps the text spelling), names that are common words
    scale   10-30 witnesses, long chains, dense graphs

    uv run --no-sync python .../ladder/stress.py build OUTDIR      # every family, level and seed
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import genx  # noqa: E402
import refsolve  # noqa: E402

FAMILIES = ("order", "wrap", "denial", "groups", "names", "scale")
LEVELS = (1, 2, 3)
SEEDS = (101, 202, 303)
PER_SEED = 40  # rows per family, level and seed -> 120 per level, 360 per family

# words that are names or modals; a wrap forces a line break before each
BREAK_WORDS = {"may", "much", "great", "will", "grace", "mark"}
WORD_NAMES_EXTRA = ["Will", "Mark"]  # with genx.WORD_NAMES' May and Grace
GROUPS = ["committee", "panel", "board", "council", "jury", "tribunal"]
# P without a leading "not" (the negated frames prefix "not")
PLAIN_P = [p for p in genx.RULE_PHRASES if not p.startswith("not ")]

# denial family: form -> (attack frame, defence frame); {A} speaker, {B} target, {P} rule phrase
DENIAL_FORMS = {
    "deny": ("{A} says that {B} is {P}.", "{A} denies that {B} is {P}."),
    "passive": ("It was stated by {A} that {B} is {P}.", "It was denied by {A} that {B} is {P}."),
    "possessive": ("According to {A}'s testimony, {B} is {P}.", "{A}'s testimony is that {B} is not {P}."),
    "quoted-question": ('{A} said: "{B} is {P}."', '{A} asked: "Is {B} {P}?"'),
    "false": ("{A} says that it is true that {B} is {P}.", "{A} says that it is false that {B} is {P}."),
    "double-neg": ("{A} says that it is not true that {B} is not {P}.",
                   "{A} says that it is not true that {B} is {P}."),
    "deny-neg": ("{A} denies that {B} is not {P}.", "{A} denies that {B} is {P}."),
}
DENIAL_LEVEL_FORMS = {1: ["deny", "passive"],
                      2: ["deny", "passive", "possessive", "quoted-question", "false"],
                      3: list(DENIAL_FORMS)}


# ---------------------------------------------------------------- assembly
def frame(rng: random.Random, level: int, spk: str, core: str) -> str:
    """A speech frame from genx's pools; harder levels draw more of them."""
    if level == 1:
        return f"Witness {spk} {rng.choice(['says that', 'stated that'])} {core}."
    if rng.random() < 0.7:
        return f"{spk} {rng.choice(genx.SPEECH)} {core}."
    return f"According to {spk}, {core}."


def stmt(spk: str, label: str, targets: list[str], text: str, rel: str, **kw) -> dict:
    return {"speaker": spk, "label": label, "targets": list(targets), "text": text, "rel": rel, **kw}


def assemble(rng: random.Random, pid: str, family: str, level: int, seed: int, statements: list[dict],
             ps: list[str], claim: str, claimers: list[str], *, roster: list[str] | None = None,
             head_lines: list[str] | None = None, aliases: dict | None = None, shuffle: bool = True,
             extra: dict | None = None) -> dict:
    """A genx-format row from rendered statements; gold by refsolve.recompute."""
    lines = [s["text"] for s in statements if s.get("text") and not s.get("inline")]
    if shuffle:
        rng.shuffle(lines)
    P_join = " or ".join(ps)
    rule = rng.choice(genx.RULES).replace("{P}", P_join)
    head = genx.PREAMBLE.format(RULE=rule + " ")
    if roster:
        head += rng.choice(genx.ROSTER_FRAMES).replace("{LIST}", ", ".join(roster[:-1]) + " and " + roster[-1])
        head += "\n\n"
    if head_lines:
        head += "\n".join(head_lines) + "\n\n"
    facts = "\n".join(lines)
    bq = genx.BIN_Q[0].replace("{C}", claim)
    mq = rng.choice(genx.MULTI_Q)
    row = {
        "id": pid, "binary_prompt": head + facts + "\n\n" + bq + "\n" + genx.END_BIN,
        "multi_label_prompt": head + facts + "\n\n" + mq + "\n" + genx.END_MULTI,
        "statements": statements, "claimers": sorted(set(claimers)), "attack_words": ps, "attack_word": ps[0],
        "claim": claim, "about": None, "witnesses": roster, "aliases": aliases or {},
        "facts_span": {"binary": [len(head), len(head) + len(facts)], "multi": [len(head), len(head) + len(facts)]},
        "rule_rendered": rule, "rule_join": P_join, "generator": "stress", "family": family,
        "level": level, "seed": seed, "reading_ambiguous": [],
    }
    row.update(extra or {})
    return finish(row)


def edges_of(statements: list[dict]) -> list[list[str]]:
    out = set()
    for s in statements:
        if not s.get("label") or s["label"] == "IGNORED" or not s.get("targets"):
            continue
        for spk in [s["speaker"]] + list(s.get("co_speakers", [])):
            for t in s["targets"]:
                out.add((spk, t, s["label"]))
    return [list(e) for e in sorted(out)]


def finish(row: dict) -> dict:
    """Edges from statements, gold_speakers, gold by refsolve; checks gold-in-text."""
    row["edges"] = edges_of(row["statements"])
    row["gold_speakers"] = sorted({s["speaker"] for s in row["statements"] if s.get("speaker")})
    g = refsolve.recompute(row)
    row["gold"] = g
    row["binary"], row["multi_label"] = g["LIT"]["binary"], g["LIT"]["multi_label"]
    row["tier"] = f"S{row['level']}"
    problems = gold_text_problems(row)
    if problems:
        raise AssertionError(f"{row['id']}: {problems}")
    ok = refsolve.check(row)
    if ok is not True:
        raise AssertionError(f"{row['id']}: refsolve {ok}")
    return row


def gold_text_problems(row: dict) -> list[str]:
    bad = []
    for nm in set(row["gold"]["LIT"]["multi_label"]) | set(row["gold"]["R1"]["multi_label"]) | set(row["gold_speakers"]):
        for key in ("binary_prompt", "multi_label_prompt"):
            pat = r"\s+".join(re.escape(w) for w in nm.split(" "))  # a wrap may break inside a name
            if not re.search(rf"(?<![\w]){pat}(?![\w])", row[key]):
                bad.append(f"{nm!r} not in {key}")
    return bad


def fill_graph(rng: random.Random, n: int, kind: str, p: float = 0.0) -> list[tuple[int, int]]:
    if kind == "dense":
        return [(a, b) for a in range(n) for b in range(n) if a != b and rng.random() < p]
    return genx.make_graph(rng, n, kind)


def claim_of(rng: random.Random, level: int, names: list[str]) -> tuple[str, str, dict]:
    claim = rng.choice(genx.CLAIMS)
    spk = rng.choice(names)
    return claim, spk, stmt(spk, "OTHER", [], frame(rng, level, spk, claim), "claim")


def filler(rng: random.Random, level: int, spk: str, others: list[str]) -> dict:
    t = rng.choice(others)
    return stmt(spk, "OTHER", [t], frame(rng, level, spk, f"{t} {rng.choice(genx.NEUTRALS)}"), "neutral")


def basic_statements(rng: random.Random, level: int, names: list[str], edges: list[tuple[int, int]],
                     mix: dict[str, float]) -> list[dict]:
    """Every node speaks: its out-edges rendered as attack/word/neg/support, or a neutral filler."""
    P = rng.choice(PLAIN_P)
    W = rng.choice(genx.OTHER_WORDS)
    out, by = [], {}
    for a, b in edges:
        by.setdefault(a, []).append(b)
    rels, wts = list(mix), list(mix.values())
    for i, nm in enumerate(names):
        if not by.get(i):
            out.append(filler(rng, level, nm, [x for x in names if x != nm]))
            continue
        for j in by[i]:
            r = rng.choices(rels, wts)[0]
            t = names[j]
            if r == "attack":
                out.append(stmt(nm, "PRED", [t], frame(rng, level, nm, f"{t} is {P}"), "attack"))
            elif r == "word":
                out.append(stmt(nm, "WORD", [t], frame(rng, level, nm, f"{t} is {W}"), "word"))
            elif r == "neg":
                out.append(stmt(nm, "NEG", [t], frame(rng, level, nm, f"{t} is not {P}"), "neg"))
            else:
                out.append(stmt(nm, "SUPPORT", [t], frame(rng, level, nm, f"{t} is {rng.choice(genx.SUPPORTS)}"),
                                "support"))
    return out, P


# ---------------------------------------------------------------- families
def gen_denial(seed: int, level: int, k: int) -> list[dict]:
    """Minimal pairs: twin a/b differ in the polarity of ONE statement (same form, same people)."""
    rng = random.Random(f"denial|{seed}|{level}|{k}")
    n = rng.randint(*{1: (4, 7), 2: (7, 12), 3: (12, 18)}[level])
    names = rng.sample(genx.ASCII_NAMES, n)
    edges = fill_graph(rng, n, rng.choice(["chain", "tree", "fan", "dense"]), p=2.0 / n)
    P = rng.choice(PLAIN_P)
    plan = []  # (speaker idx, target idx, form, attack?)
    for a, b in edges:
        plan.append((a, b, rng.choice(DENIAL_LEVEL_FORMS[level]), rng.random() < 0.5))
    if not plan:
        plan.append((0, 1, rng.choice(DENIAL_LEVEL_FORMS[level]), True))
    flip = rng.randrange(len(plan))
    claim, cl, cst = claim_of(rng, level, names)
    order_seed = rng.random()
    rows = []
    for twin in ("a", "b"):
        r2 = random.Random(f"{order_seed}|{twin}")
        sts = []
        spoke = set()
        for i, (a, b, form, atk) in enumerate(plan):
            if i == flip and twin == "b":
                atk = not atk
            txt = DENIAL_FORMS[form][0 if atk else 1].format(A=names[a], B=names[b], P=P)
            sts.append(stmt(names[a], "PRED" if atk else "NEG", [names[b]], txt, "attack" if atk else "deny",
                            form=form))
            spoke.add(a)
        for i, nm in enumerate(names):
            if i not in spoke:
                sts.append(filler(random.Random(f"{seed}|{level}|{k}|f{i}"), level, nm,
                                  [x for x in names if x != nm]))
        sts.append(dict(cst))
        rows.append(assemble(random.Random(f"{seed}|{level}|{k}|order"), f"st-denial-L{level}-{seed}-{k}{twin}",
                             "denial", level, seed, sts, [P], claim, [cl],
                             extra={"pair_id": f"st-denial-L{level}-{seed}-{k}", "flip_form": plan[flip][2]}))
    return rows


PREFIX_PEOPLE = [(a, b) for a in genx.ASCII_NAMES for b in genx.ASCII_NAMES if a != b and b.startswith(a)]


def group_people(rng: random.Random, n: int) -> list[str]:
    """Plain pool names, with the pool's prefix-sharing first names (one a prefix of another) mixed in."""
    out: list[str] = []
    for a, b in PREFIX_PEOPLE:
        if rng.random() < 0.6:
            out += [a, b]
    while len(out) < n:
        x = rng.choice(genx.ASCII_NAMES)
        if x not in out:
            out.append(x)
    rng.shuffle(out)
    return out


def _list(xs: list[str]) -> str:
    return ", ".join(xs[:-1]) + " and " + xs[-1] if len(xs) > 1 else xs[0]


def gen_groups(seed: int, level: int, k: int) -> dict:
    """Committees. Group nouns share a prefix ('committee' / 'committee panel'), may be capitalised;
    membership is defined in several frames, negated ('X is not a member of', 'It is false that the G
    consists of ...'), nested (a group inside a group), and may follow its use. Every member also
    speaks individually; the group's statement is an attack by each member (genx 'collective')."""
    rng = random.Random(f"groups|{seed}|{level}|{k}")
    n = rng.randint(*{1: (6, 9), 2: (8, 12), 3: (10, 14)}[level])
    names = group_people(rng, n)
    n = len(names)
    edges = fill_graph(rng, n, rng.choice(["chain", "tree", "fan"]))
    sts, P = basic_statements(rng, level, names, edges, {"attack": 0.6, "word": 0.2, "neg": 0.2})
    g1, h = rng.sample(GROUPS, 2)
    cap = level >= 2 and rng.random() < 0.6
    nouns = [g1] if level == 1 else [g1, f"{g1} {h}"]  # shared prefix from level 2

    def gref(g: str, start: bool = False) -> str:
        w = " ".join(x.capitalize() for x in g.split()) if cap else g
        return ("The " if start else "the ") + w

    def define(g: str, mem: list[str], nested: str | None = None) -> str:
        items = mem + ([gref(nested)] if nested else [])
        forms = [f"{gref(g, True)} consists of {_list(items)}."]
        if level >= 2 and not nested:
            forms += [f"{_list(items)} form {gref(g)}.", f"The members of {gref(g)} are {_list(items)}."]
        return rng.choice(forms)

    members: dict[str, list[str]] = {}
    defs: list[str] = []
    free = list(names)
    rng.shuffle(free)
    for g in nouns:
        m = [free.pop() for _ in range(rng.randint(2, 3))]
        members[g] = m
        defs.append(define(g, m))
    if level == 3:  # nested: an outer group holds a person and one of the groups
        outer = rng.choice([x for x in GROUPS if x not in (g1, h)])
        inner = rng.choice(nouns)
        m = [free.pop()]
        members[outer] = m + members[inner]
        defs.append(define(outer, m, nested=inner))
    neg: list[str] = []
    if level >= 2:
        g = rng.choice(list(members))
        d = rng.choice([x for x in names if x not in members[g]])
        neg.append(f"{d} is not a member of {gref(g)}.")
        if level == 3:
            g = rng.choice(list(members))
            wrong = [x for x in names if x not in members[g]]
            neg.append(f"It is false that {gref(g)} consists of {_list(rng.sample(wrong, 2))}.")
    speaking = rng.choice(list(members))
    mem = members[speaking]
    t = rng.choice([x for x in names if x not in mem])
    sts.append(stmt(mem[0], "PRED", [t], f"{gref(speaking, True)} says that {t} is {P}.", "attack",
                    co_speakers=mem[1:], group=speaking))
    block = defs + neg
    rng.shuffle(block)
    after = level >= 2 and rng.random() < 0.5
    head_lines = [] if after else block
    if after:  # members defined after use: the definitions close the facts block
        for i, line in enumerate(block):
            sts.append({"speaker": None, "label": None, "targets": [], "text": line, "rel": "membership",
                        "order_last": i})
    claim, cl, cst = claim_of(rng, level, names)
    sts.append(cst)
    return assemble_ordered(rng, f"st-groups-L{level}-{seed}-{k}", "groups", level, seed, sts, [P], claim, [cl],
                            head_lines=head_lines,
                            extra={"groups": members, "capitalised": cap, "defined_after": after,
                                   "group_nouns": sorted(members)})


def assemble_ordered(rng, pid, family, level, seed, sts, ps, claim, claimers, **kw) -> dict:
    """assemble() with the statements shuffled except 'order_last' lines, which close the facts block."""
    body = [s for s in sts if "order_last" not in s]
    last = sorted([s for s in sts if "order_last" in s], key=lambda s: s["order_last"])
    rng.shuffle(body)
    return assemble(rng, pid, family, level, seed, body + last, ps, claim, claimers, shuffle=False, **kw)


def gen_names(seed: int, level: int, k: int) -> dict:
    rng = random.Random(f"names|{seed}|{level}|{k}")
    kinds = {1: ["word", "near"], 2: ["title", "nick", "word", "near"], 3: ["alias", "homoglyph", "title", "nick"]}
    kind = kinds[level]
    names: list[str] = []
    aliases: dict[str, list[str]] = {}
    used_alias_pairs = rng.sample(genx.ALIAS_PAIRS, 3)

    def push(x: str) -> None:
        if x not in names:
            names.append(x)

    if "word" in kind:
        for x in rng.sample(genx.WORD_NAMES + WORD_NAMES_EXTRA, 2):
            push(x)
    if "near" in kind:
        for a, b in rng.sample(genx.NEAR_PAIRS, 2 if level == 1 else 1):
            push(a)
            push(b)
    if "title" in kind:  # same surname, different titles: different people
        ln = rng.choice(genx.LAST_NAMES)
        for tt in rng.sample(genx.TITLES, 2):
            push(f"{tt} {ln}")
    if "nick" in kind:  # undeclared nickname: two people
        a, b = used_alias_pairs[0]
        push(a)
        push(b)
    if "homoglyph" in kind:
        a, b = rng.choice(genx.HOMOGLYPHS)
        push(a)
        push(b)
    if "alias" in kind:  # declared alias joins the forms: "Robert 'Bob' Smith"
        a, b = used_alias_pairs[1]
        ln = rng.choice(genx.LAST_NAMES)
        canon = f"{a} '{b}' {ln}"
        push(canon)
        aliases[canon] = [a, b, f"{a} {ln}", f"{b} {ln}"]
    n = rng.randint(*{1: (6, 9), 2: (8, 12), 3: (9, 14)}[level])
    while len(names) < n:
        x = rng.choice(genx.ASCII_NAMES)
        if x.casefold() not in {y.casefold() for y in names} and not any(
                x in v for v in aliases.values()):
            push(x)
    rng.shuffle(names)
    edges = fill_graph(rng, len(names), rng.choice(["chain", "tree", "fan", "dense"]), p=1.5 / len(names))
    sts, P = basic_statements(rng, level, names, edges, {"attack": 0.7, "word": 0.15, "neg": 0.15})
    if aliases:  # alias mentions: the first mention of the canonical form stays full, later ones vary
        canon = next(iter(aliases))
        seen = False
        for s in sts:
            if canon in s["text"]:
                if seen:
                    s["text"] = s["text"].replace(canon, rng.choice(aliases[canon]))
                seen = True
    claim, cl, cst = claim_of(rng, level, names)
    sts.append(cst)
    # the canonical alias form must appear verbatim: put its first full mention at the top
    rng.shuffle(sts)
    if aliases:
        canon = next(iter(aliases))
        i = next(i for i, s in enumerate(sts) if canon in s["text"])
        sts.insert(0, sts.pop(i))
    return assemble(rng, f"st-names-L{level}-{seed}-{k}", "names", level, seed, sts, [P], claim, [cl],
                    aliases=aliases, shuffle=False, extra={"name_kinds": kind})


def gen_scale(seed: int, level: int, k: int) -> dict:
    rng = random.Random(f"scale|{seed}|{level}|{k}")
    n = rng.randint(*{1: (10, 15), 2: (15, 22), 3: (22, 30)}[level])
    pool = list(genx.ASCII_NAMES)
    names = rng.sample(pool, n)
    shape = rng.choice({1: ["chain", "tree"], 2: ["chain", "dense", "cycle-chain"], 3: ["chain", "dense", "dense"]}[level])
    p = {1: 0.08, 2: 0.12, 3: 0.18}[level]
    edges = fill_graph(rng, n, shape, p=p)
    if shape == "chain":  # long chain: a random order of the names
        perm = list(range(n))
        rng.shuffle(perm)
        edges = [(perm[i], perm[i + 1]) for i in range(n - 1)]
    mix = {1: {"attack": 1.0}, 2: {"attack": 0.7, "word": 0.15, "neg": 0.15},
           3: {"attack": 0.6, "word": 0.15, "neg": 0.15, "support": 0.1}}[level]
    sts, P = basic_statements(rng, level, names, edges, mix)
    claim, cl, cst = claim_of(rng, level, names)
    sts.append(cst)
    return assemble(rng, f"st-scale-L{level}-{seed}-{k}", "scale", level, seed, sts, [P], claim, [cl],
                    extra={"shape": shape, "n_witnesses": n, "n_edges": len(edges)})


# ---------------------------------------------------------------- transforms of genx rows
ORDER_SPECS = {1: {"D08": "mild", "D03": "extreme", "D04": "mild", "D10": "mild"},
               2: {"D08": "hard", "D03": "extreme", "D04": "hard", "wild": "collective"}}


def _relist(text: str, items: list[str], perm: list[str], sep_last: str = " and ") -> str:
    old = ", ".join(items[:-1]) + sep_last + items[-1]
    new = ", ".join(perm[:-1]) + sep_last + perm[-1]
    return text.replace(old, new) if len(items) > 1 else text


def permute(row: dict, rng: random.Random, tag: str) -> dict:
    """Same puzzle: statement lines, roster list, committee list and 'both X and Y' targets permuted."""
    r = json.loads(json.dumps(row))
    r["id"] = f"{row['id']}-{tag}"
    r["base_id"] = row["id"]
    both = re.compile(r"\bboth (.+?) and (.+?) are ")
    swap = rng.random() < 0.5

    def tx(text: str) -> str:
        return both.sub(lambda m: f"both {m.group(2)} and {m.group(1)} are ", text) if swap else text

    lists = []
    if row.get("witnesses"):
        lists.append(list(row["witnesses"]))
    m = re.search(r"The committee consists of (.+?) and ([^.]+)\.", row["multi_label_prompt"])
    if m:
        lists.append(m.group(1).split(", ") + [m.group(2)])
    perms = [rng.sample(x, len(x)) for x in lists]
    for key, sk in (("binary_prompt", "binary"), ("multi_label_prompt", "multi")):
        s0, s1 = row["facts_span"][sk]
        head, facts, tail = row[key][:s0], row[key][s0:s1], row[key][s1:]
        lines = facts.split("\n")
        keep = [i for i, ln in enumerate(lines) if ln.strip() and not ln.startswith("Rule:")]
        body = [lines[i] for i in keep]
        rng.shuffle(body)
        for i, ln in zip(keep, body):
            lines[i] = ln
        new = head + "\n".join(lines) + tail
        for items, perm in zip(lists, perms):
            new = _relist(new, items, perm)
        r[key] = tx(new)
    r["statements"] = [{**s, "text": tx(s.get("text", ""))} for s in row["statements"]]
    r["permuted"] = {"lists": len(lists), "both_swapped": swap}
    return r


def alias_roster_base(seed: int, k: int) -> dict:
    """Level 3 (the n3 review's witness-list class): the roster introduces a declared-alias person
    ("William 'Bill' Sloane", always written in full) and, separately, a person called by the nickname
    alone ("Bill"); a bare mention of the nickname is that separate person."""
    rng = random.Random(f"order-alias|{seed}|{k}")
    a, b = rng.choice(genx.ALIAS_PAIRS)
    canon = f"{a} '{b}' {rng.choice(genx.LAST_NAMES)}"
    names = [canon, b]
    while len(names) < rng.randint(5, 9):
        x = rng.choice(genx.ASCII_NAMES)
        if x not in names and x not in (a, b):
            names.append(x)
    rng.shuffle(names)
    edges = fill_graph(rng, len(names), rng.choice(["chain", "tree", "fan"]))
    j = names.index(b)
    edges.append((rng.choice([i for i in range(len(names)) if i != j]), j))  # the nickname person is targeted
    sts, P = basic_statements(rng, 2, names, sorted(set(edges)), {"attack": 0.7, "word": 0.15, "neg": 0.15})
    claim, cl, cst = claim_of(rng, 2, names)
    sts.append(cst)
    roster = list(names)
    rng.shuffle(roster)
    return assemble(rng, f"st-order-L3-{seed}-{k}", "order", 3, seed, sts, [P], claim, [cl], roster=roster,
                    extra={"alias_pair": [canon, b]})


def gen_order(seed: int, level: int, k: int) -> list[dict]:
    if level == 3:
        base = alias_roster_base(seed, k)
    else:
        base = genx.build_puzzle(ORDER_SPECS[level], random.Random(f"order|{seed}|{level}|{k}"),
                                 f"st-order-L{level}-{seed}-{k}")
    rows = [base] + [permute(base, random.Random(f"perm|{seed}|{level}|{k}|{v}"), f"p{v}") for v in range(1, 4)]
    out = []
    for r in rows:
        r.update({"family": "order", "level": level, "seed": seed, "generator": "stress",
                  "base_id": r.get("base_id", base["id"])})
        out.append(finish(r))
    return out


WRAP_SPECS = {1: {"D04": "mild"}, 2: {"D04": "hard", "D05": "mild"}, 3: {"D04": "hard", "D05": "hard", "D02": "hard"}}
WRAP_WIDTH = {1: (80, 120), 2: (50, 80), 3: (30, 50)}


def rename_row(row: dict, mapping: dict) -> dict:
    """metamorph's renamed transform with a given mapping (longest names first)."""
    import metamorph
    mapping = dict(sorted(mapping.items(), key=lambda kv: -len(kv[0])))
    r = json.loads(json.dumps(row))
    for key, sk in (("binary_prompt", "binary"), ("multi_label_prompt", "multi")):
        s0, s1 = row["facts_span"][sk]
        r[key] = metamorph._rename(row[key], mapping)
        r["facts_span"][sk] = [len(metamorph._rename(row[key][:s0], mapping)),
                               len(metamorph._rename(row[key][:s1], mapping))]
    m = lambda x: mapping.get(x, x)  # noqa: E731
    r["statements"] = [{**s, "speaker": m(s.get("speaker")), "co_speakers": [m(c) for c in s.get("co_speakers", [])],
                        "targets": [m(t) for t in s.get("targets", [])],
                        "text": metamorph._rename(s.get("text", ""), mapping)} for s in row["statements"]]
    r["claimers"] = [m(c) for c in row["claimers"]]
    if r.get("witnesses"):
        r["witnesses"] = [m(x) for x in r["witnesses"]]
    if r.get("about"):
        r["about"] = m(r["about"])
    return r


def wrap_text(text: str, width: int, join: bool) -> str:
    """Hard wrap at width; a break is forced before every BREAK_WORDS word. join=True wraps the whole
    block as one paragraph (statements run across lines)."""
    paras = [" ".join(ln for ln in text.split("\n") if ln.strip())] if join else text.split("\n")
    out = []
    for para in paras:
        cur = ""
        for w in para.split(" "):
            if not w:
                continue
            forced = re.sub(r"\W", "", w).casefold() in BREAK_WORDS
            if cur and (forced or len(cur) + 1 + len(w) > width):
                out.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}" if cur else w
        out.append(cur)
    return "\n".join(out)


def gen_wrap(seed: int, level: int, k: int) -> dict:
    rng = random.Random(f"wrap|{seed}|{level}|{k}")
    base = genx.build_puzzle(WRAP_SPECS[level], random.Random(f"wrapbase|{seed}|{level}|{k}"),
                             f"st-wrap-L{level}-{seed}-{k}")
    people = sorted(base["gold_speakers"])
    words = [x for x in genx.WORD_NAMES + WORD_NAMES_EXTRA if x.casefold() in BREAK_WORDS]
    words = [w for w in words if w not in people]
    alone = [x for x in people if not any(x != y and re.search(rf"(?<!\w){re.escape(x)}(?!\w)", y) for y in people)]
    pick = rng.sample(alone, min(len(words), len(alone), max(1, len(people) // 3)))
    mapping = dict(zip(pick, rng.sample(words, len(pick))))
    row = rename_row(base, mapping)
    width = rng.randint(*WRAP_WIDTH[level])
    join = level == 3 or (level == 2 and rng.random() < 0.5)
    for key, sk in (("binary_prompt", "binary"), ("multi_label_prompt", "multi")):
        s0, s1 = row["facts_span"][sk]
        f = wrap_text(row[key][s0:s1], width, join)
        row[key] = row[key][:s0] + f + row[key][s1:]
        row["facts_span"][sk] = [s0, s0 + len(f)]
    row.update({"family": "wrap", "level": level, "seed": seed, "generator": "stress", "wrap_width": width,
                "wrap_join": join, "word_names": sorted(mapping.values())})
    return finish(row)


# ---------------------------------------------------------------- build
GEN = {"order": gen_order, "wrap": gen_wrap, "denial": gen_denial, "groups": gen_groups, "names": gen_names,
       "scale": gen_scale}
UNIT = {"order": 4, "denial": 2}  # rows per generator call


def gen_family(family: str, level: int, seed: int, count: int = PER_SEED) -> list[dict]:
    rows: list[dict] = []
    k = 0
    while len(rows) < count:
        out = GEN[family](seed, level, k)
        rows += out if isinstance(out, list) else [out]
        k += 1
    return rows[:count] if family not in UNIT else rows


def build(out: Path) -> dict:
    man = {}
    for fam in FAMILIES:
        for lvl in LEVELS:
            rows = [r for s in SEEDS for r in gen_family(fam, lvl, s)]
            p = out / fam / f"{fam}-L{lvl}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
            man[str(p.relative_to(out))] = len(rows)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    return man


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "build":
        man = build(Path(sys.argv[2]))
        print(json.dumps({"sets": len(man), "rows": sum(man.values())}))
        return
    raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
