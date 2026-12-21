"""Does a rendered puzzle row realise the covering value its specification asked for? Read from the row alone.

`realised(row, factor, value)` returns True or False when the value leaves a trace in the row (graph, statements,
names, layout, metadata the text shows), and None when this module has no check for it (its coverage is unmeasured).
Every value of covering.FACTORS has a check. The checks read the prompt text and the records it supports (statement
spans, mentions, references, labelled edges); wordings are recognised by ladder.levels's constants (rule headers, questions,
answer instructions, hand templates), never by the specification the row was asked for.
`report` prints, per factor value, how many rows asked for it and how many show it; a coverage claim counts only
realised rows.

    python -m monologos.ladder.realised report runs/ladder/factor-*.jsonl runs/ladder/combined-*.jsonl
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from monologos import paths
from monologos.ladder import (
    covering,
    rowcheck,
)

SIZE = {
    "5-15": (5, 15),
    "16-50": (16, 50),
    "51-100": (51, 100),
    "101-300": (101, 300),
    "301-1000": (301, 1000),
    "1001-5000": (1001, 5000),
}
TITLES = ("Dr.", "Mr.", "Mrs.", "Ms.", "Professor", "Officer", "Detective", "Judge", "Sergeant", "Inspector", "Agent")


def persons(r: dict) -> set[str]:
    return {x for e in r["edges"] for x in e[:2]} | rowcheck.speakers_of(r)


def longest_path(edges: set[tuple[str, str]]) -> int:
    succ: dict[str, list[str]] = defaultdict(list)
    indeg: Counter = Counter()
    nodes = {x for e in edges for x in e}
    for a, b in edges:
        succ[a].append(b)
        indeg[b] += 1
    order, todo = [], [x for x in nodes if not indeg[x]]
    while todo:
        x = todo.pop()
        order.append(x)
        for y in succ[x]:
            indeg[y] -= 1
            if not indeg[y]:
                todo.append(y)
    if len(order) < len(nodes):
        return -1  # cyclic
    best: dict[str, int] = {}
    for x in reversed(order):
        best[x] = 1 + max((best[y] for y in succ[x]), default=0)
    return max(best.values(), default=0) - 1


def dense_component(att: set[tuple[str, str]], min_nodes: int = 6, ratio: float = 1.5) -> bool:
    """Some weakly connected component of at least min_nodes nodes has at least ratio arcs per node."""
    import networkx as nx

    g = nx.DiGraph([(a, b) for a, b in att if a != b])
    return any(
        len(c) >= min_nodes and g.subgraph(c).number_of_edges() >= ratio * len(c)
        for c in nx.weakly_connected_components(g)
    )


def cycle_kinds(att: set[tuple[str, str]]) -> set[str]:
    """Which cycle values a graph shows: an even or odd simple cycle (length 2 or more), and a tail (a node on no
    cycle that attacks a node on one)."""
    import networkx as nx

    g = nx.DiGraph([(a, b) for a, b in att if a != b])
    out: set[str] = set()
    on: set[str] = set()
    for c in nx.simple_cycles(g, length_bound=12):
        out.add("cycle_even" if len(c) % 2 == 0 else "cycle_odd")
        on |= set(c)
    if any(a not in on and b in on for a, b in att if a != b):
        out.add("cycle_with_tail")
    return out


def components(att: set[tuple[str, str]]) -> list[set[str]]:
    """The weakly connected components of an attack graph (nodes in some edge)."""
    adj: dict[str, set[str]] = defaultdict(set)
    for a, b in att:
        adj[a].add(b)
        adj[b].add(a)
    seen: set[str] = set()
    out = []
    for x in adj:
        if x in seen:
            continue
        c, todo = {x}, [x]
        while todo:
            for y in adj[todo.pop()] - c:
                c.add(y)
                todo.append(y)
        seen |= c
        out.append(c)
    return out


def shape_of(att: set[tuple[str, str]], v: str) -> bool:
    """Shapes of the attack graph. diamond: a attacks b and c, and both attack d. The others are properties of one
    acyclic component: star_of_chains (every node attacks at most one, and exactly one node, attacking no one, is
    attacked by two or more), tree (every node attacks at most one, and a node that itself attacks someone is attacked
    by two or more), dag_sparse (no tree even without directions: edges >= nodes, and fewer than 1.5 edges per node),
    mixed (two or more independent undirected cycles: edges >= nodes + 1)."""
    if v == "diamond":
        succ: dict[str, set[str]] = defaultdict(set)
        for a, b in att:
            if a != b:
                succ[a].add(b)
        return any(
            succ.get(b, set()) & succ.get(c, set()) - {a} for a in succ for b, c in itertools.combinations(succ[a], 2)
        )
    for c in components(att):
        e = {(a, b) for a, b in att if a in c}
        if longest_path(e) < 0:
            continue  # cyclic
        indeg = Counter(b for _, b in e)
        outdeg = Counter(a for a, _ in e)
        in_tree = all(k <= 1 for k in outdeg.values())
        hubs = [x for x, k in indeg.items() if k >= 2]
        if v == "star_of_chains" and in_tree and len(hubs) == 1 and not outdeg[hubs[0]]:
            return True
        if v == "tree" and in_tree and any(k >= 2 and outdeg[x] for x, k in indeg.items()):
            return True
        if v == "dag_sparse" and len(c) <= len(e) < 1.5 * len(c):
            return True
        if v == "mixed" and len(e) >= len(c) + 1:
            return True
    return False


def depths(r: dict, att: set[tuple[str, str]], about: bool = False) -> dict[str, int]:
    """Each person's distance from a claimer (and, with `about`, from the witness a named question asks about)
    against the attack edges."""
    d = {c: 0 for c in r["claimers"] + ([r["about"]] if about and r.get("about") else [])}
    todo = list(d)
    while todo:
        y = todo.pop(0)
        for a, b in att:
            if b == y and a not in d:
                d[a] = d[y] + 1
                todo.append(a)
    return d


def order_keys(r: dict, att: set[tuple[str, str]]) -> list[float]:
    """The statements' distances from the claim in text order (inf: no attack path to a claimer); a "the latter"
    sentence continues the group of its antecedent and is left out."""
    d = depths(r, att)
    st = sorted((s for s in r["statements"] if s.get("form") != "latter"), key=lambda s: s["span"][0])
    return [d.get(s["speaker"], float("inf")) for s in st]


def monotone(keys: list[float], up: bool) -> bool:
    """Sorted by distance (up: claim first) with at least two distinct finite distances."""
    pairs = list(itertools.pairwise(keys))
    ok = all(a <= b for a, b in pairs) if up else all(a >= b for a, b in pairs)
    return ok and len({k for k in keys if k != float("inf")}) >= 2


def relevant(r: dict, att: set[tuple[str, str]]) -> set[str]:
    """The claimers (and the witness a named question asks about), and everyone with an attack path to them."""
    return set(depths(r, att, about=True))


def testifiers(r: dict) -> set[str]:
    return rowcheck.speakers_of(r)


def name_forms(r: dict) -> set[str]:
    return set(persons(r)) | set(r.get("silent", [])) | {f for fs in r.get("aliases", {}).values() for f in fs}


def facts_end(r: dict) -> int:
    """Where the facts block ends in the multi-label prompt: before the question (or, with the rule after the
    testimony, before the rule)."""
    from monologos.ladder import levels

    text = r["multi_label_prompt"]
    end = len(text) if r.get("q_first") else text.rfind("\n\n")
    if text.startswith(levels.RULE_AFTER_HEAD):
        end = text.rfind("\n\n", 0, end)
    return end


LAYOUT_TOKEN = re.compile(r'^\s*(?:\d+\.|\(\d+\)|\[\d+\]|Statement \d+:|[-*|\[\]]|\{"statement": "|"\},?)\s*')


def loose_lines(r: dict) -> list[str]:
    """The pieces of the facts block outside every statement span that hold at least two words and no name form of a
    person: filler lines (roster, nickname and role lines name someone; layout markers hold no two words)."""
    text = r["multi_label_prompt"]
    spans = sorted(s["span"] for s in r["statements"])
    if not spans:
        return []
    cuts = [r["head_len"]] + [x for sp in spans for x in sp] + [facts_end(r)]
    forms = sorted(name_forms(r), key=len, reverse=True)
    out = []
    for a, b in zip(cuts[::2], cuts[1::2], strict=True):
        for piece in re.split(r"\n|(?<=[.;!?])\s+", text[a:b]):
            p = piece.strip()
            while m := LAYOUT_TOKEN.match(p):
                p = p[m.end() :]
            if len(re.findall(r"[^\W\d_]{2,}", p)) < 2:
                continue
            if any(f in p and re.search(rf"(?<!\w){re.escape(f)}(?!\w)", p) for f in forms):
                continue
            out.append(p)
    return out


def head_rule(r: dict) -> tuple[str, str] | None:
    """(header kind, rule) when the prompt opens with a rule in one of ladder.levels's headers: "training" (the organisers'
    header) or "wrapped" (another structural header around the rule)."""
    from monologos.ladder import levels

    text = r["multi_label_prompt"]
    for k, h in enumerate([*levels.HEADERS, levels.HAND_HEAD]):
        pre, post = h.split("{rule}")
        if text.startswith(pre):
            j = text.find(post, len(pre))
            rule = text[len(pre) : j]
            if j > len(pre) and "\n\n" not in rule:
                return ("training" if k == 0 else "wrapped"), rule
    return None


def rule_region(r: dict) -> str:
    """The prompt outside the facts block (where the rule stands)."""
    text = r["multi_label_prompt"]
    spans = [s["span"] for s in r["statements"]]
    lo = min((a for a, _ in spans), default=len(text))
    hi = max((b for _, b in spans), default=0)
    return text[:lo] + "\n" + text[hi:]


def question_lines(r: dict) -> dict[str, tuple[str, str]]:
    """{"binary"|"multi": (question line, answer instruction)}: the answer instruction is one of ladder.levels's, on its own
    lines, and the question is the line before it."""
    from monologos.ladder import levels

    out = {}
    given = r.get("answers") or ["", ""]  # the open models' answer instructions the row used (ladder.levels)
    for key, answers in (
        ("binary", [levels.ANSWER_B, *levels.HAND_ANSWER_B, given[0]]),
        ("multi", [levels.ANSWER_M, *levels.HAND_ANSWER_M, given[1]]),
    ):
        answers = [a for a in answers if a]
        p = r[f"{key}_prompt" if key == "binary" else "multi_label_prompt"]
        for a in answers:
            i = p.rfind("\n" + a)
            j = i + 1 + len(a)
            if i >= 0 and (j == len(p) or p.startswith("\n\n", j)):
                out[key] = (p[:i].rsplit("\n", 1)[-1], a)
                break
    return out


def is_typo(w: str, vocab: set[str]) -> bool:
    """w (not a word) is one of ladder.levels.typo's edits of a word in vocab: two inner letters swapped, an inner letter
    dropped or doubled (the first letter is never touched)."""
    lw = w.lower()
    if lw in vocab or len(lw) < 3:
        return False
    n = len(lw)
    for i in range(1, n - 1):  # swap back
        if lw[:i] + lw[i + 1] + lw[i] + lw[i + 2 :] in vocab:
            return True
    for i in range(1, n):  # a dropped letter put back
        for c in "abcdefghijklmnopqrstuvwxyz":
            x = lw[:i] + c + lw[i:]
            if len(x) >= 4 and x in vocab:
                return True
    return any(lw[i] == lw[i + 1] and lw[:i] + lw[i + 1 :] in vocab for i in range(1, n - 2))  # a doubled letter


def name_typo(surf: str, x: str) -> bool:
    """The surface form is ladder.levels.typo's edit of the one-word name x."""
    return surf != x and surf.isalpha() and x.isalpha() and is_typo(surf, {x.lower()})


_CACHE: dict = {}


def train_facts() -> tuple[list[str], list[str], list[str]] | None:
    """The organisers' training names, claims and attack words (run from the repository root), or None."""
    from monologos import generator
    from monologos.ladder import levels

    if "train" not in _CACHE:
        _CACHE["train"] = generator.train_facts(levels.TRAIN) if Path(levels.TRAIN).exists() else None
    return _CACHE["train"]


def first_names() -> set[str]:
    """Known first names: NLTK's names corpus and the open models' NAMES lists (data/wording)."""
    if "first" not in _CACHE:
        from monologos.ladder import levels

        out = {
            x.strip()
            for g in ("male", "female")
            if (levels.NAMES_DIR / f"{g}.txt").exists()
            for x in (levels.NAMES_DIR / f"{g}.txt").open(encoding="utf-8")
            if x.strip() and not x.startswith("#")
        }
        for p in paths.WORDING.glob("*.json"):
            out |= {x for x in json.loads(p.read_text(encoding="utf-8")).get("NAMES", []) if isinstance(x, str)}
        _CACHE["first"] = out
    return _CACHE["first"]


def vocab() -> set[str]:
    """Words a clean statement can hold: the English word lists, every wording list, and ladder.levels's hand templates."""
    if "vocab" not in _CACHE:
        from monologos import stress
        from monologos.ladder import levels

        words = {
            x.strip().lower()
            for p in ("en-words.txt", "en-common.txt")
            if (paths.LEXICON / p).exists()
            for x in (paths.LEXICON / p).open(encoding="utf-8")
        }
        texts = [p.read_text(encoding="utf-8") for p in paths.WORDING.glob("*.json")]
        texts += [
            json.dumps([v for k, v in vars(m).items() if k.isupper() and not k.startswith("_")], default=str)
            for m in (levels, stress)
        ]  # public constants only: a cache such as ladder.levels._VERDICTS has tuple keys
        words |= {w.lower() for t in texts for w in re.findall(r"[A-Za-z]+", t)}
        _CACHE["vocab"] = words
    return _CACHE["vocab"]


def template_text(r: dict, s: dict) -> str:
    """A statement's text with its name mentions and references blanked out, and the claim (and its variants), which
    keep the organisers' spacing, replaced by one blank."""
    text = r["multi_label_prompt"]
    a, b = s["span"]
    t = list(text[a:b])
    for x, y, *_ in s.get("mentions", []) + s.get("refs", []):
        t[x - a : y - a] = "\x00" * (y - x)
    out = "".join(t)
    for c in [r["claim"]] + [n["variant"] for n in r.get("nuance", [])]:
        out = out.replace(c, "\x00") if c else out
    return out


def statement_words(r: dict) -> list[str]:
    """The template words of the statements: whole ASCII words only (a word with a zero-width character or a homoglyph
    inside is the other noise class)."""
    return [
        w for s in r["statements"] for w in re.findall(r"(?<![\w\u200b])[A-Za-z]+(?![\w\u200b])", template_text(r, s))
    ]


def claim_frames(r: dict) -> list[str]:
    """The frames of the claim statements: the text with the speaker's mention as {A} and the stated claim (or its
    variant) as {C}, normalised (zero-width characters and homoglyphs undone, lower case, single spaces)."""
    text = r["multi_label_prompt"]
    claims = [r["claim"]] + [n["variant"] for n in r.get("nuance", []) if n.get("claimer")]
    out = []
    for s in r["statements"]:
        if s["label"] != "CLAIM" or s.get("form"):
            continue
        a, b = s["span"]
        t = text[a:b]
        m = next(((x - a, y - a) for x, y, who in s["mentions"] if who == s["speaker"]), None)
        c = max((t.rfind(cl), cl) for cl in claims)
        if m is None or c[0] < m[1]:
            continue
        out.append(clean(t[: m[0]] + "{A}" + t[m[1] : c[0]] + "{C}" + t[c[0] + len(c[1]) :]).strip().rstrip("."))
    return out


def osa(a: str, b: str) -> int:
    """Edit distance with adjacent transpositions (optimal string alignment)."""
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def clean(t: str) -> str:
    """Noise undone as far as it can be: zero-width characters dropped, homoglyphs mapped back, lower case, single
    spaces."""
    from monologos.ladder import levels

    back = {v: k for k, v in levels.HOMOGLYPH.items()}
    return re.sub(r"\s+", " ", "".join(back.get(c, c) for c in t.replace(levels.ZW, ""))).lower()


def witness_framed(text: str, s: dict) -> bool:
    """The statement opens with "Witness <speaker> says that" (each word up to one typo; case and spacing free)."""
    m = next(((x, y) for x, y, w in s.get("mentions", []) if w == s["speaker"]), None)
    if not s["speaker"] or m is None:
        return False
    w = clean(text[s["span"][0] : m[0]] + " {a} " + text[m[1] : m[1] + 24]).split()
    return witness_words(w)


def witness_words(w: list[str]) -> bool:
    """Words that open with "witness {a} says that", each up to one typo."""
    return (
        len(w) >= 4
        and w[1] == "{a}"
        and osa(w[0], "witness") <= 1
        and osa(w[2], "says") <= 1
        and osa(w[3], "that") <= 1
    )


def first_pos(s: dict, who: set[str]) -> int | None:
    pos = [x for x, _, w in s.get("mentions", []) + s.get("refs", []) if w in who]
    return min(pos) if pos else None


QUOTED = re.compile(r'"[^"]+"|“[^”]+”|(?<!\w)\'.+?\'(?!\w)')


def realised(r: dict, f: str, v: str) -> bool | None:
    """Whether row `r` shows value `v` of covering factor `f`: True or False from the row's text and records, None
    when no check reads that factor value."""
    st = r["statements"]
    forms = Counter(s.get("form") for s in st)
    labels = Counter(s["label"] for s in st)
    att = {(a, b) for a, b, lab in r["edges"] if lab in rowcheck.POLICIES["R3"]}
    names = set(persons(r)) | set(r.get("silent", []))
    text = r["multi_label_prompt"]
    if f == "shape":
        indeg = Counter(b for _, b in att)
        outdeg = Counter(a for a, _ in att)
        if v in ("cycle_even", "cycle_odd", "cycle_with_tail"):
            return v in cycle_kinds(att)
        return {
            "self_attack": any(a == b for a, b in att),
            "mutual_pair_in_dag": any((b, a) in att for a, b in att if a != b),
            "fan_in": any(k >= 2 for x, k in indeg.items() if x not in r["claimers"]),
            "fan_out": any(k >= 2 for k in outdeg.values()),
            "dag_dense": dense_component(att),
            "chain": not r.get("has_cycle") and all(k <= 1 for k in outdeg.values()),
        }.get(v, shape_of(att, v) if v in ("star_of_chains", "tree", "diamond", "dag_sparse", "mixed") else None)
    if f == "size":
        if v == "depth_500_chain":
            return longest_path(att) >= 499  # 500 witnesses in a row: 499 attacks
        lo, hi = SIZE[v]
        return lo <= len(names) <= hi
    if f == "targets_per_sentence":
        k = [len(s["targets"]) for s in st if s["label"] in rowcheck.POLICIES["R3"]]
        return {
            "1": bool(k),
            "2": 2 in k,
            "3-8": any(3 <= x <= 8 for x in k),
            "all_others": forms["all_others"] > 0,
        }.get(v)
    if f == "speakers_per_sentence":
        return {
            "one": True,
            "joint_testimony": any(s.get("co_speakers") for s in st),
            "speakerless": any(not s["speaker"] for s in st),
        }.get(v)
    if f == "testimonies_per_witness":
        per = Counter(s["speaker"] for s in st if s["speaker"])
        return {
            "one": True,
            "two_separate": any(k >= 2 for k in per.values()),
            "none_listed_in_roster": bool(r.get("silent")),
        }.get(v)
    if f == "claim":
        return {
            "verbatim": len(r["claimers"]) >= 1,
            "several_claimers": len(r["claimers"]) >= 2,
            "no_claimer": not r["claimers"],
            "paraphrase": any(n.get("claimer") for n in r.get("nuance", [])),
            "near_synonym": any(not x.get("claimer") for x in r.get("nuance", [])),
            "stronger_or_weaker": any(x.get("relation") in ("STRONGER", "WEAKER") for x in r.get("nuance", [])),
            "negated_claim_testimony": "claim_deny" in r.get("beyond", []),
            "two_world_claims": forms["second_claim"] > 0,
        }.get(v)
    if f in ("claim_commitment", "clarity"):  # the commitment line is there, its speaker believed, and its claim shown
        cm = r.get("commitment")
        if not cm:
            return v in ("none", "clear")
        line = [x for x in st if x.get("form") == "commitment" and x["speaker"] == cm["speaker"]]
        shown = bool(line) and (cm.get("variant") or r["claim"]).lower() in line[0]["text"].lower()
        ok = shown and all(cm.get("speaker_believed", {}).values())
        return ok and (cm["class"] == v if f == "claim_commitment" else cm["clarity"] == v)
    if f == "distractor":
        lab = {"weak_doubt": "WEAK", "support": "SUPPORT", "denial": "NEG", "other": "OTHER"}.get(v)
        if lab:
            return labels[lab] > 0
        form = {
            "hedge": "hedge",
            "retraction": "retract",
            "nested_report": "nested",
            "speakerless_denial": "nobody",
            "near_miss_attack_word": "novel",
        }.get(v)
        if form:
            return forms[form] > 0
        if v == "question_or_conditional":
            return forms["question"] + forms["cond"] > 0
        if v == "none":  # no vouching, doubting, denying or other non-attack testimony about a person, no struct form
            return not any(
                s["label"] in ("WEAK", "SUPPORT", "NEG", "OTHER") and s.get("form") not in NOT_DISTRACTOR for s in st
            )
        return None
    if f == "attack_vocab":
        lab = {
            "rule_word": "PRED",
            "other_training_word": "WORD",
            "sincerity": "SINC",
            "credibility": "CRED",
            "bias": "BIAS",
            "inconsistency": "INCONS",
            "competence": "COMP",
            "contradiction": "CONTRA",
        }.get(v)
        if lab:
            return labels[lab] > 0
        if v == "double_negation":
            return forms["dneg"] > 0
        if v == "unseen_character_idiom":
            from monologos.ladder import levels

            return any(i in text for i in levels.IDIOMS) or "IDIOMS" in r.get("model_wording", [])
        if v == "rule_word_negated_antonym":  # "B is anything but honest": the negation of an antonym of the rule word
            from monologos.ladder import levels

            neg = [t.split("{B} is ")[1].rstrip(".").lower() for t in levels.NEG_ANTONYM]
            return any(
                s["label"] in rowcheck.POLICIES["R3"] and any(x in s["text"].lower() for x in neg) for s in st
            ) or ("SINC_NEGV" in r.get("model_wording", []) and labels["SINC"] > 0)
        return None
    if f == "frame":
        if v == "witness_says_that":  # "Witness A says that ..." (allowing for noise)
            return any(witness_framed(text, s) for s in st)
        if v == "reported_speech_variants":  # a claim statement in another reporting frame than the organisers'
            return any(
                not witness_words(x.replace("{a}", " {a} ").split()) and not x.startswith("{a}:")
                for x in claim_frames(r)
            )
        if v == "passive_or_target_first":  # a target is named (or referred to) before the speaker
            return any(
                first_pos(s, set(s["targets"]) - {s["speaker"]}) is not None
                and first_pos(s, {s["speaker"]}) is not None
                and first_pos(s, set(s["targets"]) - {s["speaker"]}) < first_pos(s, {s["speaker"]})
                for s in st
                if s["speaker"] and s["targets"]
            )
        if v == "direct_quote":  # the testimony in quotation marks, the speaker outside them
            for s in st:
                if not s["speaker"]:
                    continue
                a = s["span"][0]
                for m in QUOTED.finditer(text, a, s["span"][1]):
                    inside = {w for x, _, w in s.get("mentions", []) + s.get("refs", []) if m.start() < x < m.end()}
                    who = [x for x, _, w in s.get("mentions", []) + s.get("refs", []) if w == s["speaker"]]
                    said = inside & set(s["targets"]) or (s["label"] == "CLAIM" and r["claim"] in m.group())
                    if said and s["speaker"] not in inside and any(not m.start() < x < m.end() for x in who):
                        return True
            return False
        if v == "cleft_or_possessive":  # "It was A who ...", "A's account": the speaker in a cleft or a possessive
            for s in st:
                for x, y, w in s.get("mentions", []) + s.get("refs", []):
                    if w != s["speaker"] or not w:
                        continue
                    poss = re.match(r"['’]s?\b", text[y : y + 2]) or text[x:y].lower() in ("his", "her", "their")
                    cleft = re.search(r"\bIt (?:was|is) $", text[max(0, x - 7) : x]) and re.match(
                        r" (?:who|that)\b", text[y:]
                    )
                    if poss or cleft:
                        return True
            return False
        return {
            "nested_quotes": forms["quote2"] + forms["quote3"] > 0,
            "two_sentences_one_testimony": forms["coref"] + forms["coref_lead"] > 0,
        }.get(v)
    if f == "reference":
        refw = [text[a:b] for s in st for a, b, _ in s.get("refs", [])]
        if v == "role_description":  # "A is the night guard." and a later sentence calls A by that role
            from monologos.ladder import levels

            roles = {x.lower() for x in levels.ROLES}
            model = "ROLES" in r.get("model_wording", [])  # an open model's role phrase, in its role line
            lines = re.split(r"\n", text)
            intro = {
                (x, fm.lower())
                for x, fs in r.get("aliases", {}).items()
                for fm in fs
                if (fm.lower() in roles and f"{x} is {fm.lower()}." in text)
                or (model and fm.startswith("the ") and any(x in ln and fm in ln.lower() for ln in lines))
            }
            return any((w, text[a:b].lower()) in intro for s in st for a, b, w in s["mentions"])
        return {
            "explicit_name": True,
            "pronoun": any(w.lower() in ("he", "she", "they") for w in refw),
            "same_witness": any(
                w.lower() == "the same witness"
                or ("COREF_SAME" in r.get("model_wording", []) and w.lower() not in rowcheck.REF_WORDS)
                for w in refw
            ),
            "the_latter_former": forms["latter"] > 0,
        }.get(v)
    if f == "names":
        n = [x for x in names if x]
        from monologos.ladder import levels

        hard = {w.lower() for w in levels.hard_words()} | {w.lower() for w in levels.WILD_NAMES}
        toks = [t for x in n for t in x.split() if t not in levels.TITLES]
        if v == "new_first_names":  # a first name that is no training name (nor a word, wild or very long name)
            tf = train_facts()
            if tf is None:
                return None
            other = set(tf[0]) | set(levels.TITLES) | set(levels.WORD_NAMES) | set(levels.WILD_NAMES)
            return any(x.split()[0] not in other and x.split()[0] in first_names() for x in n)
        if v == "word_names":
            return any(t in levels.WORD_NAMES for t in toks)
        if v == "nickname_introduced":  # "A is also known as K." with K one of A's forms
            model = "NICK" in r.get("model_wording", [])  # an open model's nickname line
            lines = text.split("\n")
            return any(
                f"{x} is also known as {k}." in text
                or (
                    model
                    and any(
                        x in ln and re.search(rf"(?<!\w){re.escape(k)}(?!\w)", ln) and ln.count(x) == 1
                        for ln in lines
                        if not any(s["span"][0] <= text.find(ln) < s["span"][1] for s in st)
                    )
                )
                for x, fs in r.get("aliases", {}).items()
                for k in fs[1:]
            )
        if v == "attack_words_as_names":
            tf = train_facts()
            words = (
                {w.lower() for w in levels.ATTACK_NAMES}
                | {w for w in (tf[2] if tf else []) if " " not in w}
                | {r["attack_word"].lower()}
            )
            return any(t.lower() in words for t in toks)
        return {
            "training_first_names": True,
            "titles": any(x.startswith(TITLES) for x in n),
            "full_names": any(len(x.split()) >= 2 for x in n),
            "diacritics_apostrophes": any(re.search(r"[À-ɏ'’]", x) for x in n),
            "aliases_of_one_person": bool(r.get("aliases")),
            "non_latin_script": any(re.search(r"[Ͱ-ϿЀ-ӿ一-鿿]", x) for x in n),
            "very_long_50_2400": any(len(x) >= 50 for x in n),
            "case_variants": any(
                f_ != x and f_.lower() == x.lower() for x, fs in r.get("aliases", {}).items() for f_ in fs
            ),
            "same_first_name_two_people": len({x.split()[0] for x in n}) < len(n),
            "names_with_digits_or_initials": any(re.search(r"\d|\b[A-Z]\.", x) for x in n),
            "offensive_or_trigger_words": any(t.lower().strip(".,") in hard for x in n for t in x.split()),
        }.get(v)
    if f == "layout":
        lay = {
            "lines_witness_says": "lines",
            "plain_lines": "lines",
            "numbered": "numbered",
            "prose_paragraph": "prose",
            "joined_clauses": "joined",
            "bulleted": "bullet",
            "markdown_sections": "md_bullets",
            "json": "json",
            "table": "table",
            "dialogue_transcript": "dialogue",
        }.get(v)
        if v == "plain_lines":  # one statement per line, no "A: ..." transcript, mostly without "Witness A says that"
            lines = all(text[a - 1] == "\n" for a, _ in (s["span"] for s in st))
            dialogue = any(text[y : y + 1] == ":" for s in st for x, y, w in s["mentions"][:1] if x == s["span"][0])
            spk = [s for s in st if s["speaker"]]
            return bool(spk) and lines and not dialogue and 2 * sum(witness_framed(text, s) for s in spk) < len(spk)
        if v == "roster_then_statements":
            return "witnesses" in r or bool(r.get("silent")) or bool(re.search(r"\n\n.*witnesses", text[:3000]))
        return (r.get("layout") == lay) if lay else None
    if f == "noise":
        from monologos.ladder import levels

        if v == "spacing_punctuation":  # doubled spaces or tabs, or ".." after a sentence (not after "Jr.")
            return any(re.search(r"\S(?: {2,}|\t)\S|[^.]\.\.$", template_text(r, s)) for s in st)
        if v == "case":  # a sentence starting in lower case, a sentence in capitals, or a name in another case
            return any(
                s["text"][:1].islower() or (s["text"].isupper() and len(s["text"].split()) >= 2) for s in st
            ) or any(text[a:b] != x and text[a:b] in (x.lower(), x.upper()) for s in st for a, b, x in s["mentions"])
        if v == "typos":
            voc = vocab() | {
                w.lower()
                for w in re.findall(
                    r"[A-Za-z]+", " ".join([r["claim"], r["attack_word"]] + [n["variant"] for n in r.get("nuance", [])])
                )
            }
            return any(is_typo(w, voc) for w in statement_words(r))
        if v == "zero_width_homoglyph":
            glyphs = "".join(levels.HOMOGLYPH.values())
            return any(
                levels.ZW in t or re.search(rf"[A-Za-z][{glyphs}]|[{glyphs}][A-Za-z]", t)
                for t in (template_text(r, s) for s in st)
            )
        if v == "typos_in_names":  # a name written with a typo (a nickname line declares its form: no typo)
            return any(
                name_typo(text[a:b], x) and f"{x} is also known as {text[a:b]}" not in text
                for s in st
                for a, b, x in s["mentions"]
            )
        return {"none": True, "broken_lines": any("\n" in s["text"] for s in st)}.get(v)
    if f == "irrelevant":
        if v == "chains_to_nonwitness":  # an attack chain apart from the claim, ending at someone who never testifies
            rel, spk = relevant(r, att), testifiers(r)
            for c in components(att):
                e = {(a, b) for a, b in att if a in c}
                if (
                    c & rel
                    or longest_path(e) < 0
                    or any(k > 1 for k in Counter(a for a, _ in e).values())
                    or any(k > 1 for k in Counter(b for _, b in e).values())
                ):
                    continue
                if any(x not in spk for x in c if x not in {a for a, _ in e}):
                    return True
            return False
        if v == "filler_lines":
            return bool(loose_lines(r))
        if v == "mostly_irrelevant":  # most testimony-givers have no attack path to a claimer
            spk = testifiers(r)
            return len(spk - relevant(r, att)) * 2 > len(spk)
        return {
            "none": True,
            "unrelated_statements": labels["UNREL"] > 0,
            "attacks_across_components": forms["cross_component"] > 0,
            "irrelevant_world_claims_like_the_claim": forms["second_claim"] + forms["near_claim"] > 0,
        }.get(v)
    if f == "order":
        keys = order_keys(r, att)
        if v == "chain_order":  # the claim first, then its attackers, theirs, ...
            return monotone(keys, True)
        if v == "reverse_chain_order":
            return monotone(keys, False)
        if v == "shuffled":
            return any(a < b for a, b in itertools.pairwise(keys)) and any(a > b for a, b in itertools.pairwise(keys))
        if v == "attack_before_target_introduced":  # an attack on someone who testifies only after it
            first: dict[str, int] = {}
            for s in st:
                for x in [s["speaker"], *s.get("co_speakers", [])]:
                    if x:
                        first[x] = min(first.get(x, s["span"][0]), s["span"][0])
            return any(
                s["label"] in rowcheck.POLICIES["R3"]
                and any(t != s["speaker"] and first.get(t, -1) > s["span"][0] for t in s["targets"])
                for s in st
            )
        return None
    if f == "question":
        from monologos import stress
        from monologos.ladder import levels

        q = question_lines(r)
        bq, mq = q.get("binary", ("", ""))[0], q.get("multi", ("", ""))[0]
        train_b, train_m = stress.BIN_Q[0].replace("{C}", r["claim"]), stress.MULTI_Q[0]
        about = [re.fullmatch(re.escape(t).replace(r"\{X\}", "(.+)"), bq) for t in levels.ABOUT_Q]
        if r.get("about") and "ABOUT_Q" in r.get("model_wording", []):  # an open model's question about one witness
            about.append(
                re.search(
                    "("
                    + "|".join(
                        re.escape(f)
                        for f in sorted({r["about"], *r.get("aliases", {}).get(r["about"], [])}, key=len, reverse=True)
                    )
                    + ")",
                    bq,
                )
            )
        hand = (
            bq in [t.replace("{C}", r["claim"]) for t in levels.HAND_BIN_Q] or mq in levels.HAND_MULTI_Q or any(about)
        )
        if v == "training":
            return bq == train_b and mq == train_m
        if v == "model_paraphrase":
            return bool(bq and mq) and not hand and r["claim"] in bq and (bq != train_b or mq != train_m)
        if v == "imperative":  # the multi-label question is an instruction, not a question
            return bool(mq) and "?" not in mq and mq.rstrip().endswith((".", "!"))
        if v == "question_about_named_witness":
            forms = {fm: x for x, fs in r.get("aliases", {}).items() for fm in fs} | {x: x for x in testifiers(r)}
            return any(m and forms.get(m.group(1)) in testifiers(r) for m in about)
        return {"question_before_testimony": bool(r.get("q_first"))}.get(v)
    if f == "answer_format":
        from monologos.ladder import levels

        q = question_lines(r)
        ab, am = q.get("binary", ("", ""))[1], q.get("multi", ("", ""))[1]
        mw = r.get("model_wording", [])
        return {
            "training": ab == levels.ANSWER_B and am == levels.ANSWER_M,
            "json": (ab == levels.HAND_ANSWER_B[0] and am == levels.HAND_ANSWER_M[0])
            or ("ANSWER_B_JSON" in mw and "ANSWER_M_JSON" in mw and "json" in ab.lower() and "json" in am.lower()),
            "one_word": ab == levels.HAND_ANSWER_B[1] or ("ANSWER_B_WORD" in mw and ab != levels.ANSWER_B),
            "comma_list": am == levels.HAND_ANSWER_M[1] or ("ANSWER_M_COMMA" in mw and am != levels.ANSWER_M),
        }.get(v)
    if f == "rule":
        from monologos import stress
        from monologos.ladder import levels

        hr = head_rule(r)
        P = r.get("attack_word") or ""
        if v == "training_preamble":
            return bool(P) and hr == ("training", stress.RULES[0].replace("{P}", P))
        if v == "model_paraphrase":  # the organisers' header around another rule that names the attack word
            return (
                bool(P and hr)
                and hr[0] == "training"
                and P in hr[1]
                and hr[1] != stress.RULES[0].replace("{P}", P)
                and levels.RULE_EXCEPTIONS not in hr[1]
            )
        if v == "header_wrapped":
            return bool(hr) and hr[0] == "wrapped"
        if v == "several_attack_words":  # "... they are P, Q or R": the rule lists more than one attack word
            return bool(P) and bool(re.search(re.escape(P) + r", [^,.;\n]{1,60}? or \S", rule_region(r)))
        if v == "rule_after_testimony":
            tail = text[max((s["span"][1] for s in st), default=0) :]
            return text.startswith(levels.RULE_AFTER_HEAD) and (
                (bool(P) and P in tail)
                or any(h in tail for h in levels.HAND_RULES)
                or ("RULES_NOWORD" in r.get("model_wording", []) and not P and len(tail.strip()) > 40)
            )
        if v == "rule_with_exceptions_listed":
            return levels.RULE_EXCEPTIONS in rule_region(r) or "RULE_EXCEPTIONS" in r.get("model_wording", [])
        return {"definition_without_attack_word": not r.get("attack_word")}.get(v)
    return None


NOT_DISTRACTOR = (
    "quote2",
    "quote3",
    "claim_deny",
    "claim_deny_self",
    "coref_hard_intro",
    "commitment",
    "commit_control",
    "commit_attack",
)  # other factors' forms


def spec_of(r: dict) -> dict:
    return r.get("gen4", {}).get("spec") or {}


SKIP = ("level", "lex_pred", "rule_word", "twin_word", "name_swap", "claim_text", "claim_control")


def report(rows: list[dict]) -> dict:
    """Per value: rows asking for it, rows showing it, rows where it is unchecked. Per pair (and triple) of values of
    different factors: asked (some row's spec has them all, all checkable) and shown (some such row shows them all)."""
    asked: Counter = Counter()
    shown: Counter = Counter()
    unk: Counter = Counter()
    pairs_asked: set = set()
    pairs_shown: set = set()
    tri_asked: set = set()
    tri_shown: set = set()
    for r in rows:
        got = {}
        off = covering.conflicted(spec_of(r))
        for f, v in spec_of(r).items():
            if f in SKIP or (f, v) in off:
                continue
            got[(f, v)] = realised(r, f, v)
            asked[(f, v)] += 1
            if got[(f, v)] is None:
                unk[(f, v)] += 1
            elif got[(f, v)]:
                shown[(f, v)] += 1
        ks = sorted(k for k, x in got.items() if x is not None)
        for i, a in enumerate(ks):
            for b in ks[i + 1 :]:
                pairs_asked.add((a, b))
                if got[a] and got[b]:
                    pairs_shown.add((a, b))
        for t in itertools.combinations(ks, 3):
            tri_asked.add(t)
            if all(got[k] for k in t):
                tri_shown.add(t)
    return {
        "asked": asked,
        "shown": shown,
        "unknown": unk,
        "pairs_asked": pairs_asked,
        "pairs_shown": pairs_shown,
        "triples_asked": tri_asked,
        "triples_shown": tri_shown,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["report"])
    ap.add_argument("files", nargs="+", type=Path)
    a = ap.parse_args()
    rows = [json.loads(x) for p in a.files for x in p.open(encoding="utf-8")]
    res = report(rows)
    checked = [k for k in res["asked"] if res["unknown"][k] < res["asked"][k]]
    print(
        f"{len(rows)} rows; {len(res['asked'])} values asked, {len(checked)} checkable; pairs of checkable values: "
        f"{len(res['pairs_shown'])} of {len(res['pairs_asked'])} shown together in some row; triples: "
        f"{len(res['triples_shown'])} of {len(res['triples_asked'])}"
    )
    print("| factor | value | asked | shown | unchecked |")
    print("|---|---|---|---|---|")
    for (f, v), n in sorted(res["asked"].items()):
        print(f"| {f} | {v} | {n} | {res['shown'][(f, v)]} | {res['unknown'][(f, v)]} |")


if __name__ == "__main__":
    main()
