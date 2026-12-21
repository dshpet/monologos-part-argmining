"""Run 2 parser round q: own evaluation families over the organisers' train items, gold recomputed by
construction (the graph the transform leaves intact), as runs/run2/train/metamorph.py does.

Families (150 sampled items each, seed 20271209):
  w-word-50/65/80  every fact line re-wrapped at word boundaries to at most that width (the organisers'
                   prose-wrap style: breaks at spaces, no hyphen, continuation lines keep the remainder)
  w-mixed          only lines longer than 60 columns wrapped (at 80), one blank line between statements
  t-titles         witness names renamed to titled multi-token names (Dr., Mr., Mrs., Ms., Prof., Officer,
                   Judge, Captain, Sir; two- and three-token names, dotted initials, hyphenated forms)
  n-words          witness names renamed to common-English-word, attack-word, pronoun-like and rule words
                   (Will, Hope, Faith, May, Truth, Honest, Liar, Said, Witness, ...)
  wt / wn / wtn    wrap-65 combined with titles / word names / both

Kept from lane train-x as one family each (measured from runs/run2/train/): meta.wrap-split.jsonl (W-mid),
meta.rename-title.jsonl (T), meta.rename-word.jsonl (N).
"""
import collections
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
DATA = ROOT / "data/part/train.jsonl"
OUT = Path(__file__).parent

LINE = re.compile(r"^Witness (.+?) says that (.+)$")
RULE = re.compile(r"they are\s*\n?(.+?)\.")
BODY = re.compile(r"(following facts:\n\n)(.*?)(\n\nFinal question: )(.*?)(\nEnd your answer with: )(.*?)\.?\s*$", re.S)

rows = [json.loads(l) for l in DATA.open()]
rng = random.Random(20271209)
SAMPLE = rng.sample(rows, 150)


def parse(p):
    m = BODY.search(p)
    head, body, q, tr = p[:m.start()], m.group(2), m.group(4), m.group(6)
    rule = RULE.search(head).group(1)
    lines = [LINE.match(ln).groups() for ln in body.split("\n")]
    return head, rule, lines, q, tr


def render(head, rule, lines, q, tr):
    body = "\n".join(f"Witness {s} says that {t}" for s, t in lines)
    return f"{head}following facts:\n\n{body}\n\nFinal question: {q}\nEnd your answer with: {tr}."


def grounded(nodes, edges):
    attackers = collections.defaultdict(list)
    for s, t in edges:
        attackers[t].append(s)
    memo = {}

    def inn(x, stack=()):
        if x in memo:
            return memo[x]
        if x in stack:
            return False
        v = not any(inn(a, stack + (x,)) for a in attackers.get(x, ()))
        memo[x] = v
        return v

    return {x for x in nodes if inn(x)}


def gold_of(rule, lines, q):
    edges, claims = set(), collections.defaultdict(list)
    speakers = set()
    for s, t in lines:
        speakers.add(s)
        m = re.match(r"^(.+?) is (.+)$", t)
        if m and m.group(2) == rule:
            edges.add((s, m.group(1)))
        else:
            claims[re.sub(r"\s+", " ", t).strip()].append(s)
    nodes = speakers | {t for s, t in edges}
    bel = grounded(nodes, edges)
    cm = re.match(r"(?:can we believe|is it credible) that (.+?)\?$", re.sub(r"\s+", " ", q).strip())
    if cm:
        cl = re.sub(r"\s+", " ", cm.group(1)).strip()
        b = "yes" if set(claims.get(cl, ())) & bel else "no"
    else:
        b = "yes"
    return b, sorted(bel & speakers)


# ---------------------------------------------------------------- wraps

def wrap_words(ln: str, width: int) -> list[str]:
    """The line re-wrapped at word boundaries to at most `width` columns (the organisers' prose wrap)."""
    if len(ln) <= width:
        return [ln]
    out, cur = [], ""
    for w in ln.split(" "):
        if cur and len(cur) + 1 + len(w) > width:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        out.append(cur)
    return out


def render_wrapped(head, rule, lines, q, tr, width, min_len=0, blanks=False):
    body = []
    for s, t in lines:
        ln = f"Witness {s} says that {t}"
        ws = wrap_words(ln, width) if len(ln) > min_len else [ln]
        body.append("\n".join(ws))
    join = "\n\n" if blanks else "\n"
    return f"{head}following facts:\n\n{join.join(body)}\n\nFinal question: {q}\nEnd your answer with: {tr}."


# ---------------------------------------------------------------- renames

TITLES = ["Dr.", "Mr.", "Mrs.", "Ms.", "Prof.", "Officer", "Judge", "Captain", "Sir"]
# one surname pool per name style: no core of one style is a word prefix of another's, and no one-word core is a
# word of a longer one (the people pass joins a one-word core into the longer name that contains it: name twins
# are a known class, not this family's subject)
SUR_T = ["Hale", "Bly", "Voss", "Fenn", "Moss", "Pike", "Quill", "Rune", "Wren", "Sorrell", "Beaumont", "Astrid",
         "Ives", "Kade", "Lorr", "Okafor", "Rex", "Dylan", "Marsh", "Novak"]
SUR_TL = ["Hart", "Lane", "Cross", "Vane", "Ford", "Birch", "Cole", "Dane", "Frost", "Grey", "Hollis", "Irving",
          "Jett", "Kent", "Lowe", "Merrill", "Nash", "Ogden", "Pryce", "Quin"]
SUR_IN = ["Rhodes", "Steele", "Tate", "Ulrich", "Vaughn", "Webb", "Xander", "York", "Abbott", "Banks", "Corbin",
          "Draper", "Ellis", "Fairfield", "Grant", "Huxley", "Innes", "Janson", "Keller", "Lombard"]
SUR_HY = ["Lawton", "Mercer", "Norwood", "Osborne", "Pemberton", "Radley", "Sinclair", "Thorne", "Underhill",
          "Vance", "Whitmore", "Yardley", "Zimmerman", "Archer", "Bolton", "Crane", "Dunmore", "Easton"]
SUR_F = ["Garrow", "Holloway", "Ingram", "Jarrett", "Lovelace", "Marlowe", "Nightingale", "Overton", "Prescott",
         "Rookwood", "Sable", "Thornton", "Winterbourne", "Yorke", "Ashcombe", "Bellamy", "Carmichael", "Delacroix"]
INITIALS = ["J. R.", "M. T.", "A. L.", "S. P.", "E. N.", "H. W.", "K. D.", "R. F.", "T. G.", "C. M."]
HYPH = ["Anne-Marie", "Jean-Luc", "Mary-Jane", "Karl-Otto", "Rosa-Lee", "John-Paul", "Anna-Lise",
        "Sara-Beth", "Mark-Tobias", "Lise-Britte"]
FIRSTS = ["Ada", "Ben", "Cleo", "Dana", "Eli", "Fiona", "Gus", "Hana", "Ivan", "Jada", "Kofi", "Lena", "Milo",
          "Nia", "Omar", "Pia", "Rena", "Sol", "Thea", "Wren"]


def _free(core: str, cores: set[str]) -> bool:
    """No other name of the puzzle has this core or a core it is the word prefix of; a one-word core is no word of a
    longer core and holds no longer core's one-word core (the people pass joins a one-word core into the single
    longer name that contains it: name twins are a known class, not this family's subject)."""
    w = core.split()
    for x in cores:
        xs = x.split()
        if w == xs:
            return False
        if len(w) > 1 and len(xs) > 1 and (xs[: len(w)] == w or w[: len(xs)] == xs):
            return False
        if len(w) == 1 and w[0] in xs:
            return False
        if len(xs) == 1 and xs[0] in w:
            return False
    return True


def title_name(i: int, used_cores: set[str]) -> str:
    """A titled / multi-token / initial / hyphenated name; the first free form of the name's style (two tokens with a
    title, three with a trailing letter, dotted initials, a title before a hyphenated first name, a hyphenated first
    name before a surname)."""
    style = i % 5
    t = TITLES[(i // 5) % len(TITLES)]
    ini = INITIALS[i % len(INITIALS)]
    for k in range(200):
        sur = SUR_T[(i // 5 + k) % len(SUR_T)]
        if style == 0:
            base = f"{TITLES[(i // 5 + k) % len(TITLES)]} {sur}"
        elif style == 1:
            base = f"{TITLES[(i // 5 + k) % len(TITLES)]} {SUR_TL[(i // 5 + k) % len(SUR_TL)]} {chr(65 + (i // 5) % 26)}"
        elif style == 2:
            base = f"{INITIALS[(i + k) % len(INITIALS)]} {SUR_IN[(i // 5 + k) % len(SUR_IN)]}"
        elif style == 3:
            base = (f"{TITLES[(i // 5 + k) % len(TITLES)]} {HYPH[(i + k) % len(HYPH)]}" if k < len(HYPH)
                    else f"{TITLES[(i // 5 + k) % len(TITLES)]} {SUR_HY[(i + k) % len(SUR_HY)]}")
        else:
            base = f"{FIRSTS[(i + k) % len(FIRSTS)]} {SUR_F[(i // 5 + k) % len(SUR_F)]}"
        toks = base.split()
        core = " ".join(toks[1:]) if toks[0] in TITLES else base
        if _free(core, used_cores):
            used_cores.add(core)
            return base
    raise RuntimeError(f"no free titled name: style {style} i {i} cores {sorted(used_cores)[:8]}")


WORDS = ["Will", "Hope", "Faith", "May", "Truth", "Honest", "Liar", "Said", "Witness", "Grace",
         "Joy", "Summer", "Amber", "Dawn", "Iris", "Jade", "Ruby", "River", "Sky", "Storm",
         "Sage", "Cedar", "Flint", "Chase", "Miles", "Justice", "Peace", "Patience", "Charity", "Verity",
         "Reliable", "Believable", "Testify", "Swore", "Denied", "Claim", "Reported", "Fraud", "Trust", "Doubt",
         "Autumn", "Berry", "Blaze", "Brook", "Clover", "Ember", "Gale", "Harbor", "Jasper", "Keel",
         "Lark", "Meadow", "North", "Opal", "Pilot", "Honor", "Mercy", "Bliss", "Haven", "Destiny",
         "Fortune", "Glory", "Gold", "Silver", "Star", "Moon", "Rain", "Snow", "Frost", "Holly",
         "Ivy", "Lily", "Rose", "Daisy", "Pearl", "Coral", "Crystal", "Hazel", "Olive", "Piper",
         "Sandy", "Rocky", "Cliff", "Forrest", "Hunter", "Mason", "Sawyer", "Fletcher", "Him", "Them",
         "Us", "Mine", "Yours"]


def word_name(i: int, used: set[str]) -> str:
    """A common-English-word, attack-word, verb-like, rule-word or pronoun-like name (110 words, no suffix: the
    organisers' puzzles have at most 78 persons)."""
    return WORDS[i % len(WORDS)]


def apply_rename(lines, mp):
    out = []
    for s, t in lines:
        m = re.match(r"^(.+?) is (.+)$", t)
        t2 = (mp.get(m.group(1), m.group(1)) + " is " + m.group(2)) if m else t
        out.append((mp.get(s, s), t2))
    return out


def variants(r):
    head, rule, lines, q, tr = parse(r["binary_prompt"])
    _, _, mlines, mq, mtr = parse(r["multi_label_prompt"])
    names = sorted({s for s, t in lines} | {m.group(1) for s, t in lines
                   for m in [re.match(r"^(.+?) is (.+)$", t)] if m and m.group(2) == rule})
    out = {}
    annos = {}

    def anno_of(rule2, blines):
        st, ed = [], []
        for s, t in blines:
            m = re.match(r"^(.+?) is (.+)$", t)
            if m and m.group(2) == rule2:
                st.append({"text": t, "speaker": s, "label": "PRED", "targets": [m.group(1)]})
                ed.append([s, m.group(1), "PRED"])
            else:
                st.append({"text": t, "speaker": s, "label": "OTHER", "targets": []})
        return st, ed

    def mk(name, rule2, blines, q2, mlines2, mq2, wrap=None, blanks=False):
        b, m = gold_of(rule2, blines, q2)
        bm, mm = gold_of(rule2, mlines2, mq2)
        if wrap is None:
            bp, mp = render(head, rule2, blines, q2, tr), render(head, rule2, mlines2, mq2, mtr)
        else:
            width, min_len = wrap
            bp = render_wrapped(head, rule2, blines, q2, tr, width, min_len, blanks)
            mp = render_wrapped(head, rule2, mlines2, mq2, mtr, width, min_len, blanks)
        out[name] = (bp, mp, b, m, bm, mm)
        st, ed = anno_of(rule2, blines)
        annos[name] = {"statements": st, "edges": ed,
                       "claimers": [x["speaker"] for x in st if x["label"] == "OTHER"],
                       "aliases": {x["speaker"]: [x["speaker"]] for x in st}}

    # wraps only
    for w in (50, 65, 80):
        mk(f"w-word-{w}", rule, lines, q, mlines, mq, wrap=(w, 0))
    mk("w-mixed", rule, lines, q, mlines, mq, wrap=(50, 0), blanks=True)
    # renames
    tmap = {}
    used_cores: set[str] = set()
    for i, n in enumerate(names):
        tmap[n] = title_name(i, used_cores)
    mk("t-titles", rule, apply_rename(lines, tmap), q, apply_rename(mlines, tmap), mq)
    wmap = {}
    used = set()
    for i, n in enumerate(names):
        wmap[n] = word_name(i, used)
        used.add(wmap[n])
    mk("n-words", rule, apply_rename(lines, wmap), q, apply_rename(mlines, wmap), mq)
    # combinations: wrap-65 with renames
    mk("wt", rule, apply_rename(lines, tmap), q, apply_rename(mlines, tmap), mq, wrap=(65, 0))
    mk("wn", rule, apply_rename(lines, wmap), q, apply_rename(mlines, wmap), mq, wrap=(65, 0))
    allmap = {}
    used_cores = set()
    for i, n in enumerate(names):
        allmap[n] = title_name(i // 2, used_cores) if i % 2 == 0 else word_name(i, set())
    mk("wtn", rule, apply_rename(lines, allmap), q, apply_rename(mlines, allmap), mq, wrap=(65, 0))
    return {"out": out, "annos": annos}


allv = collections.defaultdict(list)
allanno = collections.defaultdict(list)
for r in SAMPLE:
    v = variants(r)
    for fam, (bp, mp, b, m, bm, mm) in v["out"].items():
        allv[fam].append({"id": f"{r['id']}.{fam}", "binary_prompt": bp, "multi_label_prompt": mp,
                          "binary": b, "multi_label": m})
        allanno[fam].append({"id": f"{r['id']}.{fam}", **v["annos"][fam]})
for fam, items in allv.items():
    (OUT / f"{fam}.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items))
    (OUT / f"{fam}.anno.jsonl").write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in allanno[fam]))
    print(fam, len(items), "e.g.", items[0]["binary"], items[0]["multi_label"][:4])
print("families:", sorted(allv))
