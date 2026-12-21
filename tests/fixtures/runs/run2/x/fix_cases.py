"""Self-attack, collective-speaker and roster cases derived mechanically from existing ladder text and gold tags."""
import copy
import json
import re
from pathlib import Path

RUN = Path(__file__).resolve().parents[1]
SETS = RUN / "ladder/sets"
SOURCES = [SETS / "wild" / f"w-{family}{suffix}.jsonl"
           for family in ("selfattack", "outside", "collective") for suffix in ("", "-ho")]
SOURCES += [SETS / "unit" / f"u-D09-{level}.jsonl" for level in ("baseline", "mild", "hard", "extreme")]
ROWS = {p.name: [json.loads(line) for line in p.open()] for p in SOURCES}
OWN = ROWS["w-selfattack.jsonl"] + ROWS["w-selfattack-ho.jsonl"]
DISTRACTORS = [r for p in SOURCES if p.parent.name == "unit" for r in ROWS[p.name]]

# The original self-attack case: Kaylin attacks Kaylin, Ruth makes a neutral statement; the answer is [Ruth].
ATTACKER = "Kaylin"
NEUTRAL = "Ruth"
# A collective statement whose co-speaker attacks himself: Alice and Boris each make a neutral statement, both say
# that Alice is mendacious, and Ruth says Boris is mendacious; the edges are Alice->Alice, Boris->Alice, Ruth->Boris.
COLLECTIVE_NAMES = ("Alice", "Boris")
COLLECTIVE_LINE = "They both say that Alice is mendacious"
# A roster whose last name ends in a dot (an initial or an abbreviation) before a parenthetical keeps the dot.
ROSTER_LINE = "Listed as witnesses: Alice, Boris and John Q. (a known fraudster)"
ROSTER_SUFFIXES = ("Jr.", "Sr.")  # name endings that replace "Q." in the variants
# The crowded case: Astrid attacks Astrid and Boris attacks Astrid as well.
CROWDED_NAMES = ("Astrid", "Boris")


def rename(text, mapping):
    pattern = "|".join(re.escape(x) for x in sorted(mapping, key=len, reverse=True))
    return re.sub(r"(?<!\w)(?:" + pattern + r")(?!\w)", lambda m: mapping[m[0]], text)


def statement(base, speaker, target=None):
    if target is None:
        st = next(st for r in DISTRACTORS if r["claim"] == base["claim"]
                  for st in r["statements"] if st["label"] == "OTHER" and not st["targets"])
        mapping = {st["speaker"]: speaker}
    else:
        st = next(st for st in base["statements"] if st["label"] == "PRED"
                  and len(st["targets"]) == 1 and st["speaker"] != st["targets"][0])
        mapping = {st["speaker"]: speaker, st["targets"][0]: target}
    out = copy.deepcopy(st)
    out["text"] = rename(st["text"], mapping)
    out["speaker"] = speaker
    out["targets"] = [] if target is None else [target]
    return out


def build(base, statements, prefix=""):
    # Retain source provenance and rule/claim context, not the parent's answers or graph metadata.
    row = {key: copy.deepcopy(base[key]) for key in (
        "id", "attack_word", "attack_words", "claim", "rule_rendered", "rule_join", "about") if key in base}
    row["source_id"] = base["id"]
    row["facts_span"] = {}
    row["statements"] = statements
    row["edges"] = [[s, t, st["label"]] for st in statements
                    for s in [st["speaker"], *st.get("co_speakers", [])] for t in st["targets"]]
    row["gold_speakers"] = sorted({s for st in statements for s in [st["speaker"], *st.get("co_speakers", [])]})
    row["claimers"] = [st["speaker"] for st in statements if not st["targets"]]
    row["aliases"] = {}
    row["witnesses"] = None
    for key, span in (("binary_prompt", "binary"), ("multi_label_prompt", "multi")):
        a, b = base["facts_span"][span]
        body = prefix + "\n".join(st["text"] for st in statements)
        row[key] = base[key][:a] + body + base[key][b:]
        row["facts_span"][span] = [a, a + len(body)]
    return row


def variants():
    original = OWN[0]
    yield original, ATTACKER, NEUTRAL
    predicates = {original["attack_word"]}
    for row in OWN[1:]:
        if row["attack_word"] in predicates:
            continue
        self_st = next((st for st in row["statements"] if st["speaker"] in st["targets"]), None)
        if self_st and row["claimers"] and row["claimers"][0] != self_st["speaker"]:
            yield row, self_st["speaker"], row["claimers"][0]
            predicates.add(row["attack_word"])
            if len(predicates) == 3:
                return


VARIANTS = list(variants())


def self_cases():
    return [build(base, [statement(base, a, a), statement(base, b)]) for base, a, b in VARIANTS]


def bare_self_cases():
    out = []
    for base, a, b in VARIANTS:
        st = statement(base, a, a)
        mentions = list(re.finditer(re.escape(a), st["text"]))
        verb = st["text"][mentions[0].end():mentions[1].start()].split()[0]
        st["text"] = a + " " + verb + " " + st["text"][mentions[1].start():]
        row = build(base, [st, statement(base, b)])
        row["id"] += "::bare"
        out.append(row)
    return out


def collective_cases():
    original_names = COLLECTIVE_NAMES
    collective = COLLECTIVE_LINE
    orig_pred = VARIANTS[0][0]["attack_word"]
    cases = []
    for i, (base, attacker, neutral) in enumerate(VARIANTS):
        a, b = original_names if i == 0 else (attacker, next(n for n in base["gold_speakers"] if n not in (attacker, neutral)))
        st = statement(base, b, a)
        st["co_speakers"] = [a]
        st["text"] = rename(collective, {original_names[0]: a, orig_pred: base["attack_word"]}) + "."
        cases.append(build(base, [statement(base, a), statement(base, b), st, statement(base, neutral, b)]))
    return cases


def roster_cases():
    original = ROSTER_LINE
    original_name = original.split(" and ")[-1].split(" (")[0]
    cases = [(original, original_name)]
    # The own-set names and the suffixes above supply both variants.
    for (base, name, _), suffix in zip(VARIANTS[1:], ROSTER_SUFFIXES):
        changed = name + " " + suffix
        cases.append((original.replace(original_name, changed), changed))
    return cases


def crowded_cases():
    out = []
    for i, (base, a, b) in enumerate(VARIANTS):
        if i == 0:
            a, b = CROWDED_NAMES
        row = build(base, [statement(base, a, a), statement(base, b, a)])
        out.append(row)
    return out


def neutral_self_cases():
    cases = []
    for base, name, _ in VARIANTS:
        neutral = next(st for r in DISTRACTORS for st in r["statements"]
                       if st["label"] == "OTHER" and len(st["targets"]) == 1 and st["rel"] == "neutral")
        st = copy.deepcopy(neutral)
        st["text"] = rename(st["text"], {st["speaker"]: name, st["targets"][0]: name})
        st["speaker"], st["targets"] = name, [name]
        cases.append(build(base, [st]))
    return cases


def roster_positions():
    cases = []
    for line, final in roster_cases():
        intro, body = line.split(": ", 1)
        content, tail = body.split(" (", 1)
        names = re.split(", | and ", content)
        for offset in range(len(names)):
            rotated = names[offset:] + names[:offset]
            text = intro + ": " + ", ".join(rotated[:-1]) + " and " + rotated[-1] + " (" + tail
            cases.append((text, rotated))
    return cases
