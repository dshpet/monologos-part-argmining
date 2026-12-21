"""metamorph — metamorphic variants of genx rows with the SAME gold: renamed, shuffled, padded,
reworded, rule-rephrased. Gold (LIT and R1) and all label metadata are untouched by construction;
a transform touches one kind of surface text only (facts span and rule sentence come from the row).
Invariance is measured by the scorer as answer(base) == answer(variant).

    uv run --no-sync python .../ladder/genx.py meta IN.jsonl renamed 7 OUT.jsonl
"""

from __future__ import annotations

import json
import random
import re

NEUTRAL_PAD = ["The courtroom fell silent for a moment.", "A clock was audible in the hallway.",
               "The record shows a short pause here.", "Notes were taken by the clerk.",
               "It was a cold morning, the report says.", "The hearing continued after lunch."]
FRAME_SWAP = [("says that", "stated that"), ("stated that", "reported that"), ("declared that", "noted that"),
              ("insisted that", "maintained that"), ("claimed that", "asserted that"), ("reported that", "recalled that"),
              ("noted that", "declared that"), ("asserted that", "insisted that"), ("maintained that", "claimed that")]
RENAME_POOL = ["Aoife", "Bogdan", "Chidi", "Dilara", "Esin", "Farid", "Grainne", "Hristo", "Imre", "Jolanta",
               "Kamau", "Lorena", "Musa", "Nadia", "Oleksandr", "Priya", "Qiang", "Ruslan", "Sanne", "Tariq",
               "Ulrika", "Vlad", "Wieslaw", "Xiomara", "Yavor", "Zdzislaw"]
RULE_NEW = {
    "Witnesses should always be believed unless": "A witness must be believed unless there is believable testimony that they are {P}.",
    "A witness must be believed unless": "Every witness deserves belief unless believable testimony establishes that they are {P}.",
    "Every witness deserves belief unless": "The testimony of a witness is to be believed unless there is believable testimony that they are {P}.",
    "The testimony of a witness is to be believed unless": "Witnesses should always be believed unless there is believable testimony that they are {P}.",
    "Remember the rule:": "Keep in mind: a witness must be believed unless there is believable testimony that they are {P}.",
    "Rule:": "Rule: believe every witness unless there is believable testimony that they are {P}.",
    "Unless believable testimony shows": "Believe each witness, unless there is believable testimony that the witness is {P}.",
    "Believe each witness": "Unless believable testimony shows that a witness is {P}, that witness should be believed.",
}
TRANSFORMS = ["renamed", "shuffled", "padded", "reworded", "rule-rephrased"]
V2 = False  # mksets --v2: renamed maps every person (roster included) in one pass, with no digit-suffixed names


def _v2_names(people: list[str]) -> dict:
    """More people than the pool: every new name is pool first name + surname (genx.LAST_NAMES), so no bare form
    could mean two people; otherwise one pool name each."""
    if len(people) <= len(RENAME_POOL):
        return {p: RENAME_POOL[i] for i, p in enumerate(people)}
    from genx import LAST_NAMES
    return {p: f"{RENAME_POOL[i % len(RENAME_POOL)]} {LAST_NAMES[i // len(RENAME_POOL)]}" for i, p in enumerate(people)}


def _facts(prompt: str, span: list[int]) -> tuple[str, str, str]:
    return prompt[:span[0]], prompt[span[0]:span[1]], prompt[span[1]:]


def apply(row: dict, transform: str, rng: random.Random) -> dict:
    r = {k: (list(v) if isinstance(v, list) else v) for k, v in row.items()}
    r["facts_span"] = {k: list(v) for k, v in (row.get("facts_span") or {}).items()}
    r["id"] = row["id"] + "-" + transform
    r["metamorphic"] = transform
    r["base_id"] = row["id"]
    spans = row.get("facts_span") or {}
    if transform == "renamed":
        people = sorted({s.get("speaker") for s in row["statements"] if s.get("speaker")}
                        | {x for e in row["edges"] for x in e[:2]})
        if V2:
            people = sorted(set(people) | set(row.get("witnesses") or [])
                            | {c for s in row["statements"] for c in s.get("co_speakers", [])})
        mapping = {}
        for i, p in enumerate([] if V2 else people):
            new = RENAME_POOL[i % len(RENAME_POOL)] + (str(i // len(RENAME_POOL)) if i >= len(RENAME_POOL) else "")
            mapping[p] = new
        if V2:
            mapping = _v2_names(people)
            for c, forms in (row.get("aliases") or {}).items():  # case variants follow their person
                for f in forms:
                    if c in mapping and f == c.upper():
                        mapping[f] = mapping[c].upper()
        mapping = dict(sorted(mapping.items(), key=lambda kv: -len(kv[0])))  # longest names first
        for key in ("binary_prompt", "multi_label_prompt"):
            a, f, z = _facts(row[key], spans.get(key, [0, len(row[key])]))
            r[key] = _rename(row[key], mapping)
            s0, s1 = spans.get(key, [0, len(row[key])])
            r["facts_span"] = r.get("facts_span", {})
            r["facts_span"][key] = [len(_rename(row[key][:s0], mapping)), len(_rename(row[key][:s1], mapping))]
        r["statements"] = [{**s, "speaker": mapping.get(s.get("speaker"), s.get("speaker")),
                            "co_speakers": [mapping.get(c, c) for c in s.get("co_speakers", [])],
                            "targets": [mapping.get(t, t) for t in s.get("targets", [])],
                            "text": _rename(s.get("text", ""), mapping)}
                           for s in row["statements"]]
        r["edges"] = [[mapping.get(a, a), mapping.get(b, b), l] for a, b, l in row["edges"]]
        r["claimers"] = [mapping.get(c, c) for c in row["claimers"]]
        r["gold"] = {p: {"binary": g["binary"], "multi_label": [mapping.get(x, x) for x in g["multi_label"]]}
                     for p, g in row["gold"].items()}
        r["multi_label"] = [mapping.get(x, x) for x in row["multi_label"]]
        for k in ("about",):
            if r.get(k):
                r[k] = mapping.get(r[k], r[k])
        for k in ("witnesses", "gold_speakers"):
            if r.get(k):
                r[k] = [mapping.get(x, x) for x in r[k]]
        r["aliases"] = {}
        if r.get("amendment"):
            r["amendment"] = {"ignore_witness": mapping.get(r["amendment"]["ignore_witness"],
                                                             r["amendment"]["ignore_witness"])}
    elif transform in ("shuffled", "padded"):
        for key in ("binary_prompt", "multi_label_prompt"):
            if key not in spans:
                continue
            a, f, z = _facts(row[key], spans[key])
            lines = f.split("\n")
            keep = [i for i, l in enumerate(lines) if l.strip()]
            if transform == "shuffled":
                body = [lines[i] for i in keep]
                rng.shuffle(body)
                for i, l in zip(keep, body):
                    lines[i] = l
            else:
                speakers = [x for x in row.get("gold_speakers", []) if x]
                for _ in range(max(1, len(keep) // 6)):
                    if rng.random() < 0.5:
                        pad = rng.choice(NEUTRAL_PAD)  # speakerless chatter: no new witness, no edge
                    else:
                        spk = rng.choice(speakers) if speakers else "the clerk"
                        pad = f"Witness {spk} mentioned that {rng.choice(['the weather was poor', 'the room was crowded'])}."
                    lines.insert(rng.randrange(len(lines) + 1), pad)
            f2 = "\n".join(lines)
            r[key] = a + f2 + z
            r["facts_span"][key] = [spans[key][0], spans[key][0] + len(f2)]
    elif transform == "reworded":
        for key in ("binary_prompt", "multi_label_prompt"):
            r[key] = _swap_frames(row[key])
            if key in spans:
                s0, s1 = spans[key]
                r["facts_span"][key] = [len(_swap_frames(row[key][:s0])), len(_swap_frames(row[key][:s1]))]
        r["statements"] = [{**s, "text": _swap_frames(s.get("text", ""))} for s in row["statements"]]
    elif transform == "rule-rephrased":
        old = row.get("rule_rendered")
        if not old:
            raise ValueError(f"{row['id']}: no rule_rendered")
        new = None
        for start, tmpl in RULE_NEW.items():
            if old.replace("\n", " ").startswith(start):
                new = tmpl.replace("{P}", row["rule_join"])
                break
        if new is None:
            raise ValueError(f"{row['id']}: unknown rule {old!r}")
        for key in ("binary_prompt", "multi_label_prompt"):
            a, f, z = _facts(row[key], spans.get(key, [0, len(row[key])]))
            if old in a:  # rule in the head: the facts span moves
                r[key] = row[key].replace(old, new, 1)
                r["facts_span"][key] = [spans[key][0] - len(old) + len(new), spans[key][1] - len(old) + len(new)]
            else:
                r[key] = row[key].replace(old, new, 1)
        r["rule_rendered"] = new
    else:
        raise ValueError(f"unknown transform {transform!r}")
    return r


def _rename(text: str, mapping: dict) -> str:
    if V2:  # one pass: a new name is never renamed again
        forms = {k: v for k, v in mapping.items() if k}
        # D13 JSON layouts escape non-ASCII names inside testimony strings.
        # Rename that representation too, preserving valid JSON string content.
        forms.update({json.dumps(k)[1:-1]: json.dumps(v)[1:-1] for k, v in mapping.items() if k})
        keys = sorted(forms, key=len, reverse=True)
        if not keys:
            return text
        pat = re.compile(r"(?<![\w'‘’])(?:" + "|".join(map(re.escape, keys)) + r")(?!\w)")
        return pat.sub(lambda m: forms[m.group(0)], text)
    for old, new in mapping.items():
        if old and old in text:
            text = re.sub(rf"(?<![\w'‘’]){re.escape(old)}(?![\w'‘’])", new, text)
    return text


def _swap_frames(text: str) -> str:
    for old, new in FRAME_SWAP:
        text = text.replace(old, new)
    return text
