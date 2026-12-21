"""Stress sets for the PART system: re-render training puzzles the way test sets 2 and 3 are announced to differ.

Each training puzzle's graph is recovered exactly (the rule parse reads all 3,000), then re-rendered with new witness
names, another attack word, other sentence frames, paraphrased attacks, irrelevant testimony (unrelated claims,
harmless remarks about witnesses, attack chains among new witnesses), shuffled order and other prompt wording. Gold
answers are computed from the re-rendered graph, so they stay exact.

    python -m monologos.stress TRAIN.jsonl --level 3 --n 300 --out stress3.jsonl

Levels: 1 shuffles and renames; 2 adds another attack word and irrelevant testimony; 3 adds other frames,
paraphrased attacks and other prompt wording. The wording lists below were written with Claude during development;
`--wording FILE.json` replaces them with lists a local open-weight model wrote (`wording` command), which the system
has never seen:

    python -m monologos.stress wording --model gemma4:26b --out wording.json
    python -m monologos.stress TRAIN.jsonl --level 3 --wording wording.json --out stress4.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from monologos import rules_reader

NAMES = (
    "Oleksandra Bohdan Yaroslava Taras Zuzanna Mateusz Aoife Siobhan Nguyen Minh Chiara Matteo Ingrid Sven Leilani "
    "Kofi Ama Thandiwe Sipho Priya Arjun Mei Hiroshi Yuki Zhao Farah Omar Leila Karim Ines Joaquim Beatriz Emre "
    "Elif Anouk Joris Marit Ruairi Eilidh Tomasz Agnieszka Dmytro Solomiia Ivanna Ostap Hanna-Lise Jean-Luc "
    "Marie-Claire O'Neill D'Arcy Zoë Renée André José Søren Åsa Björn Chloé Noémie Ludmila Radu Ioana Vesna Goran"
).split()
ATTACKS = [
    "lying",
    "a liar",
    "dishonest",
    "untrustworthy",
    "unreliable",
    "deceitful",
    "not credible",
    "a fraud",
    "not telling the truth",
    "biased",
    "an impostor",
    "making things up",
    "not to be trusted",
    "compromised",
    "an unreliable source",
    "bribed",
    "a false witness",
    "mistaken",
    "a con artist",
    "not honest",
]
PARAPHRASE = [  # same meaning as "B is <attack>", for any attack word
    "{B}'s testimony cannot be believed",
    "{B} should not be believed",
    "{B}'s account is false",
    "nothing {B} says can be trusted",
    "{B} gave false testimony",
]
HARMLESS = [
    "{B} is tall",
    "{B} was at home that evening",
    "{B} drives a red car",
    "{B} is a teacher",
    "{B} arrived late",
    "{B} is left-handed",
]
UNRELATED = [
    "it rained that night",
    "the shop was closed",
    "the bus was late",
    "the window was open",
    "the dog barked twice",
    "the lights were off",
    "the meeting started at noon",
]
FRAMES = [
    "Witness {A} says that {C}",
    "{A} claims that {C}",
    "According to {A}, {C}",
    "{A} testified that {C}",
    "{A}'s statement is that {C}",
    "Witness {A} states that {C}",
    "{A} insists that {C}",
]
RULES = [
    "Witnesses should always be believed\nunless there is believable testimony that they are {P}.",
    "Every witness is to be believed unless there is believable testimony that they are {P}.",
    "A witness can be trusted unless there is believable testimony that they are {P}; testimony is\n"
    "believable only if its witness can be believed.",
]
BIN_Q = [
    "Final question: can we believe that {C}?",
    "Question: can we believe that {C}?",
    "Final question: is it possible to believe that {C}?",
]
MULTI_Q = ["Final question: which witnesses can be believed?"]
LISTS = {  # name: (placeholders each item must contain, what to ask the model for)
    "ATTACKS": (
        (),
        "words or short phrases P that complete 'X is P' and say that a person's testimony cannot be "
        "trusted (for example 'a liar'); no placeholders",
    ),
    "PARAPHRASE": (
        ("{B}",),
        "sentences saying that witness {B} must not be believed, without the pattern "
        "'{B} is <word>' (for example '{B} made up the whole story')",
    ),
    "HARMLESS": (("{B}",), "neutral remarks about a person {B} that say nothing about honesty or reliability"),
    "UNRELATED": (
        (),
        "short concrete statements about an everyday event (for example 'the bus left early'), lower-case, no names, no placeholders or curly braces, no final full stop",
    ),
    "FRAMES": (
        ("{A}", "{C}"),
        "sentence frames in which witness {A} testifies statement {C}, with {C} at the end "
        "(for example 'In court, {A} declared that {C}'); vary verbs and structure",
    ),
    "RULES": (
        ("{P}",),
        "wordings of the rule: a witness is believed unless there is believable testimony that they "
        "are {P}; one or two sentences",
    ),
    "BIN_Q": (("{C}",), "final questions asking whether statement {C} can be believed, ending with '?'"),
    "MULTI_Q": ((), "final questions asking which of the witnesses can be believed, ending with '?'"),
}


def valid(key: str, item: str) -> bool:
    """Each required placeholder exactly once, and no other braces."""
    need = LISTS[key][0]
    rest = item
    for ph in need:
        rest = rest.replace(ph, "", 1)
    return all(item.count(ph) == 1 for ph in need) and "{" not in rest and "}" not in rest


def make_wording(model: str) -> dict:
    """Ask a local open-weight model for each wording list; keep the items with exactly the required placeholders."""
    from monologos import llm

    out = {}
    for key, (_need, what) in LISTS.items():
        prompt = (
            f"Write 12 different {what}. They are for a logic puzzle about witness testimony. Keep each "
            f'placeholder in curly braces exactly as written. Return JSON: {{"items": [strings]}}.'
        )
        schema = {
            "type": "object",
            "required": ["items"],
            "properties": {"items": {"type": "array", "items": {"type": "string"}, "minItems": 8, "maxItems": 16}},
        }
        items = llm.ask_json("ollama", prompt, "argpart-wording", schema=schema, model=model, timeout=1800).get(
            "items", []
        )
        ok = []
        for it in items:
            if isinstance(it, dict):  # {"statement": "..."} instead of a string
                it = next(iter(it.values()), "")
            it = str(it).strip().rstrip(".") if key not in ("BIN_Q", "MULTI_Q", "RULES") else str(it).strip()
            if valid(key, it):
                ok.append(it)
        if key == "FRAMES":
            ok = [f for f in ok if f.endswith("{C}")]
        out[key] = ok
        print(f"{key}: {len(ok)}/{len(items)}", file=sys.stderr)
    return out


def truth(r: dict) -> dict:
    """The graph of a training puzzle, read with the fixed training wording (independent of rules_reader.py)."""
    att = re.compile(r"^Witness (\w+) says that ([A-Z]\w+) is (.+)$", re.M)
    said = re.compile(r"^Witness (\w+) says that (.+)$", re.M)
    m, b = r["multi_label_prompt"], r["binary_prompt"]
    cm = re.search(r"can we believe that (.+?)\?", b)
    am = re.search(r"testimony that they are (.+?)\. Now", " ".join(b.split()))
    assert cm and am, r["id"]
    claim, attack = cm.group(1), am.group(1)
    attacks = sorted({(x, y) for x, y, _ in att.findall(m)})
    speakers = [x for x, _ in said.findall(m)]
    claimers = sorted(x for x, c in said.findall(b) if c == claim)
    return {"speakers": speakers, "attacks": attacks, "claimers": claimers, "claim": claim, "attack": attack}


def render(t: dict, level: int, rng: random.Random) -> tuple[str, str, str, list[str]]:
    speakers = list(t["speakers"])
    targets = {y for _, y in t["attacks"]} - set(speakers)
    pool = [n for n in NAMES]
    rng.shuffle(pool)
    names = {
        x: pool[i % len(pool)] + ("" if i < len(pool) else str(i)) for i, x in enumerate(speakers + sorted(targets))
    }
    P = rng.choice(ATTACKS) if level >= 2 else t["attack"]
    C = t["claim"]
    lines: list[tuple[str, str]] = []  # (speaker, content)
    att = {(names[a], names[b]) for a, b in t["attacks"]}
    for a, b in t["attacks"]:
        content = f"{names[b]} is {P}"
        if level >= 3 and rng.random() < 0.3:
            content = rng.choice(PARAPHRASE).format(B=names[b])
            content = content if content.startswith(names[b]) else content[0].lower() + content[1:]
        lines.append((names[a], content))
    for c in t["claimers"]:
        lines.append((names[c], C))
    spk = [names[s] for s in speakers]
    claimers = {names[c] for c in t["claimers"]}
    if level >= 2:
        extra = [n for n in pool if n not in names.values()][: rng.randint(2, 5)]
        for e in extra:
            kind = rng.random()
            if kind < 0.35:
                lines.append((e, rng.choice(UNRELATED)))
            elif kind < 0.7:
                lines.append((e, rng.choice(HARMLESS).format(B=rng.choice(spk))))
            else:
                victim = rng.choice([x for x in extra if x != e] or [e])
                if victim != e:
                    lines.append((e, f"{victim} is {P}"))
                    att.add((e, victim))
                else:
                    lines.append((e, rng.choice(UNRELATED)))
            spk.append(e)
    rng.shuffle(lines)
    frame = (lambda: rng.choice(FRAMES)) if level >= 3 else (lambda: "Witness {A} says that {C}")
    facts = "\n".join(frame().format(A=a, C=c) for a, c in lines)
    rule = (rng.choice(RULES) if level >= 3 else RULES[0]).format(P=P)
    head = f"The following is a reasoning puzzle. {rule} Now consider the\nfollowing facts:\n\n{facts}\n\n"
    bq = (rng.choice(BIN_Q) if level >= 3 else BIN_Q[0]).format(C=C)
    binary = head + bq + '\nEnd your answer with: "Answer: yes or no".'
    multi = (
        head + (rng.choice(MULTI_Q) if level >= 3 and len(MULTI_Q) > 1 else MULTI_Q[0]) + "\n"
        "End your answer with: \"Answer: list of names that can be believed\".\nE.g. Answer: ['Alice', 'Bob']"
    )
    believed = rules_reader.grounded(set(spk) | {x for e in att for x in e}, att) & set(spk)
    yes = "yes" if believed & claimers else "no"
    render.graph = {"speakers": sorted(set(spk)), "attacks": sorted(att), "claimers": sorted(claimers)}  # type: ignore[attr-defined]
    return binary, multi, yes, sorted(believed)


FIRST = (
    "Hope Will Grace Faith Rose Joy Mark Frank Bill May Summer Hunter Destiny Major Royal Sterling Mercy Honor Story "
    "Olena Andriy Kateryna Mykola Ngozi Chidi Aiko Haruto Lars Freya Pablo Lucía Ahmed Fatima Rustam Gulnara Tane Aroha"
).split()
LAST = "Okafor Fischer Kowalczuk Tanaka Haddad Nielsen Moreau Petrenko Silva Brennan Novak Ivanova Mensah Kaur".split()
TITLES = ["Dr.", "Mr.", "Ms.", "Mrs.", "Prof.", "Officer", "Detective"]
PROPER_CLAIMS = [
    "the train from Lviv arrived late",
    "the meeting on Monday was cancelled",
    "the parcel was sent to Berlin",
    "the car was parked on Baker Street",
    "the contract with Acme was signed",
    "the flight to Warsaw was delayed",
]
NOT_ATTACK = ["{B} is not {P}", "{B} is honest", "{B} can be trusted", "{B} is telling the truth"]
EXTREME_Q = [
    "Given these facts, can the claim that {C} be believed?",
    "Is it true that {C}?",
    "Should we believe that {C}?",
    "Answer yes or no: can it be believed that {C}?",
    "Taking all testimony into account, is it the case that {C}?",
]
EXTREME_MQ = [
    "List every witness whose testimony can be believed.",
    "Who among the witnesses should be believed?",
    "Which witnesses are believable?",
    "Name all the witnesses we can believe.",
]


def person(style: str, rng: random.Random, used: set[str]) -> str:
    for k in range(2000):
        if k == 200 and style in ("wordname", "titled"):  # few word-names and surnames: the rest get full names
            style = "full"
        if style == "full":
            n = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        elif style == "titled":
            n = f"{rng.choice(TITLES)} {rng.choice(LAST)}"
        elif style == "wordname":
            n = rng.choice(FIRST[:19])
        else:
            n = rng.choice(NAMES + FIRST)
        titled = n.split()[0] in TITLES
        clash = any(
            n in u or u in n or (titled and u.split()[0] in TITLES and u.split()[-1] == n.split()[-1]) for u in used
        )
        if n not in used and not clash:
            used.add(n)
            return n
    raise ValueError("name pool exhausted")


def render_extreme(t: dict, rng: random.Random) -> tuple[str, str, str, list[str], dict]:
    """Structural variation: name styles, prose paragraphs, joined testimonies, claims with proper nouns, statements
    that a witness is honest (no attack), witnesses with two statements, other questions and no list header."""
    f = {
        "names": rng.choice(["plain", "full", "titled", "wordname", "mixed"]),
        "prose": rng.random() < 0.3,
        "joined": rng.random() < 0.3,
        "proper_claim": rng.random() < 0.3,
        "not_attack": rng.random() < 0.4,
        "double": rng.random() < 0.3,
        "question": rng.random() < 0.5,
        "no_header": rng.random() < 0.3,
        "witness_ref": rng.random() < 0.3,
    }
    used: set[str] = set()
    style = lambda: rng.choice(["plain", "full", "titled"]) if f["names"] == "mixed" else f["names"]
    speakers = list(t["speakers"])
    targets = {y for _, y in t["attacks"]} - set(speakers)
    names = {x: person(style(), rng, used) for x in speakers + sorted(targets)}
    P = rng.choice(ATTACKS)
    C = rng.choice(PROPER_CLAIMS) if f["proper_claim"] else t["claim"]
    ref = (
        (lambda n: "witness " + n if rng.random() < 0.5 else "the witness " + n) if f["witness_ref"] else (lambda n: n)
    )
    lines: list[tuple[str, str]] = []
    att = {(names[a], names[b]) for a, b in t["attacks"]}
    for a, b in t["attacks"]:
        lines.append((names[a], f"{ref(names[b])} is {P}"))
    for c in t["claimers"]:
        lines.append((names[c], C))
    spk = [names[s] for s in speakers]
    claimers = {names[c] for c in t["claimers"]}
    if f["not_attack"]:
        for _ in range(rng.randint(1, 3)):
            a, b = rng.sample(spk, 2) if len(spk) > 1 else (spk[0], spk[0])
            if a != b:
                options = [x for x in NOT_ATTACK if not (x == "{B} is not {P}" and P.startswith("not "))]
                lines.append((a, rng.choice(options).format(B=ref(b), P=P)))
    if f["double"]:
        a = rng.choice(spk)
        lines.append((a, rng.choice(UNRELATED)))
    rng.shuffle(lines)

    def say(a: str, c: str) -> str:
        return rng.choice(FRAMES).format(A=a, C=c)

    sents = [say(a, c) for a, c in lines]
    if f["joined"]:
        out = []
        i = 0
        while i < len(sents):
            if i + 1 < len(sents) and rng.random() < 0.4:
                out.append(
                    sents[i] + rng.choice(["; ", ", and ", ", while "]) + sents[i + 1][0].lower() + sents[i + 1][1:]
                    if not sents[i + 1].startswith(tuple(used))
                    else sents[i] + "; " + sents[i + 1]
                )
                i += 2
            else:
                out.append(sents[i])
                i += 1
        sents = out
    if f["prose"]:
        paras, i = [], 0
        while i < len(sents):
            k = rng.randint(2, 5)
            paras.append(". ".join(sents[i : i + k]) + ".")
            i += k
        facts = "\n\n".join(paras)
    else:
        facts = "\n".join(sents)
    rule = rng.choice(RULES).format(P=P)
    if f["no_header"]:
        head = f"{rule.replace(chr(10), ' ')} Here is what the witnesses said.\n\n{facts}\n\n"
    else:
        head = f"The following is a reasoning puzzle. {rule} Now consider the\nfollowing facts:\n\n{facts}\n\n"
    bq = (rng.choice(EXTREME_Q) if f["question"] else BIN_Q[0]).format(C=C)
    binary = head + bq + '\nEnd your answer with: "Answer: yes or no".'
    mq = rng.choice(EXTREME_MQ) if f["question"] else MULTI_Q[0]
    multi = (
        head
        + mq
        + "\nEnd your answer with: \"Answer: list of names that can be believed\".\nE.g. Answer: ['Alice', 'Bob']"
    )
    believed = rules_reader.grounded(set(spk) | {x for e in att for x in e}, att) & set(spk)
    f["graph"] = {"speakers": sorted(set(spk)), "attacks": sorted(att), "claimers": sorted(claimers)}
    return binary, multi, "yes" if believed & claimers else "no", sorted(believed), f


VERIFY = """A witness A says this about witness B in a court case:

"{sentence}"

Does it cast doubt on whether B, or B's testimony, can be believed or relied on? Return JSON {{"doubt": "yes" or "no"}}."""


def verify_wording(lists: dict, model: str) -> dict:
    """Keep the attack wordings a judge model reads as doubt on B, and the harmless remarks it reads as no doubt."""
    from monologos import llm

    schema = {
        "type": "object",
        "properties": {"doubt": {"type": "string", "enum": ["yes", "no"]}},
        "required": ["doubt"],
    }
    out = dict(lists)
    for key, want, render_item in (
        ("ATTACKS", "yes", lambda x: f"B is {x}"),
        ("PARAPHRASE", "yes", lambda x: x),
        ("HARMLESS", "no", lambda x: x),
    ):
        kept = []
        for item in lists.get(key, []):
            a = llm.ask_json(
                "ollama",
                VERIFY.format(sentence=render_item(item).replace("{B}", "B")),
                "argpart-verify",
                schema=schema,
                model=model,
                timeout=900,
            )
            if a.get("doubt") == want:
                kept.append(item)
            else:
                print(f"dropped {key}: {item}", file=sys.stderr)
        out[key] = kept
    return out


def main() -> None:
    if sys.argv[1:2] == ["verify"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("wording", type=Path)
        ap.add_argument("--model", default="gemma4:26b")
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        a.out.write_text(
            json.dumps(
                verify_wording(json.loads(a.wording.read_text(encoding="utf-8")), a.model), ensure_ascii=False, indent=1
            ),
            encoding="utf-8",
        )
        return
    if sys.argv[1:2] == ["wording"]:
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--model", default="gemma4:26b")
        ap.add_argument("--out", type=Path, required=True)
        a = ap.parse_args()
        a.out.write_text(json.dumps(make_wording(a.model), ensure_ascii=False, indent=1), encoding="utf-8")
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("train", type=Path)
    ap.add_argument("--level", type=int, choices=[1, 2, 3, 4], default=3, help="4: structural variation")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--wording", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.wording:
        lists = {
            k: [x for x in v if valid(k, x)]
            for k, v in json.loads(a.wording.read_text(encoding="utf-8")).items()
            if k in LISTS
        }
        globals().update({k: v for k, v in lists.items() if v})
    rng = random.Random(a.seed)
    rows = [json.loads(line) for line in a.train.open(encoding="utf-8")]
    rng.shuffle(rows)
    out = []
    for r in rows[: a.n]:
        if a.level == 4:
            b, m, yes, believed, feats = render_extreme(truth(r), rng)
        else:
            b, m, yes, believed = render(truth(r), a.level, rng)
            feats = {"graph": render.graph}  # type: ignore[attr-defined]
        out.append(
            {
                "id": f"s{a.level}-{r['id']}",
                "binary_prompt": b,
                "multi_label_prompt": m,
                "binary": yes,
                "multi_label": believed,
            }
            | ({"features": feats} if feats else {})
        )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(o, ensure_ascii=False) + "\n" for o in out), encoding="utf-8")
    yes = sum(o["binary"] == "yes" for o in out)
    print(f"{len(out)} items, level {a.level}, yes {yes}", file=sys.stderr)


if __name__ == "__main__":
    main()
