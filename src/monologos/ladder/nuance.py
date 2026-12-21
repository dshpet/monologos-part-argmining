"""Claim nuances for ladder.levels: variants of each training claim and an open-model panel deciding whether a variant states
the claim.

Variants are programmatic substitutions in the claim (no model writes them):
    syn      another lemma of the word's first WordNet synset                      expected SAME
    hyper    a lemma of a hypernym (more general)                                   expected WEAKER
    hypo     a lemma of a hyponym (more specific)                                   expected STRONGER
    ant      a WordNet antonym                                                      expected CONTRARY
    neg      "not" after the first auxiliary ("was" -> "was not")                   expected CONTRARY
    hedge    "probably", "possibly" before the predicate                            expected WEAKER
    rel      a ConceptNet RelatedTo neighbour of the word                           expected DIFFERENT
    csyn     a ConceptNet Synonym of the word                                       expected SAME
Glosses of the original and substituted words come from WordNet (Open English WordNet 2025+, `wn`, data in
MONOLOGOS_LEXICONS/wordnet), or from BabelNet (HTTP API, key BABELNET_API_KEY in the environment) when WordNet has
none; BabelNet replies are cached in runs/cache/babelnet/.

Gold: three open models on Ollama (gemma4:31b, qwen3.6:35b-a3b, phi4:14b) each answer SAME, STRONGER, WEAKER,
DIFFERENT or CONTRARY, and whether the variant is grammatical. A variant whose three answers agree is gold
(`unanimous`); otherwise `contested`. Only SAME means a witness who says the variant has stated the claim.

    python -m monologos.ladder.nuance variants --out runs/gen3/nuance/variants.jsonl
    python -m monologos.ladder.nuance panel runs/gen3/nuance/variants.jsonl --model gemma4:31b --minutes 40
    python -m monologos.ladder.nuance gold runs/gen3/nuance/variants.jsonl --out runs/gen3/nuance/gold.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

from monologos import (
    generator,
    paths,
)

TRAIN = paths.TRAIN
CONCEPTNET = paths.LEXICON_SOURCES / "conceptnet/conceptnet-assertions-5.7.0.csv.gz"
RUNS = paths.RUNS
CACHE = RUNS / "cache"
GOLD = RUNS / "gen3/nuance/gold.json"
PANEL = ["gemma4:31b", "qwen3.6:35b-a3b", "phi4:14b"]
RELS = ["SAME", "STRONGER", "WEAKER", "DIFFERENT", "CONTRARY"]
STOP = {
    "the",
    "a",
    "an",
    "was",
    "is",
    "were",
    "are",
    "had",
    "has",
    "have",
    "been",
    "be",
    "to",
    "of",
    "from",
    "at",
    "in",
    "on",
    "by",
    "for",
    "with",
    "and",
    "or",
    "not",
    "did",
    "does",
    "do",
    "it",
    "that",
    "this",
    "into",
    "five",
    "two",
    "three",
    "one",
}
AUX = re.compile(r"\b(was|is|were|are|had|has|have|did|does|do|can|could|will|would)\b")
HEDGES = ["probably", "possibly", "almost certainly", "apparently"]

PROMPT = """Two statements from a court case.

Original: "{claim}"
Variant: "{variant}"

The variant changes "{old}" to "{new}".
Meaning of "{old}": {g_old}
Meaning of "{new}": {g_new}

If a witness says the variant, have they stated the original? Choose how the variant relates to the original:
SAME: it says the same thing in other words, so the witness has stated the original
STRONGER: it says more than the original (the original follows from it, but it also adds something)
WEAKER: it says less than the original (it follows from the original, or only makes it likely)
DIFFERENT: it is about something else, neither follows from the other
CONTRARY: it says the original is false, or something incompatible with it
Also say whether the variant is grammatical, natural English.
Return JSON {{"relation": one of SAME, STRONGER, WEAKER, DIFFERENT, CONTRARY, "grammatical": true or false,
"reason": a short sentence}}."""

SCHEMA = {
    "type": "object",
    "required": ["relation", "grammatical", "reason"],
    "properties": {
        "relation": {"type": "string", "enum": RELS},
        "grammatical": {"type": "boolean"},
        "reason": {"type": "string"},
    },
}


# ---- lexical sources ------------------------------------------------------------------------------------------------

WN_DIR = paths.LEXICON_SOURCES / "wordnet"  # a local Open English WordNet database for the `wn` package


def wordnet():
    import wn

    wn.config.data_directory = str(WN_DIR)
    return wn.Wordnet("oewn:2025+")


def babelnet_key() -> str | None:
    """BabelNet API key from the environment (BABELNET_API_KEY); None skips BabelNet glosses."""
    return os.environ.get("BABELNET_API_KEY") or None


def babel_gloss(word: str, budget: list[int]) -> str | None:
    """First English gloss of the word's first BabelNet synset; cached, and at most budget[0] uncached calls."""
    path = CACHE / "babelnet" / (re.sub(r"\W+", "_", word.lower()) + ".json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8")).get("gloss")
    key = babelnet_key()
    if not key or budget[0] <= 0:
        return None

    def get(p: str, **q) -> object:
        budget[0] -= 1
        q["key"] = key
        with urllib.request.urlopen(f"https://babelnet.io/v9/{p}?" + urllib.parse.urlencode(q), timeout=30) as r:
            return json.loads(r.read())

    gloss = None
    try:
        ids = get("getSynsetIds", lemma=word, searchLang="EN")
        if ids:
            s = get("getSynset", id=ids[0]["id"], targetLang="EN")
            gloss = next((g["gloss"] for g in s.get("glosses", []) if g.get("language") == "EN"), None)
    except Exception as e:  # a quota or network error: no gloss, nothing cached
        print("babelnet:", type(e).__name__, file=sys.stderr)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"word": word, "gloss": gloss}), encoding="utf-8")
    return gloss


def conceptnet(words: set[str]) -> dict[str, dict[str, list[str]]]:
    """English RelatedTo and Synonym neighbours of the given words (single words only), cached."""
    path = CACHE / "conceptnet-claims.json"
    if path.exists():
        got = json.loads(path.read_text(encoding="utf-8"))
        if words <= set(got):
            return got
    out: dict[str, dict[str, list[str]]] = {w: {"RelatedTo": [], "Synonym": []} for w in words}
    with gzip.open(CONCEPTNET, "rt", encoding="utf-8") as f:
        for line in f:
            if "/c/en/" not in line:
                continue
            parts = line.split("\t", 4)
            rel = parts[1][3:]
            if (
                rel not in ("RelatedTo", "Synonym")
                or not parts[2].startswith("/c/en/")
                or not parts[3].startswith("/c/en/")
            ):
                continue
            a, b = parts[2].split("/")[3], parts[3].split("/")[3]
            if "_" in a or "_" in b:
                continue
            for x, y in ((a, b), (b, a)):
                if x in out and y != x and y not in out[x][rel]:
                    out[x][rel].append(y)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out), encoding="utf-8")
    return out


# ---- variants -------------------------------------------------------------------------------------------------------


def inflect(new: str, old: str, lemma: str) -> str:
    """Carry the inflection of `old` (whose lemma is `lemma`) over to the lemma `new`, crudely."""
    if old == lemma:
        return new
    head, _, tail = new.rpartition(" ")
    base = tail or new
    pre = head + " " if head else ""
    if old.endswith("ed") and not lemma.endswith("ed"):
        if base.endswith("e"):
            return pre + base + "d"
        if base.endswith("y") and len(base) > 2 and base[-2] not in "aeiou":
            return pre + base[:-1] + "ied"
        return pre + base + "ed"
    if old.endswith("s") and not lemma.endswith("s"):
        return pre + (base + "es" if base.endswith(("s", "sh", "ch", "x")) else base + "s")
    return new


def variants(claims: list[str], rng: random.Random, per: int = 8) -> list[dict]:
    """Up to `per` near-paraphrases of each claim, one content word replaced from WordNet or ConceptNet, spread over
    the kinds of replacement; each variant gets an id `nv-K`."""
    W = wordnet()
    words = {t for c in claims for t in re.findall(r"[a-z]+", c.lower()) if t not in STOP and len(t) > 2}
    cn = conceptnet(words)
    out = []
    for c in claims:
        claim = c.strip()
        toks = claim.split()
        cands: list[dict] = []
        for i, t in enumerate(toks):
            low = t.lower()
            if low in STOP or not low.isalpha() or len(low) < 3:
                continue
            ss = W.synsets(low)
            if not ss:
                continue
            s0 = ss[0]
            lemma = next((lm for lm in s0.lemmas() if lm.lower() == low), None) or s0.lemmas()[0]
            g_old = s0.definition() or ""

            def add(new: str, kind: str, g_new: str | None) -> None:
                new = new.replace("_", " ")
                if new.lower() == low or not new:
                    return
                form = (
                    inflect(new, low, lemma.lower()) if kind in ("syn", "hyper", "hypo", "ant", "csyn", "rel") else new
                )
                v = " ".join(toks[:i] + [form] + toks[i + 1 :])
                cands.append(
                    {"claim": claim, "variant": v, "kind": kind, "old": t, "new": form, "g_old": g_old, "g_new": g_new}
                )

            for lm in s0.lemmas():
                if lm.lower() != low:
                    add(lm, "syn", s0.definition())
            for h in s0.hypernyms()[:2]:
                add(h.lemmas()[0], "hyper", h.definition())
            hy = s0.hyponyms()
            for h in rng.sample(hy, min(2, len(hy))):
                add(h.lemmas()[0], "hypo", h.definition())
            for sense in s0.senses():
                for a in sense.get_related("antonym"):
                    add(a.word().lemma(), "ant", a.synset().definition())
            for y in cn.get(low, {}).get("Synonym", [])[:3]:
                add(y, "csyn", None)
            for y in rng.sample(
                cn.get(low, {}).get("RelatedTo", []), min(2, len(cn.get(low, {}).get("RelatedTo", [])))
            ):
                add(y, "rel", None)
        m = AUX.search(claim)
        if m and not re.search(r"\bnot\b", claim):
            cands.append(
                {
                    "claim": claim,
                    "variant": claim[: m.end()] + " not" + claim[m.end() :],
                    "kind": "neg",
                    "old": m.group(1),
                    "new": m.group(1) + " not",
                    "g_old": "",
                    "g_new": "negation",
                }
            )
            h = rng.choice(HEDGES)
            cands.append(
                {
                    "claim": claim,
                    "variant": claim[: m.end()] + f" {h}" + claim[m.end() :],
                    "kind": "hedge",
                    "old": m.group(1),
                    "new": f"{m.group(1)} {h}",
                    "g_old": "",
                    "g_new": f"{h}: hedged",
                }
            )
        seen, picked = set(), []
        by_kind: dict[str, list[dict]] = {}
        for x in cands:
            if x["variant"] not in seen:
                seen.add(x["variant"])
                by_kind.setdefault(x["kind"], []).append(x)
        kinds = list(by_kind)
        rng.shuffle(kinds)
        while len(picked) < per and any(by_kind.values()):  # spread over kinds
            for k in kinds:
                if by_kind[k] and len(picked) < per:
                    picked.append(by_kind[k].pop(rng.randrange(len(by_kind[k]))))
        out += picked
    for k, x in enumerate(out):
        x["id"] = f"nv-{k}"
    return out


def fill_glosses(rows: list[dict], calls: int) -> None:
    budget = [calls]
    for x in rows:
        if not x["g_new"] and x["kind"] in ("csyn", "rel"):
            x["g_new"] = babel_gloss(x["new"], budget) or ""
        if not x["g_old"] and x["kind"] in ("csyn", "rel"):
            x["g_old"] = babel_gloss(x["old"], budget) or ""


# ---- panel and gold -------------------------------------------------------------------------------------------------


def panel(rows: list[dict], model: str, out: Path, minutes: float) -> int:
    from monologos import llm

    done = set()
    if out.exists():
        done = {json.loads(x)["id"] for x in out.open(encoding="utf-8")}
    start, n = time.time(), 0
    with out.open("a", encoding="utf-8") as f:
        for x in rows:
            if x["id"] in done:
                continue
            if time.time() - start > minutes * 60:
                print(f"time budget spent after {n}; rerun to continue", flush=True)
                break
            p = PROMPT.format(
                claim=x["claim"],
                variant=x["variant"],
                old=x["old"],
                new=x["new"],
                g_old=x["g_old"] or "(no gloss)",
                g_new=x["g_new"] or "(no gloss)",
            )
            try:
                a = llm.ask_json("ollama", p, "argpart3-nuance", schema=SCHEMA, model=model, timeout=600)
            except Exception as e:
                print("skip", x["id"], type(e).__name__, flush=True)
                continue
            f.write(json.dumps({"id": x["id"], "model": model, **a}) + "\n")
            f.flush()
            n += 1
    left = len(rows) - len(done) - n
    print(f"{model}: {n} answered, {left} left", flush=True)
    return left


def gold(rows: list[dict], answers: dict[str, list[dict]]) -> dict:
    """Variant -> {relation, status, kind}; status unanimous (all three panel models agree and call it grammatical)
    or contested."""
    out = {}
    for x in rows:
        got = [a for m in PANEL for a in answers.get(m, []) if a["id"] == x["id"]]
        if len(got) < len(PANEL):
            continue
        rels = [a["relation"] for a in got]
        gram = all(a["grammatical"] for a in got)
        if not any(a["grammatical"] for a in got):
            continue
        status = "unanimous" if len(set(rels)) == 1 and gram else "contested"
        out.setdefault(x["claim"], []).append(
            {
                "variant": x["variant"],
                "kind": x["kind"],
                "relations": rels,
                "relation": max(set(rels), key=rels.count),
                "status": status,
            }
        )
    return out


def load_gold(path: Path = GOLD) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["variants", "panel", "gold"])
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--model")
    ap.add_argument("--minutes", type=float, default=40)
    ap.add_argument("--babel-calls", type=int, default=300)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    if a.cmd == "variants":
        claims = generator.train_facts(TRAIN)[1]
        rows = variants(claims, random.Random(a.seed))
        fill_glosses(rows, a.babel_calls)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
        kinds: dict[str, int] = {}
        for x in rows:
            kinds[x["kind"]] = kinds.get(x["kind"], 0) + 1
        print(len(rows), "variants", kinds)
    elif a.cmd == "panel":
        rows = [json.loads(x) for x in a.files[0].open(encoding="utf-8")]
        out = a.files[0].with_name(f"panel-{a.model.replace(':', '_').replace('/', '_')}.jsonl")
        panel(rows, a.model, out, a.minutes)
    else:
        rows = [json.loads(x) for x in a.files[0].open(encoding="utf-8")]
        answers = {}
        for m in PANEL:
            p = a.files[0].with_name(f"panel-{m.replace(':', '_').replace('/', '_')}.jsonl")
            answers[m] = [json.loads(x) for x in p.open(encoding="utf-8")] if p.exists() else []
        g = gold(rows, answers)
        a.out.write_text(json.dumps(g, indent=1), encoding="utf-8")
        flat = [v for vs in g.values() for v in vs]
        un = [v for v in flat if v["status"] == "unanimous"]
        print(
            f"{len(flat)} judged, {len(un)} unanimous ({len(un) / max(1, len(flat)):.2f}), SAME unanimous "
            f"{sum(v['relation'] == 'SAME' for v in un)}"
        )
        by: dict[str, list[int]] = {}
        for v in flat:
            by.setdefault(v["kind"], [0, 0])
            by[v["kind"]][0] += 1
            by[v["kind"]][1] += v["status"] == "unanimous"
        print({k: f"{u}/{n}" for k, (n, u) in by.items()})


if __name__ == "__main__":
    main()
