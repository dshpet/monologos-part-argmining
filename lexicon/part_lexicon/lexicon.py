# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Attack lexicon: every dictionary way of doubting (or vouching for) a witness, labelled by open models.

Stages, each writing JSONL under --dir (default ./lexicon-run):

    harvest   candidates.jsonl   expressions with gloss, examples and source, from WordNet (seed synsets and their
                                 neighbours), Moby Thesaurus rows of the seeds, Wiktionary (kaikki.org English: senses
                                 whose gloss matches GLOSS_RE, and synonyms of seeds), FrameNet 1.7 lexical units of
                                 FRAMES with exemplar sentences, Collins Dictionary and Thesaurus 2021 and the Oxford
                                 Dictionary of Idioms 2010 (Collins entries whose gloss matches GLOSS_RE; every idiom), phrase sections of
                                 the Oxford Dictionary of English 2010 and McGraw-Hill's idioms 2005 (gloss filter)
    extend    candidates.jsonl   appends the rows of further harvesters (default: CLDR emoji annotations with the
                                 slang senses of EMOJI_SLANG, and every Wiktionary proverb), keeping existing ids
    screen    screened.jsonl     one open model per batch: can a witness use this sense about another witness, and
                                 which aspect (honesty, reliability, motive, consistency, competence, truth of the
                                 statement, corroboration, vouching, none)
    expand    sentences.<m>.jsonl open models of several families write witness sentences ({A} about {B}) with the
                                 expression in varied constructions (plain, reported, quoted, passive, negated,
                                 hedged, idiomatic); each row records its family, for leave-one-family-out folds
    judge     votes.<m>.jsonl    a panel of open models labels each sentence with the gen2 scheme, a confidence and
                                 metadata (aspect, intensity, negated, hedged, figurative, register, target)
    export    lexicon.jsonl      label distribution per sentence (one vote per panel model), p_attack per
              wording-lex-<fam>.json   attack policy, agreement; wording lists per expanding family for gen2 render
                                 (sentences whose top label has share >= --keep)

    python -m part_lexicon harvest --sources sources.json
    python -m part_lexicon screen --model qwen3.6:35b-a3b
    python -m part_lexicon expand --models gemma4:26b,mistral-small3.2:24b,...
    python -m part_lexicon judge --models qwen3.6:35b-a3b,gemma4:26b,gpt-oss:20b
    python -m part_lexicon export
    python -m part_lexicon stats

Input files come from sources.json (or --source KEY=PATH), keyed by source tag; a source without a file is skipped
with a one-line notice. Model calls go through part_lexicon.llm (cached by prompt under --cache), so a stage stopped
by a time limit resumes where it was. Definitions from the dictionaries and books are copyrighted: they stay in the
local run folder and are never published; released lexicon rows carry only the expression, the open-model sentences
and the labels.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from . import gen2, llm
from .sources import configure, load_sources
from .sources import src as path_of

RUN_DIR = Path("lexicon-run")  # the run folder (--dir); the brainstorm harvester reads its brainstorm.*.jsonl
HOLDER_THEMES = {"Lying": "lying, deceiving", "Bribery": "bribery, being paid", "Cheating": "cheating, dishonesty",
                 "Drunkenness": "drunkenness", "Mental illness": "mental illness",
                 "Narcotics": "taking narcotics"}
HOLDER_HEADS = set(HOLDER_THEMES) | {"Male Genitalia", "Intoxicants"} | set("""Age Aircraft Animals Bankruptcy Breasts Brothels Charity Clothing Contraception
Copulation Cosmetics Cowardice Cuckoldry Death Defecation Dismisssal Education Employment Entertainment Espionage Farting
Funerals Gambling Illegitimacy Lavatories Masturbation Menstruation Nakedness Pharmaceuticals Obesity Police Politics
Pornography Pregnancy Prison Prostitution Race Stealing Sweat Urination Vulgarisms Warfare""".split())
PROSE = {  # books on testimony, deception and cross-examination: sentences that attack or vouch for a person
    "walton-wte": "Walton, Witness Testimony Evidence (2008), PDF",
    "walton-character": "Walton, Character Evidence: An Abductive Theory (2006), PDF",
    "walton-adhominem": "Walton, Ad Hominem Arguments (2009), EPUB",
    "vrij": "Vrij, Detecting Lies and Deceit, 2nd ed. (2008), PDF",
    "pozner": "Pozner and Dodd, Cross-Examination: Science and Techniques, 2nd ed., PDF",
    "wigmore": "Wigmore, The Principles of Judicial Proof (1913), plain-text OCR",
}  # tag -> the book; each tag is also the source key of the book's file in sources.json
CUE_RE = re.compile(  # attack or vouching cues, without the topic words (witness, testimony, evidence) GLOSS_RE has
    r"\b(li(e|es|ed|ar|ars)|lying|untru\w*|false\w*|deceiv\w*|deceit\w*|dishonest\w*|honest\w*|insincer\w*|"
    r"mislead\w*|fabricat\w*|perjur\w*|untrustworth\w*|trustworth\w*|unreliab\w*|reliable|credib\w*|"
    r"incredib\w*|bias\w*|partial|prejudic\w*|motive|bribe\w*|corrupt\w*|contradict\w*|inconsisten\w*|"
    r"exaggerat\w*|embellish\w*|distort\w*|invent\w*|mistaken|drunk\w*|intoxicat\w*|could not (?:see|hear)|"
    r"(?:was|were) not (?:there|present)|poor (?:eyesight|memory)|imagin\w*|vouch\w*|discredit\w*|impeach\w*|"
    r"evasive|grudge|revenge|paid)\b", re.I)
PERSON_RE = re.compile(r"\b(witness\w*|he|she|they|him|her|them|his|their|someone|a person|the accused|defendant|"
                       r"plaintiff|accuser|informant|testif\w*|deponent)\b", re.I)

SEEDS = """lie liar lying untruth falsehood false deceive deceit deceitful deception dishonest dishonesty insincere
mislead misleading fabricate fabrication invent perjury perjurer fraud fraudulent fake cheat hoax bluff pretend feign
exaggerate embellish distort untrustworthy trustworthy trust distrust mistrust reliable unreliable credible incredible
credibility believe unbelievable dubious doubtful questionable suspect shady biased bias partial partisan prejudiced
motive bribe bribed corrupt venal contradict contradiction inconsistent inconsistency waver equivocate evasive
mistaken wrong confused incompetent unqualified drunk intoxicated delusional senile forgetful imagine hallucinate
gullible naive hearsay rumour unverified uncorroborated unconfirmed corroborate verify confirm vouch honest truthful
sincere candid frank accurate truth veracity accuse allege discredit impeach""".split()

GLOSS_RE = re.compile(
    r"\b(li(e|es|ed|ar|ars)|lying|untruth\w*|false\w*|deceiv\w*|decept\w*|deceit\w*|dishonest\w*|honest\w*|"
    r"insincer\w*|sincer\w*|mislead\w*|fabricat\w*|perjur\w*|trust\w*|distrust\w*|reliab\w*|unreliab\w*|credib\w*|"
    r"credence|credulous|believ\w*|unbeliev\w*|truth\w*|untrue|veracity|bias\w*|partial\w*|partisan|prejudic\w*|"
    r"ulterior|bribe\w*|corrupt\w*|contradict\w*|inconsisten\w*|exaggerat\w*|embellish\w*|distort\w*|fraud\w*|"
    r"cheat\w*|hoax\w*|bluff\w*|pretend\w*|feign\w*|dissembl\w*|equivocat\w*|evasive\w*|mistaken|"
    r"incompeten\w*|testimon\w*|witness\w*|corroborat\w*|uncorroborat\w*|verif\w*|unverif\w*|vouch\w*|accus\w*|"
    r"alleg\w*|discredit\w*|dubious|doubt\w*|suspicio\w*|hearsay|rumou?r\w*|gullib\w*|delusion\w*|hallucinat\w*|"
    r"humbug|spin|disinform\w*|misinform\w*|bullshit\w*|bunk\w*)\b", re.I)
SKIP_TAGS = {"obsolete", "archaic", "rare", "nonstandard", "misspelling", "alt-of", "form-of"}
POS = {"adj", "noun", "verb", "phrase", "prep_phrase", "adv", "intj", "proverb", "name"}
FRAMES = ["Prevarication", "Intentional_deception", "Deception_scenario", "Deception_success", "Trust", "Reliance",
          "Correctness", "Certainty", "Judgment", "Judgment_communication", "Judgment_direct_address", "Evidence",
          "Affirm_or_deny", "Partiality", "Suspicion", "Unattributed_information", "Awareness", "Expertise",
          "Mental_property", "Intoxication", "Perception_experience", "Opinion", "Statement", "Reveal_secret",
          "Manipulation", "Bungling", "Verdict"]

ASPECTS = ["honesty", "reliability", "motive", "consistency", "competence", "truth_of_statement", "corroboration",
           "vouching", "none"]
LABELS = gen2.ATTACK_LABELS[2:] + gen2.SAFE_LABELS  # SINC CRED BIAS INCONS COMP CONTRA WEAK SUPPORT NEG OTHER
CONSTRUCTIONS = ["plain", "reported", "quoted", "passive", "cleft", "negated", "hedged", "idiomatic", "question",
                 "nominal"]


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s))).strip()


def jl_write(path: Path, rows) -> int:
    n = 0
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def jl_read(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.open()] if path.exists() else []


# ---------------------------------------------------------------- harvest

def _oewn():
    """Open English WordNet through the `wn` package, from the data directory of source `wordnet` (None if absent)."""
    d = path_of("wordnet")
    if d is None:
        return None
    import wn

    wn.config.data_directory = d
    try:
        return wn.Wordnet("oewn")
    except wn.Error as e:
        print(f"skip wordnet: {e}", file=sys.stderr)
        return None


def h_wordnet():
    en = _oewn()
    if en is None:
        return
    seen = set()
    for seed in SEEDS:
        for ss in en.synsets(seed):
            group = [ss] + ss.get_related("similar") + ss.hyponyms() + ss.get_related("also")
            for s in group:
                if s.id in seen:
                    continue
                seen.add(s.id)
                gloss = s.definition() or ""
                for w in s.lemmas():
                    yield {"expr": w.replace("_", " "), "pos": s.pos, "gloss": gloss, "examples": s.examples(),
                           "src": "wordnet", "seed": seed}


def h_moby():
    moby = path_of("moby")
    if moby is None:
        return
    seeds = set(SEEDS)
    for line in moby.open(encoding="latin-1"):
        head, *rest = line.rstrip("\n").split(",")
        if head.lower() in seeds:
            for w in rest:
                yield {"expr": w, "pos": "", "gloss": f"synonym of {head}", "examples": [], "src": "moby",
                       "seed": head}


def h_wiktionary():
    wikt = path_of("wiktionary")
    if wikt is None:
        return
    seeds = set(SEEDS)
    for line in wikt.open():
        e = json.loads(line)
        if e.get("lang_code") not in (None, "en") or e.get("pos") not in POS:
            continue
        word = e.get("word", "")
        is_seed = word.lower() in seeds
        for s in e.get("senses", []):
            tags = set(s.get("tags", []))
            if tags & SKIP_TAGS:
                continue
            gloss = "; ".join(s.get("glosses", []))
            if not gloss or not (is_seed or GLOSS_RE.search(gloss)):
                continue
            ex = [x.get("text", "") for x in s.get("examples", [])][:3]
            yield {"expr": word, "pos": e.get("pos"), "gloss": gloss, "examples": ex, "src": "wiktionary",
                   "tags": sorted(tags)[:6]}
        if is_seed:
            for syn in e.get("synonyms", []):
                yield {"expr": syn.get("word", ""), "pos": e.get("pos"), "gloss": f"synonym of {word}",
                       "examples": [], "src": "wiktionary-syn", "seed": word}


def h_framenet():
    import xml.etree.ElementTree as ET

    fn_dir = path_of("framenet")
    if fn_dir is None:
        return
    ns = {"fn": "http://framenet.icsi.berkeley.edu"}
    for fr in FRAMES:
        p = fn_dir / "frame" / f"{fr}.xml"
        if not p.exists():
            continue
        root = ET.parse(p).getroot()
        fdef = norm(root.findtext("fn:definition", "", ns))[:300]
        for lu in root.findall("fn:lexUnit", ns):
            name, luid = lu.get("name", ""), lu.get("ID")
            word, _, pos = name.rpartition(".")
            luf = fn_dir / "lu" / f"lu{luid}.xml"
            gloss, ex = norm(lu.findtext("fn:definition", "", ns)), []
            if luf.exists():
                lr = ET.parse(luf).getroot()
                for sent in lr.iter("{http://framenet.icsi.berkeley.edu}text"):
                    if sent.text and len(ex) < 4:
                        ex.append(sent.text.strip())
            yield {"expr": word, "pos": pos, "gloss": gloss or fdef, "examples": ex, "src": "framenet",
                   "frame": fr}


def h_collins():
    collins = path_of("collins")
    if collins is None:
        return
    z = zipfile.ZipFile(collins)
    for n in z.namelist():
        if not n.endswith(".xhtml"):
            continue
        for art in re.findall(r'<article class="entry">(.*?)</article>', z.read(n).decode("utf8", "ignore"), re.S):
            hm = re.search(r"<dfn>(.*?)</dfn>", art)
            head = norm(hm.group(1)) if hm else ""
            for chunk in re.split(r"<br/>\s*<b>\d+</b>", art)[1:] or [art]:
                phrase = re.match(r"\s*(?:<!--.*?-->)?\s*<b>(.*?)</b>", chunk)
                expr = norm(phrase.group(1)) if phrase else head
                syn = re.search(r"SYNONYMS</small>:\s*(.*?)(?:<br/>|$)", chunk, re.S)
                text = norm(chunk.split("◇")[0])
                gloss = text[len(expr):].strip() if phrase else text
                ex = [norm(x) for x in re.findall(r'<span class="ex">(.*?)</span>', chunk)]
                syns = [w.strip() for w in norm(syn.group(1)).split(",")] if syn else []
                if GLOSS_RE.search(gloss) or head.lower() in SEEDS:
                    yield {"expr": expr, "pos": "", "gloss": gloss[:300], "examples": ex, "src": "collins",
                           "synonyms": syns}
                    for w in syns:
                        yield {"expr": w, "pos": "", "gloss": f"synonym of {expr}: {gloss[:120]}", "examples": [],
                               "src": "collins-syn", "seed": expr}


def h_idioms():
    idioms = path_of("oxford-idioms")
    if idioms is None:
        return
    z = zipfile.ZipFile(idioms)
    for n in z.namelist():
        if not n.endswith(".html"):
            continue
        s = z.read(n).decode("utf8", "ignore")
        for m in re.finditer(r'<div class="calibre_7"[^>]*>(.*?)</div><div class="calibre_8">(.*?)</div>', s, re.S):
            expr, body = norm(m.group(1)), m.group(2)
            gloss = norm(re.split(r'<br class="calibre2"/>', body)[0])
            ex = [norm(x) for x in re.findall(r'<span class="italic">([^<]{30,300})</span>', body)][-2:]
            if gloss:  # every idiom goes to the screen: idiom glosses rarely name the property ("dissimulating")
                yield {"expr": expr[0] + expr[1:].lower() if expr.isupper() else expr, "pos": "idiom",
                       "gloss": gloss[:300], "examples": ex, "src": "oxford-idioms"}


def h_ode():
    """Phrase and phrasal-verb sections of the Oxford Dictionary of English 2010 (gloss filter applied)."""
    ode = path_of("ode")
    if ode is None:
        return
    block = re.compile(r"</?(?:div|blockquote|p|li|h\d)[^>]*>")
    z = zipfile.ZipFile(ode)
    for n in z.namelist():
        if not n.endswith(".html"):
            continue
        lines = [norm(x) for x in block.sub("\n", z.read(n).decode("utf8", "ignore")).split("\n")]
        mode, cur, bullet, out = False, None, False, []
        for x in (x for x in lines if x):
            if x in ("phrases", "phrasal verbs"):
                mode, cur = True, None
                continue
            if not mode or re.fullmatch(r"[IVX]+\.|\d+\.|[a-z]\.", x) or x.startswith("[") or re.fullmatch(r"‹[^›]*›", x):
                continue
            if x.startswith("–") or x == "derivatives" or x.startswith("/"):
                mode, cur = False, None
                continue
            if x == "•":
                bullet = True
                continue
            if x.startswith("•") or bullet:
                bullet = False
                if cur:
                    cur["examples"].append(x.lstrip("• "))
                continue
            if cur and not cur["gloss"]:
                cur["gloss"] = re.sub(r"‹[^›]*›", "", x).strip()
            elif len(x.split()) <= 10 and not x.endswith("."):
                cur = {"expr": x, "gloss": "", "examples": []}
                out.append(cur)
        for o in out:
            if o["gloss"] and GLOSS_RE.search(o["gloss"]):
                yield {**o, "examples": o["examples"][:3], "pos": "phrase", "src": "ode"}


def h_holder():
    """Holder, A Dictionary of Euphemisms (2002): the thematic index's sections on lying, bribery, cheating,
    drunkenness, intoxicants, mental illness and narcotics (euphemisms for what a witness may be accused of)."""
    import subprocess

    holder = path_of("holder")
    if holder is None:
        return
    lines = subprocess.run(["pdftotext", str(holder), "-"], capture_output=True, text=True).stdout.split("\n")
    start = max(i for i, x in enumerate(lines) if x.strip() == "Thematic Index")
    theme, buf = None, ""
    for x in (x.strip() for x in lines[start:]):
        if x in HOLDER_HEADS:
            theme, buf = (x if x in HOLDER_THEMES else None), ""
            continue
        if not theme or not x or x.isdigit() or "|" in x:
            continue
        x = (buf + " " + x).strip() if buf else x
        if re.search(r"\b(the|of|to|at|a|an|in|with|from|and)$", x):
            buf = x
            continue
        buf = ""
        expr = re.sub(r"\s+at\s+.*$|\d+$", "", x).strip()
        if expr:
            yield {"expr": expr, "pos": "euphemism", "gloss": f"euphemism for {HOLDER_THEMES[theme]}",
                   "examples": [], "src": "holder"}


def h_oawt():
    """Oxford American Writer's Thesaurus, 3rd ed. 2012 (OCR text layer): senses of seed headwords, and senses whose
    usage example or headword matches GLOSS_RE; each synonym is a candidate with the sense's example as context."""
    import subprocess

    oawt = path_of("oawt")
    if oawt is None:
        return
    text = subprocess.run(["pdftotext", str(oawt), "-"], capture_output=True, text=True).stdout
    text = re.sub(r"-\n(?=[a-z])", "", text).replace("\n", " ")
    seeds = set(SEEDS)
    for m in re.finditer(r"(?:^|\s)([a-z][a-z' -]{1,30}?) > (noun|verb|adjective|adverb|exclamation|phrase)\b(.*?)"
                         r"(?=\s[a-z][a-z' -]{1,30}? > (?:noun|verb|adjective|adverb|exclamation|phrase)\b|$)",
                         text, re.S):
        head, pos, body = m.group(1).strip(), m.group(2), m.group(3)
        for sense in re.split(r"\s\d+\s", " " + body):
            sense = re.split(r"ANTONYMS|WORD (?:LINKS|TOOLBOX|NOTE)|CHOOSE THE RIGHT WORD|USAGE", sense)[0].strip()
            if ":" not in sense:
                continue
            ex, syns = sense.split(":", 1)
            if not (head in seeds or GLOSS_RE.search(ex) or GLOSS_RE.search(head)):
                continue
            for w in re.split(r"[,;]\s*", syns):
                w = re.sub(r"^(?:informal|formal|literary|archaic|dated|vulgar slang|British)\s+", "", w.strip(" ."))
                if w and len(w) < 40:
                    yield {"expr": w, "pos": pos, "gloss": f"synonym of {head}: {ex.strip()[:150]}", "examples": [],
                           "src": "oawt", "seed": head}


def h_cobuild():
    """Collins COBUILD Idioms Dictionary 2011 (OCR): definitions of the form "If someone X, they Y" whose Y matches
    GLOSS_RE; the if-clause is the expression in use."""
    import subprocess

    cobuild = path_of("cobuild")
    if cobuild is None:
        return
    t = re.sub(r"\s+", " ", subprocess.run(["pdftotext", str(cobuild), "-"], capture_output=True, text=True).stdout)
    for m in re.finditer(r"If ((?:you|someone|something|a person|people)[^.]{5,160}?), ((?:you|they|he|she|it|this|"
                         r"that)[^.]{3,220}\.)", t):
        if GLOSS_RE.search(m.group(2)):
            yield {"expr": m.group(1), "pos": "idiom", "gloss": m.group(2), "examples": [], "src": "cobuild"}


def h_lawdict():
    """Oxford Dictionary of Law, 10th ed. 2022: entries on witnesses, evidence, credibility and impeachment."""
    lawdict = path_of("lawdict")
    if lawdict is None:
        return
    law = re.compile(r"\b(witness\w*|testimon\w*|credib\w*|impeach\w*|perjur\w*|evidence|hearsay|"
                     r"corroborat\w*|bias\w*|inconsistent|character|cross-examin\w*|deceiv\w*|lie|lying)\b", re.I)
    z = zipfile.ZipFile(lawdict)
    for n in z.namelist():
        if "part" not in n:
            continue
        for m in re.finditer(r'<span class="chaptersubt">\s*<a[^>]*>(.*?)</a></span>(.*?)(?=<span class="chaptersubt">|$)',
                             z.read(n).decode("utf8", "ignore"), re.S):
            head, body = norm(m.group(1)), norm(m.group(2))
            if law.search(head) or len(law.findall(body)) >= 2:
                yield {"expr": head, "pos": "legal", "gloss": body[:300], "examples": [], "src": "lawdict"}


def _book_text(path: Path) -> str:
    import subprocess

    if path.suffix == ".txt":
        return path.read_text(errors="ignore")
    if path.suffix == ".epub":
        z = zipfile.ZipFile(path)
        return " ".join(norm(z.read(n).decode("utf8", "ignore")) for n in z.namelist() if n.endswith(("html", "htm")))
    return subprocess.run(["pdftotext", str(path), "-"], capture_output=True, text=True).stdout


def h_prose(cap: int = 800):
    """Sentences from books on testimony, deception and cross-examination that say something about a person's
    honesty, reliability, motive or knowledge: the cue phrase (with four words around it) is the expression, the
    sentence its context. At most `cap` per book, sentences naming a witness first."""
    for tag in PROSE:
        path = path_of(tag)
        if path is None:
            continue
        t = re.sub(r"-\s*\n\s*(?=[a-z])", "", _book_text(path))
        sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", re.sub(r"\s+", " ", t))
        picked = []
        for sent in sents:
            if not 40 <= len(sent) <= 260 or not PERSON_RE.search(sent):
                continue
            m = CUE_RE.search(sent)
            if not m:
                continue
            words = sent.split()
            pos = len(sent[: m.start()].split())
            expr = " ".join(words[max(0, pos - 4): pos + 5])
            picked.append((0 if re.search(r"witness", sent, re.I) else 1, expr, sent))
        picked.sort(key=lambda x: x[0])
        for _, expr, sent in picked[:cap]:
            yield {"expr": expr, "pos": "corpus", "gloss": sent, "examples": [sent], "src": f"book-{tag}"}


def h_transcripts(cap: int = 2500):
    """Utterances from court transcripts (transcripts.py, source `transcripts`: Old Bailey Proceedings, CC BY-NC 4.0;
    ICTY Tadić): cross-examination first; oath formulas and literal "lying down" left out. Context seeds for expand,
    never released."""
    tdir = path_of("transcripts")
    if tdir is None:
        return
    for path in sorted(tdir.glob("*.jsonl")):
        rows = jl_read(path)
        rows = [r for r in rows if not re.search(r"under (?:the )?oath|lying (?:down|on|in)|sworn in", r["text"], re.I)]
        rows.sort(key=lambda r: {"cross": 0, "defence": 1, "re": 2}.get(r.get("phase", ""), 3))
        for r in rows[:cap]:
            m = CUE_RE.search(r["text"]) or GLOSS_RE.search(r["text"])
            if not m:
                continue
            words = r["text"].split()
            pos = len(r["text"][: m.start()].split())
            yield {"expr": " ".join(words[max(0, pos - 4): pos + 5]), "pos": "transcript", "gloss": r["text"][:300],
                   "examples": [r["text"][:300]], "src": f"court-{path.stem}", "phase": r.get("phase")}


def h_spears():
    """McGraw-Hill's Dictionary of American Idioms and Phrasal Verbs 2005 (gloss filter applied)."""
    spears = path_of("spears")
    if spears is None:
        return
    z = zipfile.ZipFile(spears)
    for n in z.namelist():
        if not n.endswith(".html"):
            continue
        for p in re.findall(r'<p class="indenthanging">(.*?)</p>', z.read(n).decode("utf8", "ignore"), re.S):
            parts = re.split(r'<img[^>]*>', p)
            head = parts[0]
            m = re.match(r"(.*?)(?:<em>(?:Fig|Lit|Euph|Inf|Sl|Rur|Prov|Cliché)\.?</em>|<strong>1</strong>)", head, re.S)
            expr = norm(m.group(1) if m else re.split(r"</strong>", head)[0])
            gloss = norm(head[len(m.group(1)):] if m else head)
            ex = [norm(x) for x in parts[1:3]]
            if expr and GLOSS_RE.search(gloss):
                yield {"expr": expr, "pos": "idiom", "gloss": gloss[:300], "examples": ex, "src": "spears"}


EMOJI_RE = re.compile(r"\b(li(e|ar|es)|lying|pinocchio|fake|snake|serpent|clown|sly|sneaky|devious|cunning|cheat\w*|"
                      r"distrust|skeptic\w*|suspicious|doubt\w*|eyeroll|rolling eyes|red flag|rat|mask|two-faced|"
                      r"see-no-evil|hear-no-evil|monkey|drunk|woozy|dizzy|confused|zany|money|bribe|halo|angel|"
                      r"innocent|honest|true|truth|hundred|100|check|thumbs|handshake|cross mark|no entry|shush\w*|"
                      r"zipper|thinking|raised eyebrow|nerd|glasses|blind|sleep\w*|clueless|shrug\w*|judge|scales)\b",
                      re.I)
EMOJI_SLANG = {  # internet senses CLDR's keywords lack; hand-written, so their rows carry src "emoji-slang"
    "🧢": "slang: cap, a lie; a cap emoji after a statement says it is a lie, 'no cap' says it is true",
    "🐍": "slang: a snake, a treacherous person who cannot be trusted",
    "🤡": "slang: a clown, a fool whose word counts for nothing",
    "🚩": "slang: a red flag, a warning sign that someone is not to be trusted",
    "🐀": "slang: a rat, an informer who betrays and lies",
    "🎭": "slang: two-faced, acting a part, insincere",
    "💰": "slang: paid, bought off, testifying for money",
    "🙄": "slang: eye roll, disbelief in what someone says",
    "🤥": "lying face: someone is lying (Pinocchio's growing nose)",
    "💯": "slang: one hundred percent, completely true or honest",
    "😇": "slang: innocent as an angel, honest",
    "🍻": "slang: drunk, had too many drinks to see straight",
    "🙈": "slang: saw nothing, was not looking",
    "🤐": "slang: keeping quiet, hiding something",
    "🥴": "slang: woozy, drunk or confused",
    "🤨": "slang: raised eyebrow, suspicion of what someone says",
}


def h_cldr():
    """Unicode CLDR English emoji annotations: emoji whose keywords touch lying, trust, doubt, money, drink or
    vouching, with their keywords as the gloss; plus EMOJI_SLANG senses."""
    cldr = path_of("cldr")
    if cldr is None:
        return
    kw, tts = {}, {}
    for m in re.finditer(r'<annotation cp="([^"]+)"( type="tts")?>([^<]*)</annotation>', cldr.read_text()):
        (tts if m.group(2) else kw)[m.group(1)] = html.unescape(m.group(3))
    for cp, words in kw.items():
        name = tts.get(cp, "")
        if EMOJI_RE.search(words) or EMOJI_RE.search(name):
            yield {"expr": cp, "pos": "emoji", "gloss": f"emoji {name}: {words}", "examples": [], "src": "cldr"}
    for cp, gloss in EMOJI_SLANG.items():
        yield {"expr": cp, "pos": "emoji", "gloss": gloss, "examples": [], "src": "emoji-slang"}


def h_proverbs():
    """Every English proverb of the Wiktionary dump (pos proverb), with its glosses; the screen decides use."""
    wikt = path_of("wiktionary")
    if wikt is None:
        return
    for line in wikt.open():
        if '"pos": "proverb"' not in line:
            continue
        e = json.loads(line)
        if e.get("pos") != "proverb" or e.get("lang_code") not in (None, "en"):
            continue
        for sn in e.get("senses", []):
            gloss = "; ".join(sn.get("glosses", []))
            if gloss and not set(sn.get("tags", [])) & SKIP_TAGS:
                yield {"expr": e["word"], "pos": "proverb", "gloss": gloss,
                       "examples": [x.get("text", "") for x in sn.get("examples", [])][:2], "src": "wiktionary-proverb"}


# ---------------------------------------------------------------- extend: the open lexicon resources
# The first harvest reached senses through GLOSS_RE (lying, trust, truth, bias...). The regexes below reach the other
# aspects the PART tagger misread in a probe: competence (drink, drugs, sleep, sight, hearing, memory,
# confusion, distance), falsity of content without blame, weak doubt (unconfirmed, alleged, hearsay) and the positive
# side (sober, lucid, consistent, accurate, dependable). Each match is tagged with the aspect it hints at (`hint`).

COMP_RE = re.compile(
    r"\b(drunk(?:en|enness|ard)?|intoxicat\w*|inebriat\w*|tipsy|sozzled|hung ?over|hangover|under the influence|"
    r"alcoholi\w*|liquor|high on|stoned|narcoti\w*|drugged|sedated|asleep|sleepy|half-asleep|drows\w*|dozing|"
    r"unconscious\w*|dazed|stupor|groggy|befuddl\w*|disorient\w*|delirious|delirium|hallucinat\w*|dementia|demented|"
    r"senil\w*|amnesi\w*|forgetful\w*|poor memory|memory loss|loss of memory|blackout|black out|eyesight|"
    r"short-sighted|shortsighted|near-sighted|nearsighted|myopi\w*|blind(?:ness|ed)?|partially sighted|"
    r"impaired vision|poor vision|visual impairment|deaf(?:ness)?|hard of hearing|hearing loss|impaired hearing|"
    r"inattent\w*|distracted|absent-minded\w*|absentminded\w*|daydream\w*|not paying attention|far away|"
    r"at a distance|out of sight|out of earshot|eyewitness|first-hand|firsthand|second-hand|secondhand|"
    r"lucid\w*|sober\w*|clear-headed|compos mentis|deranged|psychotic|confused)\b", re.I)
CONTENT_RE = re.compile(
    r"\b(inaccura\w*|incorrect\w*|erroneous\w*|mistaken\w*|in error|unfounded|ill-founded|groundless|baseless|"
    r"without (?:basis|foundation)|faulty|flawed|misremember\w*|misrecollect\w*|misperceiv\w*|misheard|"
    r"misidentif\w*|confabulat\w*|inexact|imprecise|accurate\w*|accuracy|correct(?:ly)? (?:remember|recall)\w*|"
    r"honest mistake|innocent mistake|wrong(?:ly)? (?:about|in)|got it wrong|mixed up)\b", re.I)
WEAK_RE = re.compile(
    r"\b(unconfirm\w*|unverif\w*|uncorroborat\w*|unsupported|unattested|unsubstantiat\w*|unproven|anecdot\w*|"
    r"hearsay|rumou?r\w*|speculat\w*|conjectur\w*|surmis\w*|supposition|alleg\w*|purport\w*|so-called|"
    r"supposed(?:ly)?|ostensib\w*|questionab\w*|debatab\w*|disputab\w*|moot|tentativ\w*|inconclusive|"
    r"not proven|no evidence|lack of evidence|word against)\b", re.I)
SUPPORT_RE = re.compile(
    r"\b(dependab\w*|upright|upstanding|reputab\w*|plausib\w*|consisten\w*|coheren\w*|level-headed|"
    r"straight shooter|on the level|above board|forthright|aboveboard|legit\w*|genuine\w*|bona fide|"
    r"good character|of good repute|integrity|probity|candou?r\w*|vouch\w*|corroborat\w*|confirm\w*|"
    r"steadfast|sound mind|sharp memory|good memory|reliable|trustworthy|truthful\w*|honest\w*)\b", re.I)
HINTS = [("competence", COMP_RE), ("truth_of_statement", CONTENT_RE), ("corroboration", WEAK_RE),
         ("vouching", SUPPORT_RE)]
EXT_RE = re.compile("|".join(f"(?:{rx.pattern})" for _, rx in HINTS), re.I)
ALL_RE = re.compile(f"(?:{GLOSS_RE.pattern})|(?:{EXT_RE.pattern})", re.I)


def hint(text: str) -> str:
    """The aspect a gloss hints at ("" for none): the first of HINTS that matches, else "attack" for GLOSS_RE."""
    for name, rx in HINTS:
        if rx.search(text):
            return name
    return "attack" if GLOSS_RE.search(text) else ""


# seed words of the new aspects, for the relational sources (PPDB, ConceptNet): search keys, never training text
EXT_SEEDS = """drunk tipsy intoxicated inebriated hammered wasted plastered sloshed stoned high drugged sober asleep
sleepy drowsy groggy dazed unconscious blind deaf nearsighted shortsighted myopic forgetful senile amnesia confused
disoriented delirious hallucinating distracted inattentive absentminded lucid hearsay secondhand firsthand eyewitness
inaccurate incorrect erroneous mistaken wrong unfounded baseless groundless unsubstantiated unproven unconfirmed
unverified uncorroborated unsupported alleged supposedly dubious questionable consistent coherent credible reliable
trustworthy dependable honest truthful sincere accurate genuine legit upright vouch corroborated confirmed
plausible believable""".split()
PHRASE_SEEDS = ["not true", "is lying", "was lying", "made up", "making it up", "telling the truth",
                "told the truth", "not telling the truth", "under the influence", "could not see", "could n't see",
                "was not there", "was n't there", "no evidence", "not corroborated", "not reliable", "not credible",
                "can not be trusted", "can not be believed", "changed his story", "changed her story",
                "not in a position", "too far away", "poor eyesight", "bad memory", "honest mistake", "got it wrong",
                "is mistaken", "was mistaken", "is wrong", "is inaccurate", "is consistent", "is credible",
                "is honest", "is reliable", "has no reason to lie", "has a grudge", "was paid", "was drunk",
                "was asleep", "was high"]


def _wikt_index(words: set[str]) -> dict[str, list[dict]]:
    """English Wiktionary senses (not obsolete/archaic/rare/misspelt) of the given words, by lower-cased headword.
    A word with an entry but no sense left still gets a key (an empty list): the dictionary knows it."""
    out: dict[str, list[dict]] = {}
    wikt = path_of("wiktionary")
    if wikt is None or not words:
        return out
    word_rx = re.compile(r'"word": "((?:[^"\\]|\\.)*)"')
    with wikt.open() as f:
        for line in f:
            if not any(m.group(1).lower() in words for m in word_rx.finditer(line)):
                continue
            e = json.loads(line)
            w = e.get("word", "").lower()
            if w not in words or e.get("lang_code") not in (None, "en") or e.get("pos") not in POS:
                continue
            senses = out.setdefault(w, [])
            for s in e.get("senses", []):
                tags = set(s.get("tags", []))
                gloss = "; ".join(s.get("glosses", []))
                if gloss and not tags & SKIP_TAGS:
                    senses.append({"pos": e.get("pos"), "gloss": gloss, "tags": sorted(tags)[:6],
                                   "examples": [x.get("text", "") for x in s.get("examples", [])][:2]})
    return out


def _joined(items: list[tuple[str, str, str]], keep_unmatched: bool = False):
    """Word-only sources (word, hint gloss, src) joined with Wiktionary: each sense of the word whose gloss matches
    ALL_RE becomes a row; a word Wiktionary lacks keeps its hint gloss; a word Wiktionary has without a matching
    sense is dropped unless keep_unmatched (relational sources, whose relation to a seed is itself the sense)."""
    idx = _wikt_index({w.lower() for w, _, _ in items})
    for w, gloss, src in items:
        senses = idx.get(w.lower())
        hits = [s for s in senses or [] if ALL_RE.search(s["gloss"])]
        for s in hits[:4]:
            yield {"expr": w, "pos": s["pos"], "gloss": s["gloss"], "examples": s["examples"], "src": src,
                   "tags": s["tags"], "hint": hint(s["gloss"]), "via": gloss}
        if not hits and (senses is None or keep_unmatched):
            yield {"expr": w, "pos": "", "gloss": gloss, "examples": [], "src": src, "hint": hint(gloss)}


def h_wikt_ext():
    """Wiktionary senses whose gloss matches the new aspects' regexes (EXT_RE): drink and drug slang, sleep, sight,
    hearing, memory, confusion; falsity of content; unconfirmed and alleged; the positive words."""
    wikt = path_of("wiktionary")
    if wikt is None:
        return
    for line in wikt.open():
        if not EXT_RE.search(line):
            continue
        e = json.loads(line)
        if e.get("lang_code") not in (None, "en") or e.get("pos") not in POS or "word" not in e:
            continue
        for s in e.get("senses", []):
            tags = set(s.get("tags", []))
            gloss = "; ".join(s.get("glosses", []))
            if gloss and not tags & SKIP_TAGS and EXT_RE.search(gloss):
                yield {"expr": e["word"], "pos": e.get("pos"), "gloss": gloss, "src": "wikt-ext",
                       "examples": [x.get("text", "") for x in s.get("examples", [])][:3], "tags": sorted(tags)[:6],
                       "hint": hint(gloss)}


COMP_SYNSETS = ["drunkenness", "intoxication", "inebriation", "visual impairment", "blindness", "hearing impairment",
                "deafness", "amnesia", "dementia", "delirium", "unconsciousness", "drowsiness", "hallucination",
                "mental confusion", "inattention", "absentmindedness", "myopia", "eye disease", "hangover",
                "drug addiction", "alcoholism", "psychosis"]
COMP_ADJS = ["drunk", "intoxicated", "asleep", "sleepy", "blind", "deaf", "confused", "forgetful", "high", "sober",
             "lucid", "unconscious", "dazed", "nearsighted", "absentminded", "inattentive", "senile"]


def h_wn_comp():
    """WordNet: hyponyms (three levels) of states that keep a witness from perceiving or remembering (drunkenness,
    visual and hearing impairment, amnesia, delirium...) and the similar-to clusters of competence adjectives."""
    en = _oewn()
    if en is None:
        return
    seen: set[str] = set()

    def emit(s, seed):
        if s.id in seen:
            return
        seen.add(s.id)
        for w in s.lemmas():
            yield {"expr": w.replace("_", " "), "pos": s.pos, "gloss": s.definition() or "",
                   "examples": s.examples(), "src": "wordnet-comp", "seed": seed, "hint": "competence"}

    for seed in COMP_SYNSETS:
        for ss in en.synsets(seed, pos="n"):
            level = [ss]
            for _ in range(4):
                nxt = []
                for s in level:
                    yield from emit(s, seed)
                    nxt += s.hyponyms()
                level = nxt
    for seed in COMP_ADJS:
        for ss in en.synsets(seed, pos="a") + en.synsets(seed, pos="s"):
            for s in [ss] + ss.get_related("similar"):
                yield from emit(s, seed)


PPDB_REL = {"Equivalence": "paraphrase", "ForwardEntailment": "a more specific paraphrase",
            "ReverseEntailment": "a more general paraphrase", "Exclusion": "the opposite"}


def ppdb_rows(lines, seeds: set[str], min_score: float = 3.0):
    """(phrase, paraphrase, relation, score) for PPDB 2.0 lines whose phrase is a seed."""
    for line in lines:
        parts = line.split(" ||| ")
        if len(parts) < 6 or parts[1] not in seeds:
            continue
        rel = parts[5].strip()
        m = re.search(r"PPDB2\.0Score=([-\d.]+)", parts[3])
        score = float(m.group(1)) if m else 0.0
        if rel in PPDB_REL and score >= min_score and parts[2] != parts[1]:
            yield parts[1], parts[2], rel, score


def h_ppdb():
    """PPDB 2.0 (size L): paraphrases and opposites (Exclusion) of the seed words and phrases, score >= 3, joined
    with Wiktionary senses where the paraphrase has an entry."""
    import subprocess

    ppdb = path_of("ppdb")
    if ppdb is None:
        return
    seeds = {s.lower() for s in SEEDS + EXT_SEEDS + PHRASE_SEEDS}
    proc = subprocess.Popen(["zcat", str(ppdb)], stdout=subprocess.PIPE, text=True, errors="ignore")
    best: dict[str, tuple[float, str]] = {}
    assert proc.stdout is not None
    for seed, para, rel, score in ppdb_rows(proc.stdout, seeds):
        para = re.sub(r" n't\b", "n't", para.replace(" 's", "'s"))
        if re.search(r"[^\w\s'-]", para) or len(para.split()) > 5:
            continue
        g = f"{PPDB_REL[rel]} of '{seed}' (PPDB score {score:.1f})"
        if para not in best or score > best[para][0]:
            best[para] = (score, g)
    proc.wait()
    yield from _joined([(p, g, "ppdb") for p, (_, g) in sorted(best.items())], keep_unmatched=True)


CN_REL = {"/r/Synonym": "synonym", "/r/Antonym": "antonym", "/r/SimilarTo": "similar to",
          "/r/RelatedTo": "related to", "/r/DistinctFrom": "distinct from"}


def cn_term(uri: str) -> str:
    return uri.split("/")[3].replace("_", " ") if uri.startswith("/c/en/") else ""


def conceptnet_rows(lines, seeds: set[str], min_related: float = 2.0):
    """(seed, other term, relation name) for English ConceptNet edges between a seed and another term; RelatedTo
    edges need weight >= min_related."""
    for line in lines:
        parts = line.split("\t")
        if len(parts) < 5 or parts[1] not in CN_REL:
            continue
        a, b = cn_term(parts[2]), cn_term(parts[3])
        if not a or not b or a == b:
            continue
        if parts[1] == "/r/RelatedTo":
            m = re.search(r'"weight": ([\d.]+)', parts[4])
            if not m or float(m.group(1)) < min_related:
                continue
        if a in seeds:
            yield a, b, CN_REL[parts[1]]
        elif b in seeds:
            yield b, a, CN_REL[parts[1]]


def h_conceptnet():
    """ConceptNet 5.7: English synonyms, antonyms (the other polarity: unreliable -> reliable), similar and strongly
    related terms of the seeds, joined with Wiktionary senses."""
    import subprocess

    conceptnet = path_of("conceptnet")
    if conceptnet is None:
        return
    seeds = {s.lower() for s in SEEDS + EXT_SEEDS}
    proc = subprocess.Popen(["zcat", str(conceptnet)], stdout=subprocess.PIPE, text=True, errors="ignore")
    assert proc.stdout is not None
    got: dict[str, str] = {}
    for seed, other, rel in conceptnet_rows(proc.stdout, seeds):
        if len(other.split()) <= 5 and other not in seeds:
            got.setdefault(other, f"ConceptNet: {rel} '{seed}'")
    proc.wait()
    yield from _joined([(w, g, "conceptnet") for w, g in sorted(got.items())], keep_unmatched=True)


HURTLEX_CATS = {"dmc": "moral and behavioural defects", "re": "felonies, crime and immoral behaviour",
                "svp": "the seven deadly sins", "ddp": "cognitive disabilities", "ddf": "physical disabilities"}


def h_hurtlex():
    """HurtLex EN 1.2 (offensive words): moral defects, crime, deadly sins, cognitive and physical disability (a
    blind or confused witness), joined with Wiktionary senses."""
    p = path_of("hurtlex")
    if p is None:
        return
    items = []
    for line in p.open():
        f = line.rstrip("\n").split("\t")
        if len(f) >= 5 and f[2] in HURTLEX_CATS:
            items.append((f[4], f"offensive word (HurtLex: {HURTLEX_CATS[f[2]]})", "hurtlex"))
    yield from _joined(sorted(set(items)))


EMPATH_CATS = ["deception", "trust", "alcohol", "sleep", "confusion"]
MFD2_CATS = {"3": "fairness virtue", "4": "fairness vice", "5": "loyalty virtue", "6": "loyalty vice"}


def h_empath():
    """Empath categories deception, trust, alcohol, sleep, confusion (word lists), joined with Wiktionary senses."""
    p = path_of("empath")
    if p is None:
        return
    items = []
    for line in p.open():
        cat, *words = line.rstrip("\n").split("\t")
        if cat in EMPATH_CATS:
            items += [(w.replace("_", " "), f"word of the Empath category '{cat}'", "empath") for w in words]
    yield from _joined(sorted(set(items)))


def h_mfd2():
    """Moral Foundations Dictionary 2.0: fairness and loyalty, virtue and vice words, joined with Wiktionary."""
    p = path_of("mfd2")
    if p is None:
        return
    body = p.read_text(errors="ignore").split("%")[-1]
    items = []
    for m in re.finditer(r"([^\t\d%][^\t]*?)\t(\d+)", body):
        if m.group(2) in MFD2_CATS:
            items.append((m.group(1).strip(), f"moral-foundations word ({MFD2_CATS[m.group(2)]})", "mfd2"))
    yield from _joined(sorted(set(items)))


SLANG_STEM_RE = re.compile(
    r"\b(drunk|wasted|hammered|plastered|smashed|sloshed|trashed|lit|faded|stoned|baked|blazed|high|tipsy|buzzed|"
    r"zonked|wrecked|tanked|blotto|liar|lying|lies|lie|cap|capping|fake|phony|phoney|snitch|rat|snake|shady|sketchy|"
    r"sus|legit|trust|honest|fib|fibber|fibbing|bs|bull|bullshit|bluff|spin|blind|sleep|sleepy|zoned|spaced|"
    r"spacey|clueless|tripping|trippin|fishy|crooked|twisted|frontin|fronting|real|truth)\b", re.I)


def h_slang():
    """Slang: SlangSD words (Wu et al. 2016) and Urban Dictionary headwords (word list) built on SLANG_STEM_RE
    stems; Wiktionary senses where it has them, otherwise the headword alone (marked slang, the screen decides)."""
    import zipfile as zf

    sd = path_of("slangsd")
    sent: dict[str, int] = {}
    if sd is not None:
        for line in zf.ZipFile(sd).read("SlangSD.txt").decode("utf8", "ignore").splitlines():
            w, _, s = line.rpartition("\t")
            if w and s.lstrip("-").isdigit():
                sent[w.lower()] = int(s)
    ud = set()
    ud_dir = path_of("urban-dictionary")
    for p in sorted(ud_dir.glob("data/*.data")) if ud_dir else []:
        for line in p.open(errors="ignore"):
            w = line.strip()
            if 0 < len(w) <= 30 and len(w.split()) <= 3 and SLANG_STEM_RE.search(w) and re.fullmatch(r"[A-Za-z' -]+", w):
                ud.add(w.lower())
    items = []
    for w in sorted(ud):
        if w in sent:  # a headword SlangSD also lists (its sentiment marks the negative side)
            items.append((w, f"slang (Urban Dictionary headword; SlangSD sentiment {sent[w]:+d})", "slang-ud"))
    for w, s in sorted(sent.items()):
        if s < 0 and SLANG_STEM_RE.search(w) and w not in ud and len(w.split()) <= 3:
            items.append((w, f"slang (SlangSD sentiment {s:+d})", "slangsd"))
    yield from _joined(items)


def _strip_html(s: str) -> str:
    return norm(re.sub(r"<span class=\"illustration\">.*?</span>", " ", s))


def h_idioms2():
    """Idiom corpora: EPIE (static and formal idioms with dictionary meanings), PIE (MWE_PIE: idiom, sense and an
    idiomatic sentence) and MAGPIE (idiom types joined with Wiktionary senses; an idiomatic context sentence as the
    example); kept where the meaning matches ALL_RE."""
    import csv

    ep = path_of("epie")
    for kind in ("Static", "Formal") if ep else ():
        names, means = ep / f"{kind}_idioms.txt", ep / f"{kind}_idioms_meanings{'' if kind == 'Static' else '_final'}.txt"
        if not names.exists() or not means.exists():
            continue
        for name, mean in zip(names.read_text().splitlines(), means.read_text().splitlines(), strict=False):
            divs = re.findall(r"<div class=\"ds-single\">(.*?)</div>", mean, re.S)
            for d in divs[:3]:
                gloss = _strip_html(d)
                if gloss and ALL_RE.search(gloss):
                    ex = [norm(x) for x in re.findall(r'<span class="illustration">(.*?)</span>', d, re.S)][:2]
                    yield {"expr": name.strip(), "pos": "idiom", "gloss": gloss[:300], "examples": ex, "src": "epie",
                           "hint": hint(gloss)}
                    break
    pie = path_of("pie")
    if pie is not None:
        seen = set()
        for r in csv.DictReader(pie.open(errors="ignore")):
            key = (r.get("Idiom", ""), r.get("Sense", ""))
            if key in seen or not key[1] or not ALL_RE.search(key[1]):
                continue
            seen.add(key)
            yield {"expr": key[0], "pos": "idiom", "gloss": key[1], "src": "pie", "hint": hint(key[1]),
                   "examples": [re.sub(r" (?=[.,!?;:'])|(?<=\w) (?=n't)", "", r.get("Idiomatic_Sent", ""))][:1]}
    mp = path_of("magpie")
    if mp is not None:
        ex: dict[str, str] = {}
        for line in mp.open():
            r = json.loads(line)
            ctx = r.get("context") or []
            if r.get("label") == "i" and r["idiom"] not in ex and len(ctx) > 2:
                ex[r["idiom"]] = ctx[2]
        for row in _joined([(i, "", "magpie") for i in sorted(ex)]):
            if row["gloss"]:
                row["examples"] = [ex[row["expr"]]] + row["examples"][:1]
                yield row


def h_verbnet():
    """Communication senses with inherited syntax, for screening rather than automatic label assignment."""
    import xml.etree.ElementTree as ET

    def members(node, inherited_frames=(), inherited_examples=()):
        frames = list(dict.fromkeys([*inherited_frames, *[
            d.get("primary", "") for d in node.findall("./FRAMES/FRAME/DESCRIPTION") if d.get("primary")
        ]]))
        examples = list(dict.fromkeys([*inherited_examples, *[
            " ".join(e.itertext()).strip() for e in node.findall("./FRAMES/FRAME/EXAMPLES/EXAMPLE")
        ]]))
        cls = node.get("ID", "")
        for member in node.findall("./MEMBERS/MEMBER"):
            expr = member.get("name", "").replace("_", " ")
            if expr:
                yield {"expr": expr, "pos": "verb", "gloss": f"VerbNet communication sense {cls}; frames: "
                       + "; ".join(frames), "src": f"verbnet:{cls}", "examples": examples[:3],
                       "frames": frames, "hint": ""}
        for child in node.findall("./SUBCLASSES/VNSUBCLASS"):
            yield from members(child, frames, examples)

    vn = path_of("verbnet")
    for path in sorted(vn.glob("*-37*.xml")) if vn else []:
        yield from members(ET.parse(path).getroot())


def h_verbs():
    """Verbs that report what someone said (MegaVeridicality v2.1 that-clause verbs; Hooper's assertives and
    factives, Karttunen's implicatives and the report-verb list of the Dataverse stance lists): "{B} alleges that",
    "{B} imagined that", "{B} confirmed that"; the screen keeps those that carry doubt or support."""
    import zipfile as zf

    verbs: dict[str, str] = {}
    mv = path_of("megaveridicality")
    if mv is not None:
        t = zf.ZipFile(mv).read("mega-veridicality-v2.1/mega-veridicality-v2.1-normalized.tsv").decode()
        for line in t.splitlines()[1:]:
            f = line.split("\t")
            if len(f) > 2 and f[1] == "NP Ved that S" and f[2] == "positive":
                verbs.setdefault(f[0], "verb reporting a that-clause: 'someone {v}s that something happened'")
    stance = path_of("dataverse-stance-lists")
    for name, what in (("assertives_hooper1975", "assertive verb"), ("factives_hooper1975", "factive verb"),
                       ("implicatives_karttunen1971", "implicative verb"), ("report_verbs", "reporting verb")):
        p = stance / f"{name}.txt" if stance else None
        if p is not None and p.exists():
            for w in p.read_text().split("\n"):
                if w.strip():
                    verbs.setdefault(w.strip(), what + ": 'someone {v}s that something happened'")
    for v, g in sorted(verbs.items()):
        yield {"expr": v, "pos": "verb", "gloss": g.replace("{v}", v), "examples": [], "src": "verbs",
               "hint": "corroboration"}


COURT2_CUES = {"vouch", "honest", "drunk", "could_not_see", "not_there", "mistaken", "corroborate", "contradict",
               "believe", "trust", "truth", "false", "untrue", "sober", "dark", "distance", "eyesight", "memory",
               "known_years", "character", "lie", "liar", "lying", "made_up", "invented", "motive", "grudge",
               "revenge", "bribe", "paid", "credible", "reliable", "inconsistent", "changed_story", "exaggerate"}
THIRD_RE = re.compile(r"\b(he|she|him|her|his|they|them|the (?:witness|prisoner|prosecutor|prosecutrix|accused|"
                      r"defendant)|(?:Mr|Mrs|Miss)\.? [A-Z])\b")


def h_court2(cap: int = 4000):
    """Court utterances about a third person (transcripts.py --cap 30000 --out <folder>, source `transcripts-v2`:
    Old Bailey and ICTY with the competence and character cues): cross-examination and defence first, at most `cap`,
    oath formulas left out. Context seeds for expand: real phrasing of doubt and vouching, never released."""
    tdir = path_of("transcripts-v2")
    rows = [r for p in (sorted(tdir.glob("*.jsonl")) if tdir else []) for r in jl_read(p)]
    rows = [r for r in rows if set(r["cues"]) & COURT2_CUES and THIRD_RE.search(r["text"])
            and not re.search(r"under (?:the )?oath|lying (?:down|on|in)|sworn in", r["text"], re.I)]
    rows.sort(key=lambda r: ({"cross": 0, "defence": 1, "re": 2}.get(r.get("phase", ""), 3), r["text"]))
    by_cue: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cue[min(r["cues"], key=lambda c: (c not in COURT2_CUES, c))].append(r)
    picked: list[dict] = []
    while len(picked) < cap and any(by_cue.values()):  # round robin over cues, so rare ones get in
        for c in sorted(by_cue):
            if by_cue[c] and len(picked) < cap:
                picked.append(by_cue[c].pop(0))
    rx = re.compile(f"(?:{CUE_RE.pattern})|(?:{EXT_RE.pattern})", re.I)
    for r in picked:
        m = rx.search(r["text"])
        words = r["text"].split()
        pos = len(r["text"][: m.start()].split()) if m else 0
        yield {"expr": " ".join(words[max(0, pos - 4): pos + 5]), "pos": "transcript", "gloss": r["text"][:300],
               "examples": [r["text"][:300]], "src": f"court2-{r['src']}", "phase": r.get("phase"),
               "hint": hint(r["text"])}


def h_lexvar():
    """The sweep vocabulary of the PART project's lexvar.py and lexharvest.py (source `lexvar`, a folder): Wiktionary
    Thesaurus pages (thesaurus.json), Roget paragraphs and Datamuse neighbours (roget.json, datamuse.json), joined
    with Wiktionary senses."""
    lv = path_of("lexvar")
    if lv is None:
        return
    items = []
    if (lv / "thesaurus.json").exists():
        for page, words in json.loads((lv / "thesaurus.json").read_text()).items():
            items += [(w, f"synonym of '{page}' (Wiktionary Thesaurus:{page})", "lexvar-thesaurus") for w in words]
    for src in ("roget", "datamuse"):
        f = lv / f"{src}.json"
        if f.exists():
            d = json.loads(f.read_text())
            for page, words in d["words"].items():
                head = page.split(":", 2)[-1].rsplit(" ", 1)[0] if src == "roget" else page.split(":")[-1]
                items += [(w, f"synonym of '{head}' ({src})", f"lexvar-{src}") for w in words]
    yield from _joined(sorted(set(items)), keep_unmatched=True)


WITNESS_RE = re.compile(r"\b(witness\w*|testimony|testif\w*|eyewitness\w*|her account|his account|their account|"
                        r"victim's account|complainant)\b", re.I)


def h_cap(cap: int = 4000):
    """Sentences of US appellate opinions (Caselaw Access Project, static.case.law volumes, CC0) where a court
    describes a witness or testimony with an attack, competence, falsity, corroboration or vouching cue: the
    court's register for what witnesses say of each other. Balanced over the hinted aspects, at most `cap`."""
    by: dict[str, list[tuple[str, str]]] = defaultdict(list)
    seen: set[str] = set()
    rx = re.compile(f"(?:{CUE_RE.pattern})|(?:{EXT_RE.pattern})", re.I)
    cap_dir = path_of("cap")
    for z in sorted(cap_dir.glob("*/*.zip")) if cap_dir else []:
        with zipfile.ZipFile(z) as zf:
            for n in zf.namelist():
                if not n.startswith("json/"):
                    continue
                case = json.loads(zf.read(n))
                for op in case.get("casebody", {}).get("opinions", []):
                    text = re.sub(r"\s+", " ", op.get("text", ""))
                    for sent in re.split(r"(?<=[.!?])\s+(?=[A-Z\"“])", text):
                        if not 50 <= len(sent) <= 260 or sent in seen or re.search(r"\bv\.|§|\d{3}|Id\.|See ", sent):
                            continue
                        if WITNESS_RE.search(sent) and (m := rx.search(sent)):
                            seen.add(sent)
                            words = sent.split()
                            pos = len(sent[: m.start()].split())
                            by[hint(sent) or "attack"].append((" ".join(words[max(0, pos - 4): pos + 5]), sent))
    import random

    rng = random.Random(0)
    for v in by.values():
        rng.shuffle(v)
    picked: list[tuple[str, str, str]] = []
    while len(picked) < cap and any(by.values()):
        for h in sorted(by):
            if by[h] and len(picked) < cap:
                picked.append((h, *by[h].pop()))
    for h, expr, sent in picked:
        yield {"expr": expr, "pos": "corpus", "gloss": sent, "examples": [sent], "src": "cap-opinions", "hint": h}


def h_brainstorm():
    """Expressions listed by open models per facet (`prep` writes brainstorm.<model>.jsonl): slang, idioms,
    euphemisms and formal terms, with the model's gloss; the facet's aspect is the hint."""
    for p in sorted(RUN_DIR.glob("brainstorm.*.jsonl")):
        for r in jl_read(p):
            yield {"expr": r["expr"], "pos": "", "gloss": r["gloss"], "examples": [], "src": f"brainstorm-{r['model']}",
                   "hint": r["aspect"], "facet": r["facet"]}


HARVESTERS = {"wordnet": h_wordnet, "moby": h_moby, "wiktionary": h_wiktionary, "framenet": h_framenet,
              "collins": h_collins, "idioms": h_idioms, "ode": h_ode,
              "spears": h_spears, "holder": h_holder,
              "oawt": h_oawt, "cobuild": h_cobuild,
              "lawdict": h_lawdict, "prose": h_prose,
              "transcripts": h_transcripts, "cldr": h_cldr, "proverbs": h_proverbs,
              "wikt-ext": h_wikt_ext, "wn-comp": h_wn_comp, "ppdb": h_ppdb, "conceptnet": h_conceptnet,
              "hurtlex": h_hurtlex, "empath": h_empath, "mfd2": h_mfd2, "slang": h_slang, "idioms2": h_idioms2,
              "verbs": h_verbs, "verbnet": h_verbnet, "court2": h_court2, "lexvar": h_lexvar, "cap": h_cap, "brainstorm": h_brainstorm}
EXTEND2 = ["wikt-ext", "wn-comp", "ppdb", "conceptnet", "hurtlex", "empath", "mfd2", "slang", "idioms2", "verbs",
           "verbnet", "court2", "lexvar", "cap"]


def extend(d: Path, only: list[str]) -> None:
    """Append the candidates of some harvesters to candidates.jsonl, keeping every existing row and id (so the model
    stages replay their cached calls) and skipping (expression, gloss) pairs already held."""
    rows = jl_read(d / "candidates.jsonl")
    seen = {(r["expr"].lower(), r["gloss"].lower()[:120]): r for r in rows}
    nxt = max((int(r["id"][1:]) for r in rows), default=-1) + 1
    new, merged = [], 0
    for name in only:
        n0 = len(new)
        for r in HARVESTERS[name]():
            expr = r["expr"].strip()
            key = (expr.lower(), r["gloss"].lower()[:120])
            if not expr or len(expr) > 80:
                continue
            if key in seen:  # the source joins the row's list; the row and its id stay
                old = seen[key]
                if r["src"] not in old["srcs"]:
                    old["srcs"] = [*old["srcs"], r["src"]]
                    merged += 1
                continue
            r["expr"] = expr
            r["srcs"] = [r.pop("src")]
            r["id"] = f"c{nxt:06d}"
            nxt += 1
            seen[key] = r
            new.append(r)
        print(f"{name}: {len(new) - n0} new", file=sys.stderr)
    jl_write(d / "candidates.jsonl", rows + new)
    print(f"appended {len(new)} candidates ({', '.join(only)}), {merged} sources added to existing rows; "
          f"total {len(rows) + len(new)}", file=sys.stderr)


def harvest(d: Path, only: list[str] | None) -> None:
    """Merge candidates by (expression, gloss); a row lists every source that gave it."""
    merged: dict[tuple[str, str], dict] = {}
    for name, fn in HARVESTERS.items():
        if only and name not in only:
            continue
        n = 0
        for r in fn():
            expr = r["expr"].strip()
            if not expr or len(expr) > 80:
                continue
            key = (expr.lower(), r["gloss"].lower()[:120])
            if key in merged:
                merged[key]["srcs"] = sorted(set(merged[key]["srcs"]) | {r["src"]})
                continue
            r["srcs"] = [r.pop("src")]
            merged[key] = r
            n += 1
        print(f"{name}: {n} new candidates", file=sys.stderr)
    rows = list(merged.values())
    for i, r in enumerate(rows):
        r["id"] = f"c{i:06d}"
    print(f"candidates: {jl_write(d / 'candidates.jsonl', rows)}", file=sys.stderr)


# ---------------------------------------------------------------- model stages

SCREEN = """You help build a lexicon of how a witness can speak about another witness's testimony.
For each numbered dictionary sense below, decide whether a person giving testimony could use this expression, in this
sense, to say something about another witness: their honesty, their reliability or credibility, a motive or bias,
inconsistency in their story, their competence or position to know, the truth of what they said, whether their
account is corroborated, or to vouch for them. Judge the sense given by its definition, not the word: a person's name,
a place, or a sense about objects, posture, money, games, music or sport gets usable false and aspect "none", even when
the same word has another sense about lying.

{items}

Answer with one entry per number: usable (true/false) and aspect, one of {aspects}."""

SCREEN2 = """You help build a lexicon of what one trial witness says about another. Witness {{A}} testifies about
witness {{B}}. For each numbered dictionary sense below, decide whether {{A}} could use this expression, in this sense,
in a natural sentence about {{B}} or about {{B}}'s testimony that says something about one of these aspects:
- honesty: {{B}} lies, deceives, is insincere (or is honest, truthful)
- reliability: {{B}} or {{B}}'s account can or cannot be trusted, believed or relied on
- motive: {{B}} has a reason to testify one way (paid, a grudge, protecting a friend, a deal)
- consistency: {{B}} contradicted themselves or changed their story (or kept it consistent)
- competence: {{B}} was or was not in a position to know: drunk, high, asleep, too far away, in the dark, poor
  eyesight or hearing, an illness or injury that affects perception or memory, confused, not present, second-hand
- truth_of_statement: what {{B}} said is false, wrong, inaccurate or mistaken (or true, accurate), not saying {{B}} lied
- corroboration: {{B}}'s account is unconfirmed, uncorroborated, unsupported or a mere allegation (or confirmed)
- vouching: {{A}} vouches for {{B}}: honest, reliable, sober, lucid, credible, of good character
Mark usable true only if you can picture such a sentence in which the expression keeps the given sense and describes
{{B}} as a witness or {{B}}'s account. Mark usable false, aspect "none", for: names of people or places; senses about
objects, animals, plants, food, money, games, sport, music, machines, weather, or the body with no bearing on
perceiving or remembering; insults or praise that say nothing about the aspects above; words for crimes, punishments
or court procedure that do not describe a witness; senses that only fit statements about the world, not a witness;
function words and sentence fragments.

{items}

Answer with one entry per number: usable (true/false) and aspect, one of {aspects}."""

CONSTRUCTIONS = {  # how a "use" sentence is built; five per candidate, drawn by its id
    "plain": "a plain statement",
    "reported": "reported speech as in a court summary ({A} said, stated or testified that ...)",
    "quoted": "direct speech inside quotation marks",
    "passive": "passive voice",
    "idiomatic": "an idiom or figure of speech around the expression",
    "sarcastic": "sarcasm or irony that means the same thing",
    "courtroom": "formal courtroom register, as counsel or a judge would put it",
    "police": "police-report register (\"The witness stated that ...\")",
    "colloquial": "colloquial spoken register with everyday or slang words",
    "question": "a rhetorical or leading question that asserts it",
    "cleft": "a cleft or fronted sentence (\"What {A} said was that ...\")",
    "nominal": "a noun phrase built on the expression (\"{B}'s ...\")",
    "litotes": "an understatement that still asserts it (\"not exactly ...\", \"hardly ...\")",
}
BOUNDARY = {  # three sentences per candidate on the far side of the expression, so the tagger learns where it ends
    "attack": [
        ("denied", "{A} denies that the expression applies to {B}, or rejects the suggestion that it does"),
        ("weakened", "{A} only suspects or wonders whether it applies to {B} (a hedge: might, perhaps, I suspect)"),
        ("contrast", "{A} says {B} got something wrong or is unconfirmed, making clear the expression does NOT apply "
                     "to {B} (for example {B} is honest but mistaken, or sober but too far away)"),
    ],
    "truth_of_statement": [
        ("blamed", "{A} uses the expression and adds that {B} knew it: {B} lied"),
        ("denied", "{A} says {B}'s statement is NOT what the expression says: it is accurate or true"),
        ("weakened", "{A} only says {B}'s statement may be so, or that it cannot be confirmed either way"),
    ],
    "corroboration": [
        ("opposite", "{A} says the opposite: {B}'s account is confirmed or supported by other evidence"),
        ("escalated", "{A} uses the expression and goes further: {B} is lying or cannot be trusted"),
        ("contrast", "{A} uses the expression and adds that this does not make {B} a liar or wrong"),
    ],
    "vouching": [
        ("denied", "{A} refuses to say it: the expression does not apply to {B} (\"I would not call {B} ...\")"),
        ("weakened", "{A} says it only half-heartedly or with a hedge"),
        ("contrast", "{A} uses the expression of {B} and adds that {B} is mistaken about a detail"),
    ],
}
KINDS = ["use"] + sorted({k for v in BOUNDARY.values() for k, _ in v})

EXPAND = """Write witness-testimony sentences for a lexicon. Witness {{A}} speaks about witness {{B}} in a trial.
Expression: "{expr}"   Sense: {gloss}{ex}
Aspect: {aspect}

Write {k} sentences, one for each numbered line of this plan:
{plan}
Each sentence contains {{A}} exactly once and {{B}} exactly once, as literal placeholders, and no other names. Use the
expression (or an inflected form of it) in the given sense, except where a plan line says otherwise. Vary how the
sentences open and how {{A}} is introduced (bare, "witness {{A}}", a title, a court phrase, a quotation).{cues}
For each sentence give its plan number."""

JUDGE = """Label each numbered testimony sentence. {{A}} and {{B}} are witnesses in a case; label what {{A}} says
about {{B}}.

{items}

Labels:
{defs}

How to decide:
- {{B}} lied, fabricated, deliberately misled, or is dishonest: SINC, even if the sentence also says the statement is
  false.
- {{B}} or {{B}}'s account cannot be trusted, believed or relied on, is not credible: CRED.
- {{B}} was not in a position to know (drunk, high, asleep, too far away, in the dark, poor eyesight, poor memory, not
  there, only heard it from others): COMP.
- What {{B}} said is false, wrong, inaccurate or mistaken, without saying {{B}} lied or cannot be trusted: CONTRA.
- {{B}}'s account is not confirmed, corroborated or supported, or is a mere allegation, without saying it is false:
  WEAK.
- {{A}} says {{B}} is honest, reliable, sober, lucid, well placed to see, or that {{B}}'s account was consistent or
  accurate: SUPPORT.
- {{A}} denies an accusation against {{B}} ({{B}} is no liar, was not drunk, has no motive): NEG.
- A negated or doubted virtue ("{{B}} is not honest", "I doubt {{B}} is reliable") is an accusation: its attack label.
- A hedged accusation ("{{B}} might be lying") keeps the accusation's label; mark it hedged.

For every number give: the single best label, your confidence (0 to 1) that it is right, the second-best label, and:
aspect ({aspects}); negated (the sentence negates or denies the property); hedged (uncertain: "might", "I suspect");
figurative (idiom, metaphor, sarcasm or irony); register (formal, neutral, informal, legal, slang)."""

FACETS = [  # (aspect, what the other witness is said to be or do): brainstorm prompts for the open models
    ("competence", "was drunk or under the influence of alcohol (slang, euphemisms, formal and medical terms)"),
    ("competence", "was high on drugs or medication"),
    ("competence", "was asleep, half-asleep, drowsy or exhausted at the time"),
    ("competence", "was too far away, had a poor view, it was dark, or something blocked the view"),
    ("competence", "has poor eyesight or hearing (everyday words and medical terms)"),
    ("competence", "has a poor or failing memory, blacked out, or mixes up events (everyday and medical terms)"),
    ("competence", "was confused, in shock, panicking or traumatised at the time"),
    ("competence", "was distracted or not paying attention"),
    ("competence", "was not present and only heard about it from others"),
    ("competence", "lacks the knowledge or expertise to judge what they describe"),
    ("honesty", "is lying (slang and idioms)"),
    ("honesty", "is deliberately deceiving or misleading people"),
    ("honesty", "is exaggerating or embellishing"),
    ("reliability", "cannot be trusted or relied on (slang and idioms)"),
    ("motive", "was paid or bribed to testify"),
    ("motive", "wants revenge or holds a grudge"),
    ("motive", "is protecting a friend, partner or relative"),
    ("motive", "has something to gain, such as a deal with the prosecution"),
    ("consistency", "changed their story or contradicted themselves"),
    ("truth_of_statement", "got the facts wrong by an honest mistake, without lying"),
    ("truth_of_statement", "said something inaccurate or incorrect"),
    ("corroboration", "gave an account nobody else confirms: unverified, unsupported (without saying it is false)"),
    ("corroboration", "might possibly be wrong, said with doubt or hesitation"),
    ("vouching", "is honest and truthful (slang, idioms, formal words)"),
    ("vouching", "is reliable and can be trusted"),
    ("vouching", "was sober, alert, clear-headed and well placed to see"),
    ("vouching", "has a good memory and gave an accurate account"),
    ("vouching", "kept their story consistent and never wavered"),
    ("vouching", "is not lying or making anything up (ways to deny an accusation against a witness)"),
]
BRAINSTORM = """List {n} different English expressions (single words, phrases, idioms, slang, euphemisms, formal,
legal or medical terms) that a trial witness could use about another witness to say that the other witness {desc}.
Mix registers, from courtroom English to street slang. For each give the expression as it would appear in a sentence
(without names) and a short gloss."""

WORKERS = 1  # parallel requests; set by --workers (match the server's slots under --server)
DEADLINE: float | None = None  # set by --minutes: no new model call after it; the next job resumes from the cache


def late() -> bool:
    return DEADLINE is not None and time.time() > DEADLINE


def _pmap(fn, xs: list) -> list:
    """Order-preserving map with WORKERS threads (model calls are I/O-bound)."""
    if WORKERS <= 1:
        return [fn(x) for x in xs]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(WORKERS) as ex:
        return list(ex.map(fn, xs))


def _batches(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i:i + n]


def _ask(prompt: str, tag: str, schema: dict, model: str, timeout: int = 1800):
    """One model call, or None when the deadline has passed or the call failed."""
    if late():
        return None
    try:
        return llm.ask_json(prompt, tag, schema=schema, model=model, timeout=timeout)
    except Exception as e:  # noqa: BLE001 - one failed call must not end a long run
        print(f"{tag} {model}: {str(e)[:200]}", file=sys.stderr)
        return None


SCREEN_SCHEMA = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "required": ["n", "usable", "aspect"], "properties": {
        "n": {"type": "integer"}, "usable": {"type": "boolean"}, "aspect": {"type": "string", "enum": ASPECTS}}}}}}


def screen_rows(rows: list[dict], model: str, batch: int, prompt: str = SCREEN2, tag: str = "lex-screen2") -> list:
    """Screen rows in batches of `batch` senses; a short reply is asked again item by item. Rows the model did not
    answer (deadline, failures) are left out."""
    t0 = time.time()

    def item(i: int, r: dict) -> str:
        return f'{i}. "{r["expr"]}" ({r.get("pos") or "?"}): {r["gloss"][:200]}'

    def one_chunk(args: tuple[int, list[dict]]) -> list[dict]:
        bi, chunk = args
        got = _ask(prompt.format(items="\n".join(item(i + 1, r) for i, r in enumerate(chunk)),
                                 aspects=", ".join(ASPECTS)), tag, SCREEN_SCHEMA, model)
        by_n = {g.get("n"): g for g in (got or {}).get("items", []) if isinstance(g, dict)}
        if len(by_n) < len(chunk) // 2 and len(chunk) > 1 and not late():
            for i, r in enumerate(chunk):
                if i + 1 not in by_n:
                    g = _ask(prompt.format(items=item(1, r), aspects=", ".join(ASPECTS)), tag + "1", SCREEN_SCHEMA,
                             model, 600)
                    if g and g.get("items") and isinstance(g["items"][0], dict):
                        by_n[i + 1] = g["items"][0]
        if bi % 50 == 0:
            print(f"screen batch {bi} {time.time() - t0:.0f}s", file=sys.stderr)
        return [{**r, "usable": bool(by_n[i + 1].get("usable")), "aspect": by_n[i + 1].get("aspect", "none"),
                 "screen_model": model} for i, r in enumerate(chunk) if by_n.get(i + 1)]

    return [x for part_ in _pmap(one_chunk, list(enumerate(_batches(rows, batch)))) for x in part_]


def ok(r: dict | None) -> bool:
    return bool(r and r["usable"] and r["aspect"] != "none")


def pool2(d: Path) -> list[dict]:
    """The strict screen's pool: candidates the first screen kept, and candidates it never saw (later extends)."""
    seen = {r["id"]: ok(r) for r in jl_read(d / "screened.jsonl")}
    return [r for r in jl_read(d / "candidates.jsonl") if seen.get(r["id"], True)]


def screen(d: Path, model: str, batch: int, limit: int | None, which: str = "strict") -> None:
    """which: v1 (SCREEN over every candidate -> screened.jsonl), strict (SCREEN2 over pool2 -> screened2.jsonl),
    second (SCREEN2 by another family over the rows screened2 keeps -> second.<model>.jsonl)."""
    t0 = time.time()
    if which == "v1":
        rows, out, prompt, tag = jl_read(d / "candidates.jsonl"), d / "screened.jsonl", SCREEN, "lex-screen"
    elif which == "strict":
        rows, out, prompt, tag = pool2(d), d / "screened2.jsonl", SCREEN2, "lex-screen2"
    else:
        rows = interleave([r for r in jl_read(d / "screened2.jsonl") if ok(r)])
        out, prompt, tag = d / f"second.{tag_of(model)}.jsonl", SCREEN2, "lex-screen2"
    got = screen_rows(rows[:limit], model, batch, prompt, tag)
    n = jl_write(out, got)
    print(f"{out.name}: {n} of {len(rows[:limit])} answered{' (incomplete: deadline)' if late() else ''}, "
          f"usable {sum(ok(r) for r in got)}, {time.time() - t0:.0f}s", file=sys.stderr)


def tag_of(model: str) -> str:
    return re.sub(r"[^\w.-]+", "_", model)


def usable(d: Path) -> list[dict]:
    """Candidates both strict screens keep (the first screen's aspect; the second's in aspect2). Without any
    second.*.jsonl, the strict screen alone."""
    rows = [r for r in jl_read(d / "screened2.jsonl") if ok(r)]
    seconds = sorted(d.glob("second.*.jsonl"))
    if not seconds:
        return rows
    sec = {r["id"]: r for p in seconds for r in jl_read(p)}
    return [{**r, "aspect2": sec[r["id"]]["aspect"]} for r in rows if ok(sec.get(r["id"]))]


THIN = re.compile(r"^(moby|oawt|collins-syn|wiktionary-syn|book-.*)$")  # bare synonyms and book fragments


def rank(r: dict) -> int:
    """0 for a candidate with a sense of its own (a gloss, an idiom, a court sentence), 1 when every source only
    lists it as a synonym or cuts it from a book (the hand check found most screen noise there)."""
    return int(all(THIN.match(s) for s in r.get("srcs", [])))


def interleave(rows: list[dict], key: str = "aspect") -> list[dict]:
    """Round robin over the values of `key` (better-sourced rows first, then id order, within each), so any prefix
    is balanced."""
    by: dict[str, list[dict]] = defaultdict(list)
    for r in sorted(rows, key=lambda r: (rank(r), r["id"])):
        by[r[key]].append(r)
    out, i = [], 0
    while len(out) < len(rows):
        for k in sorted(by):
            if i < len(by[k]):
                out.append(by[k][i])
        i += 1
    return out


def _seed(s: str) -> int:
    import hashlib

    return int(hashlib.sha256(s.encode()).hexdigest()[:8], 16)


def _pool(name: str) -> list[str]:
    """Cue words for the expand prompt: hedges (Hyland 2005, hedging-lrec), boosters, report verbs, downward-
    entailing operators (Danescu-Niculescu-Mizil et al. 2009)."""
    files = {"hedge": [("dataverse-stance-lists", "hedges_hyland2005.txt"), ("hedging-lrec", "hedge_words.txt")],
             "booster": [("hedging-lrec", "booster_words.txt")],
             "report": [("dataverse-stance-lists", "report_verbs.txt")],
             "negation": [("downward-entailing", "cornell09-downward-entailing-operators.txt")]}[name]
    out: set[str] = set()
    for key, f in files:
        folder = path_of(key)
        p = folder / f if folder else None
        if p is None or not p.exists():
            continue
        for line in p.read_text(errors="ignore").splitlines():
            if line.startswith("#") or not line.strip():
                continue
            if name == "negation":
                parts = [x for x in line.split("\t") if x.strip()]
                if len(parts) >= 2 and parts[0].startswith("DE") and re.match(
                        r"(?:den|doubt|without|refus|fail|lack|hardly|barely|scarce|rarely|seldom|absen|reject|"
                        r"disput|question|never|neither|nor\b|no\b|not\b|dismiss|contest|deny)", parts[1].strip()):
                    out.add(parts[1].strip())
            else:
                out.add(line.strip())
    if name in ("hedge", "negation"):
        from .scope_cues import suggestions

        out.update(suggestions(name, path_of("scope-cues")))
    return sorted(out)


CUE_POOLS: dict[str, list[str]] = {}


def plan(r: dict, n_use: int = 5) -> list[tuple[str, str]]:
    """(kind, instruction) per sentence: n_use "use" sentences in constructions drawn by the candidate's id, then
    the three boundary sentences of its aspect group."""
    import random

    rng = random.Random(_seed(r["id"]))
    cons = rng.sample(sorted(CONSTRUCTIONS), n_use)
    group = r["aspect"] if r["aspect"] in BOUNDARY else "attack"
    return [("use", f"use; construction: {CONSTRUCTIONS[c]}") for c in cons] + \
        [(k, f"{k}: {txt}") for k, txt in BOUNDARY[group]]


def cue_text(r: dict) -> str:
    import random

    if not CUE_POOLS:
        CUE_POOLS.update({k: _pool(k) for k in ("hedge", "booster", "report", "negation")})
    rng = random.Random(_seed("cues" + r["id"]))
    words = [w for k, n in (("hedge", 2), ("report", 2), ("booster", 1), ("negation", 1))
             for w in rng.sample(CUE_POOLS[k], min(n, len(CUE_POOLS[k])))]
    return f"\nWords you may work in where they fit naturally (not required): {', '.join(words)}." if words else ""


def sentences(d: Path) -> list[dict]:
    """Every expanding model's sentences (sentences.<model>.jsonl), in model order."""
    rows = [r for p in sorted(d.glob("sentences.*.jsonl")) for r in jl_read(p)]
    seen = set()
    for r in rows:
        if r["sid"] in seen:
            raise ValueError(f"Duplicate sentence id: {r['sid']}")
        seen.add(r["sid"])
    return rows


def expand(d: Path, models: list[str], limit: int | None, only: list[str] | None = None, repair: bool = False) -> None:
    """Each usable candidate goes to one family (round robin over `models`, stable by id), so families split the
    lexicon; `only` runs some of those families (one batch-server job per model). Output: sentences.<model>.jsonl."""
    rows = interleave(usable(d))[:limit]
    schema = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "minItems": 4,
              "maxItems": 12, "items": {"type": "object", "required": ["n", "sentence"], "properties": {
                  "n": {"type": "integer"}, "sentence": {"type": "string"}}}}}}

    def one(r: dict) -> list[dict]:
        model = models[int(r["id"][1:]) % len(models)]
        pl = plan(r)
        ex = f'\nDictionary example: "{r["examples"][0][:200]}"' if r.get("examples") else ""
        prompt = EXPAND.format(expr=r["expr"], gloss=r["gloss"][:250], ex=ex, k=len(pl), aspect=r["aspect"],
                               plan="\n".join(f"{i + 1}. {txt}" for i, (_, txt) in enumerate(pl)), cues=cue_text(r))
        if repair:
            prompt += ("\nYour earlier attempt produced no valid witness sentence. Keep both literal placeholders "
                       "{A} and {B} exactly once in EVERY sentence. Do not substitute counsel, the witness, "
                       "a pronoun or a named person for either placeholder. {A} speaks about {B}; "
                       "do not reverse these roles. Return every numbered plan item.")
        got = _ask(prompt, "lex-expand2-repair" if repair else "lex-expand2", schema, model)
        out, seen = [], set()
        for it in (got or {}).get("items", []):
            s, n = str(it.get("sentence", "")).strip(), it.get("n")
            if not isinstance(n, int) or not 1 <= n <= len(pl) or n in seen or not gen2.valid(s, ("{A}", "{B}")):
                continue
            seen.add(n)
            kind, txt = pl[n - 1]
            out.append({"sid": f"{r['id']}-{n}", "cid": r["id"], "expr": r["expr"], "aspect": r["aspect"],
                        "sentence": s, "kind": kind, "construction": txt.split("construction: ")[-1].split(";")[0]
                        if kind == "use" else kind, "family": model, "srcs": r["srcs"],
                        "group": str(r.get("seed") or r["expr"]).lower()})
        return out

    for m in only or models:  # one model loaded at a time
        mine = [r for r in rows if models[int(r["id"][1:]) % len(models)] == m]
        path = d / f"sentences.{tag_of(m)}.jsonl"
        completed = {(r["cid"], r["sid"].rsplit("-", 1)[-1]): r for r in jl_read(path)}
        if repair:
            done_ids = {r["cid"] for r in completed.values()}
            mine = [r for r in mine if r["id"] not in done_ids]
        previous = {(r["cid"], r["sid"].rsplit("-", 1)[-1], r["sentence"]): r["sid"]
                    for r in completed.values()}
        out = [x for part_ in _pmap(one, mine) for x in part_]
        for r in out:
            number = r["sid"].rsplit("-", 1)[-1]
            r["sid"] = previous.get((r["cid"], number, r["sentence"]), f"{r['cid']}-{tag_of(m)}-{number}")
            completed[r["cid"], number] = r
        out = list(completed.values())
        n = jl_write(path, out)
        done = len({x["cid"] for x in out})
        print(f"expand {m}: {done} of {len(mine)} candidates, {n} sentences"
              f"{' (incomplete: deadline)' if late() else ''}", file=sys.stderr)


VOTE_PROPS = {"label": {"type": "string", "enum": LABELS}, "confidence": {"type": "number"},
              "second": {"type": "string", "enum": LABELS}, "aspect": {"type": "string", "enum": ASPECTS},
              "negated": {"type": "boolean"}, "hedged": {"type": "boolean"}, "figurative": {"type": "boolean"},
              "register": {"type": "string", "enum": ["formal", "neutral", "informal", "legal", "slang"]}}
JUDGE_SCHEMA = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "items": {
    "type": "object", "required": ["n", *VOTE_PROPS], "properties": {"n": {"type": "integer"}, **VOTE_PROPS}}}}}


def judge_rows(rows: list[dict], model: str, batch: int = 10) -> dict[str, dict]:
    """{sid: vote} for the rows the model answered; a sentence missing from a batch reply is asked alone."""
    defs = "\n".join(f"{lab}: {gen2.DEFS[lab]}" for lab in LABELS)

    def prompt(items: str) -> str:
        return JUDGE.format(items=items, defs=defs, aspects=", ".join(ASPECTS))

    def one_batch(chunk: list[dict]) -> list[tuple[str, dict]]:
        got = _ask(prompt("\n".join(f"{i + 1}. {r['sentence']}" for i, r in enumerate(chunk))), "lex-judge2",
                   JUDGE_SCHEMA, model)
        by_n = {g.get("n"): g for g in (got or {}).get("items", []) if isinstance(g, dict)}
        out = []
        for i, r in enumerate(chunk):
            g = by_n.get(i + 1)
            if g is None and got is not None and not late():
                one = _ask(prompt(f"1. {r['sentence']}"), "lex-judge2", JUDGE_SCHEMA, model, 900)
                g = (one or {}).get("items", [None])[0] if (one or {}).get("items") else None
            if isinstance(g, dict) and g.get("label") in LABELS:
                out.append((r["sid"], {k: v for k, v in g.items() if k != "n"}))
        return out

    return dict(x for part_ in _pmap(one_batch, list(_batches(rows, batch))) for x in part_)


def judge(d: Path, models: list[str], limit: int | None, batch: int = 10) -> None:
    """Each panel model labels every sentence, model by model (one model loaded at a time), `batch` per call."""
    all_rows = sentences(d)
    by_id = {r["sid"]: r["sentence"] for r in all_rows}
    rows = all_rows[:limit]
    t0 = time.time()
    for m in models:
        path = d / f"votes.{tag_of(m)}.jsonl"
        retained = {r["sid"]: r for r in jl_read(path)
                    if r["sid"] in by_id and r.get("sentence", by_id[r["sid"]]) == by_id[r["sid"]]
                    and r.get("vote", {}).get("label") in LABELS}
        votes = judge_rows([r for r in rows if r["sid"] not in retained], m, batch)
        retained.update({s: {"sid": s, "sentence": by_id[s], "vote": v} for s, v in votes.items()})
        n = jl_write(path, retained.values())
        print(f"votes.{tag_of(m)}.jsonl: {n} of {len(rows)}{' (incomplete: deadline)' if late() else ''} "
              f"{time.time() - t0:.0f}s", file=sys.stderr)


# ---------------------------------------------------------------- prep: benchmarks and brainstorm (system Ollama)



def probe_templates() -> list[dict]:
    """The lexicon probe's hand-labelled lines (not borderline) as {A}/{B} templates: the judge benchmark."""
    out, seen = [], set()
    probe = path_of("probe")
    for r in jl_read(probe) if probe else []:
        if r.get("borderline"):
            continue
        t = r["line"].replace(r["A"], "{A}").replace(r["B"], "{B}")
        if t in seen or not gen2.valid(t, ("{A}", "{B}")):
            continue
        seen.add(t)
        out.append({"sid": f"p{len(out):04d}", "sentence": t, "gold": r["label"], "attack": r["attack"],
                    "aspect": r["aspect"]})
    return out


def brainstorm(d: Path, model: str, n: int = 40) -> None:
    schema = {"type": "object", "required": ["items"], "properties": {"items": {"type": "array", "minItems": 8,
              "maxItems": 70, "items": {"type": "object", "required": ["expr", "gloss"], "properties": {
                  "expr": {"type": "string"}, "gloss": {"type": "string"}}}}}}

    def one(f: tuple[str, str]) -> list[dict]:
        got = _ask(BRAINSTORM.format(n=n, desc=f[1]), "lex-brainstorm", schema, model)
        return [{"expr": str(it["expr"]).strip(), "gloss": f"{str(it['gloss']).strip()} (said of a witness who "
                 f"{f[1]})", "aspect": f[0], "facet": f[1], "model": model}
                for it in (got or {}).get("items", []) if str(it.get("expr", "")).strip()]

    rows = [x for part_ in _pmap(one, FACETS) for x in part_]
    print(f"brainstorm {model}: {jl_write(d / f'brainstorm.{tag_of(model)}.jsonl', rows)}", file=sys.stderr)


def prep(d: Path, models: list[str], brain: list[str]) -> None:
    """Per model (system Ollama, one model at a time): the strict screen on the 200-sense screening benchmark,
    the judge on the probe templates, and (models in `brain`) the brainstorm lists. Output under <dir>/bench
    and <dir>/brainstorm.<model>.jsonl; inputs: sources `bench` (a folder) and `probe` (a file)."""
    b = d / "bench"
    b.mkdir(exist_ok=True)
    bench = path_of("bench")
    bench_rows = jl_read(bench / "candidates.jsonl") if bench else []
    probe = probe_templates()
    for m in models:
        t0 = time.time()
        jl_write(b / f"screen.{tag_of(m)}.jsonl", screen_rows(bench_rows, m, 20))
        t1 = time.time()
        votes = judge_rows(probe, m)
        jl_write(b / f"judge.{tag_of(m)}.jsonl", ({**r, "vote": votes[r["sid"]]} for r in probe if r["sid"] in votes))
        t2 = time.time()
        with (b / "times.txt").open("a") as f:
            f.write(f"{m} screen {t1 - t0:.0f}s judge {t2 - t1:.0f}s\n")
        if m in brain:
            brainstorm(d, m)


def bench_report(d: Path, first: str = "gemma4:26b") -> str:
    """Screening benchmark (reference labels of source `bench`) for the strict prompt alone and as a second
    opinion after `first`; judge benchmark (probe labels) per model."""
    bench = path_of("bench")
    if bench is None:
        return "no screening benchmark (source `bench`)"
    ref = {r["id"]: r for r in jl_read(bench / "reference.jsonl")}
    pos = sum(r["usable"] for r in ref.values())
    b = d / "bench"
    lines = ["| screen | answered | recall | precision | with " + first + ": recall | precision |", "|---|---|---|---|---|---|"]
    got = {p.name[7:-6]: {r["id"]: r for r in jl_read(p)} for p in sorted(b.glob("screen.*.jsonl"))}
    old = {p.parent.name: {r["id"]: r for r in jl_read(p)} for p in sorted(bench.glob("*/screened.jsonl"))}

    def pr(keep: set[str]) -> tuple[float, float]:
        tp = sum(ref[i]["usable"] for i in keep if i in ref)
        return tp / pos, tp / max(len(keep & set(ref)), 1)

    f = got.get(tag_of(first), {})
    fk = {i for i, r in f.items() if ok(r)}
    for m, g in sorted(got.items()):
        k = {i for i, r in g.items() if ok(r)}
        (rc, pc), (rc2, pc2) = pr(k), pr(k & fk)
        lines.append(f"| {m} | {len(g)} | {rc:.3f} | {pc:.3f} | {rc2:.3f} | {pc2:.3f} |")
    for m, g in sorted(old.items()):
        rc, pc = pr({i for i, r in g.items() if ok(r)})
        lines.append(f"| {m} (first prompt) | {len(g)} | {rc:.3f} | {pc:.3f} | | |")
    lines += ["", "| judge | answered | label acc | R1 attack acc | attacks | non-attacks | CONTRA | WEAK | SUPPORT |",
              "|---|---|---|---|---|---|---|---|---|"]
    r1 = gen2.POLICIES["R1"]
    for p in sorted(b.glob("judge.*.jsonl")):
        rows = jl_read(p)
        if not rows:
            continue

        def acc(rs, f=lambda r: r["vote"]["label"] == r["gold"]):
            return f"{sum(map(f, rs)) / len(rs):.2f}" if rs else "-"

        att = lambda r: (r["vote"]["label"] in r1) == r["attack"]  # noqa: E731
        lines.append(f"| {p.name[6:-6]} | {len(rows)} | {acc(rows)} | {acc(rows, att)} | "
                     f"{acc([r for r in rows if r['attack']], att)} | {acc([r for r in rows if not r['attack']], att)} | "
                     + " | ".join(acc([r for r in rows if r["gold"] == g]) for g in ("CONTRA", "WEAK", "SUPPORT")) + " |")
    return "\n".join(lines)


# ---------------------------------------------------------------- export

EXPORT_POLICIES = {**gen2.POLICIES,  # the three submitted runs: R1, R1 with contradiction and weak doubt, literal
                   "R1+CONTRA+WEAK": gen2.POLICIES["R1"] | {"CONTRA", "WEAK"}, "literal": gen2.POLICIES["P0"]}
ALL_LABELS = gen2.ATTACK_LABELS + gen2.SAFE_LABELS  # the full gen2 label set of the exported distribution


def normalise_vote(sentence: str, v: dict) -> dict | None:
    """labelnorm on one vote: the label (and second) moved by the phrase table; None when the sentence is dropped."""
    from . import labelnorm

    lab, why, unc = labelnorm.decide(sentence, v["label"])
    if lab is None:
        return None
    out = {**v, "label": lab}
    if why:
        out["moved"] = f"{v['label']}->{lab}"
    if v.get("second") in LABELS:
        sec = labelnorm.decide(sentence, v["second"])[0]
        out["second"] = sec or v["second"]
    if unc:
        out["uncertain"] = True
    return out


def aggregate(r: dict) -> dict | None:
    """One vote per panel model (labelnorm applied to each): label shares with the runner-up at a quarter vote.
    Verbalised confidence is kept as metadata, not as weight. None when labelnorm drops the sentence."""
    votes = {}
    for m, v in r["votes"].items():
        nv = normalise_vote(r["sentence"], v)
        if nv is None:
            return None
        votes[m] = nv
    dist: defaultdict[str, float] = defaultdict(float)
    meta: dict[str, Counter] = defaultdict(Counter)
    confs = []
    for v in votes.values():
        dist[v["label"]] += 1.0
        if v.get("second") and v["second"] != v["label"]:
            dist[v["second"]] += 0.25
        try:
            confs.append(min(max(float(v.get("confidence", 0.5)), 0.0), 1.0))
        except (TypeError, ValueError):
            pass
        for key in ("aspect", "negated", "hedged", "figurative", "register"):
            meta[key][str(v.get(key))] += 1
    tot = sum(dist.values()) or 1
    p = {lab: round(dist[lab] / tot, 3) for lab in LABELS if dist[lab]}
    top = max(p, key=lambda lab: p[lab]) if p else None
    agree = Counter(v["label"] for v in votes.values()).most_common(1)[0][1] / max(len(votes), 1)
    p_attack = {pol: round(sum(p.get(lab, 0) for lab in labs), 3) for pol, labs in EXPORT_POLICIES.items()}
    moved = sorted({v["moved"] for v in votes.values() if v.get("moved")})
    share = {k: round(sum(bool(v.get(k)) for v in votes.values()) / len(votes), 3)
             for k in ("hedged", "negated", "figurative")}
    return {**{k: r.get(k) for k in ("sid", "cid", "expr", "aspect", "sentence", "kind", "construction", "family",
                                      "srcs")},
            "group": r.get("group") or str(r.get("expr", "")).lower(),
            "p": p, "dist": {lab: p.get(lab, 0.0) for lab in ALL_LABELS}, "top": top, "agree": round(agree, 3),
            "n_votes": len(votes), "p_attack": p_attack,
            "flags": {**share, "sarcastic": r.get("construction") == CONSTRUCTIONS["sarcastic"] or
                      r.get("construction") == "sarcastic"},
            "conf": round(sum(confs) / len(confs), 3) if confs else None,
            "meta": {k: c.most_common(1)[0][0] for k, c in meta.items()}, "panel": sorted(votes),
            "labels": {m: v["label"] for m, v in sorted(votes.items())},
            **({"labelnorm": moved} if moved else {}),
            **({"label_uncertain": True} if any(v.get("uncertain") for v in votes.values()) else {})}


def judged(d: Path) -> list[dict]:
    """Sentences with every panel model's vote (votes.<model>.jsonl)."""
    rows = sentences(d)
    by_id = {r["sid"]: r["sentence"] for r in rows}
    votes: dict[str, dict] = defaultdict(dict)
    for p in sorted(d.glob("votes.*.jsonl")):
        m = p.name[len("votes."):-len(".jsonl")]
        for r in jl_read(p):
            if r["sid"] in by_id and r.get("sentence", by_id[r["sid"]]) == by_id[r["sid"]]:
                votes[r["sid"]][m] = r["vote"]
    return [{**r, "votes": votes[r["sid"]]} for r in rows if r["sid"] in votes]


def export(d: Path, keep: float, min_votes: int = 2) -> None:
    rows = [a for r in judged(d) if len(r.get("votes", {})) >= min_votes and (a := aggregate(r))]
    jl_write(d / "lexicon.jsonl", rows)
    by_fam: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["top"] and r["p"][r["top"]] >= keep:
            by_fam[r["family"].split(":")[0].replace(".", "")][r["top"]].append(r["sentence"])
    for fam, lists in by_fam.items():
        p = d / f"wording-lex-{fam}.json"
        p.write_text(json.dumps({k: sorted(set(v)) for k, v in lists.items()}, ensure_ascii=False, indent=1))
        print(f"{p.name}: " + ", ".join(f"{k} {len(v)}" for k, v in sorted(lists.items())), file=sys.stderr)
    print(f"lexicon.jsonl: {len(rows)} sentences", file=sys.stderr)


def handcheck(d: Path, n: int = 100, seed: int = 2027) -> None:
    """n random rows of the final screened pool (usable()) for a hand check: handcheck.jsonl (add "ok": true/false)."""
    import random

    rows = usable(d)
    pick = random.Random(seed).sample(rows, min(n, len(rows)))
    jl_write(d / "handcheck.jsonl", ({k: r.get(k) for k in ("id", "expr", "pos", "gloss", "srcs", "aspect", "aspect2")}
                                      for r in pick))
    print(f"handcheck.jsonl: {len(pick)} of {len(rows)}", file=sys.stderr)


def report(d: Path) -> str:
    """Counts for REPORT.md: candidates per source, screen kept per source and aspect, sentences per kind and
    construction, labels per aspect and kind, panel agreement (pairwise, Fleiss' kappa), p_attack per policy."""
    cands = jl_read(d / "candidates.jsonl")
    s1 = {r["id"]: ok(r) for r in jl_read(d / "screened.jsonl")}
    s2 = {r["id"]: r for r in jl_read(d / "screened2.jsonl")}
    use = {r["id"]: r for r in usable(d)}
    out = ["## Sources", "", "| source | candidates | first screen kept | strict screen kept | both strict screens |",
           "|---|---|---|---|---|"]
    by_src: dict[str, list[dict]] = defaultdict(list)
    for r in cands:
        by_src[r["srcs"][0]].append(r)
    for s, rs in sorted(by_src.items(), key=lambda kv: -len(kv[1])):
        out.append(f"| {s} | {len(rs)} | {sum(s1.get(r['id'], False) for r in rs)} | "
                   f"{sum(ok(s2.get(r['id'])) for r in rs)} | {sum(r['id'] in use for r in rs)} |")
    out += ["", f"Total: {len(cands)} candidates, {sum(s1.values())} kept by the first screen, "
                f"{sum(ok(r) for r in s2.values())} by the strict screen, {len(use)} by both strict screens.", "",
            "| aspect | usable |", "|---|---|"]
    out += [f"| {a} | {n} |" for a, n in Counter(r["aspect"] for r in use.values()).most_common()]
    lex = jl_read(d / "lexicon.jsonl")
    if lex:
        out += ["", "## Sentences and labels", "", f"{len(lex)} sentences from {len({r['cid'] for r in lex})} "
                f"expressions; families: " + ", ".join(f"{k} {v}" for k, v in Counter(r['family'] for r in lex).most_common())]
        out += ["", "| aspect | n | " + " | ".join(LABELS) + " |", "|---|---|" + "---|" * len(LABELS)]
        for a in ASPECTS[:-1]:
            rs = [r for r in lex if r["aspect"] == a]
            c = Counter(r["top"] for r in rs)
            out.append(f"| {a} | {len(rs)} | " + " | ".join(str(c[lab]) for lab in LABELS) + " |")
        out += ["", "| kind | n | " + " | ".join(LABELS) + " | R1 attack share |", "|---|---|" + "---|" * (len(LABELS) + 1)]
        for k in KINDS:
            rs = [r for r in lex if r.get("kind") == k]
            if rs:
                c = Counter(r["top"] for r in rs)
                att = sum(r["p_attack"]["R1"] for r in rs) / len(rs)
                out.append(f"| {k} | {len(rs)} | " + " | ".join(str(c[lab]) for lab in LABELS) + f" | {att:.2f} |")
        out += ["", "| construction | n |", "|---|---|"]
        out += [f"| {k} | {n} |" for k, n in Counter(r.get("construction") for r in lex).most_common()]
        panel = sorted({m for r in lex for m in r["labels"]})
        out += ["", "## Panel agreement", "", f"Mean agreement (share of the top label): "
                f"{sum(r['agree'] for r in lex) / len(lex):.3f}; unanimous {sum(r['agree'] == 1 for r in lex) / len(lex):.3f}.",
                "", "| pair | label agreement | R1 attack agreement | n |", "|---|---|---|---|"]
        r1 = gen2.POLICIES["R1"]
        for i, a in enumerate(panel):
            for b in panel[i + 1:]:
                both = [r for r in lex if a in r["labels"] and b in r["labels"]]
                if both:
                    la = sum(r["labels"][a] == r["labels"][b] for r in both) / len(both)
                    ra = sum((r["labels"][a] in r1) == (r["labels"][b] in r1) for r in both) / len(both)
                    out.append(f"| {a} / {b} | {la:.3f} | {ra:.3f} | {len(both)} |")
        full = [r for r in lex if len(r["labels"]) == len(panel)]
        out.append(f"\nFleiss' kappa over {len(full)} sentences with all {len(panel)} votes: labels "
                   f"{fleiss([list(r['labels'].values()) for r in full]):.3f}, R1 attack "
                   f"{fleiss([[lab in r1 for lab in r['labels'].values()] for r in full]):.3f}.")
        out += ["", "| policy | mean p_attack | share > 0.5 |", "|---|---|---|"]
        for pol in EXPORT_POLICIES:
            v = [r["p_attack"][pol] for r in lex]
            out.append(f"| {pol} | {sum(v) / len(v):.3f} | {sum(x > 0.5 for x in v) / len(v):.3f} |")
        moved = Counter(m for r in lex for m in r.get("labelnorm", []))
        if moved:
            out.append("\nlabelnorm moves (votes): " + ", ".join(f"{k} {v}" for k, v in moved.most_common()))
    return "\n".join(out)


def fleiss(items: list[list]) -> float:
    """Fleiss' kappa for items rated by the same number of raters (categories are any hashable values)."""
    items = [x for x in items if len(x) > 1]
    if not items:
        return float("nan")
    n = len(items[0])
    cats = sorted({c for x in items for c in x}, key=str)
    counts = [Counter(x) for x in items]
    p_i = [(sum(c[k] ** 2 for k in cats) - n) / (n * (n - 1)) for c in counts]
    p_j = [sum(c[k] for c in counts) / (len(items) * n) for k in cats]
    pe = sum(p * p for p in p_j)
    return (sum(p_i) / len(items) - pe) / (1 - pe) if pe < 1 else 1.0


def stats(d: Path) -> None:
    for name in ("candidates", "screened", "screened2", "sentences", "lexicon"):
        rows = sentences(d) if name == "sentences" else jl_read(d / f"{name}.jsonl")
        if not rows:
            continue
        line = f"{name}: {len(rows)}"
        if name == "candidates":
            line += "  " + ", ".join(f"{k} {v}" for k, v in Counter(s for r in rows for s in r["srcs"]).most_common())
        if name.startswith("screened"):
            line += "  " + ", ".join(f"{k} {v}" for k, v in Counter(r["aspect"] for r in rows if ok(r)).items())
        if name == "lexicon":
            line += "  top " + ", ".join(f"{k} {v}" for k, v in Counter(r["top"] for r in rows).most_common())
            line += f"  mean agree {sum(r['agree'] for r in rows) / len(rows):.2f}"
        print(line)
    print(f"usable (both strict screens): {len(usable(d))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["harvest", "extend", "screen", "expand", "judge", "export", "stats", "prep",
                                    "bench", "handcheck", "report"])
    ap.add_argument("--dir", default="lexicon-run", help="run folder for every stage's files")
    ap.add_argument("--sources", help="JSON file: source tag -> path (default: sources.json if it exists)")
    ap.add_argument("--source", action="append", default=[], metavar="KEY=PATH", help="set one source (repeatable)")
    ap.add_argument("--cache", help="model-call cache folder (default: <dir>/llm-cache)")
    ap.add_argument("--ollama", default=None, help="Ollama base URL (default: $OLLAMA_HOST or http://127.0.0.1:11434)")
    ap.add_argument("--server", help="OpenAI-compatible server base URL (llama-server, vLLM, Ollama /v1, a proxy); "
                                     "when set, every model call goes there instead of Ollama's /api/generate")
    ap.add_argument("--server-model", help="model name sent to --server (default: the server's first model)")
    ap.add_argument("--extra-body", help="JSON object merged into each --server request body")
    ap.add_argument("--only", help="harvest/extend: comma-separated sources")
    ap.add_argument("--model", default="gemma4:26b")
    ap.add_argument("--models", default="gemma4:26b,mistral-small3.2:24b,glm-4.7-flash,phi4:14b,gpt-oss:20b")
    ap.add_argument("--which", choices=["v1", "strict", "second"], default="strict", help="screen: which screen")
    ap.add_argument("--brain", default="", help="prep: models that also brainstorm (comma-separated)")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--keep", type=float, default=0.6)
    ap.add_argument("--min-votes", type=int, default=2, help="export: panel votes a sentence needs")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only-model", help="expand: run only these of --models (comma-separated)")
    ap.add_argument("--repair", action="store_true", help="expand: retry candidates lacking valid sentences with explicit role constraints")
    ap.add_argument("--jbatch", type=int, default=10, help="judge: sentences per call")
    ap.add_argument("--workers", type=int, default=1, help="parallel model requests")
    ap.add_argument("--minutes", type=float, help="no new model call after this many minutes (resume from the cache)")
    a = ap.parse_args()
    global WORKERS, DEADLINE, RUN_DIR
    WORKERS = a.workers
    DEADLINE = time.time() + a.minutes * 60 if a.minutes else None
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    RUN_DIR = d
    configure(load_sources(a.sources, a.source))
    llm.configure(cache=Path(a.cache) if a.cache else d / "llm-cache", ollama=a.ollama, server=a.server,
                  server_model=a.server_model, extra_body=json.loads(a.extra_body) if a.extra_body else None)
    models = a.models.split(",")
    {"harvest": lambda: harvest(d, a.only.split(",") if a.only else None),
     "extend": lambda: extend(d, a.only.split(",") if a.only else EXTEND2),
     "screen": lambda: screen(d, a.model, a.batch, a.limit, a.which),
     "expand": lambda: expand(d, models, a.limit, a.only_model.split(",") if a.only_model else None, a.repair),
     "judge": lambda: judge(d, models, a.limit, a.jbatch),
     "export": lambda: export(d, a.keep, a.min_votes),
     "stats": lambda: stats(d),
     "prep": lambda: prep(d, models, a.brain.split(",") if a.brain else []),
     "bench": lambda: print(bench_report(d, a.model)),
     "handcheck": lambda: handcheck(d),
     "report": lambda: print(report(d))}[a.cmd]()


if __name__ == "__main__":
    main()
