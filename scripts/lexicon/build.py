"""Speech-verb word list for the readers, mined from open lexical resources (no hand-written words).

Proposers (a verb of saying): verb lexical units of the FrameNet 1.7 communication frames FN_FRAMES and members of the
VerbNet 3.3 communication classes VN_CLASSES (subclasses included). Supporters, recorded but never proposing: the
Dataverse report-verb and Hooper assertive lists, VerbNet conjecture-29.5, and PPDB 2.0 paraphrases of the readers'
own speech forms (score >= PPDB_MIN).
Filters, in order (the first that applies is recorded as the reason):
    multiword          a phrase ("spill beans"): the readers match single verbs
    not a verb         no English verb entry in Wiktionary (kaikki.org extract): VerbNet spelling slips
    question           a Questioning frame or inquire/interrogate class verb: asks, does not assert
    hearsay            also a VerbNet learn-14 or comprehend-87.2 verb ("read that ..."): reports information received
    polarity           a downward-entailing operator (Danescu-Niculescu-Mizil et al. 2009) or a MegaVeridicality
                       "denies" verb: the clause it embeds is denied, so the line is no assertion of it
    hedge              a hedge (Hyland 2005, Columbia, hedging-lrec) or speculation cue (SFU Review corpus, BioScope
                       abstracts) and not a MegaVeridicality "commits" verb: the speaker does not commit to the clause
    no that-clause     no FrameNet valence with a finite clause (Sfin), no VerbNet "NP V that S" frame (indicative,
                       not S-SUBJUNCT) and no MegaVeridicality "NP Ved that S" acceptability >= ACCEPT_MIN (1-7
                       scale): "X Vs that C" is not attested
Forms: 3rd person singular present and past from the lemma's Wiktionary verb entry (LemmInflect where Wiktionary
lists none), then:
    known              already matched by the readers' own speech verbs (speech_patterns.SPEECH_BASE)
    noun-guarded       the form is a noun in Wiktionary ("whispers", "remarks"): listed only before "that" and never
                       after a determiner or a possessive ("Bo's remarks that ...", "the whispers that ..."), so the
                       noun reading makes no speaker
    person name        the form or its lemma is a first name or surname (NLTK names, nicknames table, training-set
                       names: "Miles", "Carol"): excluded
    plain              the lemma's VerbNet classes are all communication or attitude classes
    that-only          the lemma also has another VerbNet class ("write", "observe", "add")
Every listed form counts as speech only before "that" or ":" (rules_reader.lexwords_speech); the tiers record why a form
is listed, and the noun-guarded tier adds the determiner and possessive guard.
    pip install lemminflect
    MONOLOGOS_LEXICONS=DIR python scripts/lexicon/build.py [OUT]
DIR (default: lexicons/ in the repository root) holds the downloaded resources (framenet/, verbnet/, ppdb/,
wiktionary/, nicknames/, dataverse-stance-lists/, downward-entailing/, hedges/, sfu-negation-speculation/, bioscope/).
Writes OUT/lexwords.json (default: src/monologos/; FrameNet Evidence/Verification verbs left out) and
scripts/lexicon/SOURCES.tsv.
"""

import argparse
import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path

from lemminflect import getInflection, getLemma

ROOT = Path(__file__).resolve().parents[2]  # repository root
LEX = Path(os.environ.get("MONOLOGOS_LEXICONS") or ROOT / "lexicons")  # FrameNet, VerbNet, PPDB, name lists
OUT = Path(__file__).resolve().parent
FN_FRAMES = [
    "Statement",
    "Telling",
    "Reporting",
    "Communication",
    "Judgment_communication",
    "Questioning",
    "Reveal_secret",
    "Complaining",
    "Communication_manner",
    "Affirm_or_deny",
]
QUESTION = {"framenet:Questioning", "verbnet:inquire-37.1.2", "verbnet:interrogate-37.1.3"}
VN_CLASSES = [
    "say-37.7",
    "tell-37.2",
    "complain-37.8",
    "lecture-37.11",
    "manner_speaking-37.3",
    "transfer_mesg-37.1.1",
    "confess-37.10",
    "advise-37.9",
    "talk-37.5",
    "chit_chat-37.6",
    "inquire-37.1.2",
    "interrogate-37.1.3",
    "declare-29.4",
]
SUPPORT_VN = ["conjecture-29.5"]
SPEECH_VN = re.compile(r"-(?:37|29\.[45])(?:[.-]|$)")  # communication (37.*), declare-29.4, conjecture-29.5
HEARSAY_VN = re.compile(r"(?:learn-14|comprehend-87\.2)\b")  # verbs of learning and understanding
PPDB_MIN = 3.5
ACCEPT_MIN = 4.0
MEGAVER = OUT / "megaver.json"  # MegaVeridicality v2.1 (CC BY-SA 4.0) summarised per verb; rule in its "rule" field
WIKT = LEX / "wiktionary/kaikki.org-dictionary-English.jsonl"
DEAD = {"obsolete", "archaic", "rare", "dated", "nonstandard", "misspelling", "nonce-word"}  # noun senses ignored


def framenet() -> tuple[dict[str, set[str]], set[str]]:
    """verb lexical units of FN_FRAMES; those whose annotated valences realise a frame element as a finite clause
    (phrase type Sfin: "aver that ...")."""
    out, that_s = defaultdict(set), set()
    for fr in FN_FRAMES:
        xml = (LEX / f"framenet/framenet_v17/frame/{fr}.xml").read_text(encoding="utf-8")
        for lu_id, lu in _lus(xml):
            out[lu].add(f"framenet:{fr}")
            luf = LEX / f"framenet/framenet_v17/lu/lu{lu_id}.xml"
            if luf.exists() and re.search(r'<valenceUnit[^>]*PT="Sfin"', luf.read_text(encoding="utf-8")):
                that_s.add(lu)
    return out, that_s


def _lus(xml: str) -> list[tuple[str, str]]:
    """(id, lemma) of the verb lexical units of a frame file."""
    out = []
    for tag in re.findall(r"<lexUnit\b[^>]*>", xml):
        name, lu_id = re.search(r'name="([^"]+)"', tag), re.search(r'\bID="(\d+)"', tag)
        if name and lu_id and name.group(1).endswith(".v"):
            out.append((lu_id.group(1), name.group(1)[:-2]))
    return out


def verbnet() -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    """members of VN_CLASSES and SUPPORT_VN; every class of every verb; verbs with an indicative "NP V that S" frame
    (inherited from the parent class)."""
    chosen, classes, that_s = defaultdict(set), defaultdict(set), set()

    def walk(el, top: str, frames: list[tuple[str, str]]):
        fr = frames + [(d.get("primary", ""), d.get("secondary", "")) for d in el.findall("FRAMES/FRAME/DESCRIPTION")]
        cid = el.get("ID")
        for m in el.findall("MEMBERS/MEMBER"):
            name = m.get("name")
            classes[name].add(cid)
            if top in VN_CLASSES + SUPPORT_VN:
                chosen[name].add(f"verbnet:{cid}" if top in VN_CLASSES else f"verbnet-support:{cid}")
            if any(p == "NP V that S" and "SUBJUNCT" not in s for p, s in fr):
                that_s.add(name)
        for sub in el.findall("SUBCLASSES/VNSUBCLASS"):
            walk(sub, top, fr)

    for f in sorted((LEX / "verbnet/verbnet3").glob("*.xml")):
        root = ET.parse(f).getroot()
        walk(root, root.get("ID"), [])
    return chosen, classes, that_s


def lines(path: Path) -> list[str]:
    return [
        x.strip()
        for x in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if x.strip() and not x.startswith("#")
    ]


def ppdb(seeds: set[str]) -> dict[str, set[str]]:
    """ppdb-seeds.txt: the PPDB 2.0 L rules whose source is a reader speech form (zcat | grep)."""
    out = defaultdict(set)
    for ln in (OUT / "ppdb-seeds.txt").read_text(encoding="utf-8").splitlines():
        parts = [p.strip() for p in ln.split("|||")]
        if len(parts) < 4 or not parts[0].startswith("[VB"):
            continue
        score = re.search(r"PPDB2\.0Score=([\d.]+)", parts[3])
        if parts[1] in seeds and score and float(score.group(1)) >= PPDB_MIN and re.fullmatch(r"[a-z]+", parts[2]):
            out[parts[2]].add(f"ppdb:{parts[1]}")
    return out


def speculation_cues() -> set[str]:
    """single-word speculation cues of the SFU Review corpus and the BioScope abstracts, lemmatised as verbs."""
    words = set()
    z = zipfile.ZipFile(LEX / "sfu-negation-speculation/SFU_Review_Corpus_Negation_Speculation.zip")
    for n in z.namelist():
        if n.endswith(".xml"):
            for m in re.finditer(
                r'<cue[^>]*type="speculation"[^>]*>(.*?)</cue>', z.read(n).decode("utf8", "replace"), re.S
            ):
                words.add(" ".join(re.findall(r"<W>(.*?)</W>", m.group(1))).lower())
    bio = zipfile.ZipFile(LEX / "bioscope/bioscope.zip").read("abstracts.xml").decode("utf8", "replace")
    words |= {w.lower() for w in re.findall(r'<cue type="speculation"[^>]*>([^<]*)</cue>', bio)}
    return {(getLemma(w, upos="VERB") or (w,))[0] for w in words if re.fullmatch(r"[a-z]+", w)}


def wiktionary(words: set[str]) -> tuple[set[str], dict[str, dict[str, str]]]:
    """(words that are an English noun or a noun's plural, {verb lemma: {"VBZ": form, "VBD": form}}) from the
    kaikki.org English Wiktionary extract, read through a fixed-string grep for the words' entries."""
    pat = OUT / "wikt-patterns.txt"
    pat.write_text("".join(f'"word": "{w}"\n' for w in sorted(words)), encoding="utf-8")
    raw = subprocess.run(["grep", "-F", "-f", str(pat), str(WIKT)], capture_output=True, text=True).stdout
    pat.unlink()
    nouns, verbs = set(), {}
    for ln in raw.splitlines():
        e = json.loads(ln)
        if e.get("lang_code") != "en" or e.get("word") not in words:
            continue
        live = [x for x in e.get("senses", []) if not set(x.get("tags", [])) & DEAD]
        if e.get("pos") == "noun" and live:
            nouns.add(e["word"])
            nouns.update(f["form"] for f in e.get("forms", []) if "plural" in f.get("tags", []))
        elif e.get("pos") == "verb" and not any("form-of" in s.get("tags", []) for s in e.get("senses", [])):
            fs = verbs.setdefault(e["word"], {})
            for f in e.get("forms", []):
                tags = set(f.get("tags", []))
                if {"third-person", "singular", "present"} <= tags and "VBZ" not in fs:
                    fs["VBZ"] = f["form"]
                elif tags == {"past"} and "VBD" not in fs:
                    fs["VBD"] = f["form"]
    return nouns, verbs


TRAIN = ROOT / "data/part/train.jsonl"


def person_names() -> dict[str, str]:
    """lower-cased first names and surnames -> source: the NLTK names corpus (src/monologos/lexicon/names), the
    nicknames table, and every capitalised word of a name in the training set (its answers and its "Witness X Y"
    mentions). The CLDR files held here are emoji annotations and carry no person names."""
    out: dict[str, str] = {}
    for f in ("male.txt", "female.txt"):
        for w in lines(ROOT / "src/monologos/lexicon/names" / f):
            out.setdefault(w.lower(), "nltk-names")
    for ln in lines(LEX / "nicknames/names.csv")[1:]:
        for w in (ln.split(",")[0], ln.split(",")[-1]):
            out.setdefault(w.strip().lower(), "nicknames")
    for ln in TRAIN.read_text(encoding="utf-8").splitlines():
        r = json.loads(ln)
        words = [w for n in r["multi_label"] for w in n.split()]
        words += [
            w for m in re.findall(r"\bWitness ((?:[A-Z][\w'’-]+ ?){1,3})", r["multi_label_prompt"]) for w in m.split()
        ]
        for w in words:
            out.setdefault(w.lower(), "train-names")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", nargs="?", type=Path, default=ROOT / "src/monologos", help="folder for lexwords.json")
    TREE = ap.parse_args().out.resolve()
    sys.path.insert(0, str(ROOT / "src"))
    from monologos import speech_patterns

    base = speech_patterns.SPEECH_BASE  # the readers' own list, without this word list
    known_re = re.compile(rf"(?:{base})", re.I)
    seeds = set(re.findall(r"[a-z]+", base))

    fn, fn_that = framenet()
    vn, vn_classes, that_s = verbnet()
    that_s |= {k.replace(" ", "_") for k in fn_that}
    support_lists = {
        "dataverse:report_verbs": set(lines(LEX / "dataverse-stance-lists/report_verbs.txt")),
        "dataverse:assertives_hooper1975": set(lines(LEX / "dataverse-stance-lists/assertives_hooper1975.txt")),
    }
    de = {
        re.split(r"\t+", x)[1]
        for x in lines(LEX / "downward-entailing/cornell09-downward-entailing-operators.txt")
        if x.startswith("DE(ND)")
    }
    hedges = (
        set(lines(LEX / "dataverse-stance-lists/hedges_hyland2005.txt"))
        | set(lines(LEX / "hedges/columbia_hedge_words_list.txt"))
        | set(lines(LEX / "hedges/repos/hedging-lrec_resources/hedge_words.txt"))
        | speculation_cues()
    )
    megaver = json.loads(MEGAVER.read_text(encoding="utf-8"))["verbs"]
    names = person_names()

    cand: dict[str, set[str]] = defaultdict(set)
    for src in (fn, vn):
        for k, v in src.items():
            cand[k.replace("_", " ")] |= v
    proposed = {k for k, v in cand.items() if any(s.startswith(("framenet:", "verbnet:")) for s in v)}
    for name, words in support_lists.items():
        for w in words & proposed:
            cand[w].add(name)
    for w, s in ppdb(seeds).items():
        lem = (getLemma(w, upos="VERB") or (w,))[0]
        if lem in proposed:
            cand[lem] |= s
    cand = {k: v for k, v in cand.items() if k in proposed}

    single = {k for k in cand if re.fullmatch(r"[a-z]+", k)}
    guess = {k: {t: getInflection(k, tag=t)[0] for t in ("VBZ", "VBD")} for k in single}
    nouns, wverbs = wiktionary(single | {f for g in guess.values() for f in g.values()})
    missing = {f for k in single & set(wverbs) for t, f in wverbs[k].items()} - nouns
    if missing:  # the Wiktionary forms LemmInflect did not produce: their noun status too
        nouns |= wiktionary(missing)[0]

    rows, plain, that_only, guarded = [], {}, {}, {}
    for lem, srcs in sorted(cand.items()):
        mv = megaver.get(lem, {}).get("NP Ved that S", {}).get("pos") or {}
        srcs_s = ";".join(sorted(srcs))
        mvtxt = f"{mv.get('class')}/{mv.get('acceptability')}" if mv else "-"
        other = sorted(c for c in vn_classes.get(lem.replace(" ", "_"), ()) if not SPEECH_VN.search(c))
        reason = None
        if lem not in single:
            reason = "multiword"
        elif lem not in wverbs:
            reason = "not a verb (Wiktionary)"
        elif srcs & QUESTION:
            reason = "question"
        elif any(HEARSAY_VN.match(c) for c in other):
            reason = "hearsay"
        elif lem in de or mv.get("class") == "denies":
            reason = "polarity"
        elif lem in hedges and mv.get("class") != "commits":
            reason = "hedge"
        elif lem not in that_s and not mv.get("acceptability", 0) >= ACCEPT_MIN:
            reason = "no that-clause"
        if reason:
            rows.append((lem, "", "excluded", reason, srcs_s, mvtxt, ",".join(other)))
            continue
        forms = {t: wverbs[lem].get(t) or guess[lem][t] for t in ("VBZ", "VBD")}
        for f in sorted(set(forms.values())):
            if known_re.fullmatch(f):
                rows.append((lem, f, "known", "already in speech_patterns.SPEECH_BASE", srcs_s, mvtxt, ",".join(other)))
            elif f in names or lem in names:
                hit = f if f in names else lem
                rows.append((lem, f, "excluded", f"person name '{hit}' ({names[hit]})", srcs_s, mvtxt, ",".join(other)))
            elif f in nouns:
                guarded[f] = lem
                rows.append((lem, f, "noun-guarded", "noun form (Wiktionary)", srcs_s, mvtxt, ",".join(other)))
            elif other:
                that_only[f] = lem
                rows.append((lem, f, "that-only", "also another VerbNet class", srcs_s, mvtxt, ",".join(other)))
            else:
                plain[f] = lem
                rows.append((lem, f, "plain", "", srcs_s, mvtxt, ""))

    with (OUT / "SOURCES.tsv").open("w", encoding="utf-8") as out:
        out.write(
            "lemma\tform\tdecision\treason\tsources\tmegaveridicality NP-Ved-that-S (class/acceptability)\t"
            "other VerbNet classes\n"
        )
        for r in rows:
            out.write("\t".join(r) + "\n")
    # Evidential verbs out: a verb of FrameNet's Evidence or Verification frame takes inanimate subjects
    # ("Cross-examination revealed that ..."), so as a speech verb it would make a person of its subject.
    ns = "{http://framenet.icsi.berkeley.edu}"
    evidential = {
        lu.get("name").rsplit(".", 1)[0]
        for fr in ("Evidence", "Verification")
        for lu in ET.parse(LEX / f"framenet/framenet_v17/frame/{fr}.xml").getroot().iter(ns + "lexUnit")
        if lu.get("name").rsplit(".", 1)[1] == "v"
    }
    tiers = {"speech_plain": plain, "speech_that": that_only, "speech_noun_guarded": guarded}
    lexwords = {
        "about": "speech verbs mined from open lexical resources by scripts/lexicon/build.py; per-form sources and "
        "filters in scripts/lexicon/SOURCES.tsv; less the verbs of FrameNet's Evidence and Verification frames",
        **{t: {f: lem for f, lem in forms.items() if lem not in evidential} for t, forms in tiers.items()},
    }
    (TREE / "lexwords.json").write_text(json.dumps(lexwords, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(
        len(cand),
        "candidates;",
        len(plain),
        "plain forms;",
        len(that_only),
        "that-only forms;",
        len(guarded),
        "noun-guarded forms;",
        sum(r[2] == "excluded" for r in rows),
        "excluded rows",
    )


if __name__ == "__main__":
    main()
