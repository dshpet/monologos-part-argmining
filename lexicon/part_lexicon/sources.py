# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Input files of the harvesters, by source key: sources.json and --source KEY=PATH.

sources.json maps a key to a path, or to an object with a "path" field (the format of sources.example.json, whose
other fields describe the source). Relative paths in the file are read from the file's folder; --source paths from
the working directory, and they win over the file. A key without a path, or whose path does not exist, is skipped
by its harvester with one notice on stderr.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

KEYS = {  # key -> what the path points at
    # copyrighted reference works and books: the user supplies their own copy
    "collins": "Collins English Dictionary and Thesaurus, Essential Edition (2021), EPUB",
    "oxford-idioms": "Oxford Dictionary of English Idioms (Ayto, 2010), EPUB",
    "ode": "Oxford Dictionary of English (Stevenson, 2010), EPUB",
    "holder": "How Not to Say What You Mean: A Dictionary of Euphemisms (Holder, 3rd ed., 2002), PDF",
    "oawt": "Oxford American Writer's Thesaurus (Lindberg, 3rd ed., 2012), PDF with a text layer",
    "cobuild": "Collins COBUILD Idioms Dictionary (2nd ed., reissued 2011), PDF with a text layer",
    "lawdict": "A Dictionary of Law (Oxford Quick Reference, 10th ed., 2022), EPUB",
    "spears": "McGraw-Hill's Dictionary of American Idioms and Phrasal Verbs (Spears, 2005), EPUB",
    "walton-wte": "Walton, Witness Testimony Evidence (2008), PDF",
    "walton-character": "Walton, Character Evidence: An Abductive Theory (2006), PDF",
    "walton-adhominem": "Walton, Ad Hominem Arguments (2009), EPUB",
    "vrij": "Vrij, Detecting Lies and Deceit (2nd ed., 2008), PDF",
    "pozner": "Pozner and Dodd, Cross-Examination: Science and Techniques (2nd ed.), PDF",
    "wigmore": "Wigmore, The Principles of Judicial Proof (1913, public domain), plain-text OCR",
    # open resources
    "wordnet": "folder: `wn` data directory holding Open English WordNet (lexicon id oewn)",
    "moby": "file: Moby Thesaurus II, mthesaur.txt",
    "wiktionary": "file: kaikki.org English Wiktionary extract (JSON lines)",
    "framenet": "folder: FrameNet 1.7 (framenet_v17, with frame/ and lu/)",
    "cldr": "file: Unicode CLDR annotations-en.xml",
    "ppdb": "file: PPDB 2.0 size L, all types, ppdb-2.0-l-all.gz",
    "conceptnet": "file: conceptnet-assertions-5.7.0.csv.gz",
    "hurtlex": "file: HurtLex 1.2 English, hurtlex_EN.tsv",
    "empath": "file: Empath categories.tsv",
    "mfd2": "file: Moral Foundations Dictionary 2.0, mfd2.0.dic",
    "slangsd": "file: SlangSD.zip",
    "urban-dictionary": "folder: urban-dictionary-word-list clone (data/*.data)",
    "epie": "folder: EPIE_Corpus clone (Static_idioms.txt, Formal_idioms.txt and their meanings)",
    "pie": "file: MWE_PIE data_cleaned.csv",
    "magpie": "file: MAGPIE_unfiltered.jsonl",
    "verbnet": "folder: VerbNet 3.3 XML (verbnet3)",
    "megaveridicality": "file: mega-veridicality-v2.1.zip",
    "dataverse-stance-lists": "folder: the Dataverse stance word lists (*.txt)",
    "hedging-lrec": "folder: hedging-lrec resources (hedge_words.txt, booster_words.txt)",
    "downward-entailing": "folder: cornell09 downward-entailing operator lists",
    "cap": "folder: Caselaw Access Project volumes, <reporter>/<volume>.zip",
    "transcripts": "folder: transcripts.py output, <source>.jsonl (first extraction)",
    "transcripts-v2": "folder: transcripts.py output, <source>.jsonl (second extraction, --cap 30000)",
    "lexvar": "folder: thesaurus.json, roget.json, datamuse.json of the PART lexvar sweep",
    "scope-cues": "file: cues.json written by `python -m part_lexicon.scope_cues` (optional expand cue words)",
    "bench": "folder: screening benchmark (candidates.jsonl, reference.jsonl), for prep and bench",
    "probe": "file: hand-labelled probe lines (lines.jsonl), the judge benchmark of prep and bench",
}
SOURCES: dict[str, Path] = {}
_NOTED: set[str] = set()


def load_sources(file: str | None, pairs: list[str]) -> dict[str, Path]:
    """Source key -> path from the JSON file (default sources.json, if it exists) and KEY=PATH pairs."""
    out: dict[str, Path] = {}
    f = Path(file) if file else Path("sources.json")
    if file or f.exists():
        for k, v in json.loads(f.read_text()).items():
            p = v.get("path") if isinstance(v, dict) else v
            if not k.startswith("_") and p:
                out[k] = f.parent / Path(p).expanduser()
    for pair in pairs:
        k, sep, v = pair.partition("=")
        if not sep or not k or not v:
            raise SystemExit(f"--source wants KEY=PATH, got {pair!r}")
        out[k] = Path(v).expanduser()
    for k in sorted(set(out) - set(KEYS)):
        print(f"unknown source key {k!r} (known: {', '.join(sorted(KEYS))})", file=sys.stderr)
    return out


def configure(mapping: dict[str, Path]) -> None:
    SOURCES.clear()
    SOURCES.update({k: Path(v) for k, v in mapping.items()})
    _NOTED.clear()


def src(key: str) -> Path | None:
    """The path of source `key`, or None (with one notice per key) when it is not configured or does not exist."""
    p = SOURCES.get(key)
    if p is not None and p.exists():
        return p
    if key not in _NOTED:
        _NOTED.add(key)
        why = "no path given" if p is None else f"{p} does not exist"
        print(f"skip {key}: {why} (set it in sources.json or with --source {key}=PATH)", file=sys.stderr)
    return None
