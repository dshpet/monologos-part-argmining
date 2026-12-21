# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""On the real source files of the PART project, every harvester of the release yields exactly the rows of the
original. The file locations come from the original module's own path constants; the large sources (Wiktionary,
PPDB, ConceptNet, the court-opinion volumes) are cut to a subset that both versions read. Skipped where the original
or its files are absent (for example in the standalone release)."""

from __future__ import annotations

import gzip
import itertools
import subprocess
from pathlib import Path

import pytest
from conftest import load_original

from part_lexicon import lexicon, sources

WIKT_WORDS = """liar honest dishonest drunk hammered sober tipsy wasted stoned reliable unreliable credible trustworthy
fib fibber lie lying trust mistaken false perjury perjurer biased grudge bribe corroborate blind deaf forget confused
asleep sketchy shady snitch phony fake bullshit spin pants vouch truthful accurate inaccurate untrue unfounded
alleged hearsay""".split()


@pytest.fixture(scope="module")
def orig():
    mod = load_original()
    if mod is None:
        pytest.skip("original lexicon.py not found or not importable (set LEXICON_ORIGINAL)")
    return mod


def need(*paths: Path) -> None:
    missing = [p for p in paths if not p.exists()]
    if missing:
        pytest.skip(f"source missing: {missing[0].name}")


@pytest.fixture(scope="module")
def subsets(orig, tmp_path_factory):
    """Small copies of the large sources (never links: a stage writing through a link would change the original)."""
    d = tmp_path_factory.mktemp("subsets")
    out = {}
    if orig.WIKT.exists():
        lines = list(itertools.islice(orig.WIKT.open(), 3000))
        pats = [f'"word": "{w}"' for w in WIKT_WORDS] + ['"pos": "proverb"']
        grep = subprocess.run(
            ["grep", "-F", "-m", "1500", *itertools.chain.from_iterable(("-e", p) for p in pats), str(orig.WIKT)],
            capture_output=True,
            text=True,
            check=False,
        )
        out["wiktionary"] = d / "wikt.jsonl"
        out["wiktionary"].write_text("".join(dict.fromkeys(lines + grep.stdout.splitlines(keepends=True))))
    for key, src, n in (("ppdb", orig.PPDB, 300_000), ("conceptnet", orig.CONCEPTNET, 300_000)):
        if src.exists():
            out[key] = d / src.name
            with gzip.open(src, "rt", errors="ignore") as f, gzip.open(out[key], "wt", compresslevel=1) as g:
                g.writelines(itertools.islice(f, n))
    vols = sorted(orig.CAP.glob("*/*.zip"))[:3]
    if vols:
        for v in vols:
            (d / "cap" / v.parent.name).mkdir(parents=True, exist_ok=True)
            (d / "cap" / v.parent.name / v.name).write_bytes(v.read_bytes())
        out["cap"] = d / "cap"
    return out


@pytest.fixture
def both(orig, subsets, monkeypatch):
    """Point the original at the subsets and the release at the same files as the original; return run(name)."""
    lib = orig.LIBLEX
    if "wiktionary" in subsets:
        monkeypatch.setattr(orig, "WIKT", subsets["wiktionary"])
    for key, attr in (("ppdb", "PPDB"), ("conceptnet", "CONCEPTNET"), ("cap", "CAP")):
        if key in subsets:
            monkeypatch.setattr(orig, attr, subsets[key])
    ud = sorted((lib / "urban-dictionary-word-list/repos").glob("*"))
    books = orig.COLLINS.parent
    mapping = {
        "wiktionary": orig.WIKT,
        "moby": orig.MOBY,
        "framenet": orig.FN,
        "cldr": orig.CLDR,
        "ppdb": orig.PPDB,
        "conceptnet": orig.CONCEPTNET,
        "cap": orig.CAP,
        "hurtlex": lib / "hurtlex/repos/valeriobasile_hurtlex/lexica/EN/1.2/hurtlex_EN.tsv",
        "empath": lib / "empath/repos/Ejhfast_empath-client/empath/data/categories.tsv",
        "mfd2": lib / "mfd2/mfd2.0.dic",
        "slangsd": lib / "slangsd/SlangSD.zip",
        "urban-dictionary": ud[0] if ud else lib / "absent",
        "epie": lib / "epie/repos/prateeksaxena2809_EPIE_Corpus",
        "pie": lib / "pie/repos/zhjjn_MWE_PIE/data_cleaned.csv",
        "magpie": lib / "magpie/repos/hslh_magpie-corpus/MAGPIE_unfiltered.jsonl",
        "verbnet": lib / "verbnet/verbnet3",
        "megaveridicality": lib / "megaveridicality/mega-veridicality-v2.1.zip",
        "dataverse-stance-lists": lib / "dataverse-stance-lists",
        "hedging-lrec": lib / "hedges/repos/hedging-lrec_resources",
        "downward-entailing": lib / "downward-entailing",
        "transcripts": orig.HERE / "runs/transcripts",
        "transcripts-v2": orig.HERE / "runs/transcripts/v2",
        "lexvar": orig.HERE / "runs/lexvar",
        "collins": orig.COLLINS,
        "oxford-idioms": orig.IDIOMS,
        "ode": orig.ODE,
        "holder": orig.HOLDER,
        "oawt": orig.OAWT,
        "cobuild": orig.COBUILD,
        "lawdict": orig.LAWDICT,
        "spears": orig.SPEARS,
    }
    for tag, pattern in orig.PROSE.items():
        found = sorted(books.glob(pattern))
        mapping[tag] = found[0] if found else books / "absent"
    sources.configure({k: v for k, v in mapping.items() if v.exists()})
    monkeypatch.setattr(lexicon, "RUN_DIR", orig.HERE / "runs/lexicon")  # read only: brainstorm.*.jsonl

    def run(name: str) -> tuple[list, list]:
        return list(orig.HARVESTERS[name]()), list(lexicon.HARVESTERS[name]())

    run.mapping = mapping
    return run


OPEN = [
    "moby",
    "wiktionary",
    "framenet",
    "cldr",
    "proverbs",
    "wikt-ext",
    "ppdb",
    "conceptnet",
    "hurtlex",
    "empath",
    "mfd2",
    "slang",
    "idioms2",
    "verbnet",
    "verbs",
    "transcripts",
    "court2",
    "lexvar",
    "cap",
    "brainstorm",
]
NEEDS = {
    "moby": ["moby"],
    "wiktionary": ["wiktionary"],
    "framenet": ["framenet"],
    "cldr": ["cldr"],
    "proverbs": ["wiktionary"],
    "wikt-ext": ["wiktionary"],
    "ppdb": ["ppdb", "wiktionary"],
    "conceptnet": ["conceptnet", "wiktionary"],
    "hurtlex": ["hurtlex", "wiktionary"],
    "empath": ["empath", "wiktionary"],
    "mfd2": ["mfd2", "wiktionary"],
    "slang": ["slangsd", "urban-dictionary", "wiktionary"],
    "idioms2": ["epie", "pie", "magpie", "wiktionary"],
    "verbnet": ["verbnet"],
    "verbs": ["megaveridicality", "dataverse-stance-lists"],
    "transcripts": ["transcripts"],
    "court2": ["transcripts-v2"],
    "lexvar": ["lexvar", "wiktionary"],
    "cap": ["cap"],
    "brainstorm": [],
}


@pytest.mark.parametrize("name", OPEN)
def test_open_source_harvester_matches_original(both, name):
    need(*(both.mapping[k] for k in NEEDS[name]))
    a, b = both(name)
    assert a == b
    assert a or name in ("brainstorm",), f"{name}: no rows on the subset, the comparison would be empty"


def test_wordnet_harvesters_match_original(orig, both, monkeypatch):
    try:
        import wn
        from toolkit.paths import WORDNET_DATA
    except ImportError:
        pytest.skip("wn or the original's WordNet location is not available")
    need(WORDNET_DATA)
    monkeypatch.setenv("WN_DATA_DIR", str(WORDNET_DATA))
    wn.config.data_directory = WORDNET_DATA
    sources.configure({"wordnet": WORDNET_DATA, "wiktionary": both.mapping["wiktionary"]})
    for name in ("wordnet", "wn-comp"):
        a, b = both(name)
        assert a and a == b, name


COPYRIGHTED = ["collins", "idioms", "ode", "holder", "oawt", "cobuild", "lawdict", "spears", "prose"]
KEY = {"idioms": "oxford-idioms"}


@pytest.mark.parametrize("name", COPYRIGHTED)
def test_copyrighted_source_harvester_matches_original(both, name):
    if name == "prose":
        tags = [t for t in lexicon.PROSE if both.mapping[t].exists()]
        if not tags:
            pytest.skip("no book of the prose harvester present")
    else:
        need(both.mapping[KEY.get(name, name)])
    a, b = both(name)
    assert a and a == b


def test_cue_pools_match_original(orig, both, monkeypatch):
    """The expand prompt's cue words: with the scope-cue inventory (as the original reads it now) and without it
    (as the five local writer families ran, before the inventory existed)."""
    need(both.mapping["dataverse-stance-lists"])
    cues = orig.HERE / "runs/scope-cues/cues.json"
    present = {k: v for k, v in both.mapping.items() if v.exists()}
    kinds = ("hedge", "booster", "report", "negation")
    if cues.exists():
        sources.configure({**present, "scope-cues": cues})
        assert [orig._pool(k) for k in kinds] == [lexicon._pool(k) for k in kinds]
    import scope_cues as orig_scope_cues  # the original's sibling module, importable once the original is loaded

    monkeypatch.setattr(orig_scope_cues, "suggestions", lambda kind: [])
    sources.configure(present)
    assert [orig._pool(k) for k in kinds] == [lexicon._pool(k) for k in kinds]
