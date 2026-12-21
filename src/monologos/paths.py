"""Where the package finds its inputs: the repository's data folder (MONOLOGOS_DATA overrides it) and the
resources shipped inside the package."""

import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
ROOT = PACKAGE.parents[1]  # the repository root, for a source checkout
DATA = Path(os.environ.get("MONOLOGOS_DATA") or ROOT / "data")
TRAIN = DATA / "part/train.jsonl"  # the official PART training file
WORDING = DATA / "wording"  # open-model wording lists, judged (*.judged.json)
WORDING_LEXICON = DATA / "wording-lexicon"  # open-model wording of lexicon expressions (wording-lex-*.json)
COVERING = DATA / "covering"  # covering arrays: covering.json (pairs), covering3.json, covering4.json
LEXICON = PACKAGE / "lexicon"  # en-words.txt, en-common.txt
NAMES = LEXICON / "names"  # male.txt, female.txt: NLTK's names corpus (Kantrowitz 1991), shipped with its README
HEADS_OF_STATE = DATA / "lexicon/heads-of-state-wikidata.csv"
RUNS = Path(os.environ.get("MONOLOGOS_RUNS") or "runs")  # default output folder of the generators (relative to cwd)
LEXICON_SOURCES = Path(os.environ.get("MONOLOGOS_LEXICONS") or ROOT / "lexicons")  # external lexicons, not shipped
