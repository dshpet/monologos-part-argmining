"""data/court-quotations.tsv stays in step with the shipped word lists, and scripts/drop_quotations.py removes exactly
the listed strings."""

import hashlib
import json
import subprocess
import sys

from paths import ROOT


def _listed(prefix: str) -> set[str]:
    rows = (ROOT / "data/court-quotations.tsv").read_text(encoding="utf-8").splitlines()[1:]
    return {r.split("\t")[0] for r in rows if r.split("\t")[2].startswith(prefix)}


def _hashes(o) -> list[str]:
    if isinstance(o, dict):
        return [h for v in o.values() for h in _hashes(v)]
    if isinstance(o, list):
        return [h for v in o for h in _hashes(v)]
    return [hashlib.sha256(o.encode("utf-8")).hexdigest()] if isinstance(o, str) else []


def test_every_listed_lexicon_string_is_shipped():
    shipped = {h for f in (ROOT / "data/wording-lexicon").glob("*.json") for h in _hashes(json.loads(f.read_text()))}
    listed = _listed("data/wording-lexicon/")
    assert listed and listed <= shipped


def test_drop_removes_the_listed_strings_only(tmp_path):
    src = ROOT / "data/wording-lexicon/wording-lex-phi4.json"
    f = tmp_path / src.name
    f.write_bytes(src.read_bytes())
    before = _hashes(json.loads(f.read_text()))
    subprocess.run([sys.executable, str(ROOT / "scripts/drop_quotations.py"), str(f)], check=True, capture_output=True)
    after = _hashes(json.loads(f.read_text()))
    listed = _listed("data/wording-lexicon/")
    assert after == [h for h in before if h not in listed]
    assert len(after) < len(before)
