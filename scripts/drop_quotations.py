"""Drop the court-record quotations listed in data/court-quotations.tsv.

The listed strings contain a stretch of the Old Bailey Proceedings (Old Bailey Online, CC BY-NC 4.0; THIRD_PARTY.md).
For data that must be CC BY-SA throughout, run for example

    python scripts/drop_quotations.py data/wording-lexicon/*.json

A JSON file loses each listed string from its lists and is rewritten in the shipped format (one-space indentation, no
final newline); a JSONL file loses each row that holds a listed string, and the other lines are kept byte for byte.
Files are rewritten in place. A listed string that is not a list item (a key or the value of a field) cannot be
dropped without changing the file's structure: it is reported, and the script exits with status 1. --list names
another list with the same sha256 column (the Hugging Face pools carry their own).
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

LIST = Path(__file__).resolve().parents[1] / "data/court-quotations.tsv"


def listed(path: Path) -> set[str]:
    """The sha256 column of a quotation list; exits when there is none, so a wrong list cannot report a clean file."""
    if not path.is_file():
        sys.exit(f"--list {path}: no such file")
    lines = path.read_text(encoding="utf-8").splitlines()
    got = {line.split("\t", 1)[0] for line in lines[1:] if line}
    if not lines or lines[0].split("\t", 1)[0] != "sha256" or not all(re.fullmatch(r"[0-9a-f]{64}", x) for x in got):
        sys.exit(f"--list {path}: expected a TSV whose first column is sha256, one 64-hex digest a line")
    if not got:
        sys.exit(f"--list {path}: lists no quotations")
    return got


def digest(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def strings(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from strings(v)
    elif isinstance(o, str):
        yield o


def prune(o, drop: set[str]):
    if isinstance(o, dict):
        return {k: prune(v, drop) for k, v in o.items()}
    if isinstance(o, list):
        return [prune(v, drop) for v in o if not (isinstance(v, str) and digest(v) in drop)]
    return o


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    ap.add_argument("files", nargs="+", type=Path, help="JSON or JSONL files, rewritten in place")
    ap.add_argument("--list", type=Path, default=LIST, help="the sha256 list (default data/court-quotations.tsv)")
    a = ap.parse_args()
    drop = listed(a.list)
    texts = {}
    for f in a.files:  # every file read and parsed before any is rewritten: a bad one leaves the rest untouched
        if not f.is_file():
            sys.exit(f"{f}: no such file")
        texts[f] = f.read_text(encoding="utf-8", newline="")
        parts = [ln for ln in texts[f].split("\n") if ln.strip()] if f.suffix == ".jsonl" else [texts[f]]
        try:
            for part in parts:
                json.loads(part)
        except json.JSONDecodeError as e:
            sys.exit(f"{f}: not JSON ({e}); nothing was changed")
    left = 0
    for f in a.files:
        text = texts[f]
        if f.suffix == ".jsonl":
            # split at "\n" only: JSON strings may hold U+2028, which splitlines() breaks at; "\r" stays on its line
            lines = text.split("\n")
            ends = lines[-1] == ""
            lines = lines[:-1] if ends else lines
            keep = [ln for ln in lines if not ln.strip() or not any(digest(s) in drop for s in strings(json.loads(ln)))]
            gone = len(lines) - len(keep)
            f.write_text("\n".join(keep) + ("\n" if ends and keep else ""), encoding="utf-8", newline="")
        else:
            data = json.loads(text)
            before = sum(1 for _ in strings(data))
            data = prune(data, drop)
            gone = before - sum(1 for _ in strings(data))
            f.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            stay = sum(digest(x) in drop for x in strings(data))
            if stay:
                print(f"{f}: {stay} listed strings are keys or field values, not list items: remove them by hand")
                left += stay
        print(f"{f}: {gone} dropped")
    if left:
        sys.exit(1)


if __name__ == "__main__":
    main()
