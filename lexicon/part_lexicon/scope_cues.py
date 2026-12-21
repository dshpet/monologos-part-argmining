# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
"""Negation and speculation cue lexemes for optional expansion-prompt suggestions.

Reads only BioScope mirror train files and SFU's unsplit reviews. Extracts annotated
cues, never scopes or sentences; no attack, endorsement or commitment labels are
inferred. The output records training exposure, so SFU is not an untouched outside
evaluation corpus after these cues inform generation.

    python -m part_lexicon.scope_cues --aux AUX_FOLDER --out cues.json

AUX_FOLDER holds sfu-review-negation/SFU_Review_Corpus_Negation_Speculation/ (the SFU Review Corpus XML) and
tasksource__bioscope-spans/{abstracts,papers}/train.parquet (BioScope spans, Hugging Face tasksource/bioscope-spans);
pyarrow reads the parquet files. The lexicon reads cues.json as source `scope-cues`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from pathlib import Path

KINDS = {"negation": "negation", "speculation": "hedge"}


def normalize(text: str) -> str:
    text = " ".join(text.lower().replace("\x92", "'").replace("’", "'").split())
    text = text.strip('.,:;!?()[]" ')
    text = re.sub(r"\bca n't\b", "can't", text)
    text = re.sub(r"\bwo n't\b", "won't", text)
    text = re.sub(r"\s+(n't)\b", r"\1", text)
    if not re.fullmatch(r"[a-z]+(?:[ '/-][a-z]+)*", text) or len(text.split()) > 6:
        return ""
    return text


def sfu_document(path: Path, root: Path):
    for cue in ET.parse(path).getroot().iter("cue"):
        kind = KINDS.get(cue.get("type", ""))
        text = normalize(" ".join(w.text or "" for w in cue.iter("W")))
        if kind and text:
            yield dict(
                cue=text, kind=kind, source="sfu", doc=str(path.relative_to(root)), split="unsplit", train_exposure=True
            )


def bioscope_row(row: dict, file: str):
    meta = json.loads(row["metadata"])
    kind = {"negation_cues": "negation", "speculation_cues": "hedge"}.get(meta.get("field"))
    if not kind:
        return
    answers = row.get("answers") or {}
    for text, start in zip(answers.get("text", []), answers.get("answer_start", []), strict=True):
        # Reject malformed spans instead of accidentally harvesting scope/topic text.
        if not isinstance(start, int) or start < 0 or row["context"][start : start + len(text)] != text:
            continue
        cue = normalize(text)
        if cue:
            yield dict(
                cue=cue,
                kind=kind,
                source=f"bioscope:{Path(file).parent.name}",
                doc=meta["group"].rsplit(":", 1)[0],
                split="train",
                train_exposure=True,
            )


def aggregate(records, min_count: int = 2) -> list[dict]:
    groups = defaultdict(list)
    for r in records:
        groups[r["kind"], r["cue"]].append(r)
    out = []
    for (kind, cue), occurrences in sorted(groups.items()):
        if len(occurrences) < min_count:
            continue
        provenance = defaultdict(list)
        for r in occurrences:
            provenance[r["source"], r["split"]].append(r)
        out.append(
            dict(
                cue=cue,
                kind=kind,
                count=len(occurrences),
                documents=len({(r["source"], r["doc"]) for r in occurrences}),
                provenance=[
                    dict(source=s, split=split, count=len(rs), docs=sorted({r["doc"] for r in rs}), train_exposure=True)
                    for (s, split), rs in sorted(provenance.items())
                ],
            )
        )
    return out


def pool(rows: list[dict], name: str, min_count: int = 2) -> list[str]:
    if name not in {"hedge", "negation"}:
        return []
    return sorted({r["cue"] for r in rows if r["kind"] == name and r["count"] >= min_count})


def suggestions(name: str, path: Path | None = None) -> list[str]:
    """Read an extracted cue inventory; an absent inventory contributes no suggestions."""
    if path is None or not path.exists():
        return []
    return pool(json.loads(path.read_text())["cues"], name)


def extract(aux: Path, min_count: int = 2) -> dict:
    import pyarrow.parquet as pq

    records, inputs = [], []
    sfu = aux / "sfu-review-negation/SFU_Review_Corpus_Negation_Speculation"
    files = sorted(sfu.rglob("*.xml"))
    for path in files:
        records.extend(sfu_document(path, sfu))
    bioscope = aux / "tasksource__bioscope-spans"
    for subset in ("abstracts", "papers"):
        path = bioscope / subset / "train.parquet"
        if path.exists():
            files.append(path)
            for row in pq.read_table(path).to_pylist():
                records.extend(bioscope_row(row, f"{subset}/train.parquet"))
    for path in files:
        inputs.append(
            dict(
                path=str(path.relative_to(aux)),
                bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
        )
    return dict(
        version=1,
        usage="optional operator suggestions; no attack or commitment labels",
        split_policy={
            "bioscope:abstracts": "mirror document-disjoint derived train only; no native split",
            "bioscope:papers": "mirror train-only nine-document collection; no native split",
            "sfu": "unsplit collection exposed to training; not an untouched outside test",
        },
        min_count=min_count,
        inputs=inputs,
        occurrences=dict(Counter(r["source"] for r in records)),
        cues=aggregate(records, min_count),
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aux", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("cues.json"))
    ap.add_argument("--min-count", type=int, default=2)
    args = ap.parse_args()
    data = extract(args.aux, args.min_count)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n")
    print(
        json.dumps(
            {
                "out": str(args.out),
                "cue_counts": {k: len(pool(data["cues"], k)) for k in ("hedge", "negation")},
                "occurrences": data["occurrences"],
            }
        )
    )


if __name__ == "__main__":
    main()
