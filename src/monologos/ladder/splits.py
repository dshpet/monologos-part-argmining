"""Train/dev/eval split manifest for generated PART sets, with leakage control against every eval source.

Each row of the generated sets (default runs/gen4-r2, recursively; the six-step ladder `levels/` is left out, and a
file in `lex/` replaces the top-level file of the same name) gets one split, decided in this order:
    dropped       label_uncertain on the row or in ladder.sets (its gold rests on a judgement-call label), or offensive
    test-only     handwritten (a hand-written template or list): scored, never trained on
    eval          every row of a held-out writer family (deepseek, llama4)
    eval          a leak of an eval source: its graph cluster and wording family occur together in an eval source (at
                  every graph size), or its binary or multi-label prompt equals an eval prompt (whitespace collapsed:
                  an exact re-render), or it shows a lexicon variant of the eval fifth (variants split by expression
                  hash); in a blind family the same leaks go to blind-eval
    blind-eval    a blind family (gptoss, qwen36): one fifth of its graph clusters, by hash, never train
    blind-train   the rest of a blind family: only the final all-family model may train on it
    dev, train    the rest, one tenth of the (cluster, family) keys to dev, by hash
Twins share the held-out decision: paraphrase families (rows with one `family_id`), sensitive content twins (ids
ending -n/-s) and commitment twins (an item and its -ctl and -atk rows, one line apart with opposite answers). A twin
of a test-only, eval or blind-eval row that would train goes to eval (blind-eval in a blind family).
Graph cluster: the Weisfeiler-Lehman hash of the labelled attack graph with claimers marked (stats.graph_cluster), so
names, order and wording are ignored. Eval sources are the frozen sets the scoreboard uses and the sealed lockbox,
listed in EVAL; the organisers' train.jsonl is training material, not an eval source. The defaults name folders of
the run tree the released tagger was trained from, which is not shipped (its pools are on Hugging Face, see
docs/data-provenance.md); --sets and --eval point the split at other sets.

    python -m monologos.ladder.splits --sets runs/gen4-r2 \
        --out runs/gen4-r2/splits.jsonl
Writes the manifest (id, file, family, cluster, split, reason) and a report next to it (splits.md): split counts per
family and per set (directory and set name), the reasons rows leave training, exact re-renders per eval source, and
the frozen ladder.sets sweep rows that show a train-side variant (to leave out of scoring once a model trained on
these sets).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

PART = Path(".")  # the folder holding runs/ (the generators' output root); run from there

FAMILIES = ("gemma4", "phi4", "glm47", "mistral32", "gptoss", "qwen36", "realtext", "deepseek", "llama4") + tuple(
    f for f in os.environ.get("PART_EXTRA_FAMILIES", "").split(",") if f
)  # extra writer families
BLIND = ("gptoss", "qwen36")
HELDOUT = ("deepseek", "llama4")  # held-out writers: evaluation only, never trained on
EVAL = [
    "runs/v3/sets",
    "runs/opus/baseline/rows.jsonl",
    "runs/gen4",
    "runs/lockbox",
    "runs/l4cells/dev",
    "runs/l4cells/sealed",
]  # under PART; the sealed sets (lockbox, l4cells/sealed) are read only for these leak checks
SKIP_DIRS = {"lara", "inspect", "fuzz", "constructions", "speaker", "base"}  # constructions: own train/eval files
EXCLUDE = {"levels"}  # under --sets: the six-step ladder, replaced by the seven-level one (levels7/)
SPLITS = ("train", "dev", "eval", "blind-train", "blind-eval", "test-only", "dropped")
HELD = {"eval", "blind-eval", "test-only"}


def rel(p: Path, base: Path = PART) -> str:
    return str(p.relative_to(base)) if p.is_relative_to(base) else str(p)


def h(s: str, mod: int) -> int:
    return int(hashlib.sha1(s.encode()).hexdigest()[:12], 16) % mod


def cluster(r: dict) -> str | None:
    from monologos.stats import graph_cluster

    if not r.get("edges") and not r.get("claimers"):
        return None
    return graph_cluster({k: v for k, v in r.items() if k != "gen4"})


def label_uncertain(r: dict) -> bool:
    """Gold rests on a judgement call: the row's own flag (ladder.levels) or ladder.sets's (ambiguous commitment,
    lexicon variant)."""
    return bool(r.get("label_uncertain") or (r.get("gen4") or {}).get("label_uncertain"))


def family(r: dict, path: Path) -> str:
    f = r.get("family") or ""
    for x in FAMILIES:
        if f.startswith(x) or path.name.startswith(x) or f"/{x}" in str(path):
            return x
    return f or "?"


def text_keys(r: dict) -> set[str]:
    """Exact-text keys of a row's two prompts (whitespace collapsed, nothing masked)."""
    return {
        hashlib.sha1(" ".join(r[k].split()).encode()).hexdigest()
        for k in ("binary_prompt", "multi_label_prompt")
        if isinstance(r.get(k), str)
    }


def twin_key(r: dict) -> str | None:
    """The item a twin row belongs to: a paraphrase family (family_id: one graph, claim and cast in K wordings),
    sensitive -n/-s pairs, commitment items with their -ctl and -atk rows."""
    if r.get("family_id"):
        return r["family_id"]
    if (r.get("gen4") or {}).get("set") == "sensitive":
        return re.sub(r"-[ns]$", "", r["id"])
    if (r.get("gen4") or {}).get("set") == "commitment":
        return re.sub(r"-(ctl|atk)$", "", r["id"])
    return None


def files_of(path: Path, exclude: set[str] = frozenset()) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(p for p in path.rglob("*.jsonl") if not (SKIP_DIRS | exclude) & set(p.relative_to(path).parts[:-1]))
    lex = {p.name for p in files if p.parent == path / "lex"}
    return [p for p in files if not (p.parent == path and p.name in lex)]


def rows_of(path: Path, exclude: set[str] = frozenset()):
    for p in files_of(path, exclude):
        with p.open(encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(r, dict) and "multi_label_prompt" in r and "id" in r:
                    yield p, r


def decide(r: dict, fam: str, c: str, keys: set, texts: dict[str, str], eval_vid: set) -> tuple[str, str]:
    """(split, reason) of one row before twins are paired."""
    if label_uncertain(r):
        return "dropped", "label_uncertain"
    if r.get("offensive"):
        return "dropped", "offensive"
    if r.get("handwritten"):
        return "test-only", "handwritten"
    held = "blind-eval" if fam in BLIND else "eval"
    if fam in HELDOUT:
        return "eval", "held-out writer"
    if (c, fam) in keys:
        return held, "cluster+family in eval"
    hit = next((texts[k] for k in sorted(text_keys(r)) if k in texts), None)
    if hit:
        return held, f"exact re-render of {hit}"
    g4 = r.get("gen4") or {}
    if (set(g4.get("vids_present") or []) | ({g4["vid"]} if g4.get("vid") else set())) & eval_vid:
        return held, "eval lexicon variant"
    if fam in BLIND:
        return ("blind-eval" if h(c, 5) == 0 else "blind-train"), "blind family"
    return ("dev" if h(f"{c}|{fam}", 10) == 0 else "train"), ""


def pair_twins(out: list[dict]) -> None:
    """Twins share the held-out decision (a trainable twin of a held-out row goes to (blind-)eval) and the dev decision
    (a training twin of a dev row goes to dev: twins render the same lines, so they would leak tagger pairs)."""
    held = {x["_pair"] for x in out if x["_pair"] and x["split"] in HELD}
    dev = {x["_pair"] for x in out if x["_pair"] and x["split"] == "dev"}
    for rec in out:
        pr = rec.pop("_pair")
        if pr in held and rec["split"] in ("train", "dev", "blind-train"):
            rec |= {"split": "blind-eval" if rec["family"] in BLIND else "eval", "reason": "twin held out"}
        elif pr in dev and rec["split"] == "train":
            rec |= {"split": "dev", "reason": "twin in dev"}


def eval_index(sources: list[Path]) -> tuple[set[tuple[str, str]], dict[str, str]]:
    keys: set[tuple[str, str]] = set()
    texts: dict[str, str] = {}
    for src in sources:
        if not src.exists():
            continue
        for p, r in rows_of(src):
            c = cluster(r)
            if c:
                keys.add((c, family(r, p)))
            for k in text_keys(r):
                texts.setdefault(k, rel(p, PART))
    return keys, texts


def set_name(p: Path, sets: Path) -> str:
    """Directory and set name of a file under --sets: `levels7/gemma4`, `combined3`, `lex/factor`."""
    parts = p.relative_to(sets).parts if p.is_relative_to(sets) else (p.name,)
    return "/".join([*parts[:-1], p.stem.split("-")[0]])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", type=Path, default=PART / "runs/gen4-r2")
    ap.add_argument("--out", type=Path, default=PART / "runs/gen4-r2/splits.jsonl")
    ap.add_argument("--eval", nargs="+", default=EVAL, help="eval sources (files or folders), default EVAL")
    a = ap.parse_args()
    if not a.sets.is_dir():
        sys.exit(
            f"no generated sets at {a.sets}: make them with `python -m monologos.ladder.sets all --out DIR` and pass --sets DIR"
        )
    missing = [x for x in a.eval if not (PART / x).exists()]
    if missing:
        sys.exit(f"eval sources not found (the defaults are not shipped; pass --eval): {', '.join(missing)}")
    sets = a.sets.resolve()

    keys, texts = eval_index([PART / x for x in a.eval])
    print(f"eval: {len(texts)} prompt texts, {len(keys)} (cluster, family) keys", file=sys.stderr)

    from monologos.ladder.lexvar import load

    variants = {v["vid"]: v for v in load()}
    eval_vid = {vid for vid, v in variants.items() if h(v["expr"].lower(), 5) == 0}

    out, frozen_drop = [], []
    for p, r in rows_of(sets, EXCLUDE):
        fam, c = family(r, p), cluster(r) or "none"
        split, reason = decide(r, fam, c, keys, texts, eval_vid)
        out.append(
            {
                "id": r["id"],
                "file": rel(p),
                "set": set_name(p, sets),
                "family": fam,
                "cluster": c,
                "split": split,
                "reason": reason,
                "_pair": twin_key(r),
            }
        )
    pair_twins(out)
    for _p, r in rows_of(PART / "runs/gen4"):  # frozen sweep rows whose variant may now train
        g4 = r.get("gen4") or {}
        if g4.get("set", "").startswith("sweep"):
            vids = set(g4.get("vids_present") or []) | ({g4["vid"]} if g4.get("vid") else set())
            if vids and not vids & eval_vid:
                frozen_drop.append(r["id"])

    a.out.write_text("".join(json.dumps(x) + "\n" for x in out), encoding="utf-8")
    by = Counter((x["family"], x["split"]) for x in out)
    sets_c = Counter((x["set"], x["split"]) for x in out)
    why = Counter(re.sub(r" of .*", "", x["reason"]) for x in out if x["split"] not in ("train", "dev", "blind-train"))
    exact = Counter(x["reason"].split(" of ", 1)[1] for x in out if x["reason"].startswith("exact re-render"))
    lines = [
        f"# Splits of {rel(sets, PART)}",
        "",
        f"{len(out)} rows (`{'`, `'.join(sorted(EXCLUDE))}` left out); "
        f"eval keys {len(keys)}; eval prompt texts {len(texts)}; eval lexicon variants {len(eval_vid)} of "
        f"{len(variants)}.",
        "",
        "| family | " + " | ".join(SPLITS) + " |",
        "|---|" + "---|" * len(SPLITS),
    ]
    for fam in sorted({x["family"] for x in out}):
        lines.append(f"| {fam} | " + " | ".join(str(by[(fam, s)]) for s in SPLITS) + " |")
    lines += ["", "| set | " + " | ".join(SPLITS) + " |", "|---|" + "---|" * len(SPLITS)]
    for st in sorted({k for k, _ in sets_c}):
        lines.append(f"| {st} | " + " | ".join(str(sets_c[(st, s)]) for s in SPLITS) + " |")
    lines += [
        "",
        "Reasons a row is held out or dropped: " + ", ".join(f"{k} {v}" for k, v in why.most_common()),
        "",
        "Exact re-renders of an eval prompt, by eval source: "
        + (", ".join(f"{k} {v}" for k, v in exact.most_common()) or "none"),
        "",
        f"Frozen gen4 sweep rows showing only train-side variants (leave out of scoring once a model trained on "
        f"these sets): {len(frozen_drop)}; ids in splits-frozen-drop.txt.",
    ]
    (a.out.parent / "splits.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (a.out.parent / "splits-frozen-drop.txt").write_text("\n".join(frozen_drop) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
