"""Data for the site (docs/data/): ladder scores per level and the puzzles of the explorer.

    python scripts/site/build_data.py SAMPLE.jsonl PRED.jsonl --out docs/data

SAMPLE holds labelled ladder puzzles (rows of the ladder sets; their level and family come from the row's `level` and
`generator`, or from `_set` naming the row's set file as "<family>-L<k>-..."); PRED is
`monologos predict` on SAMPLE, with its trace beside it (PRED.trace.jsonl). Gold is derived for the policy of the
submitted runs (LIT) from each row's labelled edges; rows whose stored gold that rule does not reproduce are left out
and counted. Rows marked offensive are scored but never shown in the explorer."""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from monologos import generator

POLICY = "LIT"


def fold(xs) -> list[str]:
    return sorted({x.casefold() for x in xs})


def by_id(path: Path) -> dict[str, dict]:
    """The JSON lines of `path` by id; an id that occurs twice is an error."""
    out: dict[str, dict] = {}
    if not path.is_file():
        raise SystemExit(f"{path}: no such file")
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                x = json.loads(line)
            except json.JSONDecodeError as e:
                raise SystemExit(f"{path}:{n}: not a JSON line ({e})") from None
            if not isinstance(x, dict) or "id" not in x:
                raise SystemExit(f"{path}:{n}: a row needs an id")
            if x["id"] in out:
                raise SystemExit(f"{path}: id {x['id']!r} occurs twice")
            out[x["id"]] = x
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sample", type=Path, help="labelled ladder puzzles")
    ap.add_argument("pred", type=Path, help="`monologos predict` output on SAMPLE, PRED.trace.jsonl beside it")
    ap.add_argument("--out", type=Path, default=Path("docs/data"), help="folder for ladder.json and explorer.json")
    ap.add_argument("--per-level", type=int, default=8, help="explorer puzzles per level")
    ap.add_argument("--max-chars", type=int, default=2600, help="longest prompt shown in the explorer")
    a = ap.parse_args()
    rows = by_id(a.sample)
    preds = by_id(a.pred)
    traces = by_id(a.pred.with_name(a.pred.stem + ".trace.jsonl"))
    if not rows:
        raise SystemExit(f"{a.sample}: no rows")
    if missing := set(rows) - set(preds):  # a score over the predicted rows only would overstate the system
        raise SystemExit(f"{len(missing)} sample rows have no prediction, e.g. {sorted(missing)[0]!r}")
    if extra := set(preds) - set(rows):  # predictions of another sample
        raise SystemExit(f"{len(extra)} predictions are not in {a.sample}, e.g. {sorted(extra)[0]!r}")

    by_level: dict[str, list[dict]] = defaultdict(list)
    skipped = 0
    for rid, r in rows.items():
        g = generator.derived_gold(r, POLICY)
        p = preds[rid]
        if g is None:
            skipped += 1
            continue
        m = re.search(
            r"-L(\d)(?:-|\.|$)", r.get("_set", "")
        )  # the set file's name: "<family>-L<k>-...", "combined-L0.jsonl"
        if m:
            level, family = "L" + m.group(1), r["_set"].split("-L")[0]
        elif "level" in r:  # the row's own fields; the family is the model that wrote the wording, e.g. gemma4:26b
            level, family = f"L{r['level']}", r.get("generator", "?").split(":")[0]
        else:
            sys.exit(f"row {rid}: no level field and no -L<k> in its set name {r.get('_set')!r}")
        multi_ok = fold(p["multi_label"]) == fold(g["multi_label"])
        bin_ok = p["binary"] == g["binary"]
        by_level[level].append({"row": r, "gold": g, "pred": p, "family": family, "multi": multi_ok, "binary": bin_ok})

    levels = []
    for lv in sorted(by_level):
        items = by_level[lv]
        fams = defaultdict(list)
        for it in items:
            fams[it["family"]].append(it["multi"])
        levels.append(
            {
                "level": lv,
                "n": len(items),
                "multi": round(sum(i["multi"] for i in items) / len(items), 4),
                "binary": round(sum(i["binary"] for i in items) / len(items), 4),
                "by_family": {f: round(sum(v) / len(v), 4) for f, v in sorted(fams.items())},
            }
        )
    cells = Counter((lv, it["family"]) for lv, items in by_level.items() for it in items)
    families = {f for _, f in cells}
    per = f"{next(iter(cells.values()))} per wording family and level, " if len(set(cells.values())) == 1 else ""
    note = (
        f"Monologos (submitted configuration, policy {POLICY}) on {sum(l['n'] for l in levels)} ladder puzzles, "
        f"{per}{len(families)} open-model wording families (development sets: these families also wrote training "
        "data)."
    )
    if skipped:
        note += f" {skipped} sampled rows without a derivable gold are left out."
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ladder.json").write_text(
        json.dumps({"policy": POLICY, "levels": levels, "note": note}, indent=1), encoding="utf-8"
    )

    rng = random.Random(7)
    shown = []
    for lv in sorted(by_level):
        pool = [
            i
            for i in by_level[lv]
            if not i["row"].get("offensive")
            and len(i["row"]["multi_label_prompt"]) <= a.max_chars
            and i["row"]["id"] in traces
        ]
        right = [i for i in pool if i["multi"]]
        wrong = [i for i in pool if not i["multi"]]
        k_wrong = min(len(wrong), a.per_level // 4 or 1)
        pick = rng.sample(wrong, k_wrong) + rng.sample(right, min(len(right), a.per_level - k_wrong))
        for i in pick:
            r = i["row"]
            t = traces[r["id"]]["multi"]
            graph = t.get("graph") or t  # the exact router nests its graph; the reader does not
            shown.append(
                {
                    "id": r["id"],
                    "level": lv,
                    "family": i["family"],
                    "prompt": r["multi_label_prompt"],
                    "read": {"speakers": graph.get("speakers", []), "attacks": graph.get("attacks", [])},
                    "gold_attacks": [[s, d] for s, d, lab in r["edges"] if lab in generator.RUN_POLICIES[POLICY]],
                    "gold_speakers": r.get("gold_speakers")
                    or sorted({x for s in r["statements"] for x in (s["speaker"], *s.get("co_speakers", [])) if x}),
                    "pred": i["pred"]["multi_label"],
                    "gold": i["gold"]["multi_label"],
                    "right": i["multi"],
                    "source": t.get("source", "read"),
                }
            )
    (a.out / "explorer.json").write_text(json.dumps(shown, ensure_ascii=False), encoding="utf-8")
    print(f"{len(levels)} levels, {sum(l['n'] for l in levels)} scored, {skipped} skipped, {len(shown)} shown")


if __name__ == "__main__":
    main()
