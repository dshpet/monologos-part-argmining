"""refsolve — the independent solver of the run-2 ladder. Recomputes a genx row's gold under every
policy from the row's own fields (edges, gold_speakers, claimers, about) with its OWN grounded
semantics: level-elimination (repeatedly remove the unattacked level and the level it defeats),
not genx's iterated-acceptance loop and not part.grounded's fixpoint. check(row) returns True or a
diff dict; the generator must agree on 100% of rows or the bug is reported.

    uv run --no-sync python .../ladder/refsolve.py FILE.jsonl [FILE2 ...]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

R1_LABELS = ("PRED", "WORD", "SINC", "CRED", "BIAS", "INCONS", "COMP")
POLICIES = {"LIT": {"PRED"}, "R1": set(R1_LABELS)}


def grounded_levels(nodes: set, attacks: set) -> set:
    """Grounded extension by level elimination: level 0 = nodes nobody attacks (accepted); the
    nodes they attack are defeated (rejected); remove both and their edges; repeat. Whatever is
    never removed by acceptance (a cycle) is undecided and NOT believed."""
    alive = set(nodes)
    acc: set = set()
    while alive:
        lvl = {x for x in alive if not any(a in alive and y == x for a, y in attacks)}
        if not lvl:
            break  # every remaining node is attacked by a remaining node: a cycle
        acc |= lvl
        beaten = {y for a, y in attacks if a in lvl and y in alive}
        alive -= lvl | beaten
    return acc


def recompute(row: dict) -> dict:
    speakers = set(row.get("gold_speakers") or {s["speaker"] for s in row.get("statements", []) if s.get("speaker")})
    nodes = set(speakers) | {x for e in row.get("edges", []) for x in e[:2]}
    out = {}
    for pol, labs in POLICIES.items():
        atk = {(a, b) for a, b, lab in row.get("edges", []) if lab in labs}
        bel = grounded_levels(nodes, atk) & speakers
        about = row.get("about")
        yes = (about in bel) if about else bool(bel & set(row.get("claimers", [])))
        out[pol] = {"binary": "yes" if yes else "no", "multi_label": sorted(bel)}
    return out


def inconsistency(row: dict) -> list[str]:
    """Structural invariants independent of the solver: every edge is backed by exactly one
    statement (speaker or co-speaker, target, label) and every labelled statement with targets
    has its edges; gold_speakers are exactly the statement speakers; the claimers speak."""
    bad = []
    want = set()
    for st in row.get("statements", []):
        lab = st.get("label")
        if not lab or lab == "IGNORED" or not st.get("targets"):
            continue
        who = [st.get("speaker")] + list(st.get("co_speakers", []))
        for spk in who:
            if not spk:
                bad.append(f"{row['id']}: statement without speaker but with targets: {st.get('text')!r}")
                continue
            for t in st["targets"]:
                want.add((spk, t, lab))
    have = {tuple(e) for e in row.get("edges", [])}
    if want != have:
        bad.append(f"{row['id']}: edges vs statements differ: only-edges={sorted(have - want)[:3]} "
                   f"only-statements={sorted(want - have)[:3]}")
    spk = {s.get("speaker") for s in row.get("statements", []) if s.get("speaker")}
    if spk != set(row.get("gold_speakers", [])):
        bad.append(f"{row['id']}: gold_speakers differ from statement speakers")
    for c in row.get("claimers", []):
        if c not in spk:
            bad.append(f"{row['id']}: claimer {c} does not speak")
    return bad


def check(row: dict) -> bool | dict:
    got = recompute(row)
    for pol in POLICIES:
        g = (row.get("gold") or {}).get(pol)
        if g is None:
            return {"policy": pol, "problem": "no stored gold"}
        if got[pol]["binary"] != g["binary"] or sorted(g["multi_label"]) != got[pol]["multi_label"]:
            return {"policy": pol, "stored": g, "recomputed": got[pol]}
        if pol == "LIT" and (row["binary"] != g["binary"] or sorted(row["multi_label"]) != sorted(g["multi_label"])):
            return {"policy": "top-level", "stored": [row["binary"], row["multi_label"]], "recomputed": got[pol]}
    ins = inconsistency(row)
    return ins[0] if ins else True


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    total = bad = 0
    for f in sys.argv[1:]:
        for line in Path(f).open():
            if not line.strip():
                continue
            r = json.loads(line)
            total += 1
            ok = check(r)
            if ok is not True:
                bad += 1
                print(f"MISMATCH {r['id']} {json.dumps(ok)}", file=sys.stderr)
    print(json.dumps({"file": sys.argv[1], "rows": total, "mismatches": bad}))


if __name__ == "__main__":
    main()
