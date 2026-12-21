# SPDX-License-Identifier: Apache-2.0
"""Where a run's remaining errors sit (post-deadline): compare the run's own graph (its trace) with the independent
reader's graph (solve.py, any-phrase reading, which equals the official answers on all 3,000 items) for every wrong item,
name the first stage that differs, and test which single oracle substitution fixes it. Wrong = against the official
answers.

usage: residual.py PRED.jsonl TRACE.jsonl OUT.jsonl [SETS, default test3]"""

import collections
import json
import sys

import paths
import solve

L = paths.load_jsonl
T = paths.load_test()
K = paths.load_key()
UNI = solve.universe_phrases([*paths.test_files(), paths.TRAIN])
pred_p, trace_p, out_p = sys.argv[1:4]
SETS = (sys.argv[4] if len(sys.argv) > 4 else "test3").split(",")
P = L(pred_p)
JOIN_RX = __import__("re").compile(r"(?:^|\s)Witness \S+ says|says witness \S")
# fmt: off
FW = {
    "is", "you", "a", "an", "even", "in", "on", "ah", "ok", "e", "oh", "one", "the", "this", "that", "said", "says",
    "it", "he", "she", "we", "they", "i", "me", "no", "yes", "so", "to", "of", "or", "and", "be", "do", "go", "if",
    "as", "at", "by", "my", "up", "us", "de", "way"
}
# fmt: on


def line_kind(line, own):
    for rx, kind in ((solve.TRUST_RE, "trust"), (solve.SAYS_RE, "says"), (solve.QUOTE_RE, "quote")):
        m = rx.match(line)
        if m:
            if kind == "trust":
                return "trust line"
            body = m.group(2) if kind == "says" else m.group(1)
            mm = __import__("re").match(r"^(\S+) is (.+)$", body)
            if not mm:
                return f"{kind}: fact"
            ph = mm.group(2)
            return f"{kind}: " + (
                "own phrase" if ph in own else "other rule phrase" if ph in UNI else "non-attack 'is'"
            )
    return "unreadable/joined"


def answer(spk, edges, claimers, kind):
    att = collections.defaultdict(set)
    for s, t in edges:
        att[t].add(s)
    ext = solve.grounded_extension(att, set(spk) | set(att) | {s for s, _ in edges})
    return sorted(ext & set(spk)) if kind == "multi" else ("yes" if set(claimers) & ext else "no")


rows = []
with open(out_p, "w") as out:
    for line in paths.lines(trace_p):
        tr = json.loads(line)
        i = tr["id"]
        if not any(f"-{s}-" in i for s in SETS) or i not in P:
            continue
        ok_b = P[i]["binary"] == K[i]["binary"]
        ok_m = set(P[i].get("multi_label") or []) == set(K[i]["multi_label"])
        if ok_b and ok_m:
            continue
        rec = {
            "id": i,
            "block": (int(i[-4:]) - 1) // 200 if "-test3-" in i else i.split("-")[1],
            "wrong": [k for k, ok in (("binary", ok_b), ("multi", ok_m)) if not ok],
        }
        for kind in rec["wrong"]:
            own, st, q = solve.parse_prompt(T[i][f"{'multi_label' if kind == 'multi' else 'binary'}_prompt"])
            att, gspk, props = solve.build_graph(st, UNI)
            gedges = {(s, t) for t, ss in att.items() for s in ss}
            gcl = sorted(props.get(solve.BIN_Q_RE.match(q).group(1), set())) if kind == "binary" else []
            m = tr.get(kind) or {}
            if "sentences" not in m:
                rec[kind] = {"stage": "routed (no trace graph)"}
                rows.append((rec, kind))
                continue
            mspk = set(m["speakers"])
            medges = {tuple(e) for e in m["attacks"]}
            mcl = m.get("claimers") or []
            gold_ans = K[i]["multi_label"] if kind == "multi" else K[i]["binary"]
            r = {
                "missing_speakers": sorted(gspk - mspk),
                "extra_speakers": sorted(mspk - gspk),
                "missing_edges": len(gedges - medges),
                "extra_edges": len(medges - gedges),
            }
            if kind == "binary":
                r["claimers"] = {"mine": mcl, "gold": gcl}
            r["stage"] = (
                "names"
                if mspk != gspk
                else "edges"
                if medges != gedges
                else "claimers"
                if kind == "binary" and set(mcl) != set(gcl)
                else "same graph"
            )
            r["self_consistent"] = answer(mspk, medges, mcl, kind) == (
                P[i]["multi_label"] if kind == "multi" else P[i]["binary"]
            )
            r["fix"] = [
                n
                for n, (s, e, c) in (
                    ("gold names", (gspk, medges, mcl)),
                    ("gold edges", (mspk, gedges, mcl)),
                    ("gold claimers", (mspk, medges, gcl)),
                )
                if answer(s, e, c, kind) == (sorted(gold_ans) if kind == "multi" else gold_ans)
            ]
            # which lines the edge differences come from
            bysrc = {}
            for s in m["sentences"]:
                for t in s.get("pairs", {}):
                    bysrc[(s["speaker"], t)] = s["line"]
            stl = {}
            for ln in (
                T[i][f"{'multi_label' if kind == 'multi' else 'binary'}_prompt"]
                .split("following facts:\n\n")[1]
                .split("\n\nFinal")[0]
                .split("\n")
            ):
                for rx, g in ((solve.SAYS_RE, (1, 2)), (solve.QUOTE_RE, (2, 1))):
                    mm = rx.match(ln)
                    if mm:
                        b = __import__("re").match(r"^(\S+) is (.+)$", mm.group(g[1]))
                        if b:
                            stl[(mm.group(g[0]), b.group(1))] = ln
            r["missing_kinds"] = dict(collections.Counter(line_kind(stl.get(e, ""), own) for e in gedges - medges))
            r["extra_kinds"] = dict(collections.Counter(line_kind(bysrc.get(e, ""), own) for e in medges - gedges))
            r["examples"] = {
                "missing": [stl.get(e, str(e)) for e in sorted(gedges - medges)[:3]],
                "extra": [bysrc.get(e, str(e)) for e in sorted(medges - gedges)[:3]],
            }
            joined = [
                s["line"] for s in m["sentences"] if len(JOIN_RX.findall(s["line"])) > 1
            ]  # two fact lines read as one
            r["joined_lines"] = len(joined)
            ents = {
                f
                for e in m.get("entities", [])
                for f in ([e] if isinstance(e, str) else e.get("forms", []) + [e.get("canon")])
            }

            def why(n, joined=joined, ents=ents):
                if any(n in jl for jl in joined):
                    return "in a joined line"
                if n.casefold() in FW:
                    return "function-word name"
                if n not in ents:
                    return "not detected as a name"
                return "detected, not a speaker"

            r["missing_why"] = {n: why(n) for n in r["missing_speakers"]}
            rec[kind] = r
            rows.append((rec, kind))
        out.write(json.dumps(rec, ensure_ascii=False) + "\n")

print(f"{pred_p}: {len({r['id'] for r, _ in rows})} wrong items in {SETS}")
for kind in ("multi", "binary"):
    rs = [(r, r[kind]) for r, k in rows if k == kind]
    print(f"\n{kind}: {len(rs)} wrong; self-consistent {sum(x.get('self_consistent', True) for _, x in rs)}")
    tab = collections.Counter((r["block"], x["stage"]) for r, x in rs)
    for b in sorted({r["block"] for r, _ in rs}, key=str):
        print(
            f"  block {b}: "
            + ", ".join(f"{st} {n}" for (bb, st), n in sorted(tab.items(), key=lambda z: -z[1]) if bb == b)
        )
    print(
        "  single oracle fixes:", dict(collections.Counter(f for _, x in rs for f in (x.get("fix") or ["none alone"])))
    )
    print(
        "  missing-edge lines:",
        dict(sum((collections.Counter(x.get("missing_kinds", {})) for _, x in rs), collections.Counter())),
    )
    print(
        "  extra-edge lines:",
        dict(sum((collections.Counter(x.get("extra_kinds", {})) for _, x in rs), collections.Counter())),
    )
    nm = collections.Counter(n for _, x in rs for n in x.get("missing_speakers", []))
    ne = collections.Counter(n for _, x in rs for n in x.get("extra_speakers", []))
    print("  missing names (top):", nm.most_common(12))
    print("  extra names (top):", ne.most_common(12))
