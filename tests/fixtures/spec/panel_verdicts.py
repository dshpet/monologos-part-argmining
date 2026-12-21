"""The verdict file a regeneration renders from: which templates may render and under which label, from the three-judge
verification (runs/verify/all-verdicts.jsonl: label, class, word, frame and clause templates), the extra judges'
votes on the templates the three split on or never saw (runs/verify/votes2), the real-text verdicts, and the drop
lists of the generator review (speaker slot). gen3.verdicts reads the output through PART_VERDICTS.

Label templates, in this order (VOTE_SHARE = 0.75, the votes2 clearness share fixed before its scale run):
    drop list    a template on a drop list (--drop: speaker slot not the grammatical speaker) never renders
    U            the three judges unanimous on form and label: kept as the verification decided (a unanimous relabel
                 moves only when no run policy decides it differently, gen3.same_decisions; otherwise it drops);
                 where the new judges voted on it as a control, the pooled votes decide as for D
    D, D2, S3, N split by the three on label (D: form unanimous; D2: form by majority), unanimous on label with form by
                 majority only (S3: the ten-vote round where it reached the template, else the eight votes of the
                 five-new-judge round), or never verified (N, wording lists):
                 every one needs a form share of VOTE_SHARE over all judges, else "form_out";
                 hard      one label holds VOTE_SHARE of the votes: renders under that label, one-hot (no label_dist)
                 soft      no such label, but under every run policy (gen2.RUN_POLICIES) VOTE_SHARE of the votes fall
                           on one side, and the most voted label lies on R1's majority side: renders under that label
                           with the vote shares as label_dist (gold takes the top label; no runner-up reaches ALT_MIN
                           on the other side, so these templates add no alternative gold)
                 contested neither: never renders (out of every gold-carrying slot)
    other        a template without votes keeps the verification's decision (real-text family, frames, classes)
Every other kind (class, word, frame, clause) keeps its verification row unchanged.

    uv run python spec/panel_verdicts.py --out runs/gen4-r5/verdicts.jsonl \
        [--drop LIST.jsonl ...] [--md OUT.md]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PART = HERE.parent
sys.path.insert(0, str(PART))
from monologos import generator  # noqa: E402

VOTE_SHARE = 0.75
LABELS = ["SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA", "WEAK", "SUPPORT", "NEG", "OTHER"]
V = PART / "runs/verify"
SOURCES = {"base": V / "all-verdicts.jsonl", "realtext": V / "realtext-verdicts.jsonl",
           "targets": V / "votes2/targets.jsonl", "votes": V / "votes2/votes.jsonl",
           "new": V / "votes2/unlabelled/targets-new.jsonl", "s3": V / "votes2/votes-summary-panel5.jsonl"}


# Falsity lines (author, 4 Dec): a line saying that B's account, testimony, statement or story is false, untrue, a lie
# or fabricated, or that B lied, is an attack, not CONTRA: SINC or CRED as the panel prefers between the two (no
# preference: SINC for "lied"/"a lie", CRED for "false"/"untrue"/"fabricated"), unless under a quarter of the votes
# read any accusation into it. A factual contradiction ("the opposite of what B said", "B was wrong about the time")
# stays CONTRA; a line that matches both stays CONTRA.
FALSITY = re.compile(
    r"\b(?:account|testimony|statement|statements|story|version|claim|claims|evidence|words|report|narrative|"
    r"description|assertion|alibi)\b[^.;]{0,60}?\b(?:is|was|were|are|been|be)\s+(?:\w+\s+){0,2}?(?:false|untrue|"
    r"a lie|lies|a pack of lies|fabricated|made up|invented|fictitious|a fabrication|fiction|a falsehood|falsehoods)\b|"
    r"\{B\}[^.;]{0,25}?\b(?:lied|lies|is lying|was lying|has lied|had lied|told a lie|told lies)\b|"
    r"\bfalse (?:account|testimony|statement|story|version|claim|report)\b|"
    r"\bwhat \{B\}\s+\w+(?:\s+\w+)?\s+(?:was|is)\s+(?:\w+\s+)?(?:false|untrue|a lie|lies|fabricated|made up)\b|"
    r"\b(?:describing|calling|branding|labell?ing)\s+it\s+(?:as\s+)?(?:false|untrue|a lie|fabricated|a fabrication)\b",
    re.I)
CONTRADICTION = re.compile(r"\b(?:opposite|reverse|contrary|contradict\w*|wrong about|mistaken about|incorrect about|"
                           r"not what happened|not the case|inaccurate about|in error)\b", re.I)
LIE = re.compile(r"\b(?:lied|lies|lying|a lie|a pack of lies)\b", re.I)
ACCUSATIONS = {"SINC", "CRED", "BIAS", "INCONS", "COMP", "CONTRA"}


def falsity_label(text: str, votes: dict[str, int] | None) -> str | None:
    """The attack label of a falsity line (see FALSITY), or None when the line is no falsity line or the panel reads
    no accusation into it."""
    if not FALSITY.search(text) or CONTRADICTION.search(text):
        return None
    n = sum((votes or {}).values())
    if n and sum(k for lab, k in votes.items() if lab in ACCUSATIONS) / n < 0.25:
        return None
    s, c = (votes or {}).get("SINC", 0), (votes or {}).get("CRED", 0)
    if s != c:
        return "SINC" if s > c else "CRED"
    return "SINC" if LIE.search(text) else "CRED"


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.open() if x.strip()] if p.exists() else []


def r1_attack(lab: str) -> bool:
    return lab in generator.RUN_POLICIES["R1"]


def decide(votes: dict[str, int], intended: str | None, form_share: float | None = None) -> tuple[str, str | None,
                                                                                                   dict | None]:
    """(use, label, dist) for a template's vote counts: use is hard, soft, contested or form_out (see the module
    doc); label the label it renders under (None unless hard or soft); dist the vote shares for soft only."""
    n = sum(votes.values())
    if not n:
        return "contested", None, None
    if form_share is not None and form_share < VOTE_SHARE:
        return "form_out", None, None
    m = max(votes.values())
    tied = [lab for lab in LABELS if votes.get(lab) == m]
    top = intended if intended in tied else tied[0]
    if m / n >= VOTE_SHARE:
        return "hard", top, None
    for labs in generator.RUN_POLICIES.values():  # the soft tier holds under every run policy (audit 6, item 3)
        sh = sum(k for lab, k in votes.items() if lab in labs) / n
        if max(sh, 1 - sh) < VOTE_SHARE:
            return "contested", None, None
    att = sum(k for lab, k in votes.items() if r1_attack(lab)) / n
    side = [lab for lab in LABELS if votes.get(lab) and r1_attack(lab) == (att > 0.5)]
    ms = max(votes[lab] for lab in side)
    tied = [lab for lab in side if votes[lab] == ms]
    lab = intended if intended in tied else tied[0]
    if votes[lab] < m:  # the most voted label lies on the minority side: no reading to train towards
        return "contested", None, None
    return "soft", lab, {k: round(votes[k] / n, 3) for k in LABELS if votes.get(k)}


def same_decisions(r: dict) -> bool:
    from monologos.ladder import levels

    return levels.same_decisions(r)


def add_votes(new: list[dict], extra: list[dict]) -> int:
    """An extra judge's votes on never-verified templates (GLM-5.3: unlabelled/targets-new-glm.jsonl): a row with a
    full `votes` vector (and `form_share`) replaces the template's; a row with one answer (`label`, `form`) adds a
    vote. Returns how many templates changed."""
    by = {r["q"]: r for r in extra if r.get("q")}
    k = 0
    for t in new:
        x = by.get(t["q"])
        if not x:
            continue
        if x.get("votes"):
            t["votes"] = x["votes"]
            t["form_share"] = x.get("form_share", t.get("form_share"))
        elif x.get("label") in LABELS:
            n = sum(t["votes"].values())
            t["votes"] = {**t["votes"], x["label"]: t["votes"].get(x["label"], 0) + 1}
            if t.get("form_share") is not None and "form" in x:
                t["form_share"] = (t["form_share"] * n + bool(x["form"])) / (n + 1)
        else:
            continue
        k += 1
    return k


def build(sources: dict[str, Path], drops: set[str], extra_new: list[dict] | None = None) -> tuple[list[dict], Counter]:
    """The verdict rows and a count per (rule, source)."""
    base = read(sources["base"])
    rt = read(sources["realtext"])
    targets = read(sources["targets"])
    vrows = read(sources["votes"])
    form = {r["q"]: r.get("form_share") for r in vrows}
    new = [r for r in read(sources["new"]) if r.get("source") == "wording"]
    if extra_new:
        add_votes(new, extra_new)
    s3 = {(m["family"], m["list"], v["text"]): v for v in read(sources["s3"]) if v.get("stratum") == "S3"
          for m in v["rows"]}
    s3.update({(m["family"], m["list"], v["text"]): v for v in vrows if v.get("stratum") == "S3"
               for m in v["rows"]})  # the ten-vote round where it reached an S3 template (audit 6, item 13)
    # the real-text family renders from phi4's scaffold lists (runs/realtext-r4/stage.py): phi4's verdicts on every
    # list that is not a label list are copied under "realtext"
    scaffold = [{**r, "family": "realtext"} for r in base if r["family"] == "phi4" and r["list"] not in LABELS
                and not r["list"].endswith("~")]
    votes = {(t["family"], t["list"], t["text"]): t for t in targets}
    out, seen, cnt = [], set(), Counter()
    moved: Counter = Counter()  # (family, list, label): falsity lines moved from CONTRA

    def emit(r: dict, status: str, rule: str, label: str | None = None, dist: dict | None = None,
             n_votes: int | None = None, votes: dict | None = None) -> None:
        if status == "keep" and r.get("kind") == "label" and (label or r["list"]).rstrip("~") == "CONTRA":
            fl = falsity_label(r["text"], votes)
            if fl:  # the author's falsity convention: an attack, CONTRA's share of a graded reading goes with it
                moved[(r["family"], r["list"], fl)] += 1
                label = fl
                if dist:
                    dist = dict(dist)
                    dist[fl] = round(dist.get(fl, 0) + dist.pop("CONTRA", 0), 3)
                rule += "+falsity"
        if label and label == r["list"].rstrip("~"):  # a negated-virtue list keeps its own ("SINC~": audit 6, 15)
            label = r["list"]
        row = {k: v for k, v in r.items() if k not in ("label", "dist", "rule", "n_votes")}
        row.update({"status": status, "rule": rule})
        if label:
            row["label"] = label
        if dist:
            row["dist"] = dist
        if n_votes:
            row["n_votes"] = n_votes
        out.append(row)
        cnt[(rule, r.get("source") or r.get("kind"))] += 1

    for r in base + rt + scaffold:
        key = (r["family"], r["list"], r["text"])
        if key in seen:
            continue
        seen.add(key)
        if r.get("kind") != "label":
            emit(r, r["status"], f"{r.get('kind')}-{r['status']}")
            continue
        if r["text"] in drops:
            emit(r, "drop", "drop-list")
            continue
        t = votes.get(key)
        if t is None and key in s3:
            v = s3[key]
            use, lab, dist = decide(v["vector_all"], r.get("intended"), v.get("form_share") or 0.0)
            emit(r, "keep" if lab else "drop", f"S3-{use}", lab, dist, sum(v["vector_all"].values()), v["vector_all"])
            continue
        if t is not None and t["admission"] == "U" and t.get("control_votes_new"):  # audit 6, item 11
            pooled = dict(t["votes"])
            for lab, k in t["control_votes_new"].items():
                pooled[lab] = pooled.get(lab, 0) + k
            use, lab, dist = decide(pooled, t.get("intended"), form.get(t["q"]))  # the pooled form share (item 20)
            emit(r, "keep" if lab else "drop", f"U-pooled-{use}", lab, dist, sum(pooled.values()), pooled)
            continue
        if t is None or t["admission"] == "U":
            vv = t["votes"] if t else None
            if r["status"] == "keep":
                emit(r, "keep", "U-keep" if t else "keep", r["list"], votes=vv)
            elif same_decisions(r):
                emit(r, "keep", "U-move" if t else "move", r["relabel"], votes=vv)
            else:
                emit(r, "drop", "U-drop" if t else "drop")
            continue
        use, lab, dist = decide(t["votes"], t.get("intended"), form.get(t["q"]) or 0.0)  # D and D2: the pooled
        # form share; a template without a form record fails closed (audit 6, item 20)
        emit(r, "keep" if lab else "drop", f"{t['admission']}-{use}", lab, dist, sum(t["votes"].values()), t["votes"])
    for t in new:  # never-verified wording templates: their own rows, form share over the stage-2 judges
        key = (t["family"], t["list"], t["text"])
        if key in seen or t["list"] not in LABELS:
            continue
        seen.add(key)
        r = {"family": t["family"], "list": t["list"], "kind": "label", "text": t["text"], "source": "wording",
             "intended": t.get("intended"), "q": t["q"], "status": None}
        if t["text"] in drops:
            emit(r, "drop", "drop-list")
            continue
        use, lab, dist = decide(t["votes"], t.get("intended"), t.get("form_share") or 0.0)
        emit(r, "keep" if lab else "drop", f"N-{use}", lab, dist, sum(t["votes"].values()), t["votes"])
    cnt.update({("falsity-moved", f"{f}/{lst}->{lab}"): k for (f, lst, lab), k in moved.items()})
    by_key: dict[str, dict] = {}
    for r in out:  # gen3 keys distributions by normalised text (gen3.tkey): one text, one distribution
        if r.get("dist"):
            k = r["text"].strip().rstrip(".").lower()
            assert by_key.setdefault(k, r["dist"]) == r["dist"], f"two distributions for {r['text']!r}"
    return out, cnt


def report(cnt: Counter, out: list[dict]) -> str:
    lines = ["# Panel verdicts", "", "Label templates by rule (rows: family, list and template).", "",
             "| rule | source | rows |", "|---|---|---|"]
    lines += [f"| {k[0]} | {k[1]} | {v} |" for k, v in sorted(cnt.items())]
    lab = [r for r in out if r.get("kind") == "label"]
    cw = sum(1 for r in lab if r["rule"].endswith("-contested") and r.get("list", "").rstrip("~") in ("CONTRA", "WEAK"))
    keep = [r for r in lab if r["status"] == "keep"]
    lines += ["", f"Label rows kept {len(keep)} of {len(lab)}; moved to another label "
              f"{sum(r.get('label') != r['list'] for r in keep)}; with label_dist {sum('dist' in r for r in keep)}.",
              f"Contested rows listed CONTRA or WEAK (often clear under R1+CONTRA+WEAK alone, dropped as the "
              f"conservative choice): {cw}.",
              "", "Kept label rows per label: " + ", ".join(
                  f"{k} {v}" for k, v in Counter(r.get("label") or r["list"] for r in keep).most_common())]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--md")
    ap.add_argument("--drop", nargs="*", default=[], help="JSONL files with a 'text' field: templates that never render")
    ap.add_argument("--new-glm", help="an extra judge's votes on the never-verified templates (add_votes)")
    for k, p in SOURCES.items():
        ap.add_argument(f"--{k}", default=str(p))
    a = ap.parse_args()
    drops = {json.loads(x)["text"] for f in a.drop for x in open(f) if x.strip()}
    out, cnt = build({k: Path(getattr(a, k)) for k in SOURCES}, drops, read(Path(a.new_glm)) if a.new_glm else None)
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    md = report(cnt, out)
    if a.md:
        Path(a.md).write_text(md)
    print(md)


if __name__ == "__main__":
    main()
