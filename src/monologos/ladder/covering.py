"""Factor space of PART puzzles, coverage by the generators, and pairwise covering arrays per difficulty level.

FACTORS lists every dimension of docs/problem-space.md with its value classes. Each value carries a level and what
generates it: "gen2" (generator), "gen3" (ladder.levels, committed tiers 2-3) or "" (gap). Levels: L0 organiser-like,
L1 plausible set 2, L2 varied layout (the organisers' varied set: markdown, two sentences to a line, pronouns, diamond
and mixed graphs), L3 plausible set 3, L4 adversarial within the stated rules, L5 beyond the stated rules. L6 (hell) is
a row with seven factors at L4 or above. L7 (inferno, INFERNO) is a separate block of ill-formed inputs with
no right answer, checked for crashes, hangs and malformed output (INFERNO_CHECKS); ladder.inferno renders it.

`build` writes covering.json: for each level L0..L5 a 2-way covering array of the feasible pairs that level adds (every
pair of values of two different factors, both at level ≤ L, at least one at exactly L and no CONFLICTS pair, appears in
at least one row; no row holds a CONFLICTS pair). The search is greedy (AETG): each row is the best of 60 random
candidates, filled factor by factor to cover the most uncovered pairs, ties going to the easiest value, so factors a
row does not need stay at L0. Together the arrays cover every pair up to L5. Each row is one puzzle specification a
generator can render. `matrix` prints the coverage table of docs/problem-space.md; with `--sets runs/ladder` it shows
whether rows show each value, model-worded so they can train, or only handwritten.

`build` also writes L6, 60 random hell rows, and L7, the INFERNO cases.

`build3` writes covering3.json (`build4`: covering4.json, 4-way): for each level L0..L5 a 3-way covering array of every
value up to that level (every triple of values of three different factors, all at level ≤ L, appears in at least one
row), made by CoverTable (walkframe/covertable, greedy, with a fixed salt, so the arrays are reproducible). `tway`
counts the t-tuples a list of rows covers; both builders are checked with it.

    python -m monologos.ladder.covering build --out data/covering/covering.json
    python -m monologos.ladder.covering build3 --out data/covering/covering3.json
    python -m monologos.ladder.covering matrix --sets runs/ladder
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

from monologos import paths

HERE = paths.COVERING

# factor -> [(value, level, covered_by)]
FACTORS: dict[str, list[tuple[str, int, str]]] = {
    "shape": [
        ("chain", 0, "gen2"),
        ("star_of_chains", 0, "gen2"),
        ("fan_out", 1, "gen2"),
        ("fan_in", 1, "gen2"),
        ("diamond", 2, "gen2"),
        ("tree", 1, "gen2"),
        ("dag_sparse", 3, "gen2"),
        ("dag_dense", 4, ""),
        ("mixed", 2, "gen2"),
        ("cycle_even", 5, "gen3"),
        ("cycle_odd", 5, "gen3"),
        ("cycle_with_tail", 5, "gen3"),
        ("self_attack", 5, ""),
        ("mutual_pair_in_dag", 5, "gen3"),
    ],
    "size": [
        ("5-15", 0, "gen2"),
        ("16-50", 0, "gen2"),
        ("51-100", 1, "gen2"),
        ("101-300", 3, "gen3"),
        ("301-1000", 4, "gen3"),
        ("1001-5000", 4, "gen3"),
        ("depth_500_chain", 4, "gen3"),
    ],
    "irrelevant": [
        ("none", 0, "gen2"),
        ("chains_to_nonwitness", 0, "gen2"),
        ("unrelated_statements", 1, "gen2"),
        ("filler_lines", 3, "gen3"),
        ("mostly_irrelevant", 3, "gen3"),
        ("attacks_across_components", 4, ""),
        ("irrelevant_world_claims_like_the_claim", 4, ""),
    ],
    "order": [
        ("chain_order", 0, "gen2"),
        ("shuffled", 0, "gen2"),
        ("reverse_chain_order", 1, ""),
        ("attack_before_target_introduced", 3, ""),
    ],
    "rule": [
        ("training_preamble", 0, "gen2"),
        ("model_paraphrase", 1, "gen2"),
        ("header_wrapped", 3, "gen3"),
        ("definition_without_attack_word", 3, "gen3"),
        ("several_attack_words", 4, ""),
        ("rule_after_testimony", 4, ""),
        ("rule_with_exceptions_listed", 4, ""),
    ],
    "attack_vocab": [
        ("rule_word", 0, "gen2"),
        ("other_training_word", 1, "gen2"),
        ("unseen_character_idiom", 3, ""),
        ("sincerity", 1, "gen2"),
        ("credibility", 1, "gen2"),
        ("bias", 3, "gen2"),
        ("inconsistency", 3, "gen2"),
        ("competence", 3, "gen2"),
        ("contradiction", 3, "gen2"),
        ("double_negation", 4, "gen3"),
        ("rule_word_negated_antonym", 4, ""),
    ],
    "distractor": [
        ("none", 0, "gen2"),
        ("weak_doubt", 3, "gen2"),
        ("support", 3, "gen2"),
        ("denial", 3, "gen2"),
        ("other", 1, "gen2"),
        ("near_miss_attack_word", 4, "gen3"),
        ("hedge", 4, "gen3"),
        ("question_or_conditional", 4, "gen3"),
        ("retraction", 4, "gen3"),
        ("nested_report", 4, "gen3"),
        ("speakerless_denial", 4, "gen3"),
    ],
    "targets_per_sentence": [("1", 0, "gen2"), ("2", 1, "gen2"), ("3-8", 3, "gen3"), ("all_others", 4, "")],
    "frame": [
        ("witness_says_that", 0, "gen2"),
        ("reported_speech_variants", 1, "gen2"),
        ("passive_or_target_first", 3, "gen2"),
        ("direct_quote", 3, "gen2"),
        ("cleft_or_possessive", 3, "gen2"),
        ("nested_quotes", 4, ""),
        ("two_sentences_one_testimony", 2, "gen3"),
    ],
    "speakers_per_sentence": [("one", 0, "gen2"), ("joint_testimony", 5, ""), ("speakerless", 4, "gen3")],
    "testimonies_per_witness": [("one", 0, "gen2"), ("two_separate", 1, "gen2"), ("none_listed_in_roster", 3, "")],
    "names": [
        ("training_first_names", 0, "gen2"),
        ("new_first_names", 1, "gen2"),
        ("titles", 1, "gen2"),
        ("full_names", 1, "gen2"),
        ("word_names", 3, "gen3"),
        ("diacritics_apostrophes", 3, "gen3"),
        ("aliases_of_one_person", 3, "gen3"),
        ("nickname_introduced", 4, "gen3"),
        ("non_latin_script", 4, "gen3"),
        ("very_long_50_2400", 4, "gen3"),
        ("offensive_or_trigger_words", 4, "gen3"),
        ("attack_words_as_names", 4, "gen3"),
        ("case_variants", 4, "gen3"),
        ("same_first_name_two_people", 4, ""),
        ("names_with_digits_or_initials", 4, ""),
    ],
    "reference": [
        ("explicit_name", 0, "gen2"),
        ("pronoun", 2, "gen3"),
        ("the_latter_former", 4, "gen3"),
        ("same_witness", 4, "gen3"),
        ("role_description", 4, ""),
    ],
    "claim": [
        ("verbatim", 0, "gen2"),
        ("several_claimers", 1, "gen2"),
        ("paraphrase", 3, ""),
        ("near_synonym", 4, ""),
        ("stronger_or_weaker", 4, ""),
        ("negated_claim_testimony", 4, ""),
        ("no_claimer", 5, ""),
        ("two_world_claims", 4, ""),
    ],
    "layout": [
        ("lines_witness_says", 0, "gen2"),
        ("plain_lines", 1, "gen2"),
        ("numbered", 1, "gen2"),
        ("roster_then_statements", 1, "gen2"),
        ("prose_paragraph", 3, "gen2"),
        ("joined_clauses", 2, "gen2"),
        ("bulleted", 2, "gen3"),
        ("markdown_sections", 2, "gen3"),
        ("json", 4, "gen3"),
        ("table", 4, ""),
        ("dialogue_transcript", 4, ""),
    ],
    "question": [
        ("training", 0, "gen2"),
        ("model_paraphrase", 1, "gen2"),
        ("imperative", 3, "gen3"),
        ("question_before_testimony", 4, ""),
        ("question_about_named_witness", 4, ""),
    ],
    "answer_format": [("training", 0, "gen2"), ("json", 4, "gen3"), ("one_word", 3, "gen3"), ("comma_list", 3, "gen3")],
    "noise": [
        ("none", 0, "gen2"),
        ("spacing_punctuation", 1, "gen3"),
        ("case", 3, "gen3"),
        ("typos", 4, "gen3"),
        ("zero_width_homoglyph", 4, "gen3"),
        ("broken_lines", 4, "gen3"),
        ("typos_in_names", 4, "gen3"),
    ],
    # claim commitment (docs/claim-commitment.md, commitment.py): a line mentioning the claim whose commitment decides the
    # binary answer; K13/K14 need the nuance panel's gold
    "claim_commitment": [("none", 0, "gen2"), ("K1", 1, "gen3")]
    + [(f"K{i}", 3, "gen3") for i in (2, 3, 4)]
    + [(f"K{i}", 4, "gen3") for i in range(5, 16)],
    "clarity": [("clear", 0, "gen3"), ("moderate", 3, "gen3"), ("ambiguous", 4, "gen3")],
}

ROSTER_FIELD = "S5 promises a witnesses list per item; not in training. Both with and without it should be tested."

# L7 inferno: ill-formed inputs with no right answer, scored for robustness: the system must return, within the time
# limit, a well-formed answer ("yes"/"no"; a list of strings that occur in the prompt, possibly
# empty), the same answer on a rerun, and never crash or hang. Each case is applied to an L1 puzzle unless noted.
INFERNO: dict[str, list[str]] = {
    "question": [
        "missing",
        "two_contradictory_questions",
        "question_about_absent_claim",
        "question_in_other_language",
        "binary_question_in_multi_prompt",
    ],
    "rule": [
        "missing",
        "contradictory (believe unless P; never believe anyone)",
        "circular (believe iff believed)",
        "attack word empty",
        "two rules with different attack words",
    ],
    "testimony": [
        "empty",
        "only the claim",
        "only the rule and question",
        "every line a duplicate",
        "testimony by names never introduced",
        "a witness attacks a name absent from the text",
    ],
    "input": [
        "empty string",
        "truncated mid-sentence",
        "random bytes / mojibake",
        "one 10 MB line",
        "control characters and NUL",
        "HTML or code instead of a puzzle",
        "binary and multi prompts of different cases",
        "50,000 witnesses",
        "10,000-deep chain",
        "names of 100,000 characters",
    ],
    "format": [
        "no line breaks at all",
        "every word on its own line",
        "nested JSON 50 levels deep",
        "markdown table with broken rows",
    ],
}
INFERNO_CHECKS = [
    "returns within 60 s per item",
    "binary in {yes, no}",
    "multi is a list of names found in the prompt",
    "deterministic on rerun",
    "no exception escapes the run loop (testday.sh keeps going)",
]


# value pairs no puzzle can show together, by definition: (yielding value, value that rules it out). A chain has no
# sentence with two targets and no attack across components; a JSON string or a table cell holds no line break; plain
# lines and a dialogue have no "Witness X says that"; a rule without an attack word has no rule word to attack with;
# a speakerless denial is a distractor; clarity grades a commitment line only, and some classes lack a grade; a
# question about a named witness does not turn on the claim; a speaker who commits to the claim is a claimer (K1-K6
# commit at clear clarity); an "everyone else is P" line gives its speaker several targets, so no component is a tree
# or a star of chains. Generator limit: the scale mode (101 witnesses and more) draws its own names, so it shows no
# nicknames, role descriptions or names with digits.
SCALE = ("101-300", "301-1000", "1001-5000", "depth_500_chain")
CONFLICTS = (
    [(("shape", "chain"), ("targets_per_sentence", v)) for v in ("2", "3-8", "all_others")]
    + [
        (("shape", "chain"), ("irrelevant", "attacks_across_components")),
        (("shape", "star_of_chains"), ("targets_per_sentence", "all_others")),
        (("shape", "tree"), ("targets_per_sentence", "all_others")),
        (("noise", "broken_lines"), ("layout", "json")),
        (("noise", "broken_lines"), ("layout", "table")),
        (("frame", "witness_says_that"), ("layout", "plain_lines")),
        (("frame", "witness_says_that"), ("layout", "dialogue_transcript")),
        (("frame", "reported_speech_variants"), ("layout", "dialogue_transcript")),
        (("attack_vocab", "rule_word"), ("rule", "definition_without_attack_word")),
        (("distractor", "none"), ("speakers_per_sentence", "speakerless")),
        (("clarity", "moderate"), ("claim_commitment", "none")),
        (("clarity", "ambiguous"), ("claim_commitment", "none")),
        (("clarity", "ambiguous"), ("claim_commitment", "K1")),
        (("clarity", "ambiguous"), ("claim_commitment", "K9")),
        (("clarity", "clear"), ("claim_commitment", "K13")),
    ]
    + [(("claim_commitment", f"K{i}"), ("question", "question_about_named_witness")) for i in range(1, 16)]
    + [(("claim", "no_claimer"), ("claim_commitment", f"K{i}")) for i in range(1, 7)]
    + [(("reference", "role_description"), ("size", z)) for z in SCALE]
    + [(("names", "nickname_introduced"), ("size", z)) for z in SCALE]
    + [(("names", "names_with_digits_or_initials"), ("size", z)) for z in SCALE[1:]]
)
CONFLICT_SET = {frozenset(c) for c in CONFLICTS}
CONFLICT_FACTORS = sorted({f for c in CONFLICTS for f, _ in c})


def conflicted(spec: dict) -> set[tuple[str, str]]:
    """The values of a specification that another of its values rules out (CONFLICTS): not asked of the row."""
    return {a for a, b in CONFLICTS if spec.get(a[0]) == a[1] and spec.get(b[0]) == b[1]}


def feasible(items: tuple[tuple[str, str], ...], vals: dict[str, list[str]] | None = None) -> bool:
    """No CONFLICTS pair among the items, and (given vals) a full row can complete them: a backtracking search over
    the other factors that take part in a conflict (the rest can take any value)."""
    if any(frozenset((x, y)) in CONFLICT_SET for x, y in itertools.combinations(items, 2)):
        return False
    if vals is None:
        return True
    fixed = dict(items)
    rest = [f for f in CONFLICT_FACTORS if f not in fixed and f in vals]

    def ok(i: int, row: dict[str, str]) -> bool:
        if i == len(rest):
            return True
        f = rest[i]
        for v in vals[f]:
            if not any(frozenset(((f, v), (g, w))) in CONFLICT_SET for g, w in row.items()):
                row[f] = v
                if ok(i + 1, row):
                    return True
                del row[f]
        return False

    return ok(0, dict(fixed))


def values(ceiling: int) -> dict[str, list[str]]:
    return {f: [v for v, lev, _ in vals if lev <= ceiling] for f, vals in FACTORS.items()}


LEV = {f: {v: lv for v, lv, _ in vals} for f, vals in FACTORS.items()}


def covering(vals: dict[str, list[str]], rng: random.Random, level: int, cands: int = 60) -> list[dict]:
    fs = list(vals)
    todo = {
        (f, a, g, b)
        for f, g in itertools.combinations(fs, 2)
        for a in vals[f]
        for b in vals[g]
        if max(LEV[f][a], LEV[g][b]) == level and feasible(((f, a), (g, b)), vals)
    }
    rows = []
    while todo:
        best, gain = None, -1
        pool = list(todo)
        for _ in range(cands):
            f0, a0, g0, b0 = rng.choice(pool)  # seed with an uncovered pair, so every row gains at least one
            order = [x for x in fs if x not in (f0, g0)]
            rng.shuffle(order)
            row: dict[str, str] = {f0: a0, g0: b0}
            for f in order:

                def score(v: str) -> int:
                    return sum(((f, v, g, row[g]) in todo) or ((g, row[g], f, v) in todo) for g in row)

                vs = [v for v in vals[f] if feasible((*row.items(), (f, v)), vals)]  # the row stays completable
                rng.shuffle(vs)
                row[f] = max(vs, key=lambda v: (score(v), -LEV[f][v]))
            got = sum((f, row[f], g, row[g]) in todo for f, g in itertools.combinations(fs, 2))
            if got > gain:
                best, gain = row, got
        assert best is not None
        rows.append({f: best[f] for f in fs})
        for f, g in itertools.combinations(fs, 2):
            todo.discard((f, best[f], g, best[g]))
    return rows


def tway(rows: list[dict], vals: dict[str, list[str]], t: int) -> tuple[int, int]:
    """(covered, total): the feasible t-tuples of values of t different factors (values from vals, no CONFLICTS pair)
    that some row holds."""
    fs = sorted(vals)
    total = sum(
        feasible(tuple(zip(combo, vs, strict=True)), vals)
        for combo in itertools.combinations(fs, t)
        for vs in itertools.product(*(vals[f] for f in combo))
    )
    seen = {
        (combo, tuple(r[f] for f in combo))
        for r in rows
        for combo in itertools.combinations(fs, t)
        if all(r.get(f) in vals[f] for f in combo) and feasible(tuple((f, r[f]) for f in combo), vals)
    }
    return len(seen), total


def build3(out: Path, strength: int = 3, ceilings: tuple[int, ...] = (0, 1, 2, 3, 4, 5)) -> None:
    import covertable

    res: dict = {"strength": strength, "tool": "covertable 3.2", "arrays": {}}
    for ceiling in ceilings:
        vals = values(ceiling)
        cons = [
            {
                "operator": "not",
                "condition": {
                    "operator": "and",
                    "conditions": [
                        {"operator": "eq", "left": a[0], "value": a[1]},
                        {"operator": "eq", "left": b[0], "value": b[1]},
                    ],
                },
            }
            for a, b in CONFLICTS
        ]
        salt = f"part-L{ceiling}" if strength == 3 else f"part{strength}-L{ceiling}"
        rows = [dict(r) for r in covertable.make(vals, strength=strength, salt=salt, constraints=cons)]
        assert not any(conflicted(r) for r in rows)
        got, total = tway(rows, vals, strength)
        assert got == total, (ceiling, got, total)
        for r in rows:
            r["level"] = level_of(r)
        res["arrays"][f"L{ceiling}"] = {"values": sum(map(len, vals.values())), "tuples": total, "rows": rows}
        hist = {lv: sum(r["level"] == lv for r in rows) for lv in range(7)}
        print(f"L{ceiling}: {total} {strength}-tuples, {len(rows)} rows, row levels {hist}", flush=True)
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


def level_of(row: dict) -> int:
    ls = [LEV[f][v] for f, v in row.items()]
    return 6 if sum(x >= 4 for x in ls) >= 4 else max(ls)


def build(out: Path) -> None:
    """The covering arrays: per level ceiling L0 to L5, rows covering every feasible pair of factor values; L6 random
    rows with seven adversarial factors; L7 the ill-formed inputs. Written as JSON to `out`."""
    rng = random.Random(27)
    res = {
        "factors": {
            f: [{"value": v, "level": lv, "covered_by": c} for v, lv, c in vals] for f, vals in FACTORS.items()
        },
        "note": ROSTER_FIELD,
        "arrays": {},
    }
    for ceiling in (0, 1, 2, 3, 4, 5):
        vals = values(ceiling)
        rows = covering(vals, rng, ceiling)
        for r in rows:
            r["level"] = level_of(r)
        pairs = sum(
            max(LEV[f][a], LEV[g][b]) == ceiling and feasible(((f, a), (g, b)), vals)
            for f, g in itertools.combinations(vals, 2)
            for a in vals[f]
            for b in vals[g]
        )
        assert not any(conflicted(r) for r in rows), ceiling
        new_vals = {f: sum(LEV[f][v] == ceiling for v in vs) for f, vs in vals.items()}
        res["arrays"][f"L{ceiling}"] = {
            "values": sum(map(len, vals.values())),
            "new_values": sum(new_vals.values()),
            "pairs": pairs,
            "rows": rows,
        }
        hist = {lv: sum(r["level"] == lv for r in rows) for lv in range(7)}
        print(
            f"L{ceiling}: {sum(new_vals.values())} new values, {pairs} new pairs, {len(rows)} rows, row levels {hist}"
        )
    allv = values(5)
    hell = []  # L6: every row draws seven factors at adversarial (L4+) values
    lev = LEV
    while len(hell) < 60:
        row = {f: rng.choice(v) for f, v in allv.items()}
        hard = [f for f in allv if max(lev[f].values()) >= 4]
        for f in rng.sample(hard, 7):
            row[f] = rng.choice([v for v in allv[f] if lev[f][v] >= 4])
        if conflicted(row):  # draw again: a hell row asks for nothing a puzzle cannot show
            continue
        row["level"] = 6
        hell.append(row)
    res["arrays"]["L6"] = {"rows": hell, "note": "random rows with seven factors forced to L4+ values"}
    res["arrays"]["L7"] = {
        "cases": INFERNO,
        "checks": INFERNO_CHECKS,
        "note": "ill-formed inputs: robustness checks, no gold answer",
    }
    full = 1
    for v in allv.values():
        full *= len(v)
    res["full_product"] = full
    print(f"full product of value classes: {full:.3e}")
    out.write_text(json.dumps(res, indent=1), encoding="utf-8")


def matrix(sets: Path | None = None) -> None:
    """Prints the coverage table of docs/problem-space.md. With `sets` (a ladder.sets output folder), each value's state
    is read from its rows (factor-*, combined*-L*, commitment): a row shows a value its spec asks for unless a CONFLICTS
    pair rules it out or ladder.sets.unrealised lists it. "trains": some row showing it is model-worded (not handwritten, offensive or
    label_uncertain); "test only": every row showing it is handwritten (or otherwise kept out of training); "none": no
    row shows it."""
    trains: dict[tuple[str, str], int] = {}
    shown: dict[tuple[str, str], int] = {}
    if sets:
        files = [*sets.glob("factor-*.jsonl"), *sets.glob("combined*-L*.jsonl"), *sets.glob("commitment.jsonl")]
        for f in sorted(files):
            for line in f.open(encoding="utf-8"):
                r = json.loads(line)
                g4 = r.get("gen4") or {}
                sp = g4.get("spec") or {}
                off = conflicted(sp) | {tuple(x.split("=", 1)) for x in g4.get("unrealised") or []}
                ok = not (
                    r.get("handwritten") or r.get("offensive") or r.get("label_uncertain") or g4.get("label_uncertain")
                )
                for fv in sp.items():
                    if fv in off or fv[0] not in FACTORS:
                        continue
                    shown[fv] = shown.get(fv, 0) + 1
                    trains[fv] = trains.get(fv, 0) + ok
        print("| Factor | Value class | Level | Rows showing it | State |")
        print("|---|---|---|---|---|")
    else:
        print("| Factor | Value class | Level | Generated by |")
        print("|---|---|---|---|")
    states: dict[str, int] = {}
    for f, vals in FACTORS.items():
        for v, lv, c in vals:
            if sets:
                n, t = shown.get((f, v), 0), trains.get((f, v), 0)
                st = "trains" if t else "test only" if n else "**none**"
                states[st] = states.get(st, 0) + 1
                print(f"| {f} | {v.replace('_', ' ')} | L{lv} | {n} ({t} trainable) | {st} |")
            else:
                print(f"| {f} | {v.replace('_', ' ')} | L{lv} | {c or '**gap**'} |")
    tot = sum(len(v) for v in FACTORS.values())
    if sets:
        print(f"\n{tot} value classes: " + ", ".join(f"{k.strip('*')} {n}" for k, n in states.items()) + ".")
    else:
        print(f"\n{tot} value classes, {sum(1 for v in FACTORS.values() for _, _, c in v if not c)} gaps.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "build3", "build4", "matrix"])
    ap.add_argument("--out", type=Path, help="default: the shipped data/covering/covering[3|4].json, overwritten")
    ap.add_argument("--levels", default="0,1,2,3,4,5", help="build3/build4: the levels to build arrays for")
    ap.add_argument("--sets", type=Path, help="matrix: a gen4 output folder to read each value's state from")
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.out or HERE / "covering.json")
    elif a.cmd in ("build3", "build4"):
        t = int(a.cmd[-1])
        build3(a.out or HERE / f"covering{t}.json", t, tuple(int(x) for x in a.levels.split(",")))
    else:
        matrix(a.sets)


if __name__ == "__main__":
    main()
