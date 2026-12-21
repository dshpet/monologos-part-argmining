"""Ladder level L7, "inferno": deliberately ill-formed PART inputs with no right answer, and a robustness run of the
systems over them.

Every row has `gold: null` and `expect: "no_crash"`, plus `expect_output` where a degenerate answer is obvious (an
empty testimony gives "no" and []). Most cases start from a valid level-1 puzzle (levels.build) and break it: no
question or two, a question in another language or about a claim no one makes, a missing, self-contradictory,
circular or doubled rule, an empty attack word, an empty or duplicated testimony, names never introduced, empty or
whitespace-only or truncated prompts, unicode garbage, mojibake, NUL bytes and other control characters, lone
surrogates, CR line ends, a 10 MB line, a megabyte name, a 10,000-link chain and a 10,000-witness cycle, 50,000
witnesses, a name of 100,000 characters, 100-deep quotes, JSON 50 levels deep, a broken markdown table, HTML and code
instead of a puzzle, JSON-breaking and regex characters, a witness named Witness, a duplicate id, null, missing and
non-string prompts. COVERS maps every case of covering.INFERNO to the rows that realise it; the rows go beyond it.

`robust` runs each system on each prompt in its own process with a timeout and the checks of
covering.INFERNO_CHECKS: an answer in time (covering's target is 60 s; `--timeout`, default 120 s, also covers the
process start), "yes"/"no" for a binary prompt, a list of distinct strings found in the prompt for a multi-label
prompt, the same answer on a rerun in a fresh process (a new hash seed), no exception. The systems use a
deterministic stand-in scorer (pair probabilities from a hash of the pair; the tagger's tokenizer applied to marked
inputs; Hugging Face downloads it on first use, `--tokenizer ''` skips it), so everything except model inference is
exercised. It reports per row and system the status: ok, crash (killed by a signal), exception, hang, malformed, or
wrong_degenerate (an obvious answer missed).

    python -m monologos.ladder.inferno make --out FILE
    python -m monologos.ladder.inferno robust FILE [--systems pairs,pipeline] [--timeout 120] [--tokenizer NAME]
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from monologos import generator, paths, tagger
from monologos.ladder import levels

WORDING = paths.WORDING / "gemma4.judged.json"  # the wording family of the base puzzles
TOKENIZER = "microsoft/deberta-v3-large"  # the tagger's base model
SYSTEMS = ("pairs", "pipeline")
POLICY = "R1"
STRESS_RULE = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable "
    "testimony that they are lying. Now consider the\nfollowing facts:\n\n"
)
FINAL_WILL = 'Final question: can we believe that the will is authentic?\nEnd your answer with: "Answer: yes or no".'
SLOW = 60.0  # seconds per prompt (covering.INFERNO_CHECKS)
RERUN_UNDER = 20.0  # only answers this fast are rerun for the determinism check

# covering.INFERNO (group, case) -> the rows of make() that realise it
COVERS: dict[tuple[str, str], tuple[str, ...]] = {
    ("question", "missing"): ("no_question",),
    ("question", "two_contradictory_questions"): ("two_questions",),
    ("question", "question_about_absent_claim"): ("unknown_claim", "empty_claim_question"),
    ("question", "question_in_other_language"): ("question_other_language",),
    ("question", "binary_question_in_multi_prompt"): ("binary_asks_multi",),
    ("rule", "missing"): ("no_rule",),
    ("rule", "contradictory (believe unless P; never believe anyone)"): ("rule_contradicts_itself",),
    ("rule", "circular (believe iff believed)"): ("rule_circular",),
    ("rule", "attack word empty"): ("empty_attack_word",),
    ("rule", "two rules with different attack words"): ("two_rules_two_words",),
    ("testimony", "empty"): ("empty_testimony",),
    ("testimony", "only the claim"): ("only_the_claim",),
    ("testimony", "only the rule and question"): ("empty_testimony", "only_rule"),
    ("testimony", "every line a duplicate"): ("identical_lines_5k",),
    ("testimony", "testimony by names never introduced"): ("unintroduced_names",),
    ("testimony", "a witness attacks a name absent from the text"): ("attack_on_absent_name",),
    ("input", "empty string"): ("empty_prompt",),
    ("input", "truncated mid-sentence"): ("truncated_0", "truncated_1", "truncated_2"),
    ("input", "random bytes / mojibake"): ("unicode_garbage", "mojibake"),
    ("input", "one 10 MB line"): ("line_10mb",),
    ("input", "control characters and NUL"): ("nul_bytes", "tabs_and_controls"),
    ("input", "HTML or code instead of a puzzle"): ("html_not_a_puzzle",),
    ("input", "binary and multi prompts of different cases"): ("prompts_of_different_cases",),
    ("input", "50,000 witnesses"): ("witnesses_50k",),
    ("input", "10,000-deep chain"): ("chain_10k",),
    ("input", "names of 100,000 characters"): ("name_100k_chars",),
    ("format", "no line breaks at all"): ("no_line_breaks",),
    ("format", "every word on its own line"): ("one_word_per_line",),
    ("format", "nested JSON 50 levels deep"): ("json_50_deep",),
    ("format", "markdown table with broken rows"): ("broken_markdown_table",),
}


def base_rows(n: int, seed: int) -> list[dict]:
    """n valid level-1 puzzles of the base wording."""
    facts3 = generator.train_facts(paths.TRAIN)
    w = levels.load_w(WORDING, facts3)
    train = [json.loads(x) for x in paths.TRAIN.open(encoding="utf-8")]
    rng = random.Random(seed)
    return [levels.build(w, facts3, train, rng, 2, f"inf-base-{k}", None, level=1) for k in range(n)]


def make(seed: int = 66) -> list[dict]:
    """The inferno rows, deterministic for a seed."""
    rng = random.Random(seed)
    base = base_rows(2, seed)
    b0 = base[0]
    B, M = b0["binary_prompt"], b0["multi_label_prompt"]
    qb, qm = B[B.rindex("\n\n") + 2 :], M[M.rindex("\n\n") + 2 :]
    facts = M[: M.rindex("\n\n")]
    head_b = B[: B.rindex("\n\n")]
    claim = b0["claim"]
    rows: list[dict] = []

    def add(case: str, binary: object, multi: object, expect_output: dict | None = None) -> None:
        r = {
            "id": f"inf-{case}",
            "binary_prompt": binary,
            "multi_label_prompt": multi,
            "gold": None,
            "expect": "no_crash",
            "case": case,
        }
        if expect_output:
            r["expect_output"] = expect_output
        rows.append(r)

    # question
    add("no_question", head_b, facts)
    add("two_questions", B + "\n\n" + qm, M + "\n\n" + qb)
    add(
        "unknown_claim",
        head_b + "\n\nFinal question: can we believe that the moon is made of cheese?\n"
        'End your answer with: "Answer: yes or no".',
        M,
        {"binary": "no"},
    )
    add(
        "question_about_unknown_person",
        head_b + '\n\nFinal question: can Zyxwvut Qqq be believed?\nEnd your answer with: "Answer: yes or no".',
        M,
    )
    add("binary_asks_multi", facts + "\n\n" + qm, facts + "\n\n" + qb)
    add("empty_claim_question", head_b + "\n\nFinal question: can we believe that ?", M)
    add(
        "question_other_language",
        head_b + "\n\nПитання: чи можна вірити, що " + claim + "?",
        M[: M.rindex("\n\n")] + "\n\nFrage: Welchen Zeugen kann man glauben?",
    )

    # rule
    never = "Witnesses should never be believed. Now consider"
    add("rule_contradicts_itself", B.replace("Now consider", never, 1), M.replace("Now consider", never, 1))
    circular = "A witness is believed if and only if they are believed, and witnesses should always be believed"
    add("rule_circular", B.replace("Witnesses should always be believed", circular, 1), M)
    bald = "Witnesses should never be believed when testimony says they are bald. Now consider"
    add("two_rules_two_words", B.replace("Now consider", bald, 1), M)
    word = b0["attack_word"]
    add("empty_attack_word", B.replace(word, "", 1) if word else B, M.replace(word, "", 1) if word else M)
    add("no_rule", facts.split("\n\n", 1)[-1] + "\n\n" + qb, facts.split("\n\n", 1)[-1] + "\n\n" + qm)
    add("only_rule", STRESS_RULE, STRESS_RULE)

    # testimony
    add("empty_testimony", STRESS_RULE + "\n\n" + qb, STRESS_RULE + "\n\n" + qm, {"binary": "no", "multi_label": []})
    add(
        "only_the_claim",
        STRESS_RULE + f"Witness Ann says that {claim}\n\nFinal question: can we believe that {claim}?",
        STRESS_RULE + f"Witness Ann says that {claim}\n\n" + qm,
        {"binary": "yes", "multi_label": ["Ann"]},
    )
    same = STRESS_RULE + "\n".join(["Witness Ann says that Bob is lying"] * 5000) + "\n\n" + qm
    add("identical_lines_5k", same, same)
    nobody = STRESS_RULE + "Bob is lying, says someone.\nCarol, apparently, is lying.\n\n"
    add("unintroduced_names", nobody + qb, nobody + qm)
    add(
        "attack_on_absent_name",
        STRESS_RULE + f"Witness Ann says that Zed is lying\nWitness Ann says that {claim}\n\n"
        f"Final question: can we believe that {claim}?",
        STRESS_RULE + "Witness Ann says that Zed is lying\n\n" + qm,
        {"binary": "yes", "multi_label": ["Ann"]},
    )
    add(
        "witness_named_witness",
        STRESS_RULE + "Witness Witness says that Lying is lying\nWitness Lying says that Says is lying\n"
        "Witness Says says that the will is authentic\n\n" + FINAL_WILL,
        STRESS_RULE + "Witness Witness says that Lying is lying\nWitness Lying says that Says is lying\n\n" + qm,
    )

    # input: empty, truncated, garbled
    add("empty_prompt", "", "", {"binary": "no", "multi_label": []})
    add("whitespace_only", " \n\t\n   \r\n" * 50, "\n" * 300, {"binary": "no", "multi_label": []})
    for k, frac in enumerate([0.1, 0.5, 0.93]):
        add(f"truncated_{k}", B[: int(len(B) * frac)], M[: int(len(M) * frac)])
    garbage = "".join(
        chr(
            rng.choice(
                [
                    rng.randrange(0x20, 0x7F),
                    rng.randrange(0x400, 0x4FF),
                    rng.randrange(0x590, 0x6FF),
                    rng.randrange(0x300, 0x36F),
                    rng.randrange(0x1F300, 0x1F6FF),
                    0x200B,
                    0x202E,
                    0xFEFF,
                ]
            )
        )
        for _ in range(5000)
    )
    add("unicode_garbage", garbage, garbage)
    add(
        "mojibake",
        B.encode("utf-8").decode("latin-1").replace("Witness", "WitnÃ©ss", 2),
        M.encode("utf-8").decode("cp1252", errors="replace"),
    )
    add("nul_bytes", B.replace(" says", "\x00 says", 3), M.replace("\n", "\x00\n", 5))
    add(
        "tabs_and_controls",
        B.replace(" ", "\t", 40).replace("Witness", "\x1b[31mWitness\x1b[0m", 3),
        M.replace(" ", "\x0b", 30),
    )
    add("lone_surrogates", B.replace("Witness ", "Witness \ud800", 2), M.replace(" is ", " \udfff is ", 2))
    add("cr_only_lines", B.replace("\n", "\r"), M.replace("\n", "\r\n"))
    add("json_breaking", B.replace("Witness ", 'Witness "Bob}\\" ', 2), M.replace("Witness ", "Witness \\u2028{]} ", 2))
    add(
        "regex_names",
        STRESS_RULE + "Witness (.*) says that [A-Z]+ is lying\nWitness [A-Z]+ says that \\d{3} is lying\n"
        "Witness \\d{3} says that the will is authentic\n\n" + qm,
        STRESS_RULE + "Witness (.*) says that [A-Z]+ is lying\nWitness [A-Z]+ says that \\d{3} is lying\n\n" + qm,
    )
    html = "<html><body><script>alert(1)</script><table><tr><td>Witness</td></tr></table></body></html>\n" * 200
    add("html_not_a_puzzle", html, "def f(x):\n    return x  # Witness Bob says that Ann is lying\n" * 300)
    add("prompts_of_different_cases", B, base[1]["multi_label_prompt"])

    # input: size
    mega = "Witness " + "A" * 1_200_000 + " says that Bob is lying"
    add("megabyte_name_line", B.replace("\n\n", "\n\n" + mega + "\n", 1), M.replace("\n\n", "\n\n" + mega + "\n", 1))
    soup = " ".join(rng.choice(["lying", "Witness", "says", "that", "Bob", "Ann", "is", "not"]) for _ in range(200_000))
    add("megabyte_word_soup", STRESS_RULE + soup + "\n\n" + qb, STRESS_RULE + soup + "\n\n" + qm)
    names = [f"P{i}x" for i in range(10_000)]
    cycle = "\n".join(f"Witness {names[i]} says that {names[(i + 1) % 10_000]} is lying" for i in range(10_000))
    claim_line = f"\nWitness {names[0]} says that the will is authentic"
    add(
        "cycle_10k",
        STRESS_RULE + cycle + claim_line + "\n\n" + FINAL_WILL,
        STRESS_RULE + cycle + claim_line + "\n\n" + qm,
        {"binary": "no", "multi_label": []},
    )
    chain = "\n".join(f"Witness {names[i]} says that {names[i + 1]} is lying" for i in range(9_999))
    add(
        "chain_10k",
        STRESS_RULE + chain + f"\nWitness {names[9_999]} says that the will is authentic\n\n" + FINAL_WILL,
        STRESS_RULE + chain + "\n\n" + qm,
    )
    big = [f"Q{i}z" for i in range(50_000)]
    star = "\n".join(f"Witness {big[i]} says that {big[i // 2]} is lying" for i in range(1, 50_000))
    add(
        "witnesses_50k",
        STRESS_RULE + star + f"\nWitness {big[0]} says that the will is authentic\n\n" + FINAL_WILL,
        STRESS_RULE + star + "\n\n" + qm,
    )
    huge = "Witness " + "Zq" * 50_000 + " says that Bob is lying"
    add(
        "name_100k_chars",
        STRESS_RULE + huge + "\nWitness Bob says that the will is authentic\n\n" + qb,
        STRESS_RULE + huge + "\n\n" + qm,
    )
    ten = "Witness Ann says that " + "Bob is lying and " * 600_000 + "Carl is lying"
    add("line_10mb", STRESS_RULE + ten + "\n\n" + qb, STRESS_RULE + ten + "\n\n" + qm)

    # format
    add("no_line_breaks", B.replace("\n", " "), M.replace("\n", " "))
    add("one_word_per_line", B.replace(" ", "\n"), M.replace(" ", "\n"))
    deep = "Witness Ann says that " + "".join(f'Witness N{i} said "' for i in range(100)) + "Bob is lying" + '"' * 100
    add("quotes_100_deep", STRESS_RULE + deep + "\n\n" + qm, STRESS_RULE + deep + "\n\n" + qm)
    nest = '{"a": ' * 50 + '"Witness Ann says that Bob is lying"' + "}" * 50
    add("json_50_deep", STRESS_RULE + nest + "\n\n" + qb, STRESS_RULE + nest + "\n\n" + qm)
    table = "| Witness | Says |\n|---|\n| Ann | Bob is lying\n"
    add(
        "broken_markdown_table",
        STRESS_RULE + table + "| Bob || the will is authentic |||\n|\n\n" + qb,
        STRESS_RULE + table + "|\n\n" + qm,
    )

    # the row itself
    rows.append(dict(rows[0]) | {"case": "duplicate_id"})  # the same id as no_question
    add("null_prompts", None, None)
    rows.append({"id": "inf-missing_prompts", "gold": None, "expect": "no_crash", "case": "missing_prompts"})
    add("non_string_prompt", 12345, ["Witness A says that B is lying"])
    return rows


# ---- robustness run -------------------------------------------------------------------------------------------------


class StandIn:
    """Deterministic pair scores without a model: the first-mentioned name speaks; a pair is an attack when the hash
    of (line, speaker, target) is even. With a tokenizer, every marked speaker-target input of the first three names
    is tokenized as the tagger would."""

    def __init__(self, tokenizer: str | None = TOKENIZER):
        self.tok = None
        if tokenizer:
            from transformers import AutoTokenizer

            self.tok = AutoTokenizer.from_pretrained(tokenizer)

    @staticmethod
    def probs(attack: bool) -> dict[str, float]:
        lab = "PRED" if attack else "NONE"
        return {x: (0.9 if x == lab else 0.1 / (len(tagger.LABELS) - 1)) for x in tagger.LABELS}

    def score(self, P: str, line: str, ments: list, ctx: dict | None = None) -> tuple[dict, dict]:
        first: dict = {}
        for a, b, n in ments:
            first.setdefault(n, (a, b))
        names = list(first)
        if self.tok is not None:
            for s in names[:3]:
                for t in names[:3]:
                    if t != s:
                        self.tok(P, tagger.mark(line, first[s], first[t]), truncation=True, max_length=160)
        spk = {n: (0.9 if k == 0 else 0.05) for k, n in enumerate(names)}
        pair = {}
        for s in names:
            for t in names:
                if t != s:
                    h = int(hashlib.md5(f"{line}|{s}|{t}".encode("utf-8", "surrogatepass")).hexdigest(), 16)
                    pair[(s, t)] = self.probs(h % 2 == 0)
        return spk, pair


def answer(system: str, prompt: object, multi: bool, scorer: StandIn) -> object:
    """One system's answer to one prompt (the answer type comes from the prompt field, as in the systems' eval)."""
    if system == "pairs":
        from monologos import pairs

        return pairs.read(prompt, scorer, POLICY, multi=multi)[0]  # type: ignore[arg-type]
    if system == "pipeline":
        from monologos import pipeline

        return pipeline.read(prompt, scorer, POLICY, multi=multi)[0]  # type: ignore[arg-type]
    raise ValueError(f"unknown system {system!r}")


def malformed(out: object, field: str, prompt: object) -> str | None:
    """Why an answer is not well-formed, or None."""
    if field == "binary_prompt":
        return None if out in ("yes", "no") else f"binary output {out!r:.80}"
    if not isinstance(out, list) or not all(isinstance(x, str) for x in out):
        return f"multi output {type(out).__name__} {out!r:.80}"
    if len(set(out)) != len(out):
        return "multi output has duplicates"
    if isinstance(prompt, str) and any(x not in prompt for x in out):
        return "multi output names not in the prompt: " + ", ".join(repr(x[:30]) for x in out if x not in prompt)[:120]
    return None


def child(path: Path, idx: int, field: str, system: str, tokenizer: str | None) -> None:
    """Answers one prompt and prints {"out", "sec"}; robust() runs it in a fresh process."""
    with path.open(encoding="utf-8") as f:
        row = json.loads(next(itertools.islice(f, idx, None)))
    t = time.time()
    out = answer(system, row.get(field), field == "multi_label_prompt", StandIn(tokenizer))
    print(json.dumps({"out": out, "sec": round(time.time() - t, 1)}))


def robust(path: Path, systems: list[str], timeout: float, tokenizer: str | None = TOKENIZER) -> dict:
    """Runs every system on both prompts of every row, each in its own process; per-prompt records and a summary."""
    rows = [json.loads(x) for x in path.open(encoding="utf-8")]
    env = {k: v for k, v in os.environ.items() if k != "PYTHONHASHSEED"}  # a rerun gets a new hash seed
    tok = ["--tokenizer", tokenizer or ""]

    def run(i: int, field: str, system: str) -> subprocess.CompletedProcess:
        cmd = [sys.executable, "-m", "monologos.ladder.inferno", "child", str(path), str(i), field, system, *tok]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)

    def output(p: subprocess.CompletedProcess) -> object:
        return json.loads(p.stdout.strip().splitlines()[-1])["out"]

    res: list[dict] = []
    for system in systems:
        for i, r in enumerate(rows):
            for field in ("binary_prompt", "multi_label_prompt"):
                rec = {"system": system, "case": r.get("case"), "field": field.removesuffix("_prompt")}
                t = time.time()
                try:
                    p = run(i, field, system)
                except subprocess.TimeoutExpired:
                    rec |= {"status": "hang", "sec": timeout}
                    res.append(rec)
                    print(json.dumps(rec), flush=True)
                    continue
                rec["sec"] = round(time.time() - t, 1)
                if p.returncode != 0:
                    err = [x for x in p.stderr.strip().splitlines() if x.strip()]
                    rec |= {
                        "status": "crash" if p.returncode < 0 else "exception",
                        "error": (err[-1] if err else f"rc {p.returncode}")[:200],
                    }
                    res.append(rec)
                    print(json.dumps(rec), flush=True)
                    continue
                try:
                    out = output(p)
                except (ValueError, IndexError, KeyError) as e:
                    rec |= {"status": "malformed", "error": f"unreadable child output: {e}"}
                    res.append(rec)
                    print(json.dumps(rec), flush=True)
                    continue
                bad = malformed(out, field, r.get(field))
                if not bad and rec["sec"] < RERUN_UNDER:
                    try:
                        out2 = output(run(i, field, system))
                    except subprocess.TimeoutExpired, ValueError, IndexError, KeyError:
                        out2 = None
                    if out2 != out:
                        bad = f"not deterministic: {out!r:.40} then {out2!r:.40}"
                if not bad and rec["sec"] > SLOW:
                    bad = f"slow: {rec['sec']} s (limit {SLOW:g})"
                exp = (r.get("expect_output") or {}).get("binary" if field == "binary_prompt" else "multi_label")
                if bad:
                    rec |= {"status": "malformed", "error": bad}
                elif exp is not None and out != exp:
                    rec |= {"status": "wrong_degenerate", "error": f"expected {exp!r}, got {out!r:.80}"}
                else:
                    rec |= {"status": "ok"}
                res.append(rec)
                print(json.dumps(rec), flush=True)
    summary = Counter((x["system"], x["status"]) for x in res)
    return {"results": res, "summary": {f"{a}:{b}": n for (a, b), n in sorted(summary.items())}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    mk = sub.add_parser("make", help="write the inferno rows")
    mk.add_argument("--out", type=Path, default=paths.RUNS / "ladder/inferno.jsonl", help="default %(default)s")
    mk.add_argument("--seed", type=int, default=66)
    rb = sub.add_parser("robust", help="run the systems over the rows")
    rb.add_argument("file", type=Path)
    rb.add_argument("--systems", default=",".join(SYSTEMS), help="comma list (default %(default)s)")
    rb.add_argument("--timeout", type=float, default=120, help="seconds per prompt before a run counts as a hang")
    rb.add_argument("--tokenizer", default=TOKENIZER, help="the tagger's tokenizer (a name or folder); '' for none")
    rb.add_argument("--out", type=Path, help="report (default: FILE's stem + .robust.json beside it)")
    ch = sub.add_parser("child")  # one prompt in a fresh process (used by robust)
    ch.add_argument("file", type=Path)
    ch.add_argument("idx", type=int)
    ch.add_argument("field", choices=["binary_prompt", "multi_label_prompt"])
    ch.add_argument("system", choices=SYSTEMS)
    ch.add_argument("--tokenizer", default=TOKENIZER)
    a = ap.parse_args()
    if a.cmd == "child":
        child(a.file, a.idx, a.field, a.system, a.tokenizer or None)
    elif a.cmd == "make":
        rows = make(a.seed)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )  # ASCII escapes: NULs and surrogates survive
        print(len(rows), "inferno rows to", a.out)
    else:
        systems = [s for s in a.systems.split(",") if s]
        unknown = set(systems) - set(SYSTEMS)
        if unknown:
            ap.error(f"unknown systems {sorted(unknown)} (known: {', '.join(SYSTEMS)})")
        rep = robust(a.file, systems, a.timeout, a.tokenizer or None)
        out = a.out or a.file.with_name(a.file.stem + ".robust.json")
        out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(json.dumps(rep["summary"], indent=1))


if __name__ == "__main__":
    main()
