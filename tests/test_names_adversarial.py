"""Name soundness under PART_ID_STRICT_SURFACE=1: look-alike names of different people stay apart;
only one visible spelling (NFC, white-space kinds, invisible characters, edge quotes, a declared alias, and case,
folded last) is one person.
Fixtures are generated here: in each case two people carry two look-alike names and make different statements, and the
attacks make the merged and the split reading answer differently. Expected answers: the policy's identity, solved by
rules_reader.grounded. End to end through pipeline eval (oracle-pairs scorer, LIT, the submitted runs' switches).
  pytest tests/test_names_adversarial.py
  python tests/test_names_adversarial.py [on|off]     (per-case table)"""

import json
import os
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path

import pytest
from paths import ROOT, SRC  # noqa: E402

P = "not truthful"
HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    f"that they are {P}. Now consider the\nfollowing facts:\n\n"
)
TAIL = (
    '\n\nFinal question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be '
    "believed\".\nE.g. Answer: ['Alice', 'Bob']"
)
SWITCHES = dict(
    PART_SELFPAIR_SECOND="1",
    PART_ROSTER_APART="1",
    PART_SPEAKERS_APART="1",
    PART_NO_FUZZY="1",
    PART_ID_STRICT="1",
    PART_ROUTER="1",
    PART_FAIL_ANSWERS="1",
    PART_HEARSAY="1",
    PART_NATPARSE="1",
    PART_IDENTITY_CALIB=str(ROOT / "src/monologos/assets/calib-m4.json"),
)

# (case id, name a, name b, same person under the policy)
PAIRS = [
    ("homoglyph-cyr-I", "Ivan", "Іvan", False),
    ("homoglyph-cyr-A", "Anya", "Аnya", False),
    ("homoglyph-cyr-o", "Leon", "Leоn", False),
    ("homoglyph-cyr-e", "Elle", "Еlle", False),
    ("homoglyph-cyr-c", "Cora", "Сora", False),
    ("homoglyph-cyr-p", "Paul", "Рaul", False),
    ("homoglyph-cyr-x", "Xena", "Хena", False),
    ("homoglyph-cyr-y", "Maya", "Maуa", False),
    ("homoglyph-cyr-i-inner", "Mira", "Mіra", False),
    ("homoglyph-palochka", "Ivy", "Ӏvy", False),
    ("homoglyph-greek-nu", "Nora", "Νora", False),
    ("homoglyph-greek-alpha", "Ava", "Αva", False),
    ("homoglyph-greek-omicron", "Otto", "Οtto", False),
    ("nfkc-math-bold", "Ivan", "\U0001d408van", False),
    ("nfkc-fullwidth", "Ivan", "Ｉvan", False),
    ("nfkc-ligature", "Sofia", "Soﬁa", False),
    ("dotless-i", "Aliya", "Alıya", False),
    ("diacritic-e", "Rene", "René", False),
    ("diacritic-diaeresis", "Zoe", "Zoë", False),
    ("case-upper", "Ivan", "IVAN", True),
    ("one-edit", "Ian", "Ivan", False),
    ("one-edit-2", "Suri", "Zuri", False),
    ("one-edit-3", "Roman", "Rowan", False),
    ("transposition", "Aiden", "Adien", False),
    ("doubled", "Ana", "Anna", False),
    ("prefix", "Lian", "Liana", False),
    ("noise-plus-homoglyph", "Ivan", "Iv​аn", False),
    ("nfc", "René", "René", True),
    ("nbsp", "Mary Ann", "Mary Ann", True),
    ("thin-space", "Mary Ann", "Mary Ann", True),
    ("double-space", "Ann Lee", "Ann  Lee", True),
    ("zwsp", "Ivan", "Iv​an", True),
    ("soft-hyphen", "Nora", "No­ra", True),
    ("zwj", "Ava", "A‍va", True),
    ("bidi-mark", "Lena", "‎Lena", True),
    ("variation-selector", "Lena", "Len️a", True),
]
FILLER = ["Quincy", "Davina", "Josiah", "Lucas", "Amari", "Juniper", "Nolan", "Eloise"]


def visible(s: str) -> str:
    s = "".join(c for c in s if not (unicodedata.category(c) == "Cf" or 0xFE00 <= ord(c) <= 0xFE0F))
    return " ".join(
        "".join(" " if unicodedata.category(c) == "Zs" else c for c in unicodedata.normalize("NFC", s)).split()
    )


def build(cid: str, stmts: list[tuple[str, str | None, str]], same: dict[str, str]) -> dict:
    """A row from (speaker as written, target as written or None, text); `same` maps a written form to its person."""
    from monologos import rules_reader

    pid = lambda n: same.get(n, visible(n))  # noqa: E731
    lines = [t for _, _, t in stmts]
    spk = {pid(s) for s, _, _ in stmts}
    edges = sorted({(pid(s), pid(t), "PRED") for s, t, _ in stmts if t})
    nodes = spk | {x for e in edges for x in e[:2]}
    bel = rules_reader.grounded(nodes, {(a, b) for a, b, _ in edges}) & spk
    first = {}
    for s, _, _ in stmts:
        first.setdefault(pid(s), same.get(s) or visible(s))
    statements = [
        {"speaker": s, "label": "PRED" if t else "OTHER", "targets": [t] if t else [], "text": txt}
        for s, t, txt in stmts
    ]
    return {
        "id": cid,
        "multi_label_prompt": HEAD + "\n".join(lines) + TAIL,
        "binary_prompt": HEAD + "\n".join(lines) + TAIL,
        "statements": statements,
        "edges": [list(e) for e in edges],
        "claimers": [],
        "aliases": {},
        "expected": sorted(first[x] for x in bel),
        "multi_label": sorted(first[x] for x in bel),
        "binary": "no",
    }


def says(a: str, b: str | None) -> tuple[str, str | None, str]:
    return (a, b, f"Witness {a} says that {b} is {P}" if b else f"Witness {a} says that the defendant is innocent")


def cases() -> list[dict]:
    rows = []
    for cid, a, b, same in PAIRS:
        x, y = FILLER[0], FILLER[1]
        # a attacks x; b makes another statement; y attacks a. Split: b believed. Merged: b falls with a.
        st = [says(a, x), says(b, None), says(y, a), says(FILLER[2], None)]
        rows.append(build(cid, st, {b: visible(a)} if same else {}))
    # worst cases
    three = ["Ivan", "Іvan", "\U0001d408van"]  # Latin, Cyrillic I, mathematical bold I: three people
    rows.append(
        build(
            "three-scripts",
            [
                says(three[0], "Quincy"),
                says(three[1], None),
                says(three[2], "Davina"),
                says("Lucas", three[0]),
                says("Davina", three[1]),
            ],
            {},
        )
    )
    rows.append(
        build("attacks-own-lookalike", [says("Ivan", "Іvan"), says("Іvan", "Quincy"), says("Quincy", None)], {})
    )
    rows.append(
        build("lookalike-only-mentioned", [says("Ivan", None), says("Amari", "Іvan"), says("Juniper", None)], {})
    )
    rows.append(
        build("mixed-noise-homoglyph-attacker", [says("Iv​аn", "Ivan"), says("Ivan", None), says("Nolan", None)], {})
    )
    # case merges (folded last): IVAN, ivan and Ivan are one speaker; Cyrillic-І "ІVAN" stays another person
    rows.append(
        build(
            "case-variants-vs-homoglyph",
            [
                ("IVAN", "Quincy", "Witness IVAN says that Quincy is not truthful"),
                ("ivan", None, "Witness ivan says that the defendant is innocent"),
                ("Ivan", None, "Witness Ivan says that the light was green"),
                ("\u0406VAN", "Davina", "Witness \u0406VAN says that Davina is not truthful"),
                ("Lucas", "Ivan", "Witness Lucas says that Ivan is not truthful"),
            ],
            {"IVAN": "Ivan", "ivan": "Ivan", "Ivan": "Ivan"},
        )
    )
    # a lower-case homoglyph target is the Cyrillic person; quote cleanup keeps "Soﬁa'" apart from "Sofia";
    # title case wins as the answer form
    rows.append(
        build(
            "lowercase-homoglyph-target",
            [
                ("Ivan", "\u0406van", "Witness Ivan says that \u0456van is not truthful"),
                ("\u0406van", "Quincy", "Witness \u0406van says that Quincy is not truthful"),
            ],
            {"\u0456van": "\u0406van"},
        )
    )
    rows.append(
        build(
            "edge-quote-ligature",
            [
                ("Sofia", None, "Witness Sofia says that the bus was red"),
                ("So\ufb01a", None, "Witness So\ufb01a' says that the road was wet"),
                ("Lucas", "Sofia", "Witness Lucas says that Sofia is not truthful"),
            ],
            {},
        )
    )
    rows.append(
        build(
            "title-case-answer",
            [
                ("ivan", None, "Witness ivan says that the defendant is innocent"),
                ("Ivan", "Quincy", "Witness Ivan says that Quincy is not truthful"),
            ],
            {"ivan": "Ivan", "Ivan": "Ivan"},
        )
    )
    # two-believed collisions: both look-alikes are believed and both must be answered (and pass the format check)
    for cid, a, b in (
        ("both-believed-ligature", "Sofia", "So\ufb01a"),
        ("both-believed-cyrillic", "Ivan", "\u0406van"),
        ("both-believed-fullwidth", "Ivan", "\uff29van"),
        ("both-believed-diacritic", "Rene", "Ren\u00e9"),
    ):
        rows.append(build(cid, [says(a, None), says(b, None), says("Lucas", None)], {}))
    return rows


def run(
    rows: list[dict], strict: bool, tree: Path = SRC, cmd: str = "eval", scorer: str = "oracle-pairs"
) -> dict[str, list[str]]:
    with tempfile.TemporaryDirectory() as d:
        src, out = Path(d) / "adv.jsonl", Path(d) / "adv.pred.jsonl"
        src.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        env = {
            **os.environ,
            **SWITCHES,
            "PART_ID_STRICT_SURFACE": "1" if strict else "0",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(SRC.parent),
        }
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "monologos.driver",
                cmd,
                str(src),
                "--scorer",
                scorer,
                *(["--device", "cpu"] if scorer.startswith("tagger:") else []),
                "--claim-nli",
                "off",
                "--policy",
                "LIT",
                "--witnesses-field",
                "--roster",
                "out",
                "--budget",
                "300",
                "--no-fuzzy",
                "--out",
                str(out),
                "--trace",
                str(Path(d) / "adv.trace.jsonl"),
            ],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
        )
        if not out.exists():
            raise RuntimeError(proc.stderr[-3000:])
        preds = list(map(json.loads, out.read_text().splitlines()))
        from monologos import driver, people

        was, people.STRICT_SURFACE = people.STRICT_SURFACE, strict  # the format check runs here, under the policy
        try:
            bad = (
                driver.check_format(rows, [{k: p[k] for k in ("id", "binary", "multi_label")} for p in preds])
                if strict
                else []
            )
        finally:
            people.STRICT_SURFACE = was
        assert not bad, bad[:5]  # the answers pass the submission format check (names distinct, found in the prompt)
        return {p["id"]: p.get("multi_label", []) for p in preds}


ROWS = cases()


@pytest.fixture(scope="module")
def strict_answers():
    return run(ROWS, True)


@pytest.mark.parametrize("row", ROWS, ids=[r["id"] for r in ROWS])
def test_strict_surface_answers(row, strict_answers):
    assert sorted(strict_answers[row["id"]]) == row["expected"]


PREDICT = [
    "homoglyph-cyr-I",
    "case-variants-vs-homoglyph",
    "lowercase-homoglyph-target",
    "both-believed-ligature",
    "both-believed-cyrillic",
    "title-case-answer",
    "nfc",
    "zwsp",
]
MODEL = Path(os.environ.get("MONOLOGOS_TAGGER", ROOT / "models/tagger-v12/final"))  # weights are not in the repository


@pytest.mark.skipif(
    not MODEL.exists() or os.environ.get("MONOLOGOS_SKIP_TAGGER") == "1", reason="no v12 tagger on disk"
)
def test_strict_surface_predict_path():
    """The same cases through `pipeline predict` with the v12 tagger on CPU (the submission path, its format check
    included): the identity decisions do not depend on the scorer."""
    rows = [r for r in ROWS if r["id"] in PREDICT]
    got = run(rows, True, cmd="predict", scorer=f"tagger:{MODEL}")
    assert {r["id"]: sorted(got[r["id"]]) for r in rows} == {r["id"]: r["expected"] for r in rows}


if __name__ == "__main__":
    tree = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else SRC
    got = run(ROWS, (sys.argv[1] if len(sys.argv) > 1 else "on") == "on", tree)
    bad = 0
    for r in ROWS:
        ok = sorted(got.get(r["id"], [])) == r["expected"]
        bad += not ok
        print(f"{'ok ' if ok else 'BAD'}\t{r['id']}\texpected={r['expected']}\tgot={sorted(got.get(r['id'], []))}")
    print(f"{len(ROWS) - bad}/{len(ROWS)} right")
