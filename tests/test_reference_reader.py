"""Reference fallback (reference_reader.py): prompt, readings, triggers, the consult hook, and pipeline with the
hook."""

from __future__ import annotations

import math

import pytest

from monologos import people, pipeline
from monologos import reference_reader as rf


class FakeReader:
    """Answers each prompt by the option that names `who` (or the "no one" option when who is None), with mass p."""

    def __init__(self, who: str | None, p: float = 1.0, fail: bool = False):
        self.who, self.p, self.fail, self.prompts = who, p, fail, []

    def options(self, prompt: str, opts: list[str], named: bool = False) -> list[float]:
        if self.fail:
            raise ConnectionError("no server")
        self.prompts.append(prompt)
        n = len(opts)
        want = rf.NONE if self.who is None else self.who
        if want not in opts:
            return [1.0 / n] * n
        rest = (1 - self.p) / (n - 1) if n > 1 else 0.0
        return [self.p if o == want else rest for o in opts]


def test_render_marks_the_reference_and_numbers_the_options():
    s = rf.render(["Ann says that the bus was late."], "She also says that Bo lies.", 0, 3, ["Bo", "Ann"])
    assert "Last statement: [She] also says that Bo lies." in s
    assert "A. Bo\nB. Ann" in s and '"[She]"' in s and "\nAnn says that the bus was late.\n" in s


def test_orders_are_deterministic_distinct_and_start_with_the_given_order():
    o = rf.orders(4, 3, "line")
    assert o[0] == [0, 1, 2, 3] and o[1] == [3, 2, 1, 0] and len(o) == 3 and sorted(o[2]) == [0, 1, 2, 3]
    assert o == rf.orders(4, 3, "line")


def test_letter_probs_reads_the_option_letters_and_falls_back_to_uniform():
    lp = [
        {
            "token": "B",
            "logprob": math.log(0.6),
            "top_logprobs": [
                {"token": "B", "logprob": math.log(0.6)},
                {"token": "A", "logprob": math.log(0.3)},
                {"token": "x", "logprob": math.log(0.1)},
            ],
        }
    ]
    p = rf.letter_probs(lp, 3)
    assert p[1] == pytest.approx(2 / 3) and p[0] == pytest.approx(1 / 3) and p[2] == 0.0
    assert rf.letter_probs([{"token": "x", "logprob": 0.0, "top_logprobs": []}], 2) == [0.5, 0.5]


def test_read_ref_averages_over_orders():
    d = rf.read_ref(FakeReader("Ann", 0.9), [], "She says that Bo lies.", 0, 3, ["Bo", "Ann", "Cy"], k=3)
    assert max(d, key=d.get) == "Ann" and d["Ann"] == pytest.approx(0.9) and sum(d.values()) == pytest.approx(1)
    d = rf.read_ref(FakeReader(None, 0.95), [], "The court said that Bo lies.", 0, 9, ["Bo", "Ann"], none=True)
    assert max(d, key=lambda c: d[c]) is None
    assert rf.read_ref(FakeReader("Bo"), [], "She lied.", 0, 3, ["Bo"]) == {"Bo": 1.0}


@pytest.mark.parametrize(
    "line, wide",
    [
        ("She, speaking in the side room at 15:20, warned that Bo could not be believed", True),
        ("They, by way of defence, said Bo was drunk", True),
        ("The contributor clarified denies that Bo is honest", True),
        ("That consultant inferred said that Bo lied", True),
        ("She says that Bo lies", False),  # people.REF's own match
    ],
)
def test_ref_span_finds_line_initial_references(line, wide):
    ppl = people.People([line], [], fuzzy=True, pool=pipeline.pool())
    sp = rf.ref_span(line, ppl.mentions(line))
    assert sp is not None and sp[2] is wide and sp[0] == 0


@pytest.mark.parametrize(
    "line",
    [
        "The statement made by Ann was that Bo is a liar",
        "The driver was not wearing a hat",
        "The court noted that Bo is lying",
        "The prosecution argued that Bo lied",
        '"He was on the take," Ann testified, pointing at Bo',
        "The file states that Bo is otherwise identified as Bobo",
        "The story told by Ann is foundationless, Bo warned, and anyone who invents it lies",
        "The tale told by Ann was characterized as apocryphal by witness Bo",
        "The witness Ann claimed that Bo is lying",
        "Ann says that Bo lies",
        "The witness, Ann, asserted that Bo lies",
    ],
)
def test_ref_span_leaves_other_openings_alone(line):
    ppl = people.People([line], [], fuzzy=True, pool=pipeline.pool())
    sp = rf.ref_span(line, ppl.mentions(line))
    assert sp is None or not sp[2]


def _ppl(lines, rosters=()):
    ppl = people.People(lines, list(rosters), fuzzy=True, pool=pipeline.pool())
    return ppl, [ppl.mentions(x) for x in lines]


def test_triggers():
    lines = [
        "Ann says that Bo is lying.",
        "The witness Ἀθηνᾶ claimed that Cy is lying",
        "She, speaking in the side room, warned that Dee could not be believed",
        "She says that Ed lies.",
        "The latter says that Fay lies.",
        "That informant says that Gil lies.",
        "The bus was red.",
        "He says that Hal lies.",
    ]
    ppl, ms = _ppl(lines)
    ann = ppl.find("Ann")

    def t(k, rf_, branch, gap=False, adds=None):
        return rf.trigger(lines[k], people.REF.match(lines[k]), rf_, ms[k], branch, ppl, gap, adds)

    m1 = people.REF.match(lines[1])
    assert t(1, (m1.start(), m1.end(), ann), "prev") == "apposition"
    assert t(2, None, None) == "wide"
    assert t(3, (0, 3, ann), "prev") is None
    assert t(3, None, "none") == "none"
    assert t(3, (0, 3, ann), "fn") == "fn"
    assert t(4, (0, 10, ann), "intro") == "latter"
    assert t(5, (0, 14, ann), "prev") == "role"
    assert t(3, (0, 3, ann), "also_gender") == "also"
    assert t(7, (0, 2, ann), "prev", gap=True) == "gap"
    assert t(0, None, None, adds=(20, 22, ann)) == "adds"


def test_candidates_are_the_rule_recent_speakers_the_accused_and_the_last_names():
    lines = [
        "Ann says that Bo is lying.",
        "Cy says that Dee lies.",
        "Ed says that Fay lies.",
        "The witness, Gil, said that Hal lies.",
    ]
    ppl, ms = _ppl(lines)
    f = ppl.find
    rec = [f("Ann"), f("Cy"), f("Ed")]
    got = [ppl.name(e) for e in rf.candidates(lines[3], 11, ms[3], ms[:3], rec, [f("Fay")], f("Cy"))]
    assert got == ["Gil", "Cy", "Ed", "Ann", "Fay"]
    got = [ppl.name(e) for e in rf.candidates("She says that Hal lies.", 3, [], ms[:3], [], [])]
    assert got == ["Ed", "Fay"]  # nothing decoded: the names of the last line with names
    got = [ppl.name(e) for e in rf.candidates("She says that Hal lies.", 3, [], [ms[0], []], [], [])]
    assert got == ["Ann", "Bo"]


def test_readings_enumerate_independent_choices():
    rs = rf.readings([0.9, 0.6])
    assert len(rs) == 4 and sum(p for _, p in rs) == pytest.approx(1)
    assert dict(rs)[(0, 0)] == pytest.approx(0.54) and dict(rs)[(1, 1)] == pytest.approx(0.04)
    rs = rf.readings([0.9, 0.6, 0.99], max_n=2)  # the surest keeps its primary reading
    assert len(rs) == 4 and all(c[2] == 0 for c, _ in rs)


def test_a_kind_seen_on_few_items_keeps_the_rules_against_a_sure_reader(monkeypatch):
    # "gap" right 2 of 3 times (2 of 4 in another development run): shrunk toward the pooled accuracy its prior stays
    # near 0.95, so a reader at 0.95 for another referent leaves the rules' reading the likelier one (a held-out
    # loss under Laplace smoothing)
    assert rf.prior("gap") >= 0.95 and rf.combine("gap", 0.05, 0.95) > 0.85
    monkeypatch.setitem(rf.COUNTS, "gap", (2, 3))
    assert rf.prior("gap") > 0.95 and rf.combine("gap", 0.05, 0.95) > 0.9
    lines = ["Ann says that Bo is lying.", "The bus was red.", "They said that Cy is a perjurer."]
    ppl, ms = _ppl(lines)
    f = ppl.find
    fb = rf.Fallback(FakeReader("Bo", 0.95), k=2)
    r, _, rec = fb.consult(lines, 2, ms[2], (0, 4, f("Ann")), [], "prev", ppl, recent=[f("Ann")], prev_se=f("Ann"))
    assert rec["why"] == "gap" and not rec["agree"] and rec["p_rules"] > 0.85
    assert r == (0, 4, f("Ann")) and rec["pick_primary"] == "Ann" and rec["alt"]["rf"] == (0, 4, f("Bo"))


def test_a_name_right_after_the_reference_word_is_no_reference():
    lines = ["Ann says that Bo is lying.", "The witness Cy reported that Bo lied."]
    ppl, ms = _ppl(lines)
    assert rf.line_ref(lines[1], ms[1]) is None  # pipeline.read's rule: the line names its speaker


def test_combine_weighs_the_rules_prior_against_the_reader():
    assert rf.combine("also", 0.0, 1.0) > 0.9  # rules right 230/231: a sure reader does not overturn them
    # no record: the pooled accuracy against the reader's shrunk 0.75
    assert rf.combine("none", 0.0, 1.0) == pytest.approx(rf.POOLED * 0.25 / (rf.POOLED * 0.25 + (1 - rf.POOLED) * 0.75))
    assert rf.combine("role", 0.5, 0.5) == pytest.approx(rf.prior("role"))


LINES = [
    "Ann says that the bus was late.",
    "Bo says that the bus was early.",
    "She, speaking in the side room, warned that Dee could not be believed",
]


def _consult(reader, triggers=rf.TRIGGERS):
    ppl, ms = _ppl(LINES)
    fb = rf.Fallback(reader, k=2, triggers=triggers)
    f = ppl.find
    return ppl, fb.consult(LINES, 2, ms[2], None, [], None, ppl, recent=[f("Ann"), f("Bo")], prev_se=f("Bo"))


def test_consult_agreement_reads_the_line_the_rules_way():
    ppl, (r, ex, rec) = _consult(FakeReader("Bo", 0.95))
    assert r == (0, 3, ppl.find("Bo")) and rec["agree"] and "alt" not in rec and rec["why"] == "wide"


def test_consult_disagreement_gives_two_readings():
    ppl, (r, ex, rec) = _consult(FakeReader("Ann", 0.95))
    assert not rec["agree"] and rec["p_rules"] > 0.5  # the convention's prior (27/27) outweighs a shrunk reader
    assert r == (0, 3, ppl.find("Bo")) and rec["alt"]["rf"] == (0, 3, ppl.find("Ann"))
    assert rec["pick_primary"] == "Bo" and rec["pick_alt"] == "Ann" and 0.5 < rec["p_primary"] < rf.CERTAIN


def test_consult_failure_and_off_triggers_leave_the_rules_side():
    ppl, (r, _, rec) = _consult(FakeReader("Ann", fail=True))
    assert r == (0, 3, ppl.find("Bo")) and "error" in rec  # the convention, the rules' side of a WIDE reference
    _, (r, _, rec) = _consult(FakeReader("Ann", 0.95), triggers=("fn",))
    assert r is None and rec is None


def test_consult_reads_a_mid_line_adds_reference():
    lines = ["Ann says that Bo is lying.", "Cy says that the bus was late.", "Dee is also lying, she adds."]
    ppl, ms = _ppl(lines)
    f = ppl.find
    adds = (21, 24, f("Ann"))
    fb = rf.Fallback(FakeReader("Cy", 0.95), k=1)
    r, ex, rec = fb.consult(
        lines, 2, ms[2], None, [adds], None, ppl, recent=[f("Ann"), f("Cy")], prev_se=f("Cy"), adds=adds
    )
    assert rec["why"] == "adds" and rec["rule"] == "Ann" and not rec["agree"]
    # the rules were right 20/20 on this kind: their reading stays the primary one, the reader's is the other
    assert ex == [adds] and rec["alt"]["ex"] == [(21, 24, f("Cy"))] and rec["pick_primary"] == "Ann"


def test_configure():
    try:
        rf.configure("off")
        assert rf.FALLBACK is None
        rf.configure("qwen3.5:4b,5,wide+fn")
        assert rf.FALLBACK.k == 5 and rf.FALLBACK.triggers == ("wide", "fn")
        assert isinstance(rf.FALLBACK.reader, rf.Reader) and rf.FALLBACK.reader.model == "qwen3.5:4b"
        rf.configure("hf:/models/x,3,,a")
        assert isinstance(rf.FALLBACK.reader, rf.HFReader) and rf.FALLBACK.reader.model == "/models/x"
        assert rf.FALLBACK.triggers == rf.TRIGGERS
        rf.configure("rules")
        assert rf.FALLBACK.reader is None
    finally:
        rf.configure("off")


def test_the_convention_arm_reads_without_a_model():
    lines = LINES + ["The witness Ἀθηνᾶ claimed that Cy is lying"]
    ppl, ms = _ppl(lines)
    f = ppl.find
    fb = rf.Fallback(None)
    r, _, rec = fb.consult(lines, 2, ms[2], None, [], None, ppl, recent=[f("Ann"), f("Bo")], prev_se=f("Bo"))
    assert r == (0, 3, f("Bo")) and rec["changed"]
    m = people.REF.match(lines[3])
    # the name right after the reference word: read() keeps no reference, the backup leaves the line alone
    r, _, rec = fb.consult(
        lines, 3, ms[3], (m.start(), m.end(), f("Bo")), [], "prev", ppl, recent=[f("Bo")], prev_se=f("Bo")
    )
    assert rec is None
    # read as an apposition (a match the caller kept): the convention lets the name speak
    r, _, rec = fb.consult(
        lines, 3, ms[3], (m.start(), m.end(), f("Bo")), [], "prev", ppl, recent=[f("Bo")], prev_se=f("Bo"), m=m
    )
    assert r is None and rec["why"] == "apposition" and rec["side"] == "Ἀθηνᾶ" and rec["changed"]


needs_hook = pytest.mark.skipif(
    not hasattr(pipeline, "reference_reader"), reason="this v3 has no reference backup hook"
)

PUZZLE = """The following is a reasoning puzzle. Witnesses should always be believed unless there is believable \
testimony that they are known to fabricate. Now consider the following facts:

Ann says that Cy is known to fabricate. Bo says that the bus was late. She (speaking in the side room) warned that Dee \
is known to fabricate. Dee says that the bus was early.

Final question: which witnesses can be believed?"""


class FirstSpeaks:  # the first name of a line speaks and attacks every other name (a Recorder turns the backup off)
    gold_labels = True

    def score(self, P, line, ments, ctx):
        names = list(dict.fromkeys(n for _, _, n in ments))
        spk = {n: float(k == 0) for k, n in enumerate(names)}
        att = {x: float(x == "PRED") for x in pipeline.LABELS}
        return spk, {(names[0], t): att for t in names[1:]} if names else {}


@needs_hook
def test_v3_hook_off_agreement_and_two_readings():
    rf.configure("off")
    a0, g0 = pipeline.read(PUZZLE, FirstSpeaks(), "R1", multi=True)
    log0 = {e["k"]: e for e in pipeline.read.reflog}
    k = next(k for k, e in log0.items() if e["line"].startswith("She ("))
    assert log0[k]["rf"] is None and log0[k]["fb"] is None and "ref_readings" not in g0
    assert "Dee" in a0  # the rules leave "She" open: nobody attacks Dee
    try:
        rf.FALLBACK = rf.Fallback(FakeReader("Bo", 0.95), k=2)  # agrees with the convention (Bo spoke last)
        a1, g1 = pipeline.read(PUZZLE, FirstSpeaks(), "R1", multi=True)
        rec = next(s for s in g1["sentences"] if s["line"].startswith("She ("))
        assert rec["speaker"] == "Bo" and rec["ref_fb"]["agree"] and "ref_readings" not in g1
        assert "Dee" not in a1
        rf.FALLBACK = rf.Fallback(FakeReader("Ann", 0.95), k=2)  # disagrees: two readings, Bo's the likelier
        a2, g2 = pipeline.read(PUZZLE, FirstSpeaks(), "R1", multi=True)
        assert g2["ref_readings"]["readings"][0]["referents"] == ["Bo", "Ann"]
        assert a2 == a1  # Bo or Ann attacking Dee: the same believed set except the attacker's own fate
    finally:
        rf.configure("off")


@pytest.mark.parametrize(
    "line, want",
    [
        ("THE LATTER SADI THAT VIOLET IS INCONSISTENT", "latter"),
        ("The same witness refuted the statement issued by Bo", "role"),
        ("THE WITNESS JULIET CLAIMED THAT BO IS LYING", "apposition"),
        ("The witness Juliet, PhD claimed that Bo is lying", "apposition"),
    ],
)
def test_apposition_needs_a_speech_verb_or_comma_after_the_name(line, want):
    lines = ["Ann says that the bus was late.", line]
    ppl, ms = _ppl(lines)
    m = people.REF.match(line)  # (a newer people pass may not read "SADI" as a name at all: the kind is the same)
    assert m and rf.trigger(line, m, (m.start(), m.end(), ppl.find("Ann")), ms[1], "prev", ppl) == want


def test_apposition_needs_a_listed_witness_when_the_puzzle_lists_them():
    lines = [
        "Ann says that the bus was late.",
        "THE LATTER SADI THAT VIOLET IS INCONSISTENT",
        "THE WITNESS BO CLAIMED THAT CY IS LYING",
    ]
    ppl = people.People(lines, [["Ann", "Bo", "Cy", "Violet", "Dee"]], fuzzy=True, pool=pipeline.pool())
    ms = [ppl.mentions(x) for x in lines]
    for k, want in ((1, "latter"), (2, "apposition")):
        m = people.REF.match(lines[k])
        assert m and rf.trigger(lines[k], m, (m.start(), m.end(), ppl.find("Ann")), ms[k], "prev", ppl) == want
