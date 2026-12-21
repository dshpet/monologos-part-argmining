"""PART_HEARSAY guard: every report verb of the named-reporter guard also marks an unnamed reporter ("her colleague
testified that B is P"); an evidential base is no reporter ("according to my own observations, B is P"); a reporter
coordinated with the speaker is a co-speaker ("A together with her colleague said that B is P"); and the attack goes
only when every mention of B that P follows is reported ("her colleague said that B is P, and I agree that B is P").
The inputs are checked through hearsay_guard and through read(), with a scorer that gives no attacks (the parser's
rules supply them) and with one that reads every pair of the line's first name as PRED (a tagger that reads the rule
phrase). When unsure the guard keeps the attack."""

import re

import pytest

from monologos import pipeline  # noqa: E402

P = "a liar"
BASE = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are a liar. Now consider the\nfollowing facts:\n\n"
)
END = (
    '\n\nFinal question: which witnesses can be believed?\nEnd your answer with: "Answer: list of names that can be '
    "believed\".\nE.g. Answer: ['Alice', 'Bob']"
)


class RuleOnly:
    """No attacks from the scorer: the first name speaks, every pair NONE; the rules supply the attacks."""

    def score(self, P, text, ms, ctx):
        ns = list(dict.fromkeys(n for _, _, n in ms))
        return (
            {n: float(i == 0) for i, n in enumerate(ns)},
            {(s, t): {x: float(x == "NONE") for x in pipeline.LABELS} for s in ns for t in ns},
        )


class AttackAll(RuleOnly):
    """The first name speaks and attacks every other name of the line (PRED)."""

    def score(self, P, text, ms, ctx):
        ns = list(dict.fromkeys(n for _, _, n in ms))
        return (
            {n: float(i == 0) for i, n in enumerate(ns)},
            {
                (s, t): {x: float(x == ("PRED" if s == ns[0] and t != s else "NONE")) for x in pipeline.LABELS}
                for s in ns
                for t in ns
            },
        )


def read(line, monkeypatch, on=True, scorer=RuleOnly):
    monkeypatch.setattr(pipeline, "HEARSAY_UNNAMED", on)
    prompt = BASE + "\n".join([line, "Witness Bob says that the bus was red"]) + END
    ans, _ = pipeline.read(prompt, scorer(), "LIT", multi=True, identity_on=False)
    return sorted(ans)


def guard(text, monkeypatch, on=True, p=P):
    monkeypatch.setattr(pipeline, "HEARSAY_UNNAMED", on)
    pms = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\b(?:Alice|Bob|Carol)\b", text)]
    pair = {("Alice", "Bob"): {x: float(x == "PRED") for x in pipeline.LABELS}}
    d = pipeline.hearsay_guard(text, pms, pair, "Alice", {"PRED"}, 0.5, p)[("Alice", "Bob")]
    return max(d, key=d.__getitem__)


# Report verbs of the named guard, shared with the unnamed one
UNNAMED_REPORTER = "Witness Alice says that her colleague testified that Bob is a liar"
VERBS_5 = [
    UNNAMED_REPORTER,
    "Witness Alice says that her colleague declared that Bob is a liar",
    "Witness Alice says that a friend asserted that Bob is a liar",
    "Witness Alice says that her boss explained to her that Bob is a liar",
    "Witness Alice says that his neighbour has testified that Bob is a liar",
    "Witness Alice says that a coworker informed her that Bob is a liar",
    "Witness Alice says that their roommate admitted that Bob is a liar",
    "Witness Alice says that an old friend wrote that Bob is a liar",
    "Witness Alice says that her colleague noted that Bob is a liar",
    "Witness Alice says that her colleagues say that Bob is a liar",
    "Witness Alice says that a neighbour assured her that Bob is a liar",
    "Alice testified that her sister remarked that Bob is a liar",
]

# Direct assertions the guard must not take away
DIRECT_ASSERTIONS = [
    "Witness Alice says that, according to my own observations, Bob is a liar",
    "Witness Alice together with her colleague said that Bob is a liar",
    "Witness Alice says that her colleague said that Bob is a liar, and I agree that Bob is a liar",
]
EVIDENTIAL = [
    "Witness Alice says that, according to the evidence, Bob is a liar",
    "Witness Alice says that, according to her records, Bob is a liar",
    "Witness Alice says that, according to my notes, Bob is a liar",
    "Witness Alice says that, according to her own experience, Bob is a liar",
    "Witness Alice says that the evidence states that Bob is a liar",
    "Witness Alice says that her own observations show that Bob is a liar",
    "Alice's notes say that Bob is a liar",
]
JOINT = [
    "Witness Alice along with a friend testified that Bob is a liar",
    "Witness Alice with her brother stated that Bob is a liar",
    "Witness Alice alongside her colleague says that Bob is a liar",
    "Witness Alice and her colleague said that Bob is a liar",
    "Witness Alice as well as her neighbour claims that Bob is a liar",
]
ENDORSED_LATER = [
    "Witness Alice says that a friend told her that Bob is a liar; she herself says Bob is a liar too",
    "Witness Alice says that her colleague told her that Bob is a liar, and indeed Bob is a liar",
    "Witness Alice says that her colleague said that Bob is a liar, and I agree that Bob is a big liar",
]
STILL_HEARSAY = [  # reports by someone other than the speaker: no attack under LIT
    "Witness Alice says that, according to my brother, Bob is a liar",
    "Witness Alice says that her colleague said that Bob is a liar",
    "Witness Alice says that her colleague told her that Bob is a liar, but Bob denies it",
    "Witness Alice says that her friend's colleague stated that Bob is a liar",
]


@pytest.mark.parametrize("text", VERBS_5)
def test_5_every_report_verb_marks_an_unnamed_reporter(text, monkeypatch):
    assert guard(text, monkeypatch) == "OTHER"


@pytest.mark.parametrize("scorer", [RuleOnly, AttackAll])
def test_5_codex_input_through_read(scorer, monkeypatch):
    assert read(UNNAMED_REPORTER, monkeypatch, scorer=scorer) == ["Alice", "Bob"]
    assert read(UNNAMED_REPORTER, monkeypatch, on=False, scorer=scorer) == ["Alice"]  # off: the old reading


def test_5_named_verb_list_is_unchanged():
    """HEARSAY_VERB (named reporters, switch off too) is built from the shared list without changing its pattern."""
    old = (
        r"\s*,?\s*(?:(?:has|had|have)\s+)?(?:said|says|say|told|tells|stated|states|remarked|remarks|claimed|claims|"
        r"asserted|asserts|reported|reports|mentioned|mentions|declared|declares|insisted|insists|swore|swears|"
        r"testified|testifies|confided|confides|whispered|whispers|wrote|writes|alleged|alleges|maintained|"
        r"maintains|explained|explains|noted|notes|added|adds|recounted|recounts|admitted|admits)\b"
        r"(?!\s+(?:that\s+)?(?:he|she|they)\b)"
    )
    assert pipeline.HEARSAY_VERB.pattern == old


@pytest.mark.parametrize("verb", ["told", "tells", "informed", "informs", "assured"])
def test_5_object_verbs_need_their_hearer(verb, monkeypatch):
    assert guard(f"Witness Alice says that her colleague {verb} her that Bob is a liar", monkeypatch) == "OTHER"
    assert guard(f"Witness Alice says that her colleague {verb} that Bob is a liar", monkeypatch) == "PRED"


@pytest.mark.parametrize("text", DIRECT_ASSERTIONS)
def test_6_codex_inputs_stay_attacks(text, monkeypatch):
    """With the rules alone none of these lines is read as an attack (read gives ["Alice", "Bob"] with the switch on
    or off); a scorer's attack now survives the guard, as with the switch off."""
    assert guard(text, monkeypatch) == "PRED"
    assert read(text, monkeypatch, scorer=AttackAll) == read(text, monkeypatch, on=False, scorer=AttackAll) == ["Alice"]


@pytest.mark.parametrize("text", EVIDENTIAL)
def test_6_an_evidential_base_is_no_reporter(text, monkeypatch):
    assert guard(text, monkeypatch) == "PRED"


@pytest.mark.parametrize("text", JOINT)
def test_6_a_joint_subject_with_the_speaker_asserts(text, monkeypatch):
    assert guard(text, monkeypatch) == "PRED"


@pytest.mark.parametrize("text", ENDORSED_LATER)
def test_6_an_own_assertion_after_the_report_keeps_the_attack(text, monkeypatch):
    assert guard(text, monkeypatch) == "PRED"


@pytest.mark.parametrize("text", STILL_HEARSAY)
def test_6_reports_by_others_still_go(text, monkeypatch):
    assert guard(text, monkeypatch) == "OTHER"


def test_6_unsure_coordination_keeps_the_attack(monkeypatch):
    """ ", and her boss said" may coordinate a second reporter or the speaker's co-speaker: unsure, so an attack."""
    text = "Witness Alice says that her colleague said that Bob is a liar, and her boss said that Bob is a liar"
    assert guard(text, monkeypatch) == "PRED"


@pytest.mark.parametrize("text", STILL_HEARSAY)
def test_hearsay_through_read(text, monkeypatch):
    assert read(text, monkeypatch, scorer=AttackAll) == ["Alice", "Bob"]


def test_6_without_the_rule_phrase_the_first_mention_decides(monkeypatch):
    """No P (the old call): the first mention after the speaker decides, as in the earlier guard."""
    assert guard(DIRECT_ASSERTIONS[2], monkeypatch, p="") == "OTHER"
    assert guard(STILL_HEARSAY[1], monkeypatch, p="") == "OTHER"


@pytest.mark.parametrize("text", VERBS_5 + DIRECT_ASSERTIONS + EVIDENTIAL + JOINT + ENDORSED_LATER + STILL_HEARSAY)
def test_off_is_the_id5b_guard(text, monkeypatch):
    """Switch off: unnamed reporters are never caught; every line here stays an attack."""
    assert guard(text, monkeypatch, on=False) == "PRED"


def test_named_reporter_with_a_later_own_assertion(monkeypatch):
    text = "Witness Alice says that Carol said that Bob is a liar, and I agree that Bob is a liar"
    assert guard(text, monkeypatch, on=False) == "OTHER"  # off: the old guard
    assert guard(text, monkeypatch) == "PRED"
    assert guard("Witness Alice says that Carol said that Bob is a liar", monkeypatch) == "OTHER"


@pytest.mark.parametrize(
    "p,text,want",
    [
        ("a liar", "Bob is a liar", True),
        ("a liar", "Bob is lying", False),
        ("a pathological liar", "Bob lies", False),
        ("lies constantly", "Bob lied constantly", True),
        ("a liar", "Bob denies it", False),
        ("", "Bob is a liar", False),
        ("a liar", "Bob. Carol is a liar", False),
    ],
)
def test_asserts_p(p, text, want):
    pms = [(m.start(), m.end(), m.group()) for m in re.finditer(r"\b(?:Bob|Carol)\b", text)]
    assert pipeline.asserts_p(text, pms, 3, p) is want


def test_guard_stays_fast_on_long_lines(monkeypatch):
    import time

    text = "Witness Alice says that " + "her very old former colleague told her that " * 40 + "Bob is a liar"
    t = time.perf_counter()
    guard(text, monkeypatch)
    assert time.perf_counter() - t < 1.0
