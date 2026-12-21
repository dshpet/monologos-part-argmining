"""Parser fixes for wrapped lines, rosters, alias lines and speaker slots, one small test per bug. Gold lines are our own
probe lines and their source rows. Run from the repository root."""

import pytest

from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
    rules_reader,  # noqa: E402
)


def _ppl(lines, rosters):
    return people.People(lines, rosters, frozenset(), fuzzy=True, pool=pipeline.pool())


def _speaker(ln, roster):
    """guess_speaker on one line of a puzzle whose roster names the people."""
    ppl = _ppl([ln], [roster])
    ms = ppl.mentions(ln)
    g = pipeline.guess_speaker(ln, ms, ppl, frozenset())
    return ppl.name(g) if g is not None else None


# ---- a speech verb before the list makes the line testimony, not a roster ----


def test_r2p01_declares_list_is_not_a_roster():
    assert pipeline.roster_names("Major declares Déstiny, Detective Nguyen, Løgáñ and Satoshi to be deceitful") is None
    assert pipeline.roster_names("They claimed Mercy Tenley, Amber and Riley are all a inconsistent") is None
    assert (
        pipeline.roster_names("They declare Vivienne, Lieutenant Jámiya, O'Justice and Agent Inez to be a fake") is None
    )


def test_r2p01_real_roster_still_read():
    assert pipeline.roster_names("The witnesses are Amy, Bo and Cy") == ["Amy", "Bo", "Cy"]


# ---- a passive perception line is not an alias line ----


def test_r2p02_passive_perception_line_stays_testimony():
    ln = (
        "It was clearly seen by witness Lieutenant Olivia that the nuances of the social circle were not exactly "
        "known by Taylor in terms of who's who"
    )
    ppl = _ppl([ln], [["Olivia", "Taylor"]])
    assert 0 not in ppl.nick_lines
    ln2 = "McCassie was unarguably identified as a catfish by Abigail during the cross-examination"
    ppl2 = _ppl([ln2], [["McCassie", "Abigail"]])
    assert 0 not in ppl2.nick_lines
    assert _speaker(ln2, ["McCassie", "Abigail"]) == "Abigail"


def test_r2p02_real_alias_line_still_read():
    ln = "Harley goes by Haro"
    ppl = _ppl([ln, "Witness Harley says that Bo is a liar"], [["Harley", "Bo"]])
    assert 0 in ppl.nick_lines


# ---- a lower-case reporting verb after the role word is no name ----


def test_r2p03_verb_after_witness_is_no_name():
    rs = people.runs("This witness contended that Greer Rosalie was engaged in a calculated attempt")
    assert all(t != "contended" for _, _, t in rs)
    rs2 = people.runs("witness ashby says that Bo is a liar")
    assert any(t == "ashby" for _, _, t in rs2)


# ---- a shouted or sentence-opening common word (or one slip from one) is no person ----


def test_r2p04_shouted_common_words_are_no_names():
    pool = frozenset(pipeline.pool())
    assert all(
        t != "ROUNDLY"
        for _, _, t in people.runs(
            "THE WITNESS ROUNDLY REJECTED THE PROPOSITION ADVANCED BY SISTER ANWEN, DESCRIBING IT AS UNTRUE",
            frozenset(),
            pool,
        )
    )
    assert all(
        t != "MAED"
        for _, _, t in people.runs(
            "THE POINT ZAFIRA MAED IN COURT WAS THAT ELLA'S STORY HAS NO INTERNAL COHERENCE WHATSOEVER",
            frozenset(),
            pool,
        )
    )
    assert all(
        t != "TLOD"
        for _, _, t in people.runs(
            "BECKHAM KENNEDY TLOD EVERYONE IN COURT THAT QUINN ORION'S TESTIMONY IS RUBBISH", frozenset(), pool
        )
    )
    assert all(t != "SAУS" for _, _, t in people.runs("STORMY SAУS THAT STELLA IS UNTRUSTWORTHY", frozenset(), pool))
    assert any(t == "STORMY" for _, _, t in people.runs("STORMY SAУS THAT STELLA IS UNTRUSTWORTHY", frozenset(), pool))


# ---- an all-caps dictionary first name before a speech verb is a name ----


def test_r2p05_caps_first_name_before_speech_verb():
    assert _speaker("MUHAMMAD SAYS THAT ALIA IS UNRELIABLE", ["Muhammad", "Alia"]) == "Muhammad"


# ---- a fronted topic: the main clause's subject after the comma speaks ----


def test_r2p06_fronted_topic_speaker_is_main_clause_subject():
    ln = "The story Jonathan told about the wire transfers, Kiera declared to be entirely fabricated"
    assert _speaker(ln, ["Jonathan", "Kiera"]) == "Kiera"


# ---- a line opening a new source is not joined to the one before ----


def test_r2p07_source_line_not_joined():
    prompt = (
        "Rule: witnesses are believed unless there is believable testimony that they are liars.\n\n"
        "According to Juniper, Lavinia is not credible\naccoridng to Willow, the bus was full\n\n"
        "Question: can we believe that the bus was full?\n"
    )
    prep = pipeline.prepare(prompt)
    lines = [ln for ln in prep.splitlines() if ln and not ln.startswith(("Rule:", "Question:"))]
    assert any(ln.startswith("According to Juniper") for ln in lines)
    assert any("Willow" in ln for ln in lines)
    assert not any("credible accoridng" in ln or "credible according" in ln for ln in lines)


# ---- a second source frame after a plain comma starts a new testimony ----


def test_r2p08_second_source_frame_splits():
    parts = rules_reader.split_testimony(
        "At the 14 March preliminary hearing, Kaylin stated that Captain Kiera's account could not be counted on "
        "witness O'Jorja observed, \"D'Maelynn is hardly dependable as a source of facts.\""
    )
    assert len(parts) == 2 and parts[1].lower().startswith("witness o'jorja")
    parts2 = rules_reader.split_testimony(
        "According to Juniper, Lavinia is not credible according to Willow, the bus was full"
    )
    assert len(parts2) == 2 and "Willow" in parts2[1]
    parts3 = rules_reader.split_testimony(
        "In the oppinion of Zane, Alivia was engaging in a dangerous dance of knavery with the jury in their private "
        "discussion, witness Alayna scoffed at the notion that witness Etta could truly be seen as a compurgator"
    )
    assert len(parts3) == 2 and "Alayna" in parts3[1]


# The split after a plain comma needs a completed clause before the second source, not six words plus a cue.


def test_f1_embedded_report_is_not_split():
    parts = rules_reader.split_testimony("Witness Amy says that the unreliable witness Bo claimed that Cy lied")
    assert len(parts) == 1 and "Bo claimed" in parts[0]


def test_f1_trailing_attribution_is_not_split():
    parts = rules_reader.split_testimony("Witness Amy says that Bo is unreliable according to Cy, who saw him lie")
    assert len(parts) == 1 and "according to Cy" in parts[0]


# The new-source rule respects open quotes and incomplete copular clauses.


def test_f2_prepare_joins_inside_open_quote():
    prep = pipeline.prepare('Witness Amy says, "\nAccording to Bo, Cy is unreliable."\n')
    lines = [ln for ln in prep.splitlines() if ln]
    assert len(lines) == 1 and "According to Bo" in lines[0]


def test_f2_prepare_joins_incomplete_copular_clause():
    prep = pipeline.prepare("Witness Amy says that Bo is\naccording to Cy, unreliable\n")
    lines = [ln for ln in prep.splitlines() if ln]
    assert len(lines) == 1 and "according to Cy" in lines[0]


# A name in a fronted source frame is kept ("ACCORDING TO KANT,").


def test_f3_fronted_source_frame_keeps_the_name():
    ln = "ACCORDING TO KANT, ALIA IS UNRELIABLE"
    rs = people.runs(ln, frozenset(), frozenset(pipeline.pool()))
    assert any(t == "KANT" for _, _, t in rs)
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    ms = ppl.mentions(ln)
    g = pipeline.guess_speaker(ln, ms, ppl, frozenset())
    assert (ppl.name(g) if g is not None else None) == "Kant"


# An alias whose relative clause sits in an aside is not rejected.


def test_f4_alias_with_relative_clause_in_aside():
    ln = "Olivia, who grew up in a village that flooded, is also known as Taylor"
    ppl = people.People([ln], [["Olivia", "Taylor"]], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert 0 in ppl.nick_lines
    assert ppl._find(people.core("Taylor")) is ppl._find(people.core("Olivia"))


# An all-caps first name is discovered without a roster (the speech slot matches capitals).


def test_f5_caps_first_name_discovered_without_roster():
    ln = "MUHAMMAD SAYS THAT ALIA IS UNRELIABLE"
    rs = people.runs(ln, frozenset(), frozenset(pipeline.pool()))
    assert any(t == "MUHAMMAD" for _, _, t in rs)
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    ms = ppl.mentions(ln)
    g = pipeline.guess_speaker(ln, ms, ppl, frozenset())
    assert (ppl.name(g) if g is not None else None) == "Muhammad"


# A reporting verb right before the list makes the line testimony ("said they believed A, B and C").


def test_f6_reporting_verb_chain_before_list_is_not_a_roster():
    assert pipeline.roster_names("They said they believed Amy, Bo and Cy to be mistaken") is None
    assert pipeline.roster_names("Major declares Amy, Bo and Cy to be deceitful") is None
    assert pipeline.roster_names("The witnesses are Amy, Bo and Cy") == ["Amy", "Bo", "Cy"]


# The fronted-topic branch is reached on an input the earlier reader misreads.


def test_f7_fronted_topic_long_tail_speaker():
    ln = (
        "The story Jonathan told about the wire transfers, Kiera declared that the whole narrative was a fabrication "
        "concocted for the tabloids and never once verified by anyone at the hearing today"
    )
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    ms = ppl.mentions(ln)
    g = pipeline.guess_speaker(ln, ms, ppl, frozenset())
    assert (ppl.name(g) if g is not None else None) == "Kiera"


# The plain-comma branch is reachable: a new source frame after a plain comma starts a new testimony.


def test_f8_plain_comma_new_source_splits():
    parts = rules_reader.split_testimony("Amy says Bo lied, witness Cy said Dee lied")
    assert len(parts) == 2 and parts[1].lower().startswith("witness cy")


# A modifier before an embedded source ("the retired witness Bo claimed") is no clause end.


def test_g1_modifier_before_embedded_source_does_not_split():
    for mod in ("retired", "only"):
        parts = rules_reader.split_testimony(f"Witness Amy says that the {mod} witness Bo claimed that Cy lied")
        assert len(parts) == 1 and "Bo claimed" in parts[0]


# A trailing attribution keeps its apposition or subordinate clause ("a reliable observer", "as ...").


def test_g2_trailing_attribution_keeps_apposition_or_subordinate():
    for tail in ("a reliable observer", "as he saw him lie"):
        parts = rules_reader.split_testimony(f"Witness Amy says that Bo is unreliable according to Cy, {tail}")
        assert len(parts) == 1 and "according to Cy" in parts[0]


# A comma plus a parenthetical report ("the man, witness Bo said, lied") is no second statement.


def test_g3_parenthetical_report_after_comma_does_not_split():
    parts = rules_reader.split_testimony("Amy says the man, witness Bo said, lied")
    assert len(parts) == 1 and "witness Bo said" in parts[0]


# A line ending on a complementizer joins the next line whatever it starts with.


def test_g4_complementizer_ending_joins_next_source_line():
    for second in ("According to Bo, Cy is unreliable", "As reported by Bo, Cy is unreliable"):
        prep = pipeline.prepare(f"Witness Amy says that\n{second}\n")
        lines = [ln for ln in prep.splitlines() if ln]
        assert len(lines) == 1 and "Bo" in lines[0]


# A name in a passive ("by KANT") or joint ("KANT AND ALIA say") speaker slot is kept in capitals.


def test_g5_passive_and_joint_speaker_names_kept_in_caps():
    ln = "IT WAS SAID BY KANT THAT ALIA IS UNRELIABLE"
    rs = people.runs(ln, frozenset(), frozenset(pipeline.pool()))
    assert any(t == "KANT" for _, _, t in rs)
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    g = pipeline.guess_speaker(ln, ppl.mentions(ln), ppl, frozenset())
    assert (ppl.name(g) if g is not None else None) == "Kant"
    ln2 = "THE WITNESSES KANT AND ALIA SAY THAT BO IS UNRELIABLE"
    rs2 = people.runs(ln2, frozenset(), frozenset(pipeline.pool()))
    assert any(t == "KANT" for _, _, t in rs2) and any(t == "ALIA" for _, _, t in rs2)


# A restrictive relative clause between the names ("Olivia who ... flooded is also known as Taylor").


def test_g6_restrictive_relative_clause_between_names_still_alias():
    ln = "Olivia who grew up in a village that flooded is also known as Taylor"
    ppl = people.People([ln], [["Olivia", "Taylor"]], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert 0 in ppl.nick_lines
    assert ppl._find(people.core("Taylor")) is ppl._find(people.core("Olivia"))


# A focus modifier between the reporting verb and the list ("believed even Amy, Bo and Cy").


def test_g7_focus_modifier_before_list_is_not_a_roster():
    assert pipeline.roster_names("They said they believed even Amy, Bo and Cy to be mistaken") is None
    assert pipeline.roster_names("The witnesses are Amy, Bo and Cy") == ["Amy", "Bo", "Cy"]


# Variants below are built by code, substituting names, predicates and modifiers from our own sets (the probe lines
# and the tests above).

_NAMES = ("Amy", "Bo", "Cy", "Dee", "Jonathan", "Kiera", "Muhammad", "Alia")
_PREDS = ("unreliable", "dishonest", "mistaken", "a liar")
_MODS = ("retired", "only", "very retired")


# The copular-frame templates read through read_rules ("B is P", "being P is Q") under both policies.


def test_p3a_copular_frame_templates_read():
    assert rules_reader.read_rules("Witness A says that B is unreliable", "unreliable", "literal") == (
        "A",
        "attack",
        "B",
        "B is unreliable",
    )
    assert rules_reader.read_rules("Witness A says that being honest is essential", "unreliable", "literal") == (
        "A",
        "statement",
        None,
        "being honest is essential",
    )
    assert rules_reader.read_rules("Witness A says that B is unreliable", "unreliable", "lexicon") == (
        "A",
        "attack",
        "B",
        "B is unreliable",
    )
    for pred in _PREDS:
        r = rules_reader.read_rules(f"Witness A says that B is {pred}", pred if pred != "a liar" else "liar", "literal")
        assert r is not None and r[0] == "A" and r[3] == f"B is {pred}", (pred, r)


# An incomplete noun phrase ("the witness Cy claimed ...", "the very retired ...") is no complete clause.


def test_p3b_incomplete_noun_phrase_does_not_split():
    inputs = [
        "Amy says that Bo is the witness Cy claimed was unreliable",
        "Amy says that the very retired witness Bo claimed that Cy lied",
    ]
    for a, b, c in (("Jonathan", "Kiera", "Alia"), ("Muhammad", "Alia", "Dee")):
        for mod in _MODS:
            inputs.append(f"{a} says that the {mod} witness {b} claimed that {c} was {_PREDS[0]}")
        inputs.append(f"{a} says that {b} is the only witness {c} claimed was {_PREDS[1]}")
    for ln in inputs:
        assert rules_reader.split_testimony(ln) == [ln], ln


# A trailing "according to X" attaches to the clause before it whatever follows X.


def test_p3c_trailing_attribution_attaches_whatever_follows():
    tails = ("a respected observer", "an honest man", "until he speaks", "a careful observer")
    for tail in tails:
        ln = f"Witness Amy says that Bo is unreliable according to Cy, {tail}"
        assert rules_reader.split_testimony(ln) == [ln], ln
    for a, b, c in (("Jonathan", "Kiera", "Dee"), ("Muhammad", "Alia", "Bo")):
        for tail in tails[:2]:
            ln = f"Witness {a} says that {b} is {_PREDS[2]} according to {c}, {tail}"
            assert rules_reader.split_testimony(ln) == [ln], ln


# Bare joint speakers keep every conjunct in the speaker slot; the first conjunct speaks.


def test_p3d_bare_joint_speakers_keep_every_conjunct():
    for a, b, c in (("KANT", "ALIA", "BO"), ("MUHAMMAD", "JONATHAN", "KIERA")):
        ln = f"{a} AND {b} SAY THAT {c} IS UNRELIABLE"
        ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
        ms = ppl.mentions(ln)
        names = {ppl.name(e) for _, _, e in ms}
        assert {a.capitalize(), b.capitalize()} <= names, (ln, names)
        g = pipeline.guess_speaker(ln, ms, ppl, frozenset())
        assert (ppl.name(g) if g is not None else None) == a.capitalize(), (ln, g)


# The comma split does not depend on the first predicate's morphology.


def test_p3e_comma_split_independent_of_predicate_morphology():
    for pred in _PREDS:
        ln = f"Amy says Bo is {pred}, witness Cy said Dee lied"
        parts = rules_reader.split_testimony(ln)
        assert len(parts) == 2 and parts[1].lower().startswith("witness cy"), (ln, parts)
    for a, b, c, d in (("Jonathan", "Kiera", "Dee", "Alia"), ("Muhammad", "Bo", "Cy", "Amy")):
        ln = f"{a} says {b} was {_PREDS[1]}, witness {c} said {d} was {_PREDS[2]}"
        parts = rules_reader.split_testimony(ln)
        assert len(parts) == 2 and parts[1].lower().startswith(f"witness {c.lower()}"), (ln, parts)


# Any reporting verb before a list with a predicate after it makes the line testimony, not a roster.


def test_p3f_reporting_verb_before_list_with_predicate_is_not_a_roster():
    lines = [
        "They believe not only Amy, Bo and Cy to be mistaken",
        "They said they considered Amy, Bo and Cy to be mistaken",
    ]
    for adv in ("not merely", "not just", "even"):
        lines.append(f"They believe {adv} Amy, Bo and Cy to be {_PREDS[2]}")
    for verb in ("considered", "regarded", "deemed"):
        lines.append(f"They said they {verb} Jonathan, Kiera and Dee to be {_PREDS[1]}")
    for ln in lines:
        assert pipeline.roster_names(ln) is None, ln
    assert pipeline.roster_names("The witnesses are Amy, Bo and Cy") == ["Amy", "Bo", "Cy"]
    assert pipeline.roster_names("The following individuals testified: Amy, Bo, Cy") == ["Amy", "Bo", "Cy"]


# Variants below are built by code, substituting names, predicates and modifiers from our own sets (the probe lines
# and the tests above) and the modifier words used in the cases.

_ADJS = ("tall", "extremely old", "old")  # dangling adjectives


# An ordinary adjective after a determiner is a dangling modifier, whatever the word ("the tall").


def test_p4f1_dangling_adjective_does_not_split():
    inputs = [
        "Amy says that Bo is the tall witness Cy claimed was unreliable",
        "It was said by Amy that Bo is the tall witness Cy claimed was unreliable",
    ]
    for a, b, c in (("Jonathan", "Kiera", "Alia"), ("Muhammad", "Dee", "Bo")):
        for mod in _ADJS[1:]:
            inputs.append(f"{a} says that {b} is the {mod} witness {c} claimed was {_PREDS[0]}")
    for ln in inputs:
        assert rules_reader.split_testimony(ln) == [ln], ln


# An auxiliary inside a relative clause in an apposition is no independent clause ("a man who is respected").


def test_p4f2_relative_clause_in_apposition_does_not_split():
    inputs = [
        "Witness Amy says that Bo is unreliable according to Cy, a man who is respected",
        "Witness Amy says that Bo is unreliable according to Cy, the man Bo said was honest",
    ]
    for a, b, c in (("Jonathan", "Kiera", "Dee"), ("Muhammad", "Alia", "Bo")):
        inputs.append(f"Witness {a} says that {b} is {_PREDS[2]} according to {c}, a man who is respected")
        inputs.append(f"Witness {a} says that {b} is {_PREDS[1]} according to {c}, the man {b} said was honest")
    for ln in inputs:
        assert rules_reader.split_testimony(ln) == [ln], ln


# Comma-separated joint speakers keep every conjunct ("KANT, ALIA AND MUHAMMAD SAY ...").


def test_p4f3_comma_separated_joint_speakers_keep_every_conjunct():
    for a, b, c, d in (("KANT", "ALIA", "MUHAMMAD", "BO"), ("JONATHAN", "KIERA", "DEE", "ALIA")):
        ln = f"{a}, {b} AND {c} SAY THAT {d} IS UNRELIABLE"
        ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
        ms = ppl.mentions(ln)
        names = {ppl.name(e) for _, _, e in ms}
        assert {a.capitalize(), b.capitalize(), c.capitalize()} <= names, (ln, names)
        g = pipeline.guess_speaker(ln, ms, ppl, frozenset())
        assert (ppl.name(g) if g is not None else None) == a.capitalize(), (ln, g)


# A complete predicate noun ("a student") is no dangling modifier; the comma split fires.


def test_p4f4_predicate_noun_comma_split():
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    for noun in ("student", "parent", "resident", "agent"):
        ln = f"Amy says Bo is a {noun}, witness Cy said Dee lied"
        parts = rules_reader.split_testimony(ln)
        assert len(parts) == 2 and parts[1].lower().startswith("witness cy"), (ln, parts)
    for a, b, c, d in (("Jonathan", "Kiera", "Dee", "Alia"), ("Muhammad", "Bo", "Cy", "Amy")):
        ln = f"{a} says {b} is a student, witness {c} said {d} was {_PREDS[1]}"
        parts = rules_reader.split_testimony(ln)
        assert len(parts) == 2 and parts[1].lower().startswith(f"witness {c.lower()}"), (ln, parts)


# A finite "were" report (or "considered ... to be") is testimony, not a roster.


def test_p4f5_finite_verb_report_is_not_a_roster():
    lines = ["They believe not only Amy, Bo and Cy were mistaken", "They considered Amy, Bo and Cy to be mistaken"]
    for verb in ("believed", "regarded", "deemed"):
        lines.append(f"They {verb} Jonathan, Kiera and Dee were {_PREDS[1]}")
    for ln in lines:
        assert pipeline.roster_names(ln) is None, ln
    assert pipeline.roster_names("The witnesses are Amy, Bo and Cy") == ["Amy", "Bo", "Cy"]
    assert pipeline.roster_names("The following individuals testified: Amy, Bo, Cy") == ["Amy", "Bo", "Cy"]


# An ordinary upper-case single speaker is kept ("KANT SAYS THAT BO IS UNRELIABLE").


def test_p4f6_uppercase_single_speaker_kept():
    for a, b in (("KANT", "BO"), ("KANT", "ALIA")):
        for verb in ("SAYS", "DECLARES"):
            ln = f"{a} {verb} THAT {b} IS UNRELIABLE"
            rs = people.runs(ln, frozenset(), frozenset(pipeline.pool()))
            assert any(t == a for _, _, t in rs), (ln, rs)
            ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
            ms = ppl.mentions(ln)
            g = pipeline.guess_speaker(ln, ms, ppl, frozenset())
            assert (ppl.name(g) if g is not None else None) == a.capitalize(), (ln, g)


# An explicit "known by [people] as [alias]" line is an alias line; passive perception stays rejected.


def test_p4f7_known_by_people_as_alias():
    for ln, n1, n2 in (
        ("Harley is known by everyone as Haro", "Harley", "Haro"),
        ("Harley is known by locals as Haro", "Harley", "Haro"),
    ):
        ppl = people.People([ln], [[n1, n2]], frozenset(), fuzzy=True, pool=pipeline.pool())
        assert 0 in ppl.nick_lines, ln
        assert ppl._find(people.core(n2)) is ppl._find(people.core(n1)), ln
    for who in ("everyone", "locals", "his friends"):
        ln = f"Bo is known by {who} as Cy"
        ppl = people.People([ln], [["Bo", "Cy"]], frozenset(), fuzzy=True, pool=pipeline.pool())
        assert 0 in ppl.nick_lines, ln
        assert ppl._find(people.core("Cy")) is ppl._find(people.core("Bo")), ln
    ln = "It was clearly seen by witness Olivia that the nuances were not exactly known by Taylor"
    ppl = people.People([ln], [["Olivia", "Taylor"]], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert 0 not in ppl.nick_lines


# A line ending on a dangling determiner joins the wrapped next line whatever it opens.


def test_p4f8_wrapped_determiner_joins():
    prep = pipeline.prepare("Witness Amy says that Bo is the\nwitness Cy claimed was unreliable\n")
    lines = [ln for ln in prep.splitlines() if ln]
    assert len(lines) == 1 and "witness Cy" in lines[0], prep
    for a, b, c in (("Jonathan", "Kiera", "Alia"), ("Muhammad", "Dee", "Bo")):
        prep = pipeline.prepare(f"Witness {a} says that {b} is the\nwitness {c} claimed was {_PREDS[0]}\n")
        lines = [ln for ln in prep.splitlines() if ln]
        assert len(lines) == 1 and f"witness {c}" in lines[0], (prep, lines)
    prep = pipeline.prepare("Witness Amy says that Bo is unreliable\nAccording to Cy, Dee lied\n")
    lines = [ln for ln in prep.splitlines() if ln]
    assert len(lines) == 2, prep


# Variants below are built by code, substituting names, predicates and modifiers from our own sets (the probe lines
# and the tests above) and the words used in the cases.

# A predicate noun phrase after a copula ("B is a fake") is a complete complement whatever the
# noun, so the boundary between the two statements is kept ("a fake", "a cheat", "a minor", "a liar too", "a liar
# as well"); the first testimony keeps its attack.


def test_p5f1_predicate_noun_comma_split_keeps_both_testimonies():
    pytest.importorskip("spacy")  # the answers pinned here are read with spaCy's noun tagger
    inputs = [
        "Witness A says that B is a fake, Witness C says that D is a fake",
        "Amy says that Bo is a liar too, witness Cy said Dee lied",
        "Amy says that Bo is a liar as well, witness Cy said Dee lied",
    ]
    for noun in ("fake", "cheat", "minor"):
        inputs.append(f"Witness A says that B is a {noun}, Witness C says that D is a liar")
    for a, b, c, d in (("Jonathan", "Kiera", "Alia", "Dee"), ("Muhammad", "Bo", "Cy", "Amy")):
        for noun in ("fake", "cheat", "minor", "student"):
            inputs.append(f"Witness {a} says that {b} is a {noun}, Witness {c} says that {d} is a liar")
    for ln in inputs:
        parts = rules_reader.split_testimony(ln)
        assert len(parts) == 2, (ln, parts)
    assert rules_reader.read_rules("A says that B is a fake", "a fake", "literal") == (
        "A",
        "attack",
        "B",
        "B is a fake",
    )


# A relative clause in an apposition is recognised by clause structure, not adjacent words ("a man who
# has been respected", "a man who really is respected", "a man that is respected", "and is honest" coordination).


def test_p5f2_relative_clause_in_apposition_does_not_split():
    tails = (
        "a man who has been respected",
        "a man who really is respected",
        "a man that is respected",
        "a man who is respected and is honest",
    )
    inputs = [f"Witness Amy says that Bo is unreliable according to Cy, {t}" for t in tails]
    for a, b, c in (("Jonathan", "Kiera", "Dee"), ("Muhammad", "Alia", "Bo")):
        for t in tails:
            inputs.append(f"Witness {a} says that {b} is {_PREDS[0]} according to {c}, {t}")
        inputs.append(f"Witness {a} says that {b} is {_PREDS[1]} according to {c}, a witness who really is respected")
    for ln in inputs:
        assert rules_reader.split_testimony(ln) == [ln], ln


# A determiner-initial clause after an attribution is an independent clause when the report has its own
# subject after the speech verb ("the witness said Dee was honest"); the gap form stays a relative clause.


def test_p5f3_reported_subject_after_attribution_splits():
    inputs = ["Witness Amy says that Bo is unreliable according to Cy, the witness said Dee was honest"]
    for a, b, c, d in (("Jonathan", "Kiera", "Alia", "Dee"), ("Muhammad", "Bo", "Cy", "Amy")):
        inputs.append(
            f"Witness {a} says that {b} is {_PREDS[0]} according to {c}, the witness said {d} was {_PREDS[1]}"
        )
        inputs.append(
            f"Witness {a} says that {b} is {_PREDS[1]} according to {c}, the witness stated {d} was {_PREDS[0]}"
        )
    for ln in inputs:
        parts = rules_reader.split_testimony(ln)
        assert len(parts) == 2 and "the witness" in parts[1], (ln, parts)
    for ln in (
        "Witness Amy says that Bo is unreliable according to Cy, the man Bo said was honest",
        "Witness Amy says that Bo is unreliable according to Cy, a man who is respected",
    ):
        assert rules_reader.split_testimony(ln) == [ln], ln


# An explicit "known by [people] as [alias]" line is an alias line whatever the people phrase's length.


def test_p5f4_known_by_long_people_phrase_as_alias():
    for ln in ("Harley is known by all of his friends as Haro", "Harley is known by most of his colleagues as Haro"):
        ppl = people.People([ln], [["Harley", "Haro"]], frozenset(), fuzzy=True, pool=pipeline.pool())
        assert 0 in ppl.nick_lines, ln
        assert ppl._find(people.core("Haro")) is ppl._find(people.core("Harley")), ln
    for who in ("all of his friends", "most of her colleagues", "several of his neighbours"):
        ln = f"Bo is known by {who} as Cy"
        ppl = people.People([ln], [["Bo", "Cy"]], frozenset(), fuzzy=True, pool=pipeline.pool())
        assert 0 in ppl.nick_lines, ln
        assert ppl._find(people.core("Cy")) is ppl._find(people.core("Bo")), ln
    ln = "It was clearly seen by witness Olivia that the nuances were not exactly known by Taylor"
    ppl = people.People([ln], [["Olivia", "Taylor"]], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert 0 not in ppl.nick_lines


# A previous line ending on a dangling determiner joins the next line whatever it starts with, across
# capitalisation and determiner variants; a genuine new source still starts its own line.


def test_p5f5_dangling_determiner_joins_any_continuation():
    for det in ("the", "a", "an", "this", "that", "his", "her", "their", "each", "every", "some", "any"):
        for cont in ("Witness Cy claimed was unreliable", "witness Cy claimed was unreliable"):
            prep = pipeline.prepare(f"Witness Amy says that Bo is {det}\n{cont}\n")
            lines = [ln for ln in prep.splitlines() if ln]
            assert len(lines) == 1 and "Cy" in lines[0], (det, cont, lines)
    for a, b, c in (("Jonathan", "Kiera", "Alia"), ("Muhammad", "Dee", "Bo")):
        for det in ("the", "each", "every"):
            prep = pipeline.prepare(f"Witness {a} says that {b} is {det}\nWitness {c} claimed was {_PREDS[0]}\n")
            lines = [ln for ln in prep.splitlines() if ln]
            assert len(lines) == 1 and f"Witness {c}" in lines[0], (a, b, c, det, lines)
    prep = pipeline.prepare("Witness Amy says that Bo is unreliable\nAccording to Cy, Dee lied\n")
    lines = [ln for ln in prep.splitlines() if ln]
    assert len(lines) == 2, prep


# A finite modal predicate after the list ("can lie") makes the line testimony, not a roster.


def test_p5f6_modal_predicate_report_is_not_a_roster():
    lines = ["They believe not only Amy, Bo and Cy can lie"]
    for verb in ("believe", "believed", "thought", "insisted"):
        for modal in ("can", "could", "will", "would", "may", "might", "must"):
            lines.append(f"They {verb} not only Amy, Bo and Cy {modal} lie")
    for a, b, c in (("Jonathan", "Kiera", "Dee"), ("Muhammad", "Alia", "Bo")):
        lines.append(f"They believe not only {a}, {b} and {c} can lie")
        lines.append(f"They believed not only {a}, {b} and {c} would lie")
    for ln in lines:
        assert pipeline.roster_names(ln) is None, ln
    assert pipeline.roster_names("The witnesses are Amy, Bo and Cy") == ["Amy", "Bo", "Cy"]
    assert pipeline.roster_names("The following individuals testified: Amy, Bo, Cy") == ["Amy", "Bo", "Cy"]
