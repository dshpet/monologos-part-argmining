"""Parser fixes from the single-difficulty cells of the L4 ladder sets and from natural wording: one minimal case per
fix, and the readings each fix must keep. Run from the repository root."""

import re

import pytest

from monologos import rules_reader, text_repair  # noqa: E402

HEAD = (
    "The following is a reasoning puzzle. Witnesses should always be believed\nunless there is believable testimony "
    "that they are not truthful. Now consider the\nfollowing facts:\n\n"
)
FACTS = (
    "Witness Amy says that the car was red\nWitness Bo says that Amy is not truthful\n"
    "Witness Cy says that Bo is not truthful\n"
)


# ---- a binary question about a named witness in other words -------------------------------------------------------


@pytest.mark.parametrize(
    "q,name",
    [
        ("Can the testimony of Rayna be believed?", "Rayna"),
        (
            "Can Rayna be believed, even though their recollection appears to have been shaped by later conversations?",
            "Rayna",
        ),
        ("Can Rayna be depended on?", "Rayna"),
        ("Should Rayna be taken at their word?", "Rayna"),
        ("Is Rayna a witness who can be believed?", "Rayna"),
        ("Is Rayna to be believed?", "Rayna"),
        (
            "Must Rayna be believed simply because no other witness saw the incident from the same vantage point?",
            "Rayna",
        ),
        ("Is Rayna credible?", "Rayna"),
        ("Does Rayna tell the truth?", "Rayna"),
        ("Might Rayna be believed?", "Rayna"),
        ("Should Rayna be considered a credible witness?", "Rayna"),
        ("Is it proper that Rayna be believed?", "Rayna"),
        ("Ought Rayna to be believed?", "Rayna"),
        ("Is there reason to believe Rayna?", "Rayna"),
        ("Is it advisable to believe Rayna?", "Rayna"),
        ("Can we trust Rayna?", "Rayna"),
        ("Can Rayna be relied upon for truthful testimony?", "Rayna"),
        ("Does Rayna deserve to be believed?", "Rayna"),
        ("Would it be wise to believe Rayna?", "Rayna"),
        (
            "Might Rayna be believed at all, considering how selectively they recalled the events of that evening?",
            "Rayna",
        ),
        ("Do we believe Rayna?", "Rayna"),
        ("Is Rayna a witness whose statements can be believed?", "Rayna"),
        ("Should the court believe Rayna?", "Rayna"),
        ("Should we rely on Rayna?", "Rayna"),
        ("Is Rayna a reliable witness?", "Rayna"),
        (
            "Can Dr. Rayna Lee be believed, or does the pattern of omissions undermine their credibility?",
            "Dr. Rayna Lee",
        ),
    ],
)
def test_b124_about_a_named_witness(q, name):
    assert rules_reader.about_name(q) == name


@pytest.mark.parametrize(
    "q",
    [
        "Can we believe that the car was red?",
        "Can we believe that Ann was at home when the bus left?",
        "Is the claim that the car was red credible?",
        "Is Rayna an unreliable witness?",  # a question the other way round: not read as "is Rayna believed"
        "Is it true that the car was red?",
        "Which witnesses can be believed?",
        "Should we believe that Rayna lied?",
    ],
)
def test_b124_not_about_a_witness(q):
    assert rules_reader.about_name(q) is None


def test_b124_answer_is_about_the_witness():
    prompt = (
        HEAD
        + FACTS
        + '\nFinal question: Can the testimony of Cy be trusted?\nEnd your answer with: "Answer: yes or no".'
    )
    assert rules_reader.answer(prompt, mode="rules", multi=False)[0] == "yes"
    prompt = (
        HEAD
        + FACTS
        + '\nFinal question: Is Bo a witness who can be believed?\nEnd your answer with: "Answer: yes or no".'
    )
    assert rules_reader.answer(prompt, mode="rules", multi=False)[0] == "no"


# ---- name suffixes (II, III, IV) and particle sequences (van der, de la) ---------------------------------------------


from monologos import (
    people,  # noqa: E402
    pipeline,  # noqa: E402
)


def names(lines: list[str]) -> set[str]:
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    return {e.canon for e in ppl.ents}


@pytest.mark.parametrize(
    "lines, want",
    [
        (
            ["Witness Chinelo says that Jaylani III is a deceiver", "Witness Jaylani III says that Bo is a spy"],
            {"Chinelo", "Jaylani III", "Bo"},
        ),
        (
            [
                "Witness Tatum III says that Arlo is a con artist",
                "Witness Arlo says that Jorja II is a con artist",
                "Witness Jorja II says that Maverick7 is a con artist",
            ],
            {"Tatum III", "Arlo", "Jorja II", "Maverick7"},
        ),
        (["Witness Kennedy IV says that Bo is a spy"], {"Kennedy IV", "Bo"}),
    ],
)
def test_b125_roman_numeral_suffix_is_part_of_the_name(lines, want):
    assert names(lines) == want


@pytest.mark.parametrize(
    "lines, want",
    [
        (
            ["Witness Alayna van der Evelyn says that Nina Davina is a con artist"],
            {"Alayna van der Evelyn", "Nina Davina"},
        ),
        (
            ["Witness Evelyn de la Brooklyn says that Jace bin Teagan is a spy"],
            {"Evelyn de la Brooklyn", "Jace bin Teagan"},
        ),
        (["Witness Anna van Dijk says that Bo is a spy"], {"Anna van Dijk", "Bo"}),
    ],
)
def test_b126_particle_sequences_join_the_name(lines, want):
    assert names(lines) == want


@pytest.mark.parametrize(
    "lines, want",
    [  # what the particle rule must not join
        (["Witness Ann says that Bo is a liar"], {"Ann", "Bo"}),
        (["Ann met Bo in la Paz"], {"Ann", "Bo", "Paz"}),
    ],
)
def test_b126_keeps_other_runs(lines, want):
    assert want <= names(lines) | {"Paz"}


# ---- nickname lines in other words -------------------------------------------------------------------------------


def merged(lines: list[str], n: str, k: str) -> bool:
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    e = next((e for e in ppl.ents if e.canon == n), None)
    return e is not None and k in e.forms and not any(x.canon == k for x in ppl.ents)


TESTIMONY = [
    "Witness Sawyer says that Bo is a liar",
    "Witness Bo says that Sawyer is a liar",
    "Witness Saws says that Cy is a liar",
]


@pytest.mark.parametrize(
    "line",
    [
        "The name Saws belongs to Sawyer.",
        "Saws is what Sawyer is called.",
        "People call Sawyer by Saws.",
        "People call Sawyer Saws.",
        "People refer to Sawyer as Saws.",
        "People know Sawyer as Saws.",
        "They know Sawyer as Saws.",
        "Sawyer is dubbed Saws by the neighbours on the next farm.",
        "The transcript further reveals that Sawyer is occasionally styled Saws, a usage the witness described as longstanding.",
        "The court was informed that Sawyer is commonly addressed as Saws.",
        "Sawyer was christened Saws, though nobody uses it now.",
        "Sawyer goes under the name Saws in the local newspaper.",
        "One deposition line notes that Sawyer answers to Saws whenever the formal name is deemed too cumbersome.",
        "The name Saws is also used for Sawyer.",
        "Sawyer carries the nickname Saws everywhere.",
        "A marginal annotation in the testimony specifies that Sawyer carries the alternate appellation Saws in informal settings.",
        "The person Sawyer is recorded under the alternate designation Saws.",
        "The individual identified as Sawyer is alternatively designated Saws.",
        "Later in the proceedings, it was stipulated that Sawyer may legitimately be identified by the secondary name Saws.",
        "It was established that Sawyer bears the additional name Saws.",
        "The moniker Saws is used for Sawyer.",
        "Sawyer is sometimes named Saws.",
        "The name Saws is another way to address Sawyer.",
        "The witness volunteered, without prompting, that Sawyer is widely recognized as Saws within the relevant community.",
        "Sawyer is also known as Saws.",  # kept
        "Saws is another name for Sawyer.",  # kept
    ],
)
def test_b128_nickname_lines_in_other_words(line):
    assert merged(TESTIMONY + [line], "Sawyer", "Saws")


@pytest.mark.parametrize(
    "line",
    [
        "Witness Sawyer says that Saws is a snake-oil salesman",
        "Witness Sawyer called Saws a snake-oil salesman",
        "Witness Sawyer does not know Saws",
        "Witness Sawyer met Saws at the station",
    ],
)
def test_b128_two_people_stay_apart(line):
    assert not merged(TESTIMONY + [line], "Sawyer", "Saws")


def test_b128_a_roster_name_stays_the_main_name():
    lines = [
        "Witness Caitlyn says that the will was changed",
        "Caitlyn goes under the name Cais.",
        "Witness Saffron says that Cais is a liar",
        "Witness Zaylee says that Cais is a liar",
    ]
    ppl = people.People(lines, [["Caitlyn", "Saffron", "Zaylee"]], frozenset(), fuzzy=True, pool=pipeline.pool())
    e = next(e for e in ppl.ents if "Cais" in e.forms)
    assert e.canon == "Caitlyn" and sum("Caitlyn" in x.forms for x in ppl.ents) == 1


# ---- a lower-case mention of a known name in a name slot -------------------------------------------------------------


def mention_names(lines: list[str], line: str) -> list[str]:
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    return [ppl.name(e) for _, _, e in ppl.mentions(line)]


@pytest.mark.parametrize(
    "lines, line, want",
    [
        (
            ["Witness Sofia says that Bo is a liar", "Witness sofia says that Harmony is dishonest"],
            "Witness sofia says that Harmony is dishonest",
            ["Sofia", "Harmony"],
        ),
        (
            ["Witness Mason says that Bo is a liar", "Witness Madison says that mason is a swindler"],
            "Witness Madison says that mason is a swindler",
            ["Madison", "Mason"],
        ),
        (
            ["Witness Summer says that Bo is a liar", "Witness summer says that Gianna is a fabulist"],
            "Witness summer says that Gianna is a fabulist",
            ["Summer", "Gianna"],
        ),
        (
            ["Witness Joseph says that Bo is a liar", "The witness, Anthony, asserted thhat  joseph is untrustworthy"],
            "The witness, Anthony, asserted thhat  joseph is untrustworthy",
            ["Anthony", "Joseph"],
        ),
    ],
)
def test_b61_lower_case_name_in_a_name_slot(lines, line, want):
    assert mention_names(lines, line) == want


@pytest.mark.parametrize(
    "lines, line, want",
    [
        (
            ["Witness Summer says that Bo is a liar", "Witness Ann says that the summer is hot"],
            "Witness Ann says that the summer is hot",
            ["Ann"],
        ),
        (
            ["Witness Mason says that Bo is a liar", "Witness Ann says that a mason was hired"],
            "Witness Ann says that a mason was hired",
            ["Ann"],
        ),
        (
            ["Witness Will says that Bo is a liar", "Witness Ann says that she will testify"],
            "Witness Ann says that she will testify",
            ["Ann"],
        ),
    ],
)
def test_b61_common_words_stay_words(lines, line, want):
    assert mention_names(lines, line) == want


# ---- a one-edit typo of a name written as often as the name, or in four letters --------------------------------------


@pytest.mark.parametrize(
    "lines, name, typo",
    [
        (
            [
                "Witness Hiroshi says that Bo is a liar",
                "Witness Cy says that Hirohi is a liar",
                "Witness Hiroshi says that Dee is a liar",
                "Witness Hirohi says that Eve is a liar",
            ],
            "Hiroshi",
            "Hirohi",
        ),  # as often as the name: the first-written wins
    ],
)
def test_b129_typo_joins_the_name(lines, name, typo):
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    e = next(e for e in ppl.ents if e.canon == name)
    if people.NO_FUZZY:  # strict names: a one-letter spelling is its own person
        assert typo not in e.forms and any(x.canon == typo for x in ppl.ents)
        return
    assert typo in e.forms and not any(x.canon == typo for x in ppl.ents)


@pytest.mark.parametrize(
    "lines, a, b",
    [
        (
            ["Witness Lucas says that Bo is a liar", "Witness Lukas says that Cy is a liar"],
            "Lucas",
            "Lukas",
        ),  # real names
        (["Witness Mila says that Bo is a liar", "Witness Milo says that Cy is a liar"], "Mila", "Milo"),
        (["Witness Ross says that Bo is a liar", "Witness Rose says that Cy is a liar"], "Ross", "Rose"),
    ],
)
def test_b129_two_real_names_stay_two_people(lines, a, b):
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert {a, b} <= {e.canon for e in ppl.ents}


# ---- "all the other witnesses" in other words ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "It is the position of witness Ann that every other person who gave evidence is a fabulist.",
        "Ann testifies that everyone else who appeared is unreliable.",
        "Ann avers that each and every one of the other witnesses is a fake.",
        "Ann affirms that the rest of those who testified are untrustworthy.",
        "Witness Ann says that the other witnesses are unreliable.",
        "It is the testimony of Ann that each of the remaining witnesses is a perjurer.",
        "Witness Ann asserts that all other witnesses present are untrustworthy.",
        "All the other witnesses are a spy, claims Ann.",
        "Ann swears that everyone else who has spoken in this proceeding is a deceiver.",
        "In Ann's account, each of the other witnesses is a perjurer.",
        "In the statement of Ann, it is claimed that all others who appeared as witnesses are untruthful.",
        "Says Ann: every other witness in this case is a fake.",
        "In Ann's view, everyone else on the stand is not truthful.",
        "Ann affirms that every other individual who has given testimony here is a false witness.",
        "The witness Ann declares that all others who testified before the court are a fabricator.",
        "Witness Ann claims that all the remaining witnesses are untrustworthy.",
        "Ann says that everyone else here is lying.",  # kept
    ],
)
def test_b130_all_others_wordings(text):
    m = pipeline.ALL_OTHERS.search(text)
    assert m and "Ann" not in m.group("q")


@pytest.mark.parametrize(
    "text",
    [
        "Ann says that the other car was red.",
        "Ann says that Bo is unreliable.",
        "Ann says that the other witnesses saw the car.",
    ],
)
def test_b130_no_quantifier(text):
    assert pipeline.ALL_OTHERS.search(text) is None


# ---- the speaker reports another person's words (hearsay): no accusation of the speaker's own ------------------------


def guarded(text: str, spk: str, tgt: str) -> bool:
    """Whether hearsay_guard takes the attack spk -> tgt away in the rewritten line."""
    pms = [(m.start(), m.end(), m.group(0)) for m in re.finditer(r"\b(?:Aaron|Bella|Cyd|Dora)\b", text)]
    pair = {(spk, tgt): {x: float(x == "PRED") for x in pipeline.LABELS}}
    out = pipeline.hearsay_guard(text, pms, pair, spk, {"PRED", "WORD", "SINC", "CRED"}, 0.5)
    return out[(spk, tgt)]["PRED"] < 0.5


@pytest.mark.parametrize(
    "text",
    [
        "Aaron reported: \"Bella said: 'Cyd is a deceiver'.\"",
        "Aaron stated in evidence: \"Bella said to me: 'Cyd is dishonest'\"",
        "Aaron alleges that Bella stated that Cyd is untrustworthy",
        "According to Aaron, Bella claimed that Cyd is dishonest",
        "Aaron recalled: \"Bella asserted, 'Cyd is lying.'\"",
        "Aaron answered, \"Bella remarked: 'Cyd is dishonest'.\"",
    ],
)
def test_b131_hearsay_is_no_accusation(text):
    assert guarded(text, "Aaron", "Cyd")


@pytest.mark.parametrize(
    "text",
    [
        "Aaron says that Cyd is lying",
        "Aaron and Bella say that Cyd is lying",
        "Aaron, Bella and Dora say that Cyd is lying",
        "Aaron told Bella that Cyd is lying",
        '"Cyd is lying," Aaron responded when questioned by counsel.',
        "Aaron says that Cyd is lying, as Bella said",
    ],
)
def test_b131_own_accusation_kept(text):
    assert not guarded(text, "Aaron", "Cyd")


# ---- a person introduced by a role and then called by it -----------------------------------------------------------


@pytest.mark.parametrize(
    "lines, line, want",
    [
        (
            [
                "Eleni is employed as the victim's spouse.",
                "Witness Fatima says that Eleni is a con artist",
                "The victim's spouse testified under oath that Hiroshi is a con artist",
            ],
            "The victim's spouse testified under oath that Hiroshi is a con artist",
            ["Eleni", "Hiroshi"],
        ),
        (
            [
                "The role of the arresting officer is occupied by Brooklyn.",
                "Witness Kaiser says that Brooklyn is a faker",
                "According to the arresting officer's statement, Ebenezer is a faker",
            ],
            "According to the arresting officer's statement, Ebenezer is a faker",
            ["Brooklyn", "Ebenezer"],
        ),
        (
            [
                "It has been confirmed that Raelynn is the the investigating officer.",
                "Witness Lyla says that Raelynn is a faker",
                "In their deposition, the investigating officer stated that Carter is a faker",
            ],
            "In their deposition, the investigating officer stated that Carter is a faker",
            ["Raelynn", "Carter"],
        ),
        (
            [
                "Hiroshi holds the position of the police informant.",
                "Witness Rhea says that Hiroshi is a liar",
                "Witness Rhea says that the police informant is a con artist",
            ],
            "Witness Rhea says that the police informant is a con artist",
            ["Rhea", "Hiroshi"],
        ),
    ],
)
def test_b132_role_reference(lines, line, want):
    assert mention_names(lines, line) == want


def test_b132_role_lines_are_no_testimony_and_claims_keep_roles():
    lines = [
        "Ann is the defendant.",
        "Witness Bo says that the defendant lied to police",
        "The defendant testified that Cy is a liar",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert 0 in ppl.nick_lines
    assert [ppl.name(e) for _, _, e in ppl.mentions(lines[1])] == ["Bo"]  # the claim's "the defendant" stays a phrase
    assert [ppl.name(e) for _, _, e in ppl.mentions(lines[2])] == ["Ann", "Cy"]


# ---- joint testimony in further wordings ----------------------------------------------------------------------------


def joint(line: str) -> set[str]:
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    return {ppl.name(e) for e in pipeline.joint_subject(line, ppl.mentions(line))}


@pytest.mark.parametrize(
    "line, want",
    [
        ("Briella and Aubree, testifying jointly, state that Gracie is a phony.", {"Briella", "Aubree"}),
        ("In a combined statement, Juniper and Wynter assert that Reyna is not believable.", {"Juniper", "Wynter"}),
        ("Alicia and Goddart, speaking with one voice, maintain that Holden is a faker.", {"Alicia", "Goddart"}),
        (
            "Liam and Saige, appearing before the court together, depose that Jaxon is a false witness.",
            {"Liam", "Saige"},
        ),
        ("Arden and Grace put forward a joint deposition to the effect that Lian is a phony.", {"Arden", "Grace"}),
        (
            "Speaking not separately but in unison, Evan and Raelynn affirm that Zaria is deceiving.",
            {"Evan", "Raelynn"},
        ),
        ("In their joint testimony, Gianna and Tahlia say that Malia is a fake.", {"Gianna", "Tahlia"}),
        ("In a unified statement, Ace and Starla assert that Adley is a charlatan.", {"Ace", "Starla"}),
        (
            "Pooling their recollections, Ace and Erica maintain as one that Nora is unworthy of belief.",
            {"Ace", "Erica"},
        ),
        (
            "In their collaborative testimony, Paten and Eviana say that Layne is unworthy of belief.",
            {"Paten", "Eviana"},
        ),
    ],
)
def test_b133_joint_wordings(line, want):
    assert joint(line) == want


@pytest.mark.parametrize(
    "line",
    [
        "Ann and Bo, the two neighbours, were at home, Cy said.",
        "Ann and Bo met at the station, and Cy says that Dee is lying.",
        "Ann accused Bo and Cy of lying",
        "In court, Ann and Bo were described as honest by Cy.",
    ],
)
def test_b133_no_joint(line):
    assert joint(line) == set()


# ---- a word written only in a shouted line is no name in lower case --------------------------------------------------


def test_b134_shouted_word_does_not_mask_lower_case_text():
    lines = [
        "Witness Benjamin says that Jorja is a snake-oil salesman",
        "WITNESS SKYE SAYS THAT CELESTIA IS A SNAKE-OIL SALESMAN",
        "Witness Celestia says that Devina is a snake-oil salesman",
        "Witness Colette says that Skye is a snake-oil salesman",
    ]
    assert mention_names(lines, lines[0]) == ["Benjamin", "Jorja"]
    assert mention_names(lines, lines[2]) == ["Celestia", "Devina"]


# ---- roster lines in further wordings -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line, want",
    [
        (
            "The names of the witnesses are recorded as Sofia, Darrin, Raelynn and Emma",
            ["Sofia", "Darrin", "Raelynn", "Emma"],
        ),
        (
            "Everyone who gave witness testimony is contained in Greer, Clover, Laila and Zadie",
            ["Greer", "Clover", "Laila", "Zadie"],
        ),
        (
            "We have identified the witnesses as Paisley, Saphira, Ethan and Juliet",
            ["Paisley", "Saphira", "Ethan", "Juliet"],
        ),
        (
            "According to the court record, the witnesses are Xavier, Ethan, Zadie and Rowan",
            ["Xavier", "Ethan", "Zadie", "Rowan"],
        ),
        ("The witnesses are Ann, Bo and Cy", ["Ann", "Bo", "Cy"]),  # kept
    ],
)
def test_b135_roster_wordings(line, want):
    assert pipeline.roster_names(line) == want


@pytest.mark.parametrize(
    "line",
    [
        "According to Ann, Bo, Cy and Dee are lying",
        "Ann says that Bo, Cy and Dee are liars",
    ],
)
def test_b135_testimony_is_no_roster(line):
    assert pipeline.roster_names(line) is None


# ---- dates, streets and garbled sentence words are no persons -------------------------------------------------------


@pytest.mark.parametrize(
    "line, gone, keep",
    [
        ("Witness Ann says that the shop closed in March", "March", "Ann"),
        ("Witness Ann says that the bus left on June 5", "June", "Ann"),
        ("Witness Ann says that the car was parked on Elm St", "Elm St", "Ann"),
        ("Witness Ann says that the car was parked on Elm Street", "Elm Street", "Ann"),
        ("Witness Ann says that the car was parked on Elm street", "Elm", "Ann"),
        ("Thaat Ann is a liar was confirmed by Bo", "Thaat", "Bo"),
    ],
)
def test_b136_non_persons(line, gone, keep):
    got = names([line])
    assert gone not in got and keep in got


@pytest.mark.parametrize(
    "line, keep",
    [
        ("Witness May says that June is lying", {"May", "June"}),
        ("Witness Ann says that August is a liar", {"Ann", "August"}),
        ("Witness Thea says that Bo is a liar", {"Thea", "Bo"}),
    ],
)
def test_b136_names_that_look_like_dates_stay(line, keep):
    assert keep <= names([line])


def test_b136_testimony_of_a_month_name_person():
    assert {"Ann", "June"} <= names(["Witness Ann says that the testimony of June is a lie"])


# ---- the speaker of a target-first line: "in B's view", "as B observed", "identified as such by B" -------------------


def speaker(line: str) -> str:
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    return ppl.name(pipeline.guess_speaker(line, ppl.mentions(line), ppl, frozenset()))


@pytest.mark.parametrize(
    "line, want",
    [
        ("Zaiden's befooling of the jury was, in Rylan's view, a deliberate hoax rather than a slip.", "Rylan"),
        (
            "It was not exactly a harmless mistake, in Ashlynn's view; it was Fredra's device, a quiet artifice.",
            "Ashlynn",
        ),
        ("The statement provided by Gershon was, in Tanner's view, a smoke screen.", "Tanner"),
        ("Plainly, Millie is posturing, lacking any actual belief in his own statements, as Aria observed.", "Aria"),
        ("Rhea's pseudograph was identified as such by Kassidy during cross-examination.", "Kassidy"),
        ("According to the record, Greer was called a dissembler by Emory during cross-examination.", "Emory"),
        ("In the view of Tanner, Gershon is a fraud.", "Tanner"),
    ],
)
def test_b137_target_first_speakers(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [
        ("Ann says that, in Bo's view, Cy lied.", "Ann"),
        ("Ann said that Bo is lying.", "Ann"),
    ],
)
def test_b137_speech_verb_first(line, want):
    assert speaker(line) == want


def test_b128_called_with_a_predicate_is_no_alias():
    assert not merged(
        TESTIMONY + ["Sawyer was called a dissembler by Saws during cross-examination."], "Sawyer", "Saws"
    )


@pytest.mark.parametrize(
    "line, gone, keep",
    [
        ("Witness Saia says that Anna is a Judas in the pack", "Judas", "Anna"),
        (
            "“Plainly, I believe Leena invented this entire defense,” remarked Dedie during cross-examination.",
            "Plainly",
            "Dedie",
        ),
        (
            'Cross-examination revealed that Maverick testified, "Witness Hunter is playing fast and loose."',
            "Cross-examination",
            "Maverick",
        ),
        ("WITNESS HARLOW THHAT ZARIA IS A SABOTEUR", "THHAT", "Harlow"),
        ("Witness Harlow says Taht Zaria is a saboteur", "Taht", "Harlow"),
    ],
)
def test_b136_idioms_adverbs_and_garbled_words(line, gone, keep):
    got = names([line])
    assert gone not in got and keep in got


@pytest.mark.parametrize(
    "line, keep",
    [
        ("Witness Judas says that Tahlia is not worthy of belief", {"Judas", "Tahlia"}),
        ("Trust, a clerk, says that Bo is lying.", {"Trust", "Bo"}),
        ("Emily, the clerk, says that Bo is lying.", {"Emily", "Bo"}),
        ("Witness Thad says that Bo is lying.", {"Thad", "Bo"}),
    ],
)
def test_b136_names_kept(line, keep):
    assert keep <= names([line])


# ---- a list of accused names after "that" stays one testimony with its predicate -------------------------------------


@pytest.mark.parametrize(
    "line, n",
    [
        (
            "Katriona alleged that Aurelio, Wendell, Fenna, Emeric, Delphine, and Nikolai are providing unreliable testimony.",
            1,
        ),
        ("Sebastien alleged that Percival, Thalia, Emeric, Quentin, and Rowena are all deceitful.", 1),
        ("Ann said: Bo, Cy, and Dee are giving false testimony.", 1),
        ("Ann said that Bo lied, and Cy testified that Dee is honest.", 2),  # two testimonies, split as before
    ],
)
def test_b138_name_list_is_one_testimony(line, n):
    assert len(rules_reader.split_testimony(line)) == n


# ---- a name written only in capitals keeps its first spelling when a longer typo joins it ----------------------------


def test_b139_capitals_typo_does_not_name_the_person():
    lines = [
        "WITNESS ROSALIE SAYS THAT BO IS A LIAR",
        "WITNESS CY SAYS THAT ROSSALIE IS A LIAR",
        "WITNESS ROSALIE SAYS THAT DEE IS A LIAR",
        "WITNESS ROSSALIE SAYS THAT EVE IS A LIAR",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    e = next(e for e in ppl.ents if "ROSSALIE" in e.forms)
    if people.NO_FUZZY:  # strict names: the typo is a second person, named as written
        assert e.canon == "Rossalie" and "ROSALIE" not in e.forms
        return
    assert e.canon == "Rosalie"


def test_b139_full_name_in_capitals_still_wins():
    ppl = people.People(
        ["WITNESS MACKENZIE O'NEIL SAYS THAT BO IS A LIAR", "O'NEIL SAYS THAT CY IS A LIAR"],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    assert "Mackenzie O'Neil" in {e.canon for e in ppl.ents}


def test_b131_guard_is_fast_on_long_lines():
    import time

    text = "Aaron " + " ".join(["recalled the long and winding story of the evening"] * 8) + " Bella said that Cyd lied"
    t = time.time()
    guarded(text, "Aaron", "Cyd")
    assert time.time() - t < 1.0


def test_b210_sentence_split_before_a_caseless_name():
    got = rules_reader.sentences('Kamara said, "Odessa is not truthful." 张伟 says that Brielle is not truthful.')
    assert len(got) == 2 and got[1].startswith("张伟")


@pytest.mark.parametrize(
    "lines, a, b",
    [  # two people one letter apart, each named twice
        (
            [
                "According to Kaya, Alivia was far away",
                "According to witness Santiago, witness Kaya deceived the court",
                "Witness Kaiya says that Bo is a liar",
                "Witness Cy says that Kaiya is a liar",
            ],
            "Kaya",
            "Kaiya",
        ),
        (
            [
                "Kaya disputes that Amira can be trusted.",
                "Isla stated that Kaya has poor eyesight",
                "Witness Raya says that Bo is a liar",
                "Witness Cy says that Raya is a liar",
            ],
            "Kaya",
            "Raya",
        ),
    ],
)
def test_b129_two_people_one_letter_apart_stay_apart(lines, a, b):
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert {a, b} <= {e.canon for e in ppl.ents}


@pytest.mark.parametrize(
    "line",
    [
        "No further validation of the words spoken by Saws was identified by Sawyer",
        "It was mentioned by Sawyer that Bo has a pet cat named Saws",
    ],
)
def test_b128_identified_by_and_named_are_no_alias_cues(line):
    assert not merged(TESTIMONY + [line], "Sawyer", "Saws")


def test_b134_a_name_written_in_capitals_is_still_found_in_lower_case():  # "LEANI" and "leani"
    lines = [
        "LEANI STATED FOR THE RECORD THAT JOSEPHINE IS DECEIVING THE COURT",
        "The official record shows leani claiming that Starla is untrustworthy",
    ]
    assert mention_names(lines, lines[1]) == ["Leani", "Starla"]


def test_b128_a_joined_testimony_is_no_alias_line():  # the claim line was lost with the alias
    lines = [
        "The latter confidently averred that the door is locked; You can call Collins Colo",
        "Witness Collins says that Bo is a liar",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert 0 not in ppl.nick_lines


def test_b136_a_witness_named_says_stays():  # a tier-3 name that is a function word
    assert {"Says", "Fraud", "Everyone"} <= names(["Says submitted that neither Fraud nor Everyone should be believed"])


def test_b136_a_hyphenated_name_at_the_line_start_stays():  # "Indigo-Leani affirmed ..."
    assert "Indigo-Leani" in names(["Indigo-Leani affirmed in court that the hallway light was left on"])


def test_b214_a_sentence_ends_after_am_before_a_capital():  # two testimonies were joined
    got = rules_reader.split_testimony(
        "Witness Sadie reported that Elle was walking past at 10:00 a.m. Witness Sadie says that "
        "Everlee is an unreliable witness"
    )
    assert len(got) == 2
    assert len(rules_reader.split_testimony("Witness Quincy says that the U.S. embassy was closed")) == 1
    got = rules_reader.split_testimony(
        "Witness Tessa saw Juliet at 10:00 a.m. under oath, Matthew affirmed that Wren lied"
    )
    assert len(got) == 2  # a time's "a.m." ends a sentence before a garbled lower-case start


def test_b211_initial_form_in_capitals_joins_the_full_name():
    lines = [
        "Witness Mira Layna says that Bo is a liar",
        "M. LAYNA REJECTS THE IDEA THAT NURSE CARTER IS A RELIABLE WITNESS",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert [ppl.name(e) for _, _, e in ppl.mentions(lines[1])][0] == "Mira Layna"


def test_b132_witness_followed_by_a_role_is_that_person():  # the role was taken for a reference
    lines = [
        "Wyatt is the arresting officer.",
        "The witness Tanner reported that Adley is a faker",
        "The witness the arresting officer reported that the photograph was edited",
        "In their deposition, Merill stated that the arresting officer is a faker",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert [ppl.name(e) for _, _, e in ppl.mentions(lines[2])] == ["Wyatt"]


def test_b129_names_with_digits_stay_apart():  # Angel4 beside Angela
    ppl = people.People(
        [
            "Witness Angel4 says that the reservation exists",
            "Witness Aaron says that Angela is a liar",
            "Witness Bo says that Angel4 is a liar",
        ],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    assert {"Angel4", "Angela"} <= {e.canon for e in ppl.ents}


def test_b213_a_capitals_title_form_does_not_name_a_person_written_in_mixed_case():
    lines = [
        "CONSTABLE COOPER ASSERTED THT AVIANA IS RELIABLE",
        "COOPER and Ella both claim that AVIANA is dishonest",
        "Cooper and Tiana gave a joint statement that the email was read",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert [ppl.name(e) for _, _, e in ppl.mentions(lines[0])][0] == "Cooper"


# Natural wording of the verified ladder levels L1-L3.


@pytest.mark.parametrize(
    "line",
    [
        'Ruby said: "I will see if I can\'t get a bit of writing paper; Inspector Makai has contradicted to day a good deal."',
        "Manifestly, Lian declared, 'Another witness corroborated this account; however, one must still seriously doubt "
        "the character of Ashlynn.'",
        'On the stand, Mary turned to the jury and said, "That is nonsense, and Levi cannot be believed on this point."',
    ],
)
def test_b140_no_clause_split_inside_a_quotation(line):
    assert len(rules_reader.split_testimony(line)) == 1


@pytest.mark.parametrize(
    "line",
    [
        "It was widely believed by Briar that the truth was carefully masked, and that Mrs. Daniel was being treated as a "
        "sophisticated dissembler",
        "Witness Merrin Azura testified that the sum was handed over as a pourboire, and that Al-Camila had been paid to "
        "look the other way.",
    ],
)
def test_b141_and_that_continues_the_reported_clause(line):
    assert len(rules_reader.split_testimony(line)) == 1


@pytest.mark.parametrize(
    "line",
    [
        "Elaine put it that the plural of anecdote is not data, and went further, insisting that Hiroshi was lying.",
        "Kinley insisted that he had corroborative evidence of her being in the asylum, and added that Sofia, far from "
        "being honest, was lying and could not be trusted.",
        "What Nikolas maintained was that there is no honor among thieves, and thus Caleb cannot be believed",
        "It is an on dit, Logan argued, and one can only conclude that Madison is lying to the court.",
        "Holly said that this admission prompted several lectures on telling the truth, and the detectives' knowledge "
        "that Henry Camila was lying",
        "The account Marigold gave the court was deceptive, and Hunter believes it was meant to mislead.",
        "Skylar's account of that night was plainly unreliable, and Olivia said so from the witness box.",
    ],
)
def test_b142_a_clause_without_its_own_speaker_stays_with_the_testimony(line):
    assert len(rules_reader.split_testimony(line)) == 1


@pytest.mark.parametrize(
    "line",
    [
        "Witness Bo says that Cy is a liar, and Di says that Ed is a liar",
        "Witness Bo says that Cy is a liar; she also says that Ed lied",
        "Witness Bo says that Cy is a liar, and the witness Di says that Ed is a liar",
        "Bo says that Cy is a liar; Di says that Ed is a liar",
    ],
)
def test_b140_b142_two_testimonies_still_split(line):
    assert len(rules_reader.split_testimony(line)) == 2


@pytest.mark.parametrize(
    "line,n",
    [
        (
            "Jenevieve claimed that Greyson is a fraud. 09:00, Station House: Daniel reported that Wynter should not be "
            "believed.",
            2,
        ),
        (
            'Abigail stated, "Emilia has a habit of drinking black coffee every morning." 14:22 hrs, Precinct 4: Emilia '
            "alleged that the testimonies of Madelyn and Collins are fraudulent",
            2,
        ),
        (
            "Witness Dean Patel says that Ava Velasco is unreliable. 08:10 - Perla Wang testified that Lopez cannot be trusted",
            2,
        ),
        ("Witness Bo says that the meeting ended at 9. 30 people stayed.", 1),
    ],
)
def test_b143_a_time_label_starts_a_sentence(line, n):
    assert len(rules_reader.split_testimony(line)) == n


@pytest.mark.parametrize(
    "text,n",
    [
        (
            "Under oath, Astrid affirmed that the dog barked when the postman walked by\nDuring the trial, Rowan testified "
            "that Aviana is a fabricator",
            2,
        ),
        (
            'In court, Sunny testified that Callen is not to be believed\n"Look," said Indigo, "it\'s plain as day that '
            'Kaydence has contradicted himself."',
            2,
        ),
        ("The claim that the van was red was asserted by\nWitness Bo.", 1),
        ("Witness Bo said that\nCy is a liar.", 1),
        ('Journey said,\n"Stella is a liar."', 1),
    ],
)
def test_b144_b145_lines_that_end_complete_stay_apart(text, n):
    assert len([x for x in pipeline.prepare(text).split("\n") if x.strip()]) == n


# ---- the rules' speaker in natural frames (oracle-pairs ceiling and the rules' references) ---------------------------


@pytest.mark.parametrize(
    "line, want",
    [  # "by B" / "from B" after a testimony noun is its source, not the speaker
        (
            "It is the opinion of witness Jaxson that the testimony provided by Brooklyn is of a most incredible nature.",
            "Jaxson",
        ),
        ("The statement offered by Azaria was ultimately brought into doubt by Witness Isaac.", "Isaac"),
        (
            "The defendant's legal team indicated Renata finds the narratives provided by Jaxson and Mateo untrustworthy.",
            "Renata",
        ),
        ("It was Salvador's position that one ought to dismiss any assertions made by Jonathan.", "Salvador"),
        ("Professor Alia concluded that the evidence presented by Ember was baseless.", "Professor Alia"),
        ("The claim was rejected by Bo.", "Bo"),
    ],
)
def test_b146_a_source_by_phrase_is_not_the_speaker(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # "What A asserted was that ..." (a pseudo-cleft) is A's testimony
        ("What Aubrey asserted was that one should heavily discount anything coming from Riley.", "Aubrey"),
        ("What Witness Ella emphasized was that the testimony from Reyna was incompatible with the footage.", "Ella"),
        ("What Lyla claimed was that the evidence provided by Jordan was false.", "Lyla"),
    ],
)
def test_b147_pseudo_cleft_speaker(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # target first, the speaker later; a possessive is no speaker
        ("Sister Mallory cast doubt upon the integrity of Agent Gabriel's claims.", "Sister Mallory"),
        ("Witness Saige highlighted Royal Evelyn's noted lack of consistency between his depositions.", "Saige"),
        ("It is alleged by witness Damaya that Sergeant Zafira holds a secret interest in the property.", "Damaya"),
        ("The jury heard Witness Alexander tell them that Maylin's claims were basically unfalsifiable.", "Alexander"),
        ("As Witness Livia observed, Daisy's claims do not attest to the truth.", "Livia"),
        (
            "Though witness Rayna was clear and sober, Kailani Sato countered that his earlier account was mistaken.",
            "Kailani Sato",
        ),
        (
            "While Dr. Nora believed the effect was permanent, Jade corrected him, saying it was merely transient.",
            "Jade",
        ),
        (
            "Asked about Summer's evidence, Isaac Harmony answered that nobody should place any credence in it.",
            "Isaac Harmony",
        ),
        ("The entire sound of Dominic's testimony was untrustworthy to Zane.", "Zane"),
        ("Watching Frank flip-flop when pressed for details was like watching a spinning top, noted Skylar.", "Skylar"),
        ("Beckham's lack of veracity was the point Hunter pressed hardest in cross-examination.", "Hunter"),
        ("Witness Bo says that Cy is a liar.", "Bo"),
        ("Bo's account was dismissed by Cy.", "Cy"),
    ],
)
def test_b148_target_first_frames(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [
        ("The witness stated that Roman provided inconsistent testimony about the timeline, according to Emma", True),
        (
            "The witness stated that Ramiro had cooked the evidence before it was submitted, testified Sergeant Caleb.",
            True,
        ),
        ("The witness stated that Roman lied, according to the records", False),
        ("She also says that Bo lied", False),
    ],
)
def test_b149_a_trailing_tag_names_the_witness_of_a_reference_line(line, want):
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert pipeline.named_tag(line, ppl.mentions(line)) is want


@pytest.mark.parametrize(
    "line, want",
    [  # a time stamp or a label of plain words before the testimony
        (
            "15:05 hrs, Interview Room B: Zalia questioned the credibility of Mary",
            "Zalia questioned the credibility of Mary",
        ),
        (
            "14:30, Precinct 4: Ms. Mabel stated that Isaiah Parker is not credible",
            "Ms. Mabel stated that Isaiah Parker is not credible",
        ),
        (
            "08:10 - Perla Wang testified that Lopez cannot be trusted",
            "Perla Wang testified that Lopez cannot be trusted",
        ),
        ("10:00 AM: Zada reported that Ayleen's words differed", "Zada reported that Ayleen's words differed"),
        ("Field notes: Jayden reports Kaylin had impaired hearing", "Jayden reports Kaylin had impaired hearing"),
        (
            "Judge's Ruling: Jovie testified that Faith was using hearsay",
            "Jovie testified that Faith was using hearsay",
        ),
        (
            "Objection: Sebastian stated that Greyson's statement was accurate",
            "Sebastian stated that Greyson's statement was accurate",
        ),
        ("Bo: Cy is a liar", "Bo: Cy is a liar"),
        ("Claim: the van was red", "Claim: the van was red"),
    ],
)
def test_b150_layout_labels_are_dropped(line, want):
    assert pipeline.prepare(line) == want


@pytest.mark.parametrize(
    "lines, gone, kept",
    [  # sentence words read as names
        (["Extremely concerned, Tori warned that Tessa lied"], "Extremely", "Tori"),
        (["Attestedly rehearsed, Liana went on, and on that basis Kiera was not to be trusted"], "Attestedly", "Liana"),
        (["Barely questioned, Witness Price denied that Xavier had sought the contract"], "Barely", "Price"),
        (["Folks, Mary Rayna reckons that Charlotte Ruby is totally opposite"], "Folks", "Mary Rayna"),
        (["Witness Bo says that Zada lied", "Further added that Zada is lying"], "Further", "Zada"),
        (["Witness Bo says that Cy lied", "Always said you would have your revenge."], "Always", "Bo"),
        (["Witness Bo says that Cy lied", "Said it was the Angel and Trumpet"], "Angel", "Bo"),
        (["Witness Bo says that Cy wouldn't know shit from Shinola"], "Shinola", "Cy"),
        (["Hope said that Bo lied"], None, "Hope"),
        (["Witness Angel says that Bo lied"], None, "Angel"),
    ],
)
def test_b151_sentence_words_are_no_people(lines, gone, kept):
    got = names(lines)
    assert kept in got and (gone is None or gone not in got)


@pytest.mark.parametrize(
    "line, want",
    [  # the speaker's position: a tag, an appositive
        ("Leah lied about checking the blade guard before the shift started, Lucila told the inquest.", "Lucila"),
        ("Leah put the accident at the planing bench, Lucila said, but it happened at the rip saw.", "Lucila"),
        ("Leah's account might not be the whole truth, Lucila admitted, but that was only a hunch.", "Lucila"),
        (
            "Leah never told a lie in twenty years at the mill, Lucila insisted, and had no reason to start now.",
            "Lucila",
        ),
        (
            "Leah was being paid by the parish clerk to keep quiet about the missing guard, according to Lucila.",
            "Lucila",
        ),
        ("The tale Leah spun for the jury, Lucila declared, was nothing but a fabrication.", "Lucila"),
        ("What Leah claimed yesterday, Lucila noted, directly contradicts the statement given this morning.", "Lucila"),
        ("No other witness, Lucila observed, has yet corroborated the version of events Leah provided.", "Lucila"),
        ("The charge that Leah lied about the cargo, Lucila maintained, is entirely without merit.", "Lucila"),
        (
            "Lucila, the lollipop lady on the crossing outside the gates, pointed out that Leah wears glasses thick as "
            "bottle bottoms and could not have identified anyone.",
            "Lucila",
        ),
        (
            "Lucila, whose own statement was taken on the Thursday morning, simply said that on past experience nothing "
            "Leah says about the break-in should be taken at face value.",
            "Lucila",
        ),
        (
            "Lucila, who lives two streets over from the school, said Leah claimed to have locked the door at six.",
            "Lucila",
        ),
        (
            "Lucila, a dinner lady who was still in the canteen, told the officer she was not sure Leah was being straight.",
            "Lucila",
        ),
        (
            "That Leah had knowingly sworn to falsehoods concerning the painting's provenance, Lucila flatly stated.",
            "Lucila",
        ),
        ("A dealer of twenty years' unblemished repute, Lucila described Leah.", "Lucila"),
        (
            "That Leah's account of the night might perhaps conceal more than it revealed, Lucila confessed to wondering.",
            "Lucila",
        ),
        ("According to Ann, Bo said that Cy lied.", "Ann"),
        ("In court, Bo testified that Cy lied.", "Bo"),
        ("Witness Bo says that Cy, Di, and Ed lied.", "Bo"),
    ],
)
def test_b152_speaker_position(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # "by B" names the speaker only after a passive verb; more frames
        (
            "In the assessment of Aria, the reasoning advanced by Harrison amounted to little more than chop logic.",
            "Aria",
        ),
        ("Journey clarified that the version of events presented by Dalia is factually inaccurate.", "Journey"),
        ("Speaking for the prosecution, Maylin rejected the description offered by Shiloh as inaccurate.", "Maylin"),
        (
            "The tale told by Maverick was characterized as apocryphal by witness Anabella, who declined to endorse it.",
            "Anabella",
        ),
        ("The claim put forward by Aris was definitively refuted by evidence presented by Elowen.", "Elowen"),
        ("It was made clear by witness Julian that the truth had been deliberately omitted by Chloe.", "Julian"),
        ("The closing argument was described by McCallen as having been slanted by Bill from the outset.", "McCallen"),
        ("The illusion was said by Gracie to have been carefully maintained by Marlee throughout.", "Gracie"),
        ("The court heard witness Jenna describe the consensus as a claque organized by Delilah.", "Jenna"),
        ("To Rhett, the whole tale spun by Liberty was nothing but a likely story designed to deceive.", "Rhett"),
        ("In the words of Meadow, Allison swore under oath that they never argued.", "Meadow"),
        ("The statement attributed to Alivia is, in the considered view of Rina, tripe.", "Rina"),
        ("As Angela clarified, the sequence of events described by Kieran was hardly on beam.", "Angela"),
        ("Vesper reckons you can't believe a word Genesis says.", "Vesper"),
        (
            "Aniyah's falseness, said Amber, was the one thing in this courtroom nobody was willing to argue about.",
            "Amber",
        ),
        ("Braelyn's clouded judgment on the day of the fire is what Olivia put to the jury.", "Olivia"),
        ("Brantley's variation in the timeline is something Leena has described in detail.", "Leena"),
        (
            "Although Reagan is genuinely honest, Witness Jayce must clarify that their observation was not credible.",
            "Jayce",
        ),
        ("As for Kinley's credibility, Witness Holden commented that his suspicions were hardly unfounded.", "Holden"),
        ("What Caitlyn was compelled to state was that Stella reported the details wrongly.", "Caitlyn"),
        ("What witness Orion focused on was the fact that Grace testified contradictorially.", "Orion"),
        ("What Kai stressed was that the dispute was traceable to an old grudge which Lux held.", "Kai"),
        ("What Oakley claimed to be true was declared by Harper to be incorrect.", "Harper"),
        ("Bo's claim was rejected by Cy.", "Cy"),
        ("Witness Bo says that the van was driven by Cy.", "Bo"),
    ],
)
def test_b153_passive_agents_and_more_frames(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # more speaker positions (ladder lines the rule above left)
        ("Witness Saige categorically denies that nothing can be drawn from the reports provided by Amity.", "Saige"),
        (
            "The prevarication of Arwen is precisely what this court must weigh, and witness Kennedy has described it "
            "in terms that leave no room for doubt.",
            "Kennedy",
        ),
        ("The jury should question Daisy's trustworthiness, as Levi has observed many inconsistencies.", "Levi"),
        (
            "The jury was unconvinced by Cassius's systematic manufacturing of excuses, as pointed out by Witness Cooper.",
            "Cooper",
        ),
        (
            "The inconstancy demonstrated by Isla, as documented by Witness McLopez, severely compromises the case",
            "McLopez",
        ),
        (
            "The entire account provided by Astrid was dismissed as flimflammery, a conclusion reached by Witness Kendra.",
            "Kendra",
        ),
        (
            "The testimony of Amber Lily recorded earlier conflicts with the current declaration, per Emily-Elara.",
            "Emily-Elara",
        ),
        (
            "The defense suggests that Chance was narcotized, asserted witness Professor Keely under oath.",
            "Professor Keely",
        ),
        ("McKelsey's credibility, Arabella would tell you, is the first thing that went down.", "Arabella"),
        ("Makai's phoney insistence was, in Jose's account, a pure performance.", "Jose"),
        (
            "Jordan's pattern of dissimulation was highly noticeable to the observing witness Father Kowalski.",
            "Father Kowalski",
        ),
        (
            "Observing Abigail, Judge Kinley concluded that their attempt was rooted in outright falsehood.",
            "Judge Kinley",
        ),
        (
            "Reckoning that Grayson was too clever by half, Witness Saphira felt he just wasn't being straight with us.",
            "Saphira",
        ),
        (
            "In the court summary, Sorrel Sawyer is recorded as having stated that the account given by Bill was false",
            "Sorrel Sawyer",
        ),
        (
            "The controversy hinged on Al-Penny's habit of laying it on thick, a pattern that Witness Beckham highlighted.",
            "Beckham",
        ),
        (
            "The investigation focused on Viktor's pretended innocence, a fact that witness Kynlee attested to.",
            "Kynlee",
        ),
        ("Witness Bo says that Cy was observed by Di.", "Bo"),
    ],
)
def test_b154_more_speaker_positions(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # the testimony-noun rule reviewed on ladder losses: the source of a statement whose content follows speaks
        ("The statement given by Sadie was that Brantley is mendacious", "Sadie"),
        ("The account provided by Bo is that Cy lied.", "Bo"),
        ("The testimony provided by Brooklyn is of a most incredible nature, according to Jaxson.", "Jaxson"),
    ],
)
def test_b146_a_statement_by_b_with_its_content_is_b_speaking(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # ladder lines that the rules above broke, kept with B's speaker
        ("According to the testimony provided by Starla, Winslow is untrustworthy", "Starla"),
        ("By Adrian, it was asserted that Kyla is insincere", "Adrian"),
        ("By witness Kyra, it is claimed that Hazel is deliberately deceiving the court", "Kyra"),
        ("By Witness Rhea's account, Jenevieve's prior representations were contradicted", "Rhea"),
        ("In the remarks made by Angela, it was declared that Liza and Leoni are both lying", "Angela"),
        ("According to the testimony of Al-Trenton, Kaylee lacked a clear line of sight", "Al-Trenton"),
        ("As told by Witness Callie, Eloise's entire story was slanted", "Callie"),
        ("Testified by Mackenzie, it was reported that Skya was intentionally pretending", "Mackenzie"),
        ("As Aubrey told the jury, Micah initially swore up and down the prosecutor needed a search", "Aubrey"),
        ("The veracity of Raegan was challenged by an assertion from Bria", "Bria"),
        ("It must be noted, by Witness Skye, that the dictum holds true even in cases involving Anthony", "Skye"),
        ("Evidence presented by Azaria shows that Charlee owns a vintage motorcycle", "Azaria"),
        ("A shift in the account given was attributed by Kaydence to Austin", "Kaydence"),
        ("It is hardly inaccurate for Briar to claim that Al-Charlee relies on spin doctoring", "Briar"),
        ('In his statement, Perla wrote, "I would not put any faith in what Levi has said."', "Perla"),
        (
            "The court heard Aniyah observe that, even accepting a nugget of truth in Kamryn's account, the rest fails",
            "Aniyah",
        ),
        ("The testimony of Lydia was recorded as denying what Maylin had stated", "Lydia"),
        ("Witness Sawyer was not exactly generous to Willow, calling him a rook", "Sawyer"),
        ("Cross-examination revealed Livia altered facts, a point raised by Elysia", "Elysia"),
    ],
)
def test_b155_lines_kept_by_their_speaker(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # second reading of the ladder lines the new rules broke
        ("The view expressed by James is that Rosalie cannot be relied upon any more than Livia can", "James"),
        ("The position taken by Ella was that neither Luke nor Jonathan deserves confidence", "Ella"),
        ("Implied by James was the belief that Ellie's testimony was pure fabrication", "James"),
        ("Documents presented by Maylin demonstrate that Velasco owns a parrot as a pet", "Maylin"),
        ("According to Marlee's deposition, Winslow had misrepresented the entire sequence of events", "Marlee"),
        ("By Sergeant Farrah it was declared that neither Nurse Hannah nor Abigail can be trusted", "Sergeant Farrah"),
        (
            "A health warning was attached by Maxine to every figure supplied by Layne during cross-examination",
            "Maxine",
        ),
        (
            "A neat counterproof was presented by Captain Juliet, and it was aimed at the account given by Lian Nova",
            "Captain Juliet",
        ),
        ("The palm of Jose was greased with a payment, according to the account given by witness Melody", "Melody"),
        (
            "It is evident, by witness Lydia's account, that Vivienne's actions constituted a calculated chicane",
            "Lydia",
        ),
        ("Anabella submitted that the number of individuals present, as stated by Camryn, was incorrect", "Anabella"),
        (
            "In the record, Teagan attested that Zanna initially claimed the transactions were from another party",
            "Teagan",
        ),
        (
            "From the perspective of Ayleen, what Destiny conveyed to the jury was a deliberate misrepresentation",
            "Ayleen",
        ),
        (
            "Zada contested Darius's claim that the keys were taken on Friday, stating they were taken on Thursday",
            "Zada",
        ),
        (
            "While Nurse Soraya agreed that the prisoner Williams called three witnesses, he added that Levi was mistaken",
            "Nurse Soraya",
        ),
        ('On the stand, Al-Patience put it this way: "What Rhett handed the jury is apocryphal."', "Al-Patience"),
        (
            "The inconsistencies in Nyah's account were highlighted by Aidan Kassidy during the cross-examination",
            "Aidan Kassidy",
        ),
        ("Nonconsistency in Layna's account was indicated by witness Liana during cross-examination", "Liana"),
        (
            "Dr. Angela indicated that the weather conditions as described by Officer Elysia are not consistent",
            "Dr. Angela",
        ),
        (
            "What Witness Professor Cora said was that the conclusion presented by Witness Gabriel was fantastic",
            "Professor Cora",
        ),
        ("Leah lied about checking the blade guard before the shift started, Lucila told the inquest.", "Lucila"),
    ],
)
def test_b156_second_reading(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # third reading (development statements and ladder lines)
        ("The evidence presented by Landon contradicted what Jenna had stated", "Landon"),
        ("Statement made by Hazel that Maxton is honest.", "Hazel"),
        (
            "SELAH ALIVIA GAVE EVIDENCE THAT THE EVENTS UNFOLDED DIFFERENTLY THAN ZAFIRA CASSIE HAD SUGGESTED.",
            "Selah Alivia",
        ),
        ("CALEB'S HONESTY WAS CALLED ITNO QUESTION BY MILA, WHO DESCRIBED THEIR TESTIMONY AS DUBIOUS.", "Mila"),
        ("I wonder if Andrew might have been blinded to the risks, a hypothesis put forth by witness Janiah", "Janiah"),
        (
            "According to Witness Addison Micah's formal report, Roslyn Bria appeared noticeably befogged.",
            "Addison Micah",
        ),
        ("A statement was given by Mallory to the effect that Peyton's credibility is in doubt", "Mallory"),
        ("A claim was put forward by Maylin Jenna that Nurse Saia's vision was so poor", "Maylin Jenna"),
        ("A key fact presented by Solara Ivanov concerned O'Sunny's condition", "Solara Ivanov"),
        ("As per Davina, Cora denied at trial what they had affirmed during earlier questioning", "Davina"),
        ("Did Paisley Arwen not claim that Mallory Chloe has been bribed to false swear?", "Paisley Arwen"),
        ("Suri Anna heard Kamara Phoenix say two different things about what was said.", "Suri Anna"),
    ],
)
def test_b157_b158_third_reading(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # a speaker's "Name said:" is no layout label
        (
            'Justice said: "Calliope was too far away to have a clear view."',
            'Justice said: "Calliope was too far away to have a clear view."',
        ),
        (
            'Lieutenant Mueller said: "Oaklee Garcia was asleep."',
            'Lieutenant Mueller said: "Oaklee Garcia was asleep."',
        ),
        (
            "Scene of Crime: Anthony disputed the veracity of statements from Maylin",
            "Anthony disputed the veracity of statements from Maylin",
        ),
    ],
)
def test_b157_speaker_lines_keep_their_label(line, want):
    assert pipeline.prepare(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # a bare reporting tag after a comma
        ("The story Leah told today, Lucila highlighted, stands in direct contradiction to the record.", "Lucila"),
        ("Leah has contradicted their own previous statements on several points, Lucila observed.", "Lucila"),
        ("Leah's version of events is false, Lucila added.", "Lucila"),
        ("Witness Bo says that Cy lied, and Di agreed with that.", "Bo"),
        ("Bo lied, and Cy knows it.", "Bo"),
    ],
)
def test_b159_bare_reporting_tag(line, want):
    assert speaker(line) == want


@pytest.mark.parametrize(
    "line, want",
    [  # development statements an earlier fix made wrong (line alone), read
        ("THAT SOFIA IS INTENTIONALLY MISLEADING THE JURY IS CONFIRMED BY THE EVDIENCE PRESENTED BY MAXTON", "Maxton"),
        ("ACCCORDING TO THE TESTIMONY PROVIDED BY BRANTLEY KAMARA, KAYLEE ANAYA IS DECEPTIVE", "Brantley Kamara"),
        ("tHE EVIDENCE PRESENTED BY RHETT CONTRADICTED WHAT AUBREE HAD STATED", "Rhett"),
        (
            "By Camryn Suri's estimation, the evidence supporting Gianna Delilah was hardly anything but speculation",
            "Camryn Suri",
        ),
        (
            "Counsel suggests that Kinley Mary's deposition manifests a stira with the evidence, a point stressed by Adira Isaac",
            "Adira Isaac",
        ),
        (
            "The defense argued that Eviana Greer's account was not verifiable, a position strongly supported by witness "
            "Indigo Jenevieve.",
            "Indigo Jenevieve",
        ),
        (
            "The testimony provided by Aurora was hardly consistent with Leena's previous statements regarding the timeline",
            "Aurora",
        ),
        (
            "Under oath, the court hears from witness Elias that Ethan initially described the living circumstances.",
            "Elias",
        ),
        ("Sadie dwelled at length on Ella's position that they leave no room for a middle course.", "Sadie"),
        ('It was Astrid Alia who said: "It was dark, and Xavier Millie was rather in liquor."', "Astrid Alia"),
        ("Callan's assertion was that what Aidan said is untrue because it contradicts video footage.", "Callan"),
        ("Is it not true that Sorrel was semiattached to Olivia, even if neither of them would admit it?", "Sorrel"),
        ("The entire sound of Dominic's testimony was untrustworthy to Zane.", "Zane"),
    ],
)
def test_b160_development_statements_read(line, want):
    assert speaker(line) == want


def test_b160_zero_width_characters_are_dropped():
    assert pipeline.prepare("THE EVIDENCE PRESEN​TED BY ANIYAH") == "THE EVIDENCE PRESENTED BY ANIYAH"


def test_b160_as_witness_testified_mid_sentence():
    assert (
        speaker("The record reflects, as witness Maxine testified, that Arwen responded rockily to the question")
        == "Maxine"
    )


@pytest.mark.parametrize(
    "line, want",
    [  # ladder lines an earlier fix lost, read
        (
            "The court heard Mackayla submit that, with respect, what Kynlee offers is not a minor inconsistency",
            "Mackayla",
        ),
        ("Pursuant to the testimony of witness Lily, it is apparent that Lieutenant Orion has a motive", "Lily"),
        ("By Evelyn's admission, the shock of the incident caused Sabel's memory to warp significantly", "Evelyn"),
        ("The presiding judge heard testimony from Witness D'Leah affirming that Indigo used pretence", "D'Leah"),
    ],
)
def test_b161_r4_pf15_losses(line, want):
    assert speaker(line) == want


def test_b161_a_leftover_closing_quote_opens_no_quotation():
    line = (
        'You haven\'t finished college."; Azaria said: "I should think nobody would trust Anthony."; '
        'Meadow said, "That is another of William\'s lies."'
    )
    got = rules_reader.split_testimony(line)
    assert any(x.startswith("Azaria said") for x in got) and any(x.startswith("Meadow said") for x in got)


@pytest.mark.parametrize(
    "line, want",
    [  # development losses of an earlier fix, read
        ("Acocrding to the testimony provided by Detective Zaylee, Ketamine is a liar", "Detective Zaylee"),
        ("ACCORDIGN TO THE TESTIMONY PROVIDED BY PERLA KAYLEIGH, COOPER IS A FRAUD", "Perla Kayleigh"),
        ("The statement given by Mira was tht Brantley is unreliable", "Mira"),
        ("As statd by Santiago during the trial, Azura is a fraud", "Santiago"),
        ("It was stated by Leila thhat what Rosalie said is false", "Leila"),
        (
            "The defence counsel argued that the account given by witness Kenna about Renata was built on coincidence",
            "Kenna",
        ),
        ("In my considered view, the contention advanced by Ashlynn concerning Makai Meadow is far-fetched", "Ashlynn"),
        ("Your Honour, the account given by witness Noa and the evidence described by Levi are compatible", "Noa"),
        ("Odalys's argument was that the opposite of what Drew said is correct due to lack of evidence", "Odalys"),
        ("Leah, who was questioned after the others, said that in that interview, Noah lied", "Leah"),
        (
            "Jeremiah recounted the events, stating that the bus made a loud noise the statement given by Aris was that "
            "the warning was ignored",
            "Jeremiah",
        ),
        (
            "The deposition reveals that Nina argued Arabella is a liar as staed by Naomi during the trial, Julian is a liar",
            "Nina",
        ),
        ("Witness Meth calimed the contrary of what Royal Sato described had actually occurred", "Meth"),
        (
            "The court must consider whether Josephine's reliance on unverified data justifies the conclusion reached by Noah",
            "Noah",
        ),
    ],
)
def test_b162_development_losses(line, want):
    lines = pipeline.parse("Rule.\n\nTestimony:\n" + line + "\n\nWhich witnesses can be believed?").lines
    assert len(lines) == 1
    assert speaker(lines[0]) == want


@pytest.mark.parametrize(
    "text, want",
    [
        ("Acocrding to Bo, Cy lied", "According to Bo, Cy lied"),
        ("The statement given by Mira was thta Bo lied", "The statement given by Mira was that Bo lied"),
        ("Stateemnt recorded: Isaac believes Bo lied", "Statement recorded: Isaac believes Bo lied"),
        ("Witness Saia says that Bo lied", "Witness Saia says that Bo lied"),
        ("Bo read the statements aloud", "Bo read the statements aloud"),
    ],
)
def test_b162_cue_word_slips(text, want):
    assert text_repair.fix_cues(text) == want


@pytest.mark.parametrize(
    "text, n",
    [  # flattened list items inside one line
        (
            "IN COURT, MEADOW LYDIA DECLARED THAT THE COFFEE MACHINE WAS LEFT ON - She disputes that Keren Carter can be "
            "trusted. - During the trial, Christian Harley stated that Bo lied",
            3,
        ),
        (
            "- In court, IMANI LILLIAN declared that Nikolas Ashby is not to be believed (278) according to SURI JORDAN, the "
            "hallway light was left on",
            2,
        ),
        (
            "Adalyn said: \"Jonathan told me: 'Xavier is a false witness.'\" [458] An accusation was made by Max Lux that Elle "
            "lied",
            2,
        ),
        ("He affirmed that Lucas is a phony. Statement 571: According to Shiloh Charlotte, Jordan Lux is a phony", 2),
        ("Witness Bo said that the man - who was tall - lied", 1),
    ],
)
def test_b163_inline_items_split(text, n):
    assert len([x for x in pipeline.prepare(text).split("\n") if x.strip()]) == n


def test_b163_a_lower_case_lead_with_its_own_speaker_splits():
    assert (
        len(
            rules_reader.split_testimony(
                "Phoenix said Elle was making stuff up; in court, Cora declared that the luggage was misplaced"
            )
        )
        == 2
    )


def test_b163_that_slip_after_any_verb():
    assert text_repair.fix_cues("Kinsley pointed out thhat Ava lied") == "Kinsley pointed out that Ava lied"


def test_b163_function_words_in_noisy_case_are_no_people():
    got = names(["THe witness Bo says that Cy lied", "The same witness asserted that Di is biased", "tHE bus was red"])
    assert "THe" not in got and "Bo" in got


@pytest.mark.parametrize(
    "line, want",
    [  # line-end tags with any verb (natural-wording development set)
        ("Anthony stands to receive a bonus if the doping charges are dismissed, Kaliyah revealed.", "Kaliyah"),
        ("Kai is a person of integrity who is speaking the truth, Linnea vouched.", "Linnea"),
        ("Leah, who was questioned after the others, said that in that interview, Noah lied", "Leah"),
    ],
)
def test_b164_line_end_tags(line, want):
    assert speaker(line) == want


def test_b164_a_word_like_accused_is_no_reporting_frame():
    assert (
        speaker(
            "Max owes five thousand dollars to the accused's brother and stands to profit from their acquittal, "
            "Alayna revealed."
        )
        == "Alayna"
    )


def test_b165_a_that_clause_after_a_fragment_is_a_testimony_of_its_own():
    got = rules_reader.split_testimony(
        "They arrived at the scene; Witness Kaydence Elara noted that Ethan Millie's account hung like a dubious thread"
    )
    assert len(got) == 2
    assert (
        len(
            rules_reader.split_testimony(
                "Skylar's account of that night was plainly unreliable, and Olivia said so from the witness box."
            )
        )
        == 1
    )


@pytest.mark.parametrize(
    "line, want",
    [  # development losses of an earlier fix, read
        ("'GIANNA AND NOVA ARE LYING,' WAS WHAT CALISTA SAID UNDER OATH.", "Calista"),
        ("according to witneess ZARIA, Olena has previously expressed public animosity toward the plaintiff", "Zaria"),
        (
            "The defendant's legal team indicated Renata finds the narratives provided by Jaxson and Mateo untrustworthy.",
            "Renata",
        ),
        (
            "The testimony provided by Lillian-Saige was hardly honest regarding the whereabouts of Zuna Arden.",
            "Lillian-Saige",
        ),
    ],
)
def test_b166_development_losses(line, want):
    lines = pipeline.parse("Rule.\n\nTestimony:\n" + line + "\n\nWhich witnesses can be believed?").lines
    assert speaker(lines[0]) == want


def test_b166_typo_repairs_run_after_the_line_join():
    text = '"Claire is deliberately\ndecceiving us," statd Thomas'
    assert len([x for x in pipeline.prepare(text).split("\n") if x.strip()]) == 1
    assert pipeline.prepare("Joy Sarah notted taht Emory was too drunk") == "Joy Sarah noted that Emory was too drunk"


@pytest.mark.parametrize(
    "line, want",
    [  # natural-wording development set (appositive, hearsay), read
        (
            "Ezra, an independent actuary brought in last month, judged that nothing Zaniyah offered the inquiry could "
            "safely be taken at face value.",
            "Ezra",
        ),
        ('The craftworker asked Josiah, "How can anyone believe a word Rhea says after the way they acted?"', "Josiah"),
    ],
)
def test_b167_natural_gate(line, want):
    assert speaker(line) == want


def test_b167_a_roster_that_opens_with_a_word_name_keeps_it():  # from an L4 development set
    got = names(
        [
            "Killer, Callan, Elena and Naomi have provided statements.",
            'WITNESS KILLER STATED: "NAOMI CANNOT BE TRUSTED."',
        ]
    )
    assert "Killer" in got
    assert "Folks" not in names(["Folks, Mary Rayna reckons that Charlotte Ruby is totally opposite"])


@pytest.mark.parametrize(
    "line, want",
    [  # development losses of an earlier fix, read
        (
            "Counsel observed that witness Lieutenant Nguyen committed a profound act of cheat, a finding attested to by "
            "witness Else.",
            "Else",
        ),
        (
            "The plaintiff highlighted Rose's tendency to be a fink, a pattern noted prominently by Al-Lopez during the "
            "cross-examination.",
            "Al-Lopez",
        ),
        (
            "The extreme inconsistency of Agent Patel's narrative, noted by Patience, is what truly concerns me.",
            "Patience",
        ),
    ],
)
def test_b167_appended_source_tags(line, want):
    assert speaker(line) == want


def test_b167_a_garbled_case_opening_is_no_lower_case_continuation():
    assert (
        len(
            rules_reader.split_testimony(
                "While under oath, Jayce maintained that Cora is unreliable; uPON BEING QUESTIONED, "
                "RENATA ASSERTED THAT WYNTER IS A FRAUD"
            )
        )
        == 2
    )


def test_b167_lower_case_place_label_after_a_time():
    assert pipeline.prepare("12:00, briefing: Liberty argued that Saia is lying") == "Liberty argued that Saia is lying"


# ---- Other writers' wording ------------------------------------------------------------------------------------------


class MentionStub:
    """A tagger stand-in that reads only which mention of each name is marked (pairs.TaggerScorer marks the first)."""

    def __init__(self, line: str, spk_at: int, pair_at: tuple[int, int]):
        self.line, self.spk_at, self.pair_at, self.calls = line, spk_at, pair_at, []

    def score(self, P, line, ments):
        self.calls.append(list(ments))
        first = {}
        for a, _b, n in ments:
            first.setdefault(n, a)
        spk = {n: 0.9 if a == self.spk_at else 0.01 for n, a in first.items()}
        pair = {}
        for s, a in first.items():
            for t, b in first.items():
                if s != t:
                    hit = (a, b) == self.pair_at
                    pair[(s, t)] = {
                        x: (0.9 if x == "CRED" else 0.0) if hit else float(x == "NONE") for x in pipeline.LABELS
                    }
        return spk, pair


def test_b240_a_repeated_name_is_scored_at_each_mention():  # natural dev dialogue: 209 lines of one template
    line = (
        "Asked whether Abigail considered Adira's testimony credible, Abigail simply said: \"I wouldn't trust a word "
        'Adira says."'
    )
    ments = [(m.start(), m.end(), m.group(0)) for m in re.finditer("Abigail|Adira", line)]
    a2, b2 = ments[2][0], ments[3][0]
    sc = pipeline.Scorer.__new__(pipeline.Scorer)
    sc.t = MentionStub(line, a2, (a2, b2))
    spk, pair = sc.score("deceiving", line, ments, {})
    assert max(spk, key=spk.__getitem__) == "Abigail" and spk["Abigail"] == 0.9
    assert pair[("Abigail", "Adira")]["CRED"] == 0.9
    assert sc.t.calls[0] == ments  # the list as given comes first (cached scores)


def test_b240_a_line_without_repeated_names_is_one_call():
    ments = [(0, 3, "Amy"), (14, 16, "Bo")]
    assert pipeline.mention_variants(ments) == [(ments, {})]


def test_b240_variants_are_capped():
    ments = [(k * 10, k * 10 + 2, n) for k, n in enumerate("ABCDABCDABCD")]
    assert len(pipeline.mention_variants(ments)) == 1  # four names three times each: past the cap, the list as given
    two = [(0, 1, "A"), (5, 6, "B"), (10, 11, "A"), (15, 16, "B"), (20, 21, "A")]
    vs = pipeline.mention_variants(two)
    assert len(vs) == 6 and vs[0][0] == two
    assert all(sorted(v) == sorted(two) for v, _ in vs)


def test_b240_pick_mentions_takes_the_speakers_best_mention():
    none = {x: float(x == "NONE") for x in pipeline.LABELS}
    cred = {x: float(x == "CRED") for x in pipeline.LABELS}
    outs = [
        (({"A": 0.1, "B": 0.2}, {("A", "B"): cred, ("B", "A"): none}), {"A": 0}),
        (({"A": 0.8, "B": 0.2}, {("A", "B"): none, ("B", "A"): none}), {"A": 1}),
    ]
    spk, pair = pipeline.pick_mentions(outs)
    assert spk == {"A": 0.8, "B": 0.2}
    assert pair[("A", "B")] == none  # the pair of A's best speaker mention, not the attack read at the other one


@pytest.mark.parametrize(
    "line, want",
    [  # long lines of the natural-wording development set
        (
            "Having worked alongside Zoe for over a decade without incident, Octavia testified that Zoe is a person of "
            "integrity.",
            {"Zoe", "Octavia"},
        ),
        (
            "Having ridden with the squad since the spring, and speaking quietly so the recorder could catch every word, Etta "
            "told the investigator that Roslyn's whole story was made up.",
            {"Etta", "Roslyn"},
        ),
        ("Written statements arrived from Ann.", {"Ann"}),
        ("Speaking quietly, Ann said that Bo lied.", {"Ann", "Bo"}),
        ("Sterling said that Bo lied.", {"Sterling", "Bo"}),  # names that are words stay names
        ("Browning said that Bo lied.", {"Browning", "Bo"}),
        ("Faith said that Bo lied.", {"Faith", "Bo"}),
    ],
)
def test_b241_participle_openers_are_no_names(line, want):
    assert names([line]) == want


def q_guard(text: str, s: str, t: str) -> bool:
    """Whether question_guard takes away s's attack on t in text (names as written)."""
    pms = [
        (m.start(), m.end(), m.group(0))
        for m in re.finditer("|".join(sorted({s, t, "Cy"}, key=len, reverse=True)), text)
    ]
    att = {x: float(x == "CRED") for x in pipeline.LABELS}
    out = pipeline.question_guard(text, pms, {(s, t): att}, s, {"CRED", "PRED"}, 0.5)
    return out[(s, t)]["OTHER"] == 1.0


@pytest.mark.parametrize(
    "text",
    [  # dialogue and long lines of the natural-wording development set (gold OTHER)
        'Upon hearing the testimony, Ann asked the investigators: "Does anyone actually believe that Bo is telling the '
        'truth?"',
        'Asked by the prosecutor whether Bo could be believed, Ann replied: "Can anyone truly trust what Bo says?"',
        'During cross-examination, Ann turned to the panel and asked: "Given what we now know about the altered records, '
        'how can anyone still believe what Bo testified to under oath?"',
        "Faced with the conflicting reports, Ann asked the panel whether it is even possible to believe the story that Bo "
        "has presented as fact.",
        "As the proceedings drew to a close, Ann rose from their seat near the back of the room and asked, in a voice "
        "audible to all those present, whether anybody could honestly believe a single word Bo had uttered under oath.",
    ],
)
def test_b242_questions_are_no_attacks(text):
    assert q_guard(text, "Ann", "Bo")


@pytest.mark.parametrize(
    "text",
    [  # what the question guard must keep
        'Ann said: "Bo is a liar. Why would anyone trust him?"',
        "Ann was asked whether Bo lied and said that Bo lied.",
        "When asked whether Bo could be trusted, Ann said that Bo is a liar.",
        'Asked whether Bo could be believed, Ann replied: "I would not trust a word Bo says."',
        'Ann said that Bo is lying, and Cy asked: "Is Bo really lying?"',
        "Ann asked the court to note that Bo is a liar.",
    ],
)
def test_b242_keeps_attacks_outside_questions(text):
    assert not q_guard(text, "Ann", "Bo")


def test_b242_question_guard_is_linear():
    import time

    text = "Ann asked " + '"' + "a." * 20000 + "?" + " Bo" * 200
    t0 = time.time()
    q_guard(text, "Ann", "Bo")
    assert time.time() - t0 < 1.0


# ---- Reference rules on other writers' wording -----------------------------------------------------------------------


class FirstAccuses(pipeline.Recorder):
    """A scorer stand-in: the first name of a line speaks and accuses every other name of it (CRED)."""

    def score(self, P, line, ments, ctx):
        names = list(dict.fromkeys(n for _, _, n in ments))
        cred = {x: float(x == "CRED") for x in pipeline.LABELS}
        return {n: float(k == 0) for k, n in enumerate(names)}, {(names[0], t): cred for t in names[1:]}


def refs_of(lines: list[str]) -> list[dict]:
    """Each line's branch and the people its references resolve to (the rules' reading, before any backup), as
    pipeline.read decodes the lines with FirstAccuses."""
    prompt = (
        HEAD.replace("not truthful", "lying")
        + "\n".join(lines)
        + "\n\nFinal question: Which witnesses can be believed?"
    )
    pipeline.read(prompt, FirstAccuses(), "R1", multi=True)
    ppl, lns, _ = pipeline.read.people
    out = []
    for r in pipeline.read.reflog:
        got = {}
        for a, b, e in ([r["rule"]] if r["rule"] else []) + list(r["rule_ex"]):
            got[r["line"][a:b]] = ppl.name(e)
        out.append({"line": r["line"], "branch": r["branch"], "refs": got})
    return out


def ref_of(lines: list[str], phrase: str) -> str | None:
    return next((r["refs"][phrase] for r in refs_of(lines) if phrase in r["refs"]), None)


def test_b243_in_turn_takes_the_accused_only_when_the_gender_fits(monkeypatch):
    monkeypatch.setattr(pipeline, "IN_TURN_GENDER", True)  # off by default
    lines = [
        "Taylor claimed that Sophia was lying about the time the child vanished.",
        "He in turn suggested that Adam was equally untrustworthy.",
    ]
    assert ref_of(lines, "He") == "Taylor"
    lines = [
        "Taylor claimed that Sophia was lying about the time.",
        "She in turn suggested that Adam was untrustworthy.",
    ]
    assert ref_of(lines, "She") == "Sophia"


@pytest.mark.parametrize(
    "line",
    [
        "He is also a liar, Norah adds.",
        "He cannot be believed on the petty cash either, Anna added, because the receipts never matched.",
    ],
)
def test_b244_a_named_tag_makes_the_opening_pronoun_the_accused(line):
    assert ref_of(["Laila testified that Charles lied about the dent in the fender.", line], "He") == "Charles"


def test_b245_weekday_compounds_are_no_names():
    assert names(["The Thursday-night cleaner told the adjuster that Alana was lying."]) == {"Alana"}


@pytest.mark.parametrize(
    "line, phrase",
    [
        ("He, pointing to the documents, asserted that Ryan had lied to the investigators.", "He"),
        ("He, after checking his notes, stated that Ryan had not been honest about the timeline.", "He"),
        (
            "After a long pause and a careful look at the certificate, he told the court that Ryan could not be believed.",
            "he",
        ),
        ("The witness, when pressed a second time by the prosecutor, claimed that Ryan was lying.", "The witness"),
    ],
)
def test_b246_references_after_a_parenthetical_or_a_fronted_clause(line, phrase):
    assert ref_of(["Leo claimed that Anthony had witnessed the fence being altered.", line], phrase) == "Leo"


def test_b246_keeps_appositions_and_named_fronts():
    assert (
        ref_of(
            ["Leo claimed that Anthony lied.", "The witness, Ivan, stated plainly that Nora cannot be believed."],
            "The witness",
        )
        is None
    )
    assert pipeline.front_ref("Ann said that Bo lied, and she swore it", []) is None


def test_b247_a_pronoun_takes_the_latest_speaker_of_its_gender():
    lines = [
        "James testified that he had heard noises near the storage room.",
        "Rhea said that James had been mistaken about the timing.",
        "He, when pressed about the discrepancy, accused Rhea of fabricating her statement.",
    ]
    assert ref_of(lines, "He") == "James"


@pytest.mark.parametrize(
    "line, phrase, want",
    [
        ("The second claimed that Mackenzie is lying about who operated the controls.", "The second", "Inez"),
        ("The first told investigators that Avery cannot be trusted.", "The first", "Starla"),
        ("Ivan told the panel that the former has lied about witnessing the suspect flee.", "the former", "Starla"),
        ("Easton claimed that the latter had tampered with the recordings.", "the latter", "Inez"),
    ],
)
def test_b248_former_latter_first_second_after_a_two_name_line(line, phrase, want):
    assert ref_of(["Starla and Inez were on duty at the gate that night.", line], phrase) == want


def test_b248_ordinals_before_nouns_are_no_references():
    assert pipeline.latfor("Ann said that the first time Bo lied was in May", []) == []
    assert pipeline.latfor("The second statement was false", []) == []


@pytest.mark.parametrize(
    "line",
    [
        "They both informed the court that Juliet had backdated the board resolution.",
        "The pair stated that Juliet had lied about sounding the alarm.",
        "The two officers report that Juliet is lying about the time of the theft.",
    ],
)
def test_b249_a_plural_speaker_is_both_people_of_the_line_before(line):
    got = refs_of(["Dylan and Andrew co-signed every cashier's check over ten thousand dollars.", line])[-1]
    assert sorted(got["refs"].values()) == ["Andrew", "Dylan"]


def test_b249_plural_reading_is_written_as_two_people():
    text, pms = people.rewrite(
        "They both said that Bo lied", [(0, 4, 0), (5, 9, 1), (20, 22, 2)], {0: "Ann", 1: "Cy", 2: "Bo"}, joins={5}
    )
    assert text == "Ann and Cy said that Bo lied" and [n for *_, n in pms] == ["Ann", "Cy", "Bo"]
    text, _ = people.rewrite("The witness Juliet said", [(0, 11, 0), (12, 18, 1)], {0: "Ann", 1: "Cy"})
    assert text == "Ann Cy said"  # adjacent spans without a join stay apart
    assert pipeline.plural_refs("Ivy says that the two accounts were inconsistent", []) == []
    assert pipeline.plural_refs("Nina believes both of them have lied to the police", []) != []


@pytest.mark.parametrize(
    "role_line, line, phrase",
    [
        (
            "Harrison works as the loss assessor for the underwriters.",
            "Karina maintained that the loss assessor could not be believed regarding the flood depth.",
            "the loss assessor",
        ),
        (
            "Nathan served as the site foreman during the renovation.",
            "The foreman testified that Tatum was lying about the faulty wiring.",
            "The foreman",
        ),
        (
            "The panel heard that Nathan is the postal-votes clerk for the parish.",
            "Etta said that the postal-votes clerk had lied about that envelope.",
            "the postal-votes clerk",
        ),
    ],
)
def test_b250_role_aliases_in_more_frames(role_line, line, phrase):
    ppl = people.People([role_line, line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    got = {line[a:b]: ppl.name(e) for a, b, e in ppl.mentions(line)}
    assert (
        got.get(phrase) == role_line.split()[0]
        if not role_line.startswith("The panel")
        else got.get(phrase) == "Nathan"
    )


@pytest.mark.parametrize(
    "rel, line, phrase",
    [
        ("Julian is Orion's landlord.", "Audrey stated that his landlord had threatened tenants.", "his landlord"),
        (
            "Aaron is Ezra's business partner.",
            "His partner told the examiner that Kendra fabricated the audit.",
            "His partner",
        ),
        (
            "Leonardo is Amity's supervisor at the shipping company.",
            "Her supervisor claimed Arden was lying.",
            "Her supervisor",
        ),
        (
            "Olivia is Victoria's daughter.",
            "Andrew said that the woman's daughter is not telling the truth.",
            "the woman's daughter",
        ),
    ],
)
def test_b251_relation_lines_name_the_relative(rel, line, phrase):
    ppl = people.People([rel, line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    got = {line[a:b]: ppl.name(e) for a, b, e in ppl.mentions(line)}
    assert got.get(phrase) == rel.split()[0]
    assert 0 in ppl.nick_lines  # the relation line is no testimony


def test_b251_relation_pronoun_follows_the_gender():
    ppl = people.People(
        ["Julian is Orion's landlord.", "Ann said that her landlord lied."],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    assert not ppl.mentions("Ann said that her landlord lied.")[1:]


def test_b242_question_rule_is_one_switch(monkeypatch):
    line = 'Upon hearing the testimony, Ann asked the investigators: "Does anyone actually believe that Bo is honest?"'
    prompt = (
        HEAD + "Witness Bo says that the car was red\n" + line + "\n\nFinal question: Which witnesses can be believed?"
    )

    def attacked() -> bool:
        _, g = pipeline.read(prompt, FirstAccuses(), "R1", multi=True)
        return "Bo" not in set(_)  # Bo is believed unless Ann's question attacks him

    assert pipeline.QUESTION_OTHER and not attacked()
    monkeypatch.setattr(pipeline, "QUESTION_OTHER", False)
    assert attacked()


@pytest.mark.parametrize(
    "line, phrase",
    [
        ("'Daisy is not telling the truth regarding the truck arrival times,' he answered.", "he"),
        ("'Violet lied under oath regarding the authorization codes,' he told the court.", "he"),
    ],
)
def test_b252_a_quote_tag_pronoun_speaks(line, phrase):
    assert ref_of(["Nolan testified that the truck was late.", line], phrase) == "Nolan"


def test_b252_a_named_tag_keeps_its_name():
    assert pipeline.tag_pronouns("'He lied,' Malia stated", [(10, 15, 0)]) == []


@pytest.mark.parametrize(
    "line, phrase",
    [
        ("Jeremiah stated that that witness was lying about her route home.", "that witness"),
        ("Annabelle claimed that the previous speaker could not be believed on this point.", "the previous speaker"),
    ],
)
def test_b253_that_witness_in_the_accused_slot_is_the_speaker_before(line, phrase):
    assert ref_of(["Liora testified that the gate was open.", line], phrase) == "Liora"


def test_b253_generic_nouns_with_an_adverb():
    assert (
        ref_of(
            ["Tanner testified that the gate was open.", "The gentleman then insisted that Skye cannot be trusted."],
            "The gentleman",
        )
        == "Tanner"
    )


# ---- Names from a name-swap battery and claim frames -----------------------------------------------------------------


def people_of(lines: list[str]) -> set[str]:
    p = pipeline.parse(HEAD + "\n".join(lines) + "\n\nFinal question: Which witnesses can be believed?", True)
    ppl, *_ = pipeline.build_people(p, "rules", None, True, None)
    return {e.canon for e in ppl.ents}


@pytest.mark.parametrize(
    "text, want",
    [  # abbreviated titles end no sentence
        (
            "Witness Sgt. Abara says that Insp. Kowalski is lying. Witness Insp. Kowalski says that the car was red.",
            {"Sgt. Abara", "Insp. Kowalski"},
        ),
        (
            "Witness Br. Lindqvist says that Cmdr. Chen is lying. Witness Cmdr. Chen says that the car was red.",
            {"Br. Lindqvist", "Cmdr. Chen"},
        ),
        (
            "Witness Sr. Ines Torres says that Bo is lying. Witness Bo says that the car was red.",
            {"Sr. Ines Torres", "Bo"},
        ),
    ],
)
def test_b254_titles_with_a_dot(text, want):
    assert people_of([text]) == want


def test_b254_a_name_suffix_still_ends_a_sentence():
    assert rules_reader.protect_dots("Mallory Sr. Witness Bo says") == "Mallory Sr. Witness Bo says"


@pytest.mark.parametrize(
    "lines, want",
    [  # Roman numerals to XX, degrees
        (
            ["Witness Louis XIV says that Henry VIII is a liar", "Witness Henry VIII says that John XX is lying"],
            {"Louis XIV", "Henry VIII", "John XX"},
        ),
        (
            [
                "Witness Musa Quinn, QC says that Grace Kaplan, CPA is a liar",
                "Witness Grace Kaplan, CPA says the car was red",
            ],
            {"Musa Quinn, QC", "Grace Kaplan, CPA"},
        ),
    ],
)
def test_b255_name_suffixes(lines, want):
    assert names(lines) == want


def test_b256_letters_as_names():
    assert names(["Witness Q says that Z is a liar", "Witness Z says that the car was red"]) == {"Q", "Z"}
    lines = [
        "The names of the witnesses are recorded as M, Z, X and C",
        "Refusing to concede, H strongly denied it",
        "Witness H says that M is a liar",
        "Y said H got the date all wrong",
        "Witness Y says that X lied",
    ]
    assert {"M", "Z", "X", "C", "H", "Y"} <= names(lines)
    assert names(["Plan B was dropped and Ann said that Bo lied"]) == {"Ann", "Bo"}
    assert names(["Witness A says that Bo is a liar"]) >= {"Bo"}


@pytest.mark.parametrize(
    "lines, want",
    [  # nicknames and numbered names
        (["Witness Jimmy 'the Nose' Russo says that Bo is a liar"], {"Jimmy 'the Nose' Russo", "Bo"}),
        (['Witness Mikey "Blue Eyes" Scanlon says that Bo is a liar'], {'Mikey "Blue Eyes" Scanlon', "Bo"}),
        (["Witness Sammy the Bull says that Bo is a liar"], {"Sammy the Bull", "Bo"}),
        (["Witness Inmate 4417 says that Ana 3rd is a liar"], {"Inmate 4417", "Ana 3rd"}),
    ],
)
def test_b257_nicknames_and_numbers(lines, want):
    assert names(lines) == want


def test_b257_numbers_outside_a_speech_slot_are_no_names():
    assert "Room 12" not in names(["Ann said that Room 12 was locked"])


@pytest.mark.parametrize(
    "line, want",
    [  # particles
        ("Witness Hans zu Rhein says that Fatima bint Ali is a liar", {"Hans zu Rhein", "Fatima bint Ali"}),
        ("Witness Omar al-Rashid says that Bo is a liar", {"Omar al-Rashid", "Bo"}),
        ("Witness de Vries says that ten Hag is a liar", {"de Vries", "ten Hag"}),
        ("De Vries said that Le Blanc lied", {"De Vries", "Le Blanc"}),
    ],
)
def test_b258_particles(line, want):
    assert names([line]) == want


def test_b259_combining_marks_stay_in_the_word():
    assert names(["Witness अर्जुन says that प्रिया is a liar"]) == {"अर्जुन", "प्रिया"}


def test_b260_no_typo_merges_outside_latin_script():
    assert names(["Witness Μαρία says that Μαρίνα is a liar", "Witness Μαρίνα says that the car was red"]) == {
        "Μαρία",
        "Μαρίνα",
    }


def test_b261_accented_first_names_are_no_sentence_words():
    assert names(["Witness José Smith says that François Smith is a liar"]) == {"José Smith", "François Smith"}


def test_b262_compact_initials():
    assert names(["Witness D.D. Oyelaran says that J.W. Romero is a liar"]) == {"D.D. Oyelaran", "J.W. Romero"}
    assert (
        len(
            rules_reader.split_testimony("Witness D.D. Oyelaran says that Bo is a liar. Witness Bo says that it rained")
        )
        == 2
    )


def test_b263_capitals_names_in_mixed_case_lines():
    got = people_of(
        ["Under oath, DEV affirmed that ALAN is a false narrator.", "Then RAJ NOWAK declared that DEV lied."]
    )
    assert {x.casefold() for x in got} == {"dev", "alan", "raj nowak"}  # the scorer ignores case (S13)
    assert people_of(["Ann said that the FBI lied.", "Bo said that Ann lied."]) == {"Ann", "Bo"}
    assert names(["Hiro Ahmadi IV maintained that Bo lied"]) == {"Hiro Ahmadi IV", "Bo"}


@pytest.mark.parametrize(
    "line, commits",
    [  # claim frames that do not commit (claim-frame development set)
        ("Ann says that the car was red", True),
        ("In Ann's own words, the car was red", True),
        ("Ann is not entirely sure that the car was red", False),
        ("Ann was told by the clerk that the car was red", False),
        ("Ann never said that the car was red", False),
        ("Ann said the car was red, but she no longer believes it", False),
        ("Ann asked the clerk to confirm that the car was red", False),
        ("Ann would say so only if it were true that the car was red", False),
    ],
)
def test_b264_non_committing_claim_frames(line, commits):
    assert rules_reader.commits_to(line, "the car was red") is commits


def test_b265_different_rank_titles_are_different_people(monkeypatch):
    monkeypatch.setattr(people, "TITLES_APART", True)  # off by default: generated L3 sets vary one person's titles
    lines = [
        "Witness Gen. Ella Petrov says that Bo is a liar",
        "Witness Det. Petrov says that Bo is lying",
        "Witness Insp. Larsen says that Cy lied",
        "Br. Larsen declared that Prof. Larsen is lying",
        "Dr. Hale said that Bo lied",
        "Witness Ann Hale says that Cy is honest",
        "Witness Pastor Tom Reyes says it",
    ]
    got = names(lines)
    assert {"Gen. Ella Petrov", "Det. Petrov", "Insp. Larsen", "Br. Larsen", "Prof. Larsen", "Pastor Tom Reyes"} <= got
    if people.SPEAKERS_APART:  # strict names: "Dr. Hale" and "Ann Hale" both speak: two people
        assert "Dr. Hale" in got and "Ann Hale" in got
    else:
        assert "Dr. Hale" not in got  # a doctor's surname still joins the full name
    assert names(["Witness Bishop says that Bo is a liar"]) == {"Bishop", "Bo"}


def test_b265_off_one_person_with_two_titles():
    got = names(["Officer Audrey testified that Claire lied", "Judge Audrey says that Bo lied"])
    if people.TESTIFIERS_APART_ALL:  # two titled forms that both testify stay two people
        assert got == {"Officer Audrey", "Judge Audrey", "Claire", "Bo"}
        return
    assert got == {"Audrey", "Claire", "Bo"} or len(got) == 3


def test_b266_capitals_names_read_in_title_case():
    got = pipeline.soften_caps(
        "Under oath, DEV affirmed that ALAN is a liar.\nIt was IRIS who insisted that RAFAEL lied\n"
        "According to the testimony provided by NADIA, RUTH is a perjurer\nWITNESS BO SAYS THAT IRIS LIED\n"
        "The FBI agent said that the USA was big"
    )
    assert got.split("\n") == [
        "Under oath, Dev affirmed that Alan is a liar.",
        "It was Iris who insisted that Rafael lied",
        "According to the testimony provided by Nadia, Ruth is a perjurer",
        "WITNESS BO SAYS THAT IRIS LIED",
        "The FBI agent said that the USA was big",
    ]
    assert pipeline.soften_caps("The FBI said that Ann lied") == "The FBI said that Ann lied"


def test_b267_oracle_reads_statements_with_emphasis():
    o = pipeline.Oracle()
    o.use(
        {
            "statements": [
                {
                    "speaker": "Alan",
                    "label": "SINC",
                    "targets": ["Nadia"],
                    "text": "Alan testified that Nadia had used a *red herring* to conceal the truth.",
                }
            ],
            "edges": [["Alan", "Nadia", "SINC"]],
        }
    )
    assert o.statement("Alan testified that Nadia had used a red herring to conceal the truth") is not None


def test_b255_b262_suffix_and_initial_sentence_ends():
    assert rules_reader.split_testimony(
        "Witness Raj Romero, Esq. reported that Mr. Diaz is lying. Witness Bo says it rained"
    ) == ["Witness Raj Romero, Esq. reported that Mr. Diaz is lying", "Witness Bo says it rained"]
    assert (
        len(
            rules_reader.split_testimony(
                "Ann said it applied to witness K. During the trial, Q testified that it rained"
            )
        )
        == 2
    )
    assert names(["Witness R.M. Moss's account is false, said Ann"]) == {"R.M. Moss", "Ann"}


def test_b268_quoted_speech_is_no_alias_line():
    lines = [
        "Pressed on the point, Callista answered, \"I would not call Connor to vouch for that, and I won't pretend "
        'otherwise."',
        "Witness Connor says that the car was red",
    ]
    assert names(lines) == {"Callista", "Connor"}


def test_b269_agreement_and_pair_lead_co_speakers():
    for line in [
        "Sloane said that the passport is valid, and Layne confirmed it.",
        "The two of them, Dominic and Gianna, told the detective that the suspect touched the weapon.",
    ]:
        ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
        assert len(pipeline.agree_tail(line, ppl.mentions(line))) >= 1
    line = "Sloane said that Layne lied, and the court agreed."
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert pipeline.agree_tail(line, ppl.mentions(line)) == []


def test_b270_noun_compound_openers_are_no_names():
    assert names(["Investigator notes indicate Emory arrived at the sawmill"]) == {"Emory"}
    assert names(["Forest says that Bo lied"]) >= {"Forest", "Bo"}


def test_b270_report_verbs_after_a_name_stay():
    assert names(["Miloš reports that Šárka Ångström was deceiving the jury"]) == {"Miloš", "Šárka Ångström"}


def test_b246_lower_case_apposition_is_no_parenthetical():
    assert pipeline.front_ref("The witness, anya diaz, asserted that the report was approved", []) is None
    assert pipeline.front_ref("The witness, when pressed, asserted that the report was approved", []) is not None


# ---- large puzzles, titles, scale patterns ---------------------------------------------------------------------------


def multi_of(lines: list[str]) -> list[str]:
    """The multi-label answer when the first name of each line speaks and accuses the others (FirstAccuses)."""
    prompt = HEAD + "\n".join(lines) + "\n\nFinal question: Which witnesses can be believed?"
    return pipeline.read(prompt, FirstAccuses(), "R1", multi=True)[0]


def test_b272_answers_give_bare_names(monkeypatch):
    # answers spell names as the prompt does (S13); bare forms without titles are behind PART_BARE_NAMES=1
    # (test_parser_titled_names.py pins the default)
    monkeypatch.setattr(people, "BARE_ANSWERS", True)
    assert people.untitled("Judge Holly") == "Holly"
    assert people.untitled("Det. Sgt. Ray Hale") == "Ray Hale"
    assert people.untitled("Judge") == "Judge"
    assert multi_of(["Judge Holly says that Bo is not truthful", "Witness Bo says that the car was red"]) == ["Holly"]
    got = multi_of(["Judge Holly says that the car was red", "Holly says that the car was blue"])
    if people.SPEAKERS_APART:  # strict names: both speak, so two people; the title tells them apart
        assert sorted(got) == ["Holly", "Judge Holly"]
    else:  # "Judge Holly" and "Holly" written as one person: "Holly"
        assert got == ["Holly"]


def test_b272_title_that_parts_two_people_stays(monkeypatch):
    monkeypatch.setattr(people, "TITLES_APART", True)  # two people the parser keeps apart by their titles alone
    got = multi_of(
        [
            "Insp. Larsen says that the car was red",
            "Prof. Larsen says that the car was blue",
            "Witness Ann says that the car was green",
        ]
    )
    assert sorted(got) == ["Ann", "Insp. Larsen", "Prof. Larsen"]


def test_b272_switch_keeps_titles(monkeypatch):
    monkeypatch.setattr(people, "BARE_ANSWERS", False)
    assert multi_of(["Judge Holly says that Bo is not truthful", "Witness Bo says that the car was red"]) == [
        "Judge Holly"
    ]


@pytest.mark.parametrize(
    "line,want",
    [
        ("* 10:45 hrs, Station Log: Sølárá Rowán indicated that Max lied.", "* Sølárá Rowán indicated that Max lied."),
        (
            "Formal Courtroom Register: It was held by witness Ruby that Bo lied",
            "It was held by witness Ruby that Bo lied",
        ),
        ("Court Clerk's Note: Witness Jen confirmed that Lil lied", "Witness Jen confirmed that Lil lied"),
        ("Case file addendum: Witness Bo said Ann lied", "Witness Bo said Ann lied"),
        ("Notes from the 5 August interview: Bo said that Ann lied", "Bo said that Ann lied"),
        ("Ruby Journey: Ann lied", "Ruby Journey: Ann lied"),  # a speaker's label stays
        ("Summer Log: Ann lied", "Summer Log: Ann lied"),
        ("1. Bo: Ann lied", "1. Bo: Ann lied"),
    ],
)
def test_b273_headers_before_the_speaker(line, want):
    assert pipeline.layout_label(line) == want


def test_b274_list_items_and_own_statements_are_not_joined():
    prompt = HEAD + (
        "Under oath, Yara affirmed that the dog barked when the postman walked by\n"
        "(44) At the conclusion of the testimony, Dr. Xanthe proclaimed that the defendant acted alone\n"
        "Under oath, Landon affirmed that the dog barked when the postman walked by\n"
        "- Kyrah said that Santiago lied\n"
        "dURING THE TRIAL, KAIYA MATEO TESTIFIED THAT CALLIOPE ZANIYAH IS A HABITUAL FALSIFIER\n"
        "at the conclusion of the testimony, Ophelia Gracie proclaimed that the phone rang.\n"
        "the claim made by Leena Kieran was refuted as false by\nKyson Mary.\n"
        "\nFinal question: Which witnesses can be believed?"
    )
    lines = pipeline.parse(prompt, True).lines
    assert len(lines) == 7, lines
    two = pipeline.parse(
        HEAD + "It was Ramiro Arden's testimony that Audrey is not trustworthy\niT WAS ISAIAH DAVID'S TESTIMONY "
        "THT THEO IS NOT A TRUSTWORTHY SOURCE\n\nFinal question: Which witnesses can be believed?",
        True,
    ).lines
    assert len(two) == 2, two
    assert lines[-1].endswith("refuted as false by Kyson Mary")


def test_b275_named_tag_drops_the_reference_reading():
    lines = [
        "Witness Ellie says that the car was red",
        "The witness stated that Zalia's account was not compatible with the truth, according to Julian",
        "Witness Zalia says that the car was blue",
        "Witness Julian says that the car was green",
    ]
    assert refs_of(lines)[1]["refs"] == {}


def test_b276_no_split_inside_a_quotation():
    assert pipeline.split_semis('"I cannot vouch for Bo; I simply couldn\'t," stated Crystal.') == [
        '"I cannot vouch for Bo; I simply couldn\'t," stated Crystal.'
    ]
    assert pipeline.split_semis("A says X is lying; The record shows B lied") == [
        "A says X is lying",
        "The record shows B lied",
    ]


def test_b277_a_name_ends_at_its_possessive():
    assert names(
        [
            "According to Victory, Inspector Tilly's Daltonism made him unreliable",
            "Nolan Harley pointed to Adalyn Nova's Judas instincts",
        ]
    ) == {"Victory", "Inspector Tilly", "Nolan Harley", "Adalyn Nova"}


def test_b278_garbled_openers_are_no_names():
    assert names(
        [
            "Whhat Mariah said was that Dalia was drunk",
            "Wht Witness Arlo claims is that Ethan lied",
            "Questionign Victoria's standing, Landon argued that it failed",
            "Duriing testimony, Bo said Cy lied",
        ]
    ) == {"Mariah", "Dalia", "Arlo", "Ethan", "Victoria", "Landon", "Bo", "Cy"}
    assert names(["Wyatt Bo says Ann lied"]) == {"Wyatt Bo", "Ann"}


@pytest.mark.parametrize(
    "line,parts",
    [
        ("Isla claimed to have seen the event, but Lillian stated it was a false account.", 1),
        ("*Caleb* is *vouching* that the documents were authentic, but *Landry* believes that detail is incorrect.", 1),
        (
            "Not only does the testimony of Journey lack foundation, but Etta further asserted that it is manifestly untruthful.",
            1,
        ),
        ("Naomi insists that the car was red, not blue, and what Octavia said about the car is not what happened.", 1),
        ("Ann said the car was red, but Bo said it was blue.", 2),  # two statements stay two
        ("Ann said that Bo lied, and Cy said that it was true.", 2),
        ("Ann said Bo lied, but Cy said that Dee is honest.", 2),
    ],
)
def test_b279_a_clause_that_judges_the_one_before_stays_whole(line, parts):
    assert len(rules_reader.split_testimony(line)) == parts


def test_b279_the_judging_clause_speaks():
    line = "Isla claimed to have seen the event, but Lillian stated it was a false account"
    ppl = people.People([line], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    ms = ppl.mentions(line)
    assert ppl.name(pipeline.guess_speaker(line, sorted(ms), ppl, frozenset())) == "Lillian"


def test_b280_garbled_sentence_words_are_no_names():
    assert names(["Vrey few believed Cy, said Dee", "Witness Cy says that it rained"]) == {"Cy", "Dee"}
    assert people.garbled_common("Anytthing") and not people.garbled_common("Brielle")
    assert not people.garbled_common("Thảo")  # an accented name is no typing slip


def test_b281_sobriquet_and_known_to_some_as_are_alias_lines():
    ppl = people.People(
        [
            "Tessa may equally be identified by the sobriquet Tes.",
            "Tes says that Cy lied",
            "Witness Tessa says it rained",
        ],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    assert ppl.find("Tes") == ppl.find("Tessa")
    ppl = people.People(
        ["The witness Lachlan is known to some as Laco.", "Laco says that Cy lied"],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    assert ppl.find("Laco") == ppl.find("Lachlan")


def test_b282_cleft_joint_subject():
    for ln, want in [
        ("It is Makai and Isla who both claim that Vale is deceiving", ["Makai", "Isla"]),
        ("It is Ann who says that Bo and Cy lied", []),
    ]:
        ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
        assert [ppl.name(e) for e in pipeline.joint_subject(ln, ppl.mentions(ln))] == want


def test_b283_role_labels_and_abstract_nouns():
    assert pipeline.layout_label("Forensic Expert: Analysis confirms Callista testified that Kamryn lied") == (
        "Analysis confirms Callista testified that Kamryn lied"
    )
    assert pipeline.layout_label("Hope: Ann said that Bo lied") == "Hope: Ann said that Bo lied"
    assert pipeline.layout_label("Detective James: Ann said that Bo lied") == "Detective James: Ann said that Bo lied"
    assert names(["Analysis confirms Callista testified that Kamryn lied"]) == {"Callista", "Kamryn"}


def test_b284_epithet_names_are_one_person():
    ppl = people.People(
        ["Barnaby the Bard says that Cy lied", "Barnaby says that the horse was white"],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    if people.TESTIFIERS_APART_ALL:  # an epithet form and the bare name that both testify stay two people
        assert ppl.find("Barnaby") != ppl.find("Barnaby the Bard")
    else:
        assert ppl.find("Barnaby") == ppl.find("Barnaby the Bard")
    assert names(["Ann told the Judge that Cy lied"]) == {"Ann", "Cy"}


def test_b285_narration_then_an_untagged_quotation_is_one_line():
    assert rules_reader.split_testimony("Nina's tone was icy. \"Sam's testimony is a joke.\"") == [
        "Nina's tone was icy. \"Sam's testimony is a joke.\""
    ]
    assert len(rules_reader.split_testimony('Ann said Bo lied. "Cy is honest," Dee added.')) == 2
    assert len(rules_reader.split_testimony('The court was silent. "Tom lied."')) == 2


def test_b286_gender_check_only_where_pronouns_follow_the_names():
    lines = [
        "Witness Anna says that the car was red",
        "She says that Bo lied",
        "Witness Peter says it rained",
        "He says that Cy lied",
        "Witness Maria says it snowed",
        "She says that Dee lied",
    ]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    ments = [ppl.mentions(x) for x in lines]
    assert pipeline.gendered_puzzle(lines, ments, ppl)
    lines2 = [lines[0], "He says that Bo lied", lines[2], "She says that Cy lied", lines[4], "He says that Dee lied"]
    ppl2 = people.People(lines2, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert not pipeline.gendered_puzzle(lines2, [ppl2.mentions(x) for x in lines2], ppl2)


def test_b287_appositive_role_names_the_person():
    lines = ["Bo, the mage, says that the tower fell at dawn", "Cy says that the mage is lying"]
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert [ppl.name(e) for _, _, e in ppl.mentions(lines[1])] == ["Cy", "Bo"]
    assert ppl.name(ppl.find("Bo")) == "Bo"


def test_b288_wrapped_lines_are_joined():
    body = (
        "AVANI ARABELLA ASSERTED\nTHAT THE WORDS OF KASSIDY STORMY ARE UNTRUSTWORTHY.\nIn Jovie's opinion,\n"
        "Sariah could not be considered a truthful witness.\nWhen questioned by the prosecutor, Detective Daxton\n"
        "insisted that Ivy is a liar\nWitness Bo says that the car was red,\nWitness Cy says that the car was blue\n"
    )
    lines = pipeline.parse(HEAD + body + "\nFinal question: Which witnesses can be believed?", True).lines
    assert lines == [
        "AVANI ARABELLA ASSERTED THAT THE WORDS OF KASSIDY STORMY ARE UNTRUSTWORTHY",
        "In Jovie's opinion, Sariah could not be considered a truthful witness",
        "When questioned by the prosecutor, Detective Daxton insisted that Ivy is a liar",
        "Witness Bo says that the car was red,",
        "Witness Cy says that the car was blue",
    ]


def test_b289_four_letter_slips_join_a_known_name():
    ppl = people.People(
        [
            "Witness Raya says that Bo lied",
            "Witness Raya says it rained",
            "Raay observed that Jace changed their story",
            "Witness Kaya says Bo lied",
            "Witness Kaiya says Jace lied",
            "Witness Kaiya says it rained",
        ],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    assert (ppl.find("Raay") != ppl.find("Raya")) if people.NO_FUZZY else (ppl.find("Raay") == ppl.find("Raya"))
    assert ppl.find("Kaya") != ppl.find("Kaiya")  # a letter dropped: two people


def test_b290_pronoun_first_then_a_named_tag_is_an_attack():
    t = "Nora is also untrustworthy, Dominic adds"
    a = t.index("Dominic")
    assert pipeline.rules_pair(t, [(0, 4, "n1"), (a, a + 7, "n2")], "untrustworthy") == ("n2", "n1")
    t = "Nora is not untrustworthy, Dominic adds"
    a = t.index("Dominic")
    assert pipeline.rules_pair(t, [(0, 4, "n1"), (a, a + 7, "n2")], "untrustworthy") is None


def test_b291_places_and_legal_roles_are_no_persons():
    assert names(
        [
            "The names were those of real persons at Scotland Yard, contrary to what Kai suggested",
            "Testimony confirming that Appellant was there, says Lachlan",
        ]
    ) == {"Kai", "Lachlan"}
    assert names(["Ann Hall says that Bo lied", "Appellant says that Bo lied"]) == {"Ann Hall", "Bo", "Appellant"}


def test_b292_pseudo_cleft_speaker_and_not_only_but():
    ln = "What Mackenzie Melody described was a calculated attempt by Briella Isha to air his dirty laundry"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == "Mackenzie Melody"
    ln = "What Elowen and Kai said was dismissed as lies by Henry"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == "Henry"
    ln = (
        "Not only is Benjamin's testimony unverifiable, but Xanthe contends that the witness is actively fabricating "
        "the entire event"
    )
    assert rules_reader.split_testimony(ln + ".") == [ln]
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == "Xanthe"
    ln = "Not only does the testimony of Journey lack foundation, but Etta further asserted that it is manifestly untruthful"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == "Etta"


def test_b293_b294_paired_things_and_role_titles():
    assert names(["While conceding that, comes the Hostler and the Stable-book, Mr Smith said Bo lied"]) == {
        "Mr Smith",
        "Bo",
    }
    assert people.untitled("Foreperson Indigo") == "Indigo" and people.untitled("Courtman Reagan") == "Reagan"
    assert names(["Justice says that Bo lied"]) == {"Justice", "Bo"}


def test_b295_company_abbreviation_before_lower_case_is_no_sentence_end():
    assert rules_reader.split_testimony(
        "Tenley noted that the clerk to Still and Co. corroborated the last witness, and that Mr. Levi was lying."
    ) == ["Tenley noted that the clerk to Still and Co. corroborated the last witness, and that Mr. Levi was lying"]
    assert len(rules_reader.split_testimony("Bo works at Acme Co. Ann says Bo lied.")) == 2


@pytest.mark.parametrize(
    "ln,want",
    [
        ("Cassie stands to gain financially from the outcome, as Nyah-Zuna pointed out", "Nyah-Zuna"),
        ("Bo lied, as Ann said to the court", "Ann"),
        ("Bo arrived late, as Ann did", "Bo"),
    ],
)
def test_b296_as_x_pointed_out_names_the_speaker(ln, want):
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == want


def test_b297_quote_tag_in_capitals():
    ln = "\"I JUST CAN'T TAKE CHARLIE'S WORD FOR IT, HONESTLY,\" NORA MUTTERED TO THE SIDEBAR"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == "Nora"


def test_b298_a_name_compared_with_is_no_speaker():
    ln = "Daisy Juniper is sure the car was blue, not black like Collins Kinsley claimed"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == "Daisy Juniper"


def test_b299_half_a_crown_is_no_person():
    assert names(["You paid but Half a Crown, said Andrew", "Witness Hope says it rained"]) == {"Andrew", "Hope"}


def test_b288_phrasal_particle_ends_a_line():
    body = (
        "In court, Juliet testified that the kettle boiled over\nIn the 10:35 memo, Lyric characterized Gabriel as "
        "wholly incredible\n"
    )
    assert len(pipeline.parse(HEAD + body + "\nFinal question: Which witnesses can be believed?", True).lines) == 2


# ---- the rules above, narrowed where they cost ladder L3 puzzles under the tagger ------------------------------------


def test_b301_ordinal_before_a_noun_is_no_reference():
    assert pipeline.latfor("Bria altered key details of the sequence of events after the first report", []) == []
    assert pipeline.latfor("Mr. Kai changed his account after the second interview was held", []) == []
    assert [w for _, _, w in pipeline.latfor("The former testified that the car was red", [])] == ["former"]
    assert [w for _, _, w in pipeline.latfor("Ann said that the latter is lying", [])] == ["latter"]


@pytest.mark.parametrize(
    "line,slot",
    [
        ("Ivy says that the pair cannot be believed", True),  # the rule's own case
        ("Ann claimed the two of them lied", True),
        ("Destiny reported that neither Trust nor Holly is to be believed, because they both refused to sign", False),
        ("Colette stated that the known relationship between the two men suggested a bias", False),
        ("Kyla said, adding only that the two had met once", False),
        ("Dawn stated that Jolene was drunk, and that the remark was made while the two of them were drinking", False),
    ],
)
def test_b302_plural_reference_inside_a_line_only_in_a_target_slot(line, slot):
    hits = [m for m in text_repair.PLURAL_REF.finditer(line)]
    assert hits and all(bool(pipeline.PLURAL_SLOT.search(line[: m.start()])) == slot for m in hits)


@pytest.mark.parametrize(
    "q,asks",
    [
        ("Does anyone actually believe that Olivia is telling the truth?", True),  # from natural-wording dev lines
        ("Can anyone truly trust what Callista says?", True),
        ("How can anyone still believe what Beatrice says?", True),
        ("Sure, Crystal might be a bit of a flimflam", False),
        ("Selah just wasn't playing with a full deck, you know what I mean?", False),
        ("what Genesis told you is just delusive nonsense, okay?", False),
        ("Isn't it true that Etta is a disreputable character?", False),
    ],
)
def test_b303_question_guard_only_on_quotes_that_ask(q, asks):
    assert (bool(pipeline.INTERROGATIVE.match(q)) and not pipeline.TRUE_Q.match(q)) == asks


@pytest.mark.parametrize(
    "text,guarded",
    [
        ('Lucas said, with a sigh, "Sure, Crystal might be a bit of a flimflam, but who\'s counting?"', False),
        ('"Look," Aris went on, "Selah just wasn\'t playing with a full deck, you know what I mean?"', False),
        (
            'Ann asked: "Given what we now know about the records, how can anyone still believe what Bo testified to?"',
            True,
        ),
    ],
)
def test_b303_the_asking_clause_must_hold_the_accused(text, guarded):
    s, t = ("Lucas", "Crystal") if "Crystal" in text else ("Aris", "Selah") if "Selah" in text else ("Ann", "Bo")
    assert q_guard(text, s, t) == guarded


# ---- roster lines, a target slot after an object, the join after a "that" clause -------------------------------------


@pytest.mark.parametrize(
    "line,names",
    [
        (
            "The testimony in this case comes from Ann Lee, Bo Diaz, Cy Moss and Dee.",
            ["Ann Lee", "Bo Diaz", "Cy Moss", "Dee"],
        ),
        ("Statements were heard from Ann, Bo, Cy and Dee.", ["Ann", "Bo", "Cy", "Dee"]),
        ("Testimony came from Ann, Bo, and Cy.", ["Ann", "Bo", "Cy"]),
        ("The witnesses are Ann, Bo and Cy.", ["Ann", "Bo", "Cy"]),  # the introducers read before
        ("Ann said she heard from Bo, Cy and Dee.", None),  # a named speaker's report
        ("Ann says Bo, Cy and Dee lied.", None),  # names listed as targets
        ("Ann heard from Bo, Cy and Dee that the car was red.", None),
    ],
)
def test_b305_roster_introduced_by_from(line, names):
    assert pipeline.roster_names(line) == names


def test_b306_target_slot_after_the_verbs_object():
    for t, slot in [
        ("Bella told the investigator that the two men have lied", True),
        ("Hattie informed the court that the pair cannot be believed", True),
        ("Kyla said, adding only that the two had met once", False),
        ("Destiny reported that neither Trust nor Holly is believed, because they both refused", False),
    ]:
        m = next(text_repair.PLURAL_REF.finditer(t))
        assert bool(pipeline.PLURAL_SLOT.search(t[: m.start()])) == slot, t


def test_b307_no_join_after_a_that_clause():
    body = (
        "Destiny Leani testtified under oath that Zanna is a spy\naccording to officer Sadira, Patience has a "
        "professional relationship\nWhen questioned by the prosecutor, Detective Daxton\ninsisted that Ivy is a liar\n"
    )
    lines = pipeline.parse(HEAD + body + "\nFinal question: Which witnesses can be believed?", True).lines
    assert lines[0] == "Destiny Leani testtified under oath that Zanna is a spy"
    assert "When questioned by the prosecutor, Detective Daxton insisted that Ivy is a liar" in lines


# ---- remaining scale patterns on large puzzles the tagger read wrong -------------------------------------------------


def _lines(body):
    return pipeline.parse(HEAD + body + "\nFinal question: Which witnesses can be believed?", True).lines


def test_b308_header_after_a_statement_number():
    assert _lines(
        "Statement 27: 14:20 hrs, Precinct 4: Suri Maeve characterized Bo's testimony as untrustworthy.\n"
    ) == ["Suri Maeve characterized Bo's testimony as untrustworthy"]


@pytest.mark.parametrize(
    "line,parts",
    [
        ("Sister Marigold claimed to have seen the event, but Professor Xavier stated it was a false account.", 1),
        ("Matthew Rina claimed to have gone to the shop, but then went further and said that Aaron Ellie is lying.", 1),
        ("Ann said the car was red, but Bo said it was blue.", 2),
    ],
)
def test_b309_titles_and_subjectless_continuations(line, parts):
    assert len(rules_reader.split_testimony(line)) == parts


def test_b310_no_split_after_a_closing_speech_tag():
    assert pipeline.split_semis("It was not merely baseless, Ember Collins insisted; Kiera Callen had invented it") == [
        "It was not merely baseless, Ember Collins insisted; Kiera Callen had invented it"
    ]
    assert pipeline.split_semis("A says X is lying; The record shows B lied") == [
        "A says X is lying",
        "The record shows B lied",
    ]


def test_b311_name_then_tag_verb_at_the_end_names_the_source():
    ln = "The witness stated that Leo had embroidered the testimony, Camila Amari indicated"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert pipeline.named_tag(ln, sorted(ppl.mentions(ln)))
    ln = "The witness stated that Leo lied, and the court agreed"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert not pipeline.named_tag(ln, sorted(ppl.mentions(ln)))


def test_b312_short_and_tag_wraps():
    assert _lines(
        'On\nthe witness stand, Fatima affirmed that Taliah is a perjurer.\n"Do not listen to Fiera; they '
        'are unreliable," warned\nLeila Indigo\nWitness Bo says it rained\n'
    ) == [
        "On the witness stand, Fatima affirmed that Taliah is a perjurer",
        '"Do not listen to Fiera; they are unreliable," warned Leila Indigo',
        "Witness Bo says it rained",
    ]


# ---- widened clause and wrap rules (own wordings of each form) -------------------------------------------------------


@pytest.mark.parametrize(
    "line,parts",
    [
        ("Fern Oakes claimed to have watched the robbery, but Gil Marsh disputes this account.", 1),
        ("Fern Oakes said the van was blue, but Gil Marsh questioned it.", 1),
        ("Rhea Voss insisted the gate was open, and Tom Hale rejected that version outright.", 1),
        ("Fern Oakes said the van was blue, but Gil Marsh said it was green.", 2),  # two statements stay two
        ("Fern Oakes said that Bo lied, and Gil Marsh doubted that Cy was there.", 2),  # a doubt about something else
    ],
)
def test_b313_a_doubting_clause_about_what_was_said_stays_whole(line, parts):
    assert len(rules_reader.split_testimony(line)) == parts


def test_b313_the_doubting_clause_speaks():
    ln = "Fern Oakes claimed to have watched the robbery, but Gil Marsh disputes this account"
    ppl = people.People([ln], [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert ppl.name(pipeline.guess_speaker(ln, sorted(ppl.mentions(ln)), ppl, frozenset())) == "Gil Marsh"


def test_b314_no_run_on_split_inside_a_quotation():
    assert rules_reader.split_testimony(
        'As Nell put it, "Bo first said they left at noon, but later says they stayed."'
    ) == ['As Nell put it, "Bo first said they left at noon, but later says they stayed."']


@pytest.mark.parametrize(
    "line,parts",
    [
        ("Fern Oakes conceded that the paperwork was late, but Gil Marsh had tampered with the seals.", 1),
        ("Rhea Voss admitted that the lights were off, and Tom Hale could not have seen the plate.", 1),
        (
            "Jo Penn allowed that it was not quite theft, but Ray Cole had kept the receipts in a way that made them useless.",
            1,
        ),
        ("Fern Oakes said that Bo lied, and Gil Marsh said that Cy lied.", 2),  # both clauses report
    ],
)
def test_b315_a_clause_without_a_report_verb_is_the_content_before(line, parts, monkeypatch):
    assert len(rules_reader.split_testimony(line)) == parts
    monkeypatch.setattr(rules_reader, "CONTENT_JOIN", False)  # the switch drops this content join
    assert (
        len(
            rules_reader.split_testimony(
                "Jo Penn allowed that it was not quite theft, but Ray Cole had kept the receipts "
                "in a way that made them useless."
            )
        )
        == 2
    )


def test_b316_wraps_inside_quotes_after_a_typo_and_before_a_clause():
    body = (
        "Rowan maintained tat\nBo had been drinking heavily.\nDuring the briefing, Avani says\n"
        'Tenley misled the court about the key.\n"Orion\nis not being truthful," said Cy.\nWitness Dee says it rained\n'
    )
    assert pipeline.parse(HEAD + body + "\nFinal question: Which witnesses can be believed?", True).lines == [
        "Rowan maintained that Bo had been drinking heavily",
        "During the briefing, Avani says Tenley misled the court about the key",
        '"Orion is not being truthful," said Cy',
        "Witness Dee says it rained",
    ]


@pytest.mark.parametrize(
    "line,parts",
    [
        ("Pia Lund states that the van left at 7:10 p.m., not at 7:40 p.m. as Hugo Brandt said.", 1),
        ("Pia Lund states that the van left at 7 a.m., not at the 8 a.m. that Hugo Brandt reported.", 1),
        (
            "Pia Lund left at 9 p.m. Witness Hugo Brandt says that Pia lied.",
            2,
        ),  # a capital after the time: a new sentence
        ("At 6:30 a.m. under oath, Hugo Brandt affirmed that Pia lied.", 2),  # test_b214's garbled case still splits
    ],
)
def test_b317_a_time_before_a_clause_word_ends_no_sentence(line, parts):
    assert len(rules_reader.split_testimony(line)) == parts


@pytest.mark.parametrize(
    "prev,nxt,new",
    [
        (
            "At the hearing, Ivo declared that Mara is untrustworthy",
            "in plain words, Lena gave testimony that Ivo lied",
            True,
        ),
        ("The witness Ivo claimed thta Mara is dishonest", "it was", True),  # a dangling opener starts the next line
        ("Ivo affirmed that Mara is a perjurer", "wITNESS LENA STAETS THAT THE GATE WAS SHUT", True),
        ("Ivo testified that Mara was standing in", "the hall when the lights failed", False),  # cannot end there
        ("Ivo said that Mara lied about the parcel", "as Lena pointed out", False),  # a trailing tag
        ("Ivo said that Mara lied about the parcel", "and Lena agreed with every word", False),
        ("Ivo said that Mara lied about the parcel", "in the end, to everyone's relief", False),  # no name, no report
        ('"Mara lied about the parcel," Ivo said', "in court, Lena gave testimony that Ivo lied", False),
    ],
)
def test_b318_a_finished_report_takes_no_line_that_opens_another(prev, nxt, new):
    assert pipeline.complete_then_new(prev, nxt) is new


def test_b318_prepare_keeps_two_reports_apart():
    got = pipeline.prepare(
        "At the hearing, Ivo declared that Mara is untrustworthy\nin plain words, Lena gave testimony that "
        "Ivo lied\nThe witness Ivo claimed thta Mara is dishonest\nit was \nLena's view that Ivo lied"
    )
    assert got.split("\n") == [
        "At the hearing, Ivo declared that Mara is untrustworthy",
        "in plain words, Lena gave testimony that Ivo lied",
        "The witness Ivo claimed that Mara is dishonest",
        "it was Lena's view that Ivo lied",
    ]


@pytest.mark.parametrize(
    "lines,main,alias",
    [
        (
            [
                "Tobi is a name by which Tobias is known.",
                "Tobi said that Wren lied.",
                "Tobias says that the tap dripped.",
            ],
            "Tobias",
            "Tobi",
        ),
        (
            [
                "Mirela has a second name, Mira, which her friends use.",
                "Mira swore that Wren is unreliable.",
                "Mirela says that the tap dripped.",
            ],
            "Mirela",
            "Mira",
        ),
    ],
)
def test_b319_alias_lines_by_which_and_second_name(lines, main, alias):
    ppl = people.People(lines, [], frozenset(), fuzzy=True, pool=pipeline.pool())
    assert 0 in ppl.nick_lines and {e.canon: e.forms for e in ppl.ents}[main] == [main, alias]


def test_b319_a_second_name_word_without_an_alias_is_no_alias_line():
    ppl = people.People(
        ["Ivo has a second name problem.", "Ivo said that Mara lied."],
        [],
        frozenset(),
        fuzzy=True,
        pool=pipeline.pool(),
    )
    assert not ppl.nick_lines


@pytest.mark.parametrize(
    "line,parts",
    [
        ("The witness stated that Mara's story was muddled, and Lena added that this made it hard to follow.", 1),
        (
            "It was settled that the receipt kept by Mara was forged, and witness Lena pointed out that the date was wrong.",
            1,
        ),
        ("On this reading, the account Mara gave was false, and Lena invites the panel to set it aside.", 1),
        ("The story about the fire was cooked up by Mara, and Lena was the one who said so.", 1),
        ("Mara's evasion was the reason the timeline collapsed, and Captain Lena was clear about that.", 1),
        ("It is not quite a lie, said Lena Ruiz, but Mara Holt clings to two versions of the night.", 1),
        ("What Lena said was that the loan was not a favour at all, but a way to buy Mara's silence.", 1),
        ("According to witness Lena, while Mara was calm, her account kept shifting.", 1),
        ("As Lena noted, while Mara's account had no support, it still merits a look.", 1),
        (
            "Witness Lena put it bluntly: the log was altered, and witness Mara knew it was altered when she filed it.",
            1,
        ),
        ("Officer Mara was plainly dazed by the wine she drank that night, according to Lena.", 1),
        ("Lena said that Mara lied, and Ivo said that Bo lied.", 2),  # two reports stay two
        ("Mara is a liar, and Ivo said that Bo lied.", 2),  # a first clause whose only name is its subject
        ("According to Lena, Mara lied, while Ivo said that Bo lied.", 2),  # the source phrase holds content: no join
    ],
)
def test_b320_clause_joins_of_large_puzzle_templates(line, parts):
    assert len(rules_reader.split_testimony(line)) == parts


@pytest.mark.parametrize(
    "line,want",
    [
        (
            "Valour: Rowan is not truthful. Witness Rowan says that the gate was open.",
            "Valour: Rowan is not truthful. Witness Rowan says that the gate was open.",
        ),  # a word-name speaker stays
        (
            "Addendum: Rowan testified that the gate was open.",
            "Rowan testified that the gate was open.",
        ),  # a label goes
        (
            "Forensic Expert: Analysis confirms Rowan testified that the gate was open.",
            "Analysis confirms Rowan testified that the gate was open.",
        ),  # a label of several words still goes
    ],
)
def test_b321_a_one_word_label_is_a_speaker_unless_its_first_sentence_has_one(line, want):
    assert pipeline.layout_label(line) == want


def test_b322_a_finished_line_ending_on_a_verb_keeps_the_next_line_apart():
    body = (
        "Under oath, Tessa testified that Bram is not to be believed\nAccording to Ione, Cal is a perjurer\n"
        "According to Ione, the ferry was confirmed\nAccording to Bram, Tessa is a fraud\n"
        "Witness Cal says that Ione is not to be believed\nBram had come forward after the storm\n"
        "During the briefing, Ione says\nTessa misled the court about the ferry.\n"
    )
    assert pipeline.parse(HEAD + body + "\nFinal question: Which witnesses can be believed?", True).lines == [
        "Under oath, Tessa testified that Bram is not to be believed",
        "According to Ione, Cal is a perjurer",
        "According to Ione, the ferry was confirmed",
        "According to Bram, Tessa is a fraud",
        "Witness Cal says that Ione is not to be believed",
        "Bram had come forward after the storm",
        "During the briefing, Ione says Tessa misled the court about the ferry",
    ]


def test_b322_a_stray_closing_quote_opens_nothing():
    body = (
        'Dr. Ione stated that the clock was right.",\nIt was noted by Bram that Cal spun the story\n'
        '"Cal\nis not being truthful," said Ione.\n'
    )
    assert pipeline.parse(HEAD + body + "\nFinal question: Which witnesses can be believed?", True).lines == [
        'Dr. Ione stated that the clock was right.",',
        "It was noted by Bram that Cal spun the story",
        '"Cal is not being truthful," said Ione',
    ]


@pytest.mark.parametrize(
    "line,parts",
    [
        ("Tessa claimed that the ferry left early, whereas Bram expressed doubt about that claim.", 2),
        ("Tessa claimed that the ferry left early, but Bram objected to the whole account.", 2),
        ("Tessa conceded that the paperwork was late, but Bram had tampered with the seals.", 1),  # content join stays
    ],
)
def test_b323_a_named_reaction_is_no_content_of_the_clause_before(line, parts):
    assert len(rules_reader.split_testimony(line)) == parts


@pytest.mark.parametrize(
    "line,parts",
    [
        (
            "Ivo claimed to have seen the fire, but Dr. Lena stated it was a false account.",
            1,
        ),  # a title is no second person
        ("The witness stated that Mara had tried to bribe the clerk, and Lena recounted the deal in her report.", 2),
        ("The witness stated that Mara had tried to bribe the clerk, and Lena added that this was no accident.", 1),
    ],
)
def test_b322_titles_and_the_witness_stated_template(line, parts):
    assert len(rules_reader.split_testimony(line)) == parts


@pytest.mark.parametrize(
    "line,names,want",
    [
        (
            "The witness stated that Tanner was at odds with the official timeline, and Kinley emphasized that the "
            "inconsistency had been noted in the initial report",
            ["The witness", "Tanner", "Kinley"],
            "Kinley",
        ),
        (
            "The account of the injury was ginned up by Tahlia, and Micah was the one who said so",
            ["Tahlia", "Micah"],
            "Micah",
        ),
        (
            "In this view, the statement Zalia gave to the court was false in every material respect, and Savannah invites the "
            "jury to weigh that against the rest of the evidence",
            ["Zalia", "Savannah"],
            "Savannah",
        ),
        (
            "It was suggested that a side payment had been cut for Officer Abigail, and Mrs. Cassius insisted that this was "
            "precisely what drove the decision",
            ["Officer Abigail", "Mrs. Cassius"],
            "Mrs. Cassius",
        ),
        (
            "Ivo claimed that Mara lied, and Lena added that the deal was struck",
            ["Ivo", "Mara", "Lena"],
            "Ivo",
        ),  # framed
        (
            "It was asserted by Liam that the statements were false, but the names were real, contrary to what Kai suggested",
            ["Liam", "Kai"],
            "Liam",
        ),  # no speaker opens the second clause
        (
            "For McArlo, the whole affair was a mountain of lies, and Mira was the one who had hauled it in bucket by bucket",
            ["McArlo", "Mira"],
            "McArlo",
        ),  # no verb of saying after the name
        (
            "The defendant was described by Luke as a ruffian, and Elaine was said to have been left deceived by that conduct",
            ["Luke", "Elaine"],
            "Luke",
        ),
    ],
)
def test_b324_a_clause_joined_to_a_named_speaker_is_that_speakers(line, names, want):
    ms = [(line.index(n), line.index(n) + len(n), k) for k, n in enumerate(names)]  # "The witness": a reference span
    assert names[pipeline.guess_speaker(line, ms, None, frozenset())] == want
