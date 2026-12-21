"""The full reading: people pass, placeholders, pair scores, decoding, grounded solver.

The pair reader (pairs.py) finds names line by line and lets the tagger see them as written. pipeline first builds the
puzzle's people (people.py: aliases, nicknames, case and script variants, references), rewrites each testimony line
with one placeholder name per person, scores the pairs of the rewritten line (tagger or gold), and answers in the
canonical spelling. Layout fixes over rules_reader.parse: markdown and bold headers, header-only lines ("Rule:",
"## Testimony"), "Statement k:" prefixes, JSON statement lists, the rule found anywhere before the testimony, roster
lines in any wording (seed the people, never testimony), nickname lines (aliases, never testimony), lines broken in the
middle of a sentence. Cycles are kept by default: grounded semantics leaves the members of an undefeated cycle
undecided, so they are not believed (`--repair` drops the least probable edge of each cycle, as pairs does).

Running a whole file (time limits, router, failure answers, output) is the driver's part (driver.py).
"""

from __future__ import annotations

import itertools
import json
import os
import re
import time
from collections import Counter

from monologos import (
    claim_nli,
    generator,
    identity,
    normalize,
    pairs,
    people,
    polarity,
    reference_reader,
    rules_reader,
)
from monologos.report_frames import (
    APPOSITIVE,
    GEN_PASSIVE,
    HELD,
    HELD_AFTER,
    HOLDER_TO,
    JOINT_ASIDE,
    JOINT_LEAD,
    LEAD,
    LEAD_CUE,
    LEAD_SOURCE,
    NONFINITE_BY,
    NOT_COMMITTED,
    OR_SO_AFTER,
    OR_SO_BEFORE,
    PASSIVE_BY,
    POST_NAME_FIRST,
    POST_VERB,
    POST_VERB_FIRST,
    POSTPOSED_INV,
    QUOTE_CLOSE,
    RECORDED_AS,
    REL_AFTER,
    REL_VERB,
    SAY_AFTER,
    SOURCE_BY,
    SOURCE_TAG,
    SUBORD_LEAD,
    TAG_END,
    TAG_VERB,
    TAIL_TAG,
    TRAILING_TAG,
    Recorder,
    _clash,
    agree_tail,
    groups_of,
    ln_word,
    named_tag,
)
from monologos.text_repair import (
    _DONE_REPORT,
    _STOP_END,
    ADDS,
    DANGLING,
    HEAD_WORDS,
    INLINE_ITEM,
    INTRO,
    ITEM_START,
    LABELS,
    LIST_ACCUSE,
    LIST_SEP,
    MAX_PROMPT_CHARS,
    PLURAL,
    PLURAL_SLOT,
    TESTIFY,
    VERB_TYPO,
    also,
    complete_then_new,
    fix_verb,
    front_ref,
    gender_clash,
    gendered_puzzle,
    in_turn,
    last_two,
    latfor,
    layout_label,
    named_adds,
    own_statement,
    plural_pair,
    plural_refs,
    pool,
    pool_set,
    prev_witness,
    tag_pronouns,
    typos,
    unfuzz,
)

IN_TURN_GENDER = False  # off; the generators' "He/She in turn" ignores the name's gender (seen in the r5 training sets)


# PART_NATPARSE=1: a line that already holds a whole report with its frame after the content ends there; the next line
# that opens with a capital or a quotation mark starts a statement of its own, whatever its first words. Forms: "Y is
# P, X said", "Y is P, the witness X told the court", '"Y is P," X said', "Y is P, according to X". The content is a
# clause with a finite verb (`_nat_clause`) and no open quotation; a lower-case next line still continues it.
NATPARSE = os.environ.get("PART_NATPARSE") == "1"
_NAT_SPEAKER = rf"(?:(?i:the\s+)?(?i:witness)\s+)?(?:{rules_reader.TITLE}\.?\s+)?[A-Z][\w'’\u2010\u2011-]*(?:\s+[A-Z][\w'’\u2010\u2011-]*){{0,2}}"
_NAT_VERB = (
    rf"(?i:{rules_reader.SPEECH}|{TESTIFY}|say|recalled|recounted|added|replied|answered|observed|"
    r"told\s+(?:the\s+)?(?:court|jury|panel|inquiry|police|investigators?|reporters?|officers?|detectives?))"
)
NAT_POSTPOSED = [
    re.compile(rf"^(?P<content>.*?[^\s,]),[\"”’']?\s+(?-i:{_NAT_SPEAKER})\s+(?:[a-z]+ly\s+)?(?:{_NAT_VERB})\s*[.!]?$"),
    re.compile(rf"^(?P<content>.*?[^\s,]),[\"”’']?\s+(?i:according\s+to)\s+(?-i:{_NAT_SPEAKER})\s*[.!]?$"),
]


_NAT_LEX = re.compile(
    r"(?:[A-Z][\w'’\u2010\u2011-]*\s+){1,2}(?:[a-z]+ly\s+)?(?:[a-z]+(?:ed|s)|put|kept|told|lied|cheated|stole|"
    r"made|took|played|ran|got|went|sold|spun|pulled)\b"
)  # "Bo lied", "Bo keeps lying", "Bo put one over"


def _nat_clause(body: str) -> bool:
    """The content has a finite verb: an auxiliary or copula, or a lexical verb right after a capitalised subject that
    is no preposition ("In fields, ..." is an adjunct)."""
    if re.match(
        r"(?i)(?:in|on|at|by|for|with|from|after|before|during|under|over|to|of|about|as|when|while|then)\b", body
    ):
        return False
    if rules_reader.FINITE_VERB.search(body):
        return rules_reader._complete_clause(body)
    return bool(_NAT_LEX.match(body)) and not _STOP_END.search(body)  # "Bo lied", not "Bo lied to"


def postposed_report(ln: str) -> bool:
    """PART_NATPARSE: `ln` is a whole report whose frame follows its content ("Bo is a liar, Ann said")."""
    if ln.count('"') % 2 or ln.count("“") != ln.count("”"):
        return False
    for rx in NAT_POSTPOSED:
        m = rx.match(ln)
        if m:
            body = m.group("content").strip().strip("\"“”'‘’").rstrip(",.!").strip()
            if body and _nat_clause(body):  # "In court, Ann said": no clause
                return True
    return False


def prepare(prompt: str, witnesses=None) -> str:
    """The prompt with layout noise removed: normalised characters, headers as "Testimony:" lines, statement prefixes,
    JSON wrappers, broken lines joined."""
    text = people.normalise(
        re.sub("[\u200b\u200c\u200d\u2060\ufeff]", "", prompt.replace("\r", "")), keep_names=True
    )  # zero-width; names as written
    known = set(witnesses or [])
    for line in text.splitlines():
        frame = rules_reader.DIRECT_SPEECH.match(line.strip())
        if frame and re.search(r"\bwitness\s+$", line.strip()[: frame.start("name")], re.I):
            known.update(name for _, _, name in rules_reader.speech_names(line.strip()))
        roster = roster_names(line.strip())
        if roster:
            known.update(roster)
    known = frozenset(known)  # read-only from here: speech_names caches its folded forms per frozenset
    out = []
    for ln in text.split("\n"):
        s = ln.strip()
        h = re.match(r"^(?:#{1,6}\s*|\*\*|__)(.+?)(?:\*\*|__)?\s*:?\s*$", s)
        if h and len(h.group(1).split()) <= 4:
            out.append("Testimony:" if re.fullmatch(HEAD_WORDS, h.group(1).strip(" :*").lower()) else "")
            continue
        if re.fullmatch(r"(?i)(?:rule|question|task|instructions?|puzzle|case|context|background)\s*:", s):
            out.append("")
            continue
        s = re.sub(r"(?i)^(?:rule|question|task)\s*:\s+(?=\S)", "", s)
        if re.fullmatch(r"[\[\]{}],?", s):
            out.append("")
            continue
        j = re.match(r'^\{?\s*"(?:statement|text|testimony|fact)"\s*:\s*"(.*)"\s*\}?,?$', s)
        if j:
            try:  # the JSON string's own escapes (\u00e9, \", \\): ASCII-escaped JSON lists spell "Amélie" as "Am\u00e9lie"
                s = json.loads('"' + j.group(1) + '"').replace("\n", " ")
            except ValueError:
                s = j.group(1).replace('\\"', '"')
        s = re.sub(r"^>\s*", "", s)  # a blockquote mark
        s = layout_label(s, known)  # "15:05 hrs, Interview Room B:", "Field notes:", "Objection:"
        s = INLINE_ITEM.sub("\n", s)  # "... LEFT ON - She disputes ...", "... (278) according to ...", "[458] ..."
        s = re.sub(
            r"(?i)^(?:(?:[-*•–·]|\(?\d+[.)])\s+)?(?:\*\*|__)?(?:statement|testimony|fact|item|line|claim)\s*#?\d+"
            r"\s*[:.)-]\s*(?:\*\*|__)?\s*",
            "",
            s,
        )  # also after a list mark and in bold
        s = layout_label(
            s, known
        )  # a header after the statement number ("Statement 27: 14:20 hrs, Precinct 4: Suri ...")
        s = re.sub(r"(?<=[.!?]\s)(?:\*\*)?(?:Statement|Testimony|Fact|Item)\s*#?\d+\s*[:.)-]\s*(?:\*\*)?\s*", "", s)
        s = VERB_TYPO.sub(fix_verb, s)
        out.append(s)
    joined: list[str] = []
    for s in out:
        # A physical break can interrupt the given-name half before its verb.
        # Reconstruct only an unfinished name slot, before own_statement sees
        # the continuation's final name word as a fresh speaker.
        name_wrap = joined and not ITEM_START.match(s) and rules_reader.wrapped_comma_name(joined[-1], s)
        if name_wrap:
            joined[-1] += " " + s
            continue
        glue = wrap_glue(joined[-1], s) if joined and joined[-1] and s else None
        if glue is not None:  # L7: a statement broken inside its speaker slot or a title, or before its relative clause
            joined[-1] = glue
            continue
        if NATPARSE and joined and joined[-1] and s and re.match(r"[A-Z\"“'‘]", s) and postposed_report(joined[-1]):
            joined.append(s)  # PART_NATPARSE: "Bo is a liar, Ann said" ends its statement; "Cy recalled ..." opens one
            continue
        if joined and joined[-1] and s and ITEM_START.match(s) and item_continues(joined[-1], ITEM_START.sub("", s, 1)):
            joined[-1] += " " + ITEM_START.sub("", s, 1)  # one sentence wrapped across two list items
            continue  # ("- Witness Nuno stated" + "- that Annabelle is a liar.", "56. Soren was born in" + "57. May, ...")
        if joined and joined[-1] and s and not ITEM_START.match(s) and dangle_join(joined[-1], s):
            joined[-1] += " " + s  # the previous line ends on a dangling determiner,
            continue  # so this line continues it, capitalised or not. Only a determiner that cannot end a clause
            # dangles ("is the"), never "when it comes to this" (a pronoun) or "and that was that" (a finished
            # complement)
        prev = joined[-1] if joined else ""
        # An attribution opener can continue an incomplete clause; a complete report
        # followed by an explicit witness begins another statement.
        fronted_source = NEW_SRC_LINE.match(s) and not re.match(r"(?i)^\W*(?:the\s+)?witness\s+", s)
        strong_end = re.search(
            r"(?i)\b(?:is|was|are|were|am|be|been|being|that|whether|if|because|since|as|"
            r"when|while|although|though|unless|until)$",
            prev,
        )
        incomplete = bool(
            prev
            and (
                prev.count('"') % 2
                or prev.count("“") > prev.count("”")
                or (
                    (_STOP_END.search(prev.rstrip(" ,")) or INCOMPLETE_END.search(prev))
                    and (not _DONE_REPORT.search(prev) or strong_end or fronted_source)
                )
            )
        )
        head = re.split(r";\s", s)[0] if s[:1].islower() else s  # a lower-case opening continues; its
        if (
            joined
            and joined[-1]
            and s
            and (
                ITEM_START.match(s)
                or (
                    not incomplete
                    and own_statement(head)  # first clause
                    and own_statement(joined[-1])
                )
            )
        ):  # decides
            joined.append(s)  # a list item, or a line with its own speaker and verb, starts a statement
            continue
        # a line broken mid-sentence: the second half starts lower case and names nobody first, or the
        # first half ends on a word that cannot end a sentence ("asserted that", "was asserted by", "is")
        bare = (
            joined
            and joined[-1]
            and s
            and s[0].islower()
            and (
                len(joined[-1].split()) <= 6
                or (  # up to 10
                    len(joined[-1].split()) <= 10 and not re.search(r"(?i)\bthat\b", joined[-1])
                )
            )  # not after a "that" clause
            and not re.search(r"[.!?:\"”]$", joined[-1])
            and not re.search(rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\b", joined[-1], re.I)
            and re.match(rf"(?:{rules_reader.SPEECH}|{TESTIFY})\b", s, re.I)
        )  # "Witness Summer" / "says that ..."
        said = (
            joined
            and joined[-1]
            and s
            and re.search(rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\s*,?$", joined[-1], re.I)
            and not re.search(r"\b(?:be|been|being)\s+\w+\s*,?$", joined[-1], re.I)  # "is not to be believed"
            and not re.search(r"[\"“”]|[,.!?]['’]\s", joined[-1])  # '"…," Bo pointed out' is a whole line
            and re.match(r"(?:(?i:that)\b|[\"“'‘])", s)
        )  # "Journey said," + '"Stella is ..."'; "he pointed out" + "that"
        whole = (
            joined
            and joined[-1]
            and s
            and s[:1].isupper()  # "... affirmed that the dog barked when the
            and re.search(
                rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\s+that\s+\S+\s+\S+", joined[-1], re.I
            )  # postman walked
            and re.search(rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\b", s, re.I)
        )  # by" + "During the trial, Rowan testified"
        open_end = (
            joined
            and joined[-1]
            and s
            and not ITEM_START.match(s)
            and re.search(  # "In Jovie's opinion,"
                r"(?:,|\b(?i:between|with|against|into|toward|towards))$", joined[-1]
            )  # not phrasal "boiled over"
            and not re.search(r"[\"“]", joined[-1])
        )  # + "Sariah could not be ..."; "a wall stood between" + "Alana ..."
        wrap = (
            joined
            and joined[-1]
            and s
            and not ITEM_START.match(s)
            and (  # "On" + "the witness stand, ..."
                (
                    (
                        joined[-1].count('"') % 2 == 1
                        and re.search(r'(?:^|[\s(:,])"[^"]*$', joined[-1])
                        and not re.search(r'[.!?,]"\W*$', joined[-1])
                    )
                    or joined[-1].count("“") > joined[-1].count("”")
                )  # inside a
                # quotation that opens on this line (not a stray closing quote, 'right on the money.",')
                or re.search(
                    rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\s+(?:t[ah]{{1,2}}t|tht|thta|taht)$", joined[-1], re.I
                )  # "tat"
                or (
                    re.search(
                        rf"(?<![\w'’.\u2010\u2011-])[A-Z][\w'’.\u2010\u2011-]*\s+(?:\w+ly\s+)?(?:{rules_reader.SPEECH}|{TESTIFY})$",
                        joined[-1],
                    )
                    and not re.search(
                        r"(?i)\b(?:believes?|believed|thinks?|thought|feels?|felt|knows?|knew)$", joined[-1]
                    )
                    and not re.search(r"[\"“”]", joined[-1])
                    and not re.match(r"(?i)(?:according to|as per|per|as)\b", s)
                    and re.match(
                        r"[A-Z][\w'’.\u2010\u2011-]*(?:\s+[A-Z][\w'’.\u2010\u2011-]*)?\s+(?:\w+ly\s+)?[a-z]", s
                    )
                    and not own_statement(s)
                    and not re.search(rf"(?i)^\S+(?:\s+[A-Z]\S*)?\s+(?:{rules_reader.SPEECH}|{TESTIFY})\b", s)
                )
                or (len(joined[-1].split()) <= 2 and not re.search(r"[.!?:;,\"”]$", joined[-1]) and s[0].islower())
                or (
                    re.search(
                        rf"[\"”]\s*(?i:{rules_reader.SPEECH}|{TESTIFY}|warned|added|said)$", joined[-1]
                    )  # '"...," warned'
                    and re.fullmatch(r"(?:[A-Z][\w'’.\u2010\u2011-]*\s*){1,3}[.!]?", s)
                )
            )
        )  # + "Leila Indigo"
        if joined and joined[-1] and s and not said and not wrap and complete_then_new(joined[-1], s):
            joined.append(s)  # a finished report, then a line that opens a report of its own
            continue
        new_src = bool(NEW_SRC_LINE.match(s))  # a line that opens a source or testimony
        if (
            new_src
            and joined
            and joined[-1]
            and (
                joined[-1].count('"') % 2 == 1
                or joined[-1].count("“") > joined[-1].count("”")
                or re.search(
                    r"(?:^|\s)(?:is|was|are|were|am|be|been|being|has|have|had|do|does|did|will|would|shall|"
                    r"should|can|could|may|might|must)$",
                    joined[-1],
                    re.I,
                )
                or INCOMPLETE_END.search(joined[-1])  # a complementizer or preposition at the end
                or DETERMINER_END.search(joined[-1])  # a dangling determiner at the end
                or re.search(rf"(?:^|\s)(?:{rules_reader.SPEECH}|{TESTIFY})\s*,?$", joined[-1], re.I)
            )
        ):  # or a speech verb
            new_src = False  # without object: the first part ends incomplete, so s joins it whatever it starts with
        qjoin = pending = False
        if (
            rules_reader.Q_JOIN and joined and joined[-1] and s
        ):  # the question-wrap join rule, behind PART_Q_JOIN=1 (rules_reader.Q_JOIN)
            qjoin = rules_reader.needs_continuation(joined[-1], s, out) and (
                not rules_reader.complete_frame(s)
                or rules_reader.extends_name(joined[-1], s, out)
                or rules_reader.extends_intro(joined[-1], s)
            )
            pending = (
                bool(rules_reader.DANGLING.search(joined[-1]))
                and not joined[-1].endswith(",")
                and not rules_reader._own_statement(s)
            )
        tail = (
            joined
            and joined[-1]
            and s
            and (
                (
                    s[0].islower()
                    and not re.search(r"[.!?:\"”]$", joined[-1])
                    and not re.search(rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\b", re.split(r";\s", s)[0], re.I)
                )  # a speech verb in its first clause only ("lives in Leeds; Witness S says ...")
                or (DANGLING.search(joined[-1]) and not whole)
            )
        )
        historical = not new_src and (bare or said or open_end or wrap or tail)
        # PART_Q_JOIN off: the joins above and the source boundary as they are; on: positive continuation evidence is
        # required for every join, and a pending dangling row is joined too
        if (historical and (qjoin or not rules_reader.Q_JOIN)) or (qjoin and pending):
            # a line broken inside a word ("Witness Annab" + "ell says that ...") is glued, one broken at a word
            # boundary joined with a space (rules_reader._glue)
            joined[-1] = joined[-1] + s if qjoin and rules_reader._glue(joined[-1], s, out) else joined[-1] + " " + s
        else:
            joined.append(s)
    return "\n".join(typos(s) for s in joined)  # again: a verb whose "that" was on the next line; cue words


INCOMPLETE_END = re.compile(  # the first part ends incomplete — a complementizer ("that", "as ...") or a
    r"(?:^|\s)(?:that|whether|if|because|since|as|when|while|although|though|unless|until|before|after|in|on|at|by|"
    r"with|from|to|of|about|into|onto|over|under|during|for|against|between|through|across|along|among|within|"
    r"without|upon|via|per|despite)$",
    re.I,
)  # preposition — so the next line joins it whatever it starts with

DETERMINER_END = re.compile(  # the first part ends on a dangling determiner ("... is the"), so the next
    r"(?:^|\s)(?:the|a|an|this|that|these|those|his|her|their|my|your|our|its|each|every|some|any)$",  # line joins
    re.I,
)  # it whatever it opens ("the" + "witness Cy claimed ...")


WRAP_TITLE_END = re.compile(r"\b(?:Prof|Dr|Mr|Mrs|Ms|Mx|St|Rev|Gen|Col|Capt|Lt|Sgt|Insp|Det|Supt|Hon)$")
WRAP_NAME_ONLY = re.compile(r"(?:(?i:witness)\s+)?(?:[A-Z][\w'’.\u2010\u2011-]*\s+){0,3}[A-Z][\w'’.\u2010\u2011-]*")
WRAP_NUMLABEL = re.compile(r"^(?:Statement|Item|Line|Entry|Note|Point)\s+\d+\s*[:.)]\s*")
WRAP_TITLE_DOT = re.compile(r"(?:\bthat|,|:)\s+(?:Prof|Dr|Mr|Mrs|Ms|Mx|Rev|Insp|Det|Supt|Hon)\.$")
WRAP_CLEFT = re.compile(
    r"(?i:\bit\s+(?:was|is)\s+)(?:(?i:the\s+)?(?i:witness)\s+)?[A-Z][\w'’.\u2010\u2011-]*(?:\s+[A-Z][\w'’.\u2010\u2011-]*){0,2}$"
)


def wrap_glue(prev: str, s: str) -> str | None:
    """The joined line when `s` (a physical line or list item) only continues `prev`: "Witness Scarlett Mallory" +
    "stated that Roslyn is ...", "... that Prof" + ". Mary is ...", "It was Sylvie" + "who insisted that ...";
    else None."""
    p, body = ITEM_START.sub("", prev, 1).rstrip(), ITEM_START.sub("", s, 1).strip()
    p, body = WRAP_NUMLABEL.sub("", p, 1), WRAP_NUMLABEL.sub("", body, 1)  # e.g. "Statement 95: It was Zelda"
    if (
        p and body and WRAP_TITLE_DOT.search(p) and re.match(r"[A-Z][\w'’\u2010\u2011-]*\s", body)
    ):  # e.g. "says that Prof." + "Mary is"
        return prev.rstrip() + " " + body
    if not p or not body or re.search(r"[.!?:;,\"”]$", p):
        return None
    if WRAP_TITLE_END.search(p) and re.match(r"\.\s*[A-Z]", body):
        return prev.rstrip() + body
    if (
        WRAP_NAME_ONLY.fullmatch(p)
        and body[:1].islower()
        and re.match(rf"(?:\w+ly\s+)?(?:{rules_reader.SPEECH}|{TESTIFY})\b", body)
    ):
        return prev.rstrip() + " " + body
    if WRAP_CLEFT.search(p) and re.match(r"(?:who|that)\s", body):
        return prev.rstrip() + " " + body
    return None


def item_continues(prev: str, body: str) -> bool:
    """A list item's text continues the item before it: that item ends where no sentence can end (a verb of saying
    without its object, a complementizer or preposition, a dangling determiner, or a fronted source and its comma
    with no clause after it), and this one opens no report of its own."""
    p = ITEM_START.sub("", prev, 1).rstrip()
    if not p or not body or re.search(r"[.!?:;\"”]$", p):
        return False
    if (
        NEW_SRC_LINE.match(body)
        or complete_then_new(p, body)
        or (body[:1].isupper() and own_statement(re.split(r";\s", body)[0]))
    ):
        return False  # A completed report followed by another source retains its item boundary.
    first = re.split(r";\s", body)[0]
    if not re.match(
        r"(?i)(?:whether|if)\b|that\b(?!\s+(?:same\s+)?(?:witness|speaker|testifier|deponent|person|man|woman)\b)", body
    ) and re.search(  # "That witness told ...": a subject, not a complementizer
        rf"\b(?:{rules_reader.SPEECH}|{TESTIFY}|say|says|said|testify|testimony|opinion|view|according|heard)\b|^in\s+(?:the\s+)?court\w*,"
        r"|\b\w+ed\b[^,]*\bthat\b",
        first,
        re.I,
    ):
        return False  # an item with its own report or source frame opens a new item; a bare complement continues
    if body[:1].isupper() and re.search(r"\b[^\W\d_]+(?:ing|s)\s+that\b", first):
        return False  # a capitalised item with a report of its own ("The record shows X claiming that ...")

    said_end = bool(
        re.search(rf"(?:^|\s)(?:{rules_reader.SPEECH}|{TESTIFY})$", p, re.I)
        and not re.search(r"(?i)\b(?:be|been|being|is|are|was|were)\s+\S+$", p)
    )  # a reporting verb
    # without its object; not a passive or infinitive ("... is not to be believed", "... was claimed")
    return bool(
        said_end
        or INCOMPLETE_END.search(p)
        or (body[:1].islower() and not re.search(rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\b", first, re.I))
        or DETERMINER_END.search(p)
        or dangle_join(p, body)
        or (NEW_SRC_LINE.match(p) and p.endswith(",") and "," not in p[:-1])
    )


def dangle_join(ln: str, continuation: str = "") -> bool:
    """A mandatory determiner needs a noun; ambiguous pronouns need continuation evidence."""
    end = re.search(
        r"(?i)\b(the|a|an|his|her|their|my|your|our|its|each|every|this|that|these|those|some|any|all|both)$", ln
    )
    if not end:
        return False
    word = end.group().casefold()
    mandatory = word in {"the", "a", "an", "his", "their", "my", "your", "our", "its", "every"} or bool(
        word in {"both", "each", "all", "some", "any"} and re.search(r"(?i)\bthat\s+\w+$", ln)
    )  # "that both"
    if mandatory:
        return True
    # A report with a subject gap continues the noun phrase across the wrap.
    # An independent report supplies its own complement and starts a new line.
    relative = rules_reader.report_subject_gap(continuation)
    return bool(relative)


NEW_SRC_LINE = re.compile(  # a line that opens a new source or testimony, not a continuation of the one before
    r"(?i)^\W*(?:acc\w{0,7}ng\s+to|per|as\s+\w+ed\s+by|in\s+the\s+(?:\w+\s+){0,2}?(?:words|view|opinion)\s+of|"
    r"from\s+the\s+perspective\s+of|based\s+on)\s+(?:(?:the\s+)?witness\s+)?(?-i:[A-Z])"
    r"|^\W*(?:the\s+)?witness\s+(?-i:[A-Z])[\w'’.\u2010\u2011-]*(?:\s+(?-i:[A-Z])[\w'’.\u2010\u2011-]*){0,2}\s+(?:\w+ly\s+)?"
    rf"(?:{rules_reader.SPEECH}|observ\w*|scoff\w*|repeat\w*|reveal\w*|testif\w*|recount\w*|added|explained|answered|replied|"
    r"affirmed|asserted|declared|noted|maintained|insisted|claimed|pointed\s+out|remarked|mentioned|indicated|admitted|"
    r"conceded|warned|countered|retorted)\b"
)
ROSTER_VERB = re.compile(  # a reporting verb in the words before a name list: the line is testimony
    r"(?i)\b(?:says?|said|tells?|told|swore|swears|went\s+on|states?|stated|claims?|claimed|declares?|declared|"
    r"asserts?|asserted|insists?|insisted|maintains?|maintained|contends?|contended|reports?|reported|alleges?|"
    r"alleged|argues?|argued|testifies|testified|denies|denied|notes?|noted|adds?|added|recounted|revealed|"
    r"explained|answered|replied|observed|indicated|mentioned|admitted|conceded|warned|countered|remarked|"
    r"suggests?|suggested|believes?|believed|thinks?|thought|holds?|held|swears|consider(?:s|ed)?|regard(?:s|ed)?|"
    r"deem(?:s|ed)?)\b"
)

RULE_LINE = re.compile(
    r"\b(?:unless|barring|except|save for|in the absence of|absent)\b.*\b(?:testimony|evidence|witness)", re.I
)
RULE_ATTACK = re.compile(
    r"unless\b.*?\b(?:that|saying|says|claiming|claims|stating|states|indicating|indicates|showing|shows|suggesting|"
    r"asserting|alleging|establishing)\s+(?:they|he|she|the witness|the witnesses|a witness|it|them|this witness)\s+"
    r"(?:are|is|were|was|have been|has been|had been)\s+(.+?)(?:[.;,]\s|\.$|;|$)",
    re.I,
)


def split_semis(ln: str) -> list[str]:
    """The line's parts at "; " before a word, never inside an open double quotation ('"I cannot vouch for Bo;
    I simply couldn't," stated Crystal')."""
    parts, start = [], 0
    for m in re.finditer(r";\s+(?=[\"“'‘]?[^\W\d_])", ln):
        before = ln[: m.start()]
        if before.count('"') % 2 or before.count("“") > before.count("”"):
            continue
        if re.search(
            rf",\s*(?:(?:the\s+)?witness\s+)?(?:[A-Z][\w'’.\u2010\u2011-]*\s+){{1,3}}(?:\w+ly\s+)?(?:{rules_reader.SPEECH}|{TESTIFY}|said)$",
            before,
        ):
            continue  # "It was not merely baseless, Ember Collins insisted; Kiera Callen had invented ..."
        parts.append(ln[start : m.start()])
        start = m.end()
    return parts + [ln[start:]]


def parse(prompt: str, multi: bool | None = None, witnesses=None) -> rules_reader.Puzzle:
    """rules_reader.parse over the prepared prompt, with the rule read from all text before the testimony; `multi` (the
    prompt field's answer type) overrides the question wording."""
    text = prepare(prompt, witnesses)
    p = rules_reader.parse(text, multi)
    rows = [ln.strip() for ln in text.splitlines()]
    # rules_reader.sentences removes final stops. A roster's final initial/abbreviation
    # keeps its own punctuation before the people pass consumes the names.
    roster_stops = {ln[:-1] for ln in rows if ln.endswith(".") and roster_stop(ln) == ln and roster_names(ln)}
    p.lines = [ln + "." if ln in roster_stops else ln for ln in p.lines]
    if (
        people.ROSTER_APART or people.TESTIFIERS_APART_ALL
    ):  # a roster line the rule text took ("The witnesses are: ..." before "### Testimony")
        kept = set(p.lines)  # still lists separate people; the people pass reads it for its vetoes only
        p.head_rosters = [
            names
            for ln in rows
            if ln and ln not in kept and roster_stop(ln) not in kept and (names := roster_names(ln))
        ]
    start = next((i + 1 for i, ln in enumerate(rows) if re.search(rf"{HEAD_WORDS}\s*:\s*$", ln, re.I)), None)
    if p.attack is None or start is not None:
        head = " ".join(rows[: start - 1]) if start else p.rule
        rm = re.search(
            r"unless\b.*?\b(?:that|saying|says|claiming|claims|stating|states)\s+(?:they|he|she|the witness|the "
            r"witnesses|a witness|it|them|this witness)\s+(?:are|is|were|was|have been|has been|had been)\s+"
            r"(.+?)(?:[.;,]\s|\.$|;|$)",
            head,
            re.I,
        )
        attack = rm.group(1).strip() if rm else rules_reader.rule_attack(head)
        last = max((i for i, ln in enumerate(rows) if re.search(rf"{HEAD_WORDS}\s*:\s*$", ln, re.I)), default=None)
        if not attack and start and last is not None and last + 1 > start:
            # a layout met in development runs: "... following facts:" then "Rule: ..." then "**Witness statements**": the rule sits
            # between the first heading and the testimony heading, so read the text up to the last heading
            head2 = " ".join(rows[:last])
            rm = re.search(
                r"unless\b.*?\b(?:that|saying|says|claiming|claims|stating|states)\s+(?:they|he|she|the witness|the "
                r"witnesses|a witness|it|them|this witness)\s+(?:are|is|were|was|have been|has been|had been)\s+"
                r"(.+?)(?:[.;,]\s|\.$|;|$)",
                head2,
                re.I,
            )
            attack = rm.group(1).strip() if rm else rules_reader.rule_attack(head2)
            if attack:
                head = head2
        if attack:
            p.attack = attack
        p.rule = head
    heads = [i for i, ln in enumerate(rows) if re.search(rf"{HEAD_WORDS}\s*:\s*$", ln, re.I)]
    if heads:  # a roster line above a testimony heading ("### Testimony") is still the puzzle's roster
        p.lines = [ln for ln in rows[: heads[-1]] if ln and ln not in p.lines and roster_names(ln)] + p.lines
    if p.attack is None:  # the rule after the testimony: a line that states the rule is not testimony
        for k in range(len(p.lines) - 1, -1, -1):
            rl = p.lines[k]
            rm = RULE_ATTACK.search(rl)
            if (
                RULE_LINE.search(rl)
                and (rm or re.search(r"\bwitness(?:es)?\b", rl, re.I))
                and not re.search(rf"\b(?:{rules_reader.SPEECH})\b\s+that\b", rl.split(" unless ")[0], re.I)
            ):
                attack = rm.group(1).strip() if rm else rules_reader.rule_attack(rl)
                if attack:
                    p.attack, p.rule = attack, rl
                    del p.lines[k]
                    break
    split = []
    for ln in p.lines:  # joined testimonies: "A says X is lying; The record shows B claiming ..."
        parts = split_semis(ln)
        if len(parts) > 1 and all(people.runs(x) for x in parts):
            split += [x[:1].upper() + x[1:] for x in parts]
        else:
            split.append(ln)
    p.lines = [
        ln
        for ln in split
        if not re.match(
            r"(?i)^(?:end your answer|e\.g\.|answer\b|give the|reply|"
            r"respond|return|output|list (?:the|every|all))",
            ln,
        )
    ]
    return p


QUOTE_OR_THAT = (
    r"\bthat\b|[\"“”‘]|(?:^|[\s,:])'(?=\w)"  # a single quote opens speech too: "They said, 'Do not trust A, B or C.'"
)


def roster_stop(name: str) -> str:
    """Remove a sentence stop while preserving a final initial or name abbreviation."""
    name = name.strip()
    if not name.endswith("."):
        return name
    token = name.split()[-1][:-1]
    if (token.isalpha() and len(token) == 1) or token in people.ABBR_TITLES | {"Jr", "Sr", "St", "Esq"}:
        return name
    return name[:-1].rstrip()


def roster_names(line: str, pairs: frozenset[str] = frozenset()) -> list[str] | None:
    """The names of a roster line ("The witnesses are A, B and C", "Witnesses: A, B, C"), or None."""
    rs = people.runs(line)
    if not rs or (len(rs) < 3 and not rules_reader.comma_name_spans(line, pairs, roster=True)):
        return None
    first = rs[1][0] if rs[0][0] == 0 and len(rs) > 1 else rs[0][0]  # a line-initial word may be misread
    if LIST_ACCUSE.search(line[first:]) or re.search(
        r"(?i)\baccording to\b(?!\s+(?:the|our|this|court)\b)|\b(?:said|stated|claimed) by\b", line
    ):
        return None  # "both A, B and C are lying", "every one of A, B, C is deceitful": testimony, not a roster
    pred_after = re.search(  # a predicate after the list ("... Cy to be mistaken", "... Cy were mistaken",
        r"(?i)\b(?:to\s+be|has\s+been|have\s+been|had\s+been|cannot|am|is|are|was|were|be|been|being|do|does|did|"
        r"can|could|will|would|shall|should|may|might|must)\b",
        line[rs[-1][1] :],
    )  # "... Cy can lie": any finite
    # form; only after the last name — a "Will" or "May" inside the list is a name, not a predicate
    for _rv in ROSTER_VERB.finditer(line[:first]):
        if re.match(r"\s*:", line[_rv.end() :]):
            continue  # "The following individuals testified: A, B, C" keeps its colon: a roster
        if pred_after:
            return None  # any reporting verb before a list with a predicate after it makes the line
            # testimony ("They believe not only A, B and C to be mistaken", "They said they considered A, B, C to be
            # mistaken"), whatever words sit between the verb and the list
        if all(
            w == ","
            or w.endswith("ly")
            or re.fullmatch(
                r"(?i)they|he|she|we|i|you|it|then|also|and|just|simply|even|only|merely|indeed|all|both|each|every", w
            )
            or ROSTER_VERB.fullmatch(w)
            for w in line[_rv.end() : first].split()
        ):  # focus modifiers
            # ("even", "only") between the reporting verb and the list do not make the line a roster
            return None  # "Major declares A, B and C to be deceitful", "They said they believed A, B and C
            # are ...": a speech verb right before the list (alone or in a chain of reporting verbs and pronouns)
            # names its speaker; the line is testimony, not a roster
    ms = [
        m
        for m in re.finditer(
            r"(?:\b(?:are|were|by|of|include|includes|including|is|individuals|people|persons|"
            r"witnesses|names|as|in|among|comprise|comprises|from)\s+|:\s*)(?=\S)",
            line,
        )  # "as", "in"
        if m.end() <= first + 1
    ]  # "Here are the individuals A, B and C"; "The testimony comes from A, B, C"
    m = ms[-1] if ms else None  # the last introducer before the list ("Listed below are the witnesses: A, B")
    if (
        m
        and m.group(0).startswith("from")
        and (
            any(  # a person named before "from" (a sentence-opening word is none)
                not (a == 0 and people.dict_word(t) and not people.is_first_name(t))
                for a, _, t in people.runs(line[: m.start()])
            )
            or re.search(rf"(?i)\b(?:{rules_reader.SPEECH}|{TESTIFY})\b", line[: m.start()])
        )
    ):
        return None  # "Ann said she heard from Bo, Cy and Dee": a named speaker's report, not a roster
    if m and not re.search(QUOTE_OR_THAT, line[:first], re.I):
        body = line[m.end() :]
    else:
        body = line[rs[0][0] :] if not re.search(QUOTE_OR_THAT, line, re.I) else ""
    tail = re.search(r"\b(?:will|are|were|have)\b.*$", body)
    if tail and re.search(rf"\b(?:{rules_reader.SPEECH}|{TESTIFY})\b", tail.group(0)) and people.runs(tail.group(0)):
        return None  # "Both A, B and C were declared to be lying by D", "'A, B and C are lying,' D declared": testimony
    body = re.sub(r"\s*(?:(?:will|are|were|have)\b.*)?$", "", body.rstrip())
    if not body:
        return None
    protected = {body.index(",", a, b) for a, b in rules_reader.comma_name_spans(body, pairs, roster=True)}
    cuts = [m for m in LIST_SEP.finditer(body) if not any(m.start() <= i < m.end() for i in protected)]
    starts, ends = [0] + [m.end() for m in cuts], [m.start() for m in cuts] + [len(body)]
    names = [roster_stop(body[a:b]) for a, b in zip(starts, ends) if roster_stop(body[a:b])]
    if (len(names) < 3 and not protected) or any(
        len(x.split()) > 6 or re.search(rf"\b(?:{rules_reader.SPEECH}|that|is|are)\b", x) for x in names
    ):
        return None
    if any(not people.is_cap(x) and x.split()[0] not in people.PARTICLES for x in names):
        return None
    if any(not people.is_cap(t) and t not in people.PARTICLES for x in names[:-1] for t in x.split()[1:]):
        return None  # "Witness Ann doubts Bo, Cy and Dee": a verb inside a list item, so testimony, not a roster
    if names:  # "We have called A, B and Ivy to the stand": the last name ends at its first lower-case word
        toks = names[-1].split()
        k = next((i for i, t in enumerate(toks) if i and not people.is_cap(t) and t not in people.PARTICLES), len(toks))
        last = " ".join(toks[:k])
        names[-1] = roster_stop(last)
    return names


def mention_variants(ments: list, cap: int = 9) -> list[tuple[list, dict]]:
    """The mention lists to score when a name occurs more than once in a line, each with its choice {name: mention
    index}. pairs.TaggerScorer marks the first mention of each name only, so in "Asked whether A considered B's
    testimony credible, A simply said: 'I wouldn't trust a word B says'" it marks the A and B of the question and the
    tagger finds neither speaker nor attack. A variant puts one mention of each repeated name first; the first variant
    is the list as given (its scores are the ones cached before). A name with more than three mentions offers its first
    and its last two; past cap variants, first and last; past that, the list as given."""
    by: dict[str, list] = {}
    for m in ments:
        if all((m[0], m[1]) != (x[0], x[1]) for x in by.setdefault(m[2], [])):
            by[m[2]].append(m)
    rep = {n: (ms if len(ms) <= 3 else ms[:1] + ms[-2:]) for n, ms in by.items() if len(ms) > 1}
    if not rep:
        return [(ments, {})]
    count = 1
    for ms in rep.values():
        count *= len(ms)
    if count > cap:
        rep = {n: [ms[0], ms[-1]] for n, ms in rep.items()}
        if 2 ** len(rep) > cap:
            return [(ments, {})]
    names = list(rep)
    out = []
    for combo in itertools.product(*[range(len(rep[n])) for n in names]):
        if not any(combo):
            out.append((ments, dict.fromkeys(names, 0)))
            continue
        lead = [rep[n][k] for n, k in zip(names, combo)]
        out.append((lead + [m for m in ments if m not in lead], dict(zip(names, combo))))
    return out


def pick_mentions(outs: list[tuple[tuple[dict, dict], dict]]) -> tuple[dict, dict]:
    """One (spk, pair) from the scores of mention_variants: a name's speaker probability is its best over its mentions;
    a pair takes, among the variants that mark the speaker's best mention, the reading least likely NONE (training
    labels every mention of the speaker SPK and every speaker-target mention pair with the statement's label)."""
    spk: dict = {}
    best: dict = {}
    for (s_, _), ch in outs:
        for n, p in s_.items():
            if n not in spk or p > spk[n]:
                spk[n], best[n] = p, ch.get(n)
    pair: dict = {}
    for (_, pr), ch in outs:
        for (a, t), d in pr.items():
            if ch.get(a) != best.get(a):
                continue
            if (a, t) not in pair or d.get("NONE", 0.0) < pair[(a, t)].get("NONE", 0.0):
                pair[(a, t)] = d
    return spk, pair


class Scorer:
    """Tagger pair scores on a rewritten line (pairs.TaggerScorer); a repeated name is scored at each of its mentions
    (mention_variants, pick_mentions)."""

    @staticmethod
    def check_prompt(prompt: object) -> None:
        if isinstance(prompt, str) and len(prompt) > MAX_PROMPT_CHARS:
            raise pairs.CandidateBudgetExceeded(f"prompt exceeds {MAX_PROMPT_CHARS} characters")

    def __init__(self, path: str, device: str):
        # Scores are memoized within an item only (no disk cache: a whole-run cache can itself exhaust memory before
        # item admission); the item guard isolates consecutive items.
        self.t = pairs.Cached(pairs.TaggerScorer(path, device))

    def begin_item(self) -> None:
        """Keep only one item's pair distributions and admission accounting in memory."""
        memo = getattr(self.t, "memo", None)
        if memo is not None:
            memo.clear()
        self._admitted = set()
        self._cost = [0, 0]

    def _admit(self, P: str, line: str, ments: list) -> None:
        if not hasattr(self, "_admitted"):
            self.begin_item()
        pending = {(P, line, tuple(v)) for v, _ in mention_variants(ments)} - self._admitted
        costs = [pairs.candidate_cost(P, line, list(v)) for _, _, v in pending]
        cost = [self._cost[0] + sum(x[0] for x in costs), self._cost[1] + sum(x[1] for x in costs)]
        if cost[0] > pairs.MAX_CANDIDATES or cost[1] > pairs.MAX_CANDIDATE_CHARS:
            raise pairs.CandidateBudgetExceeded(f"item requires {cost[0]} candidates / {cost[1]} characters")
        self._cost = cost
        self._admitted.update(pending)

    def score(self, P: str, line: str, ments: list, ctx: dict) -> tuple[dict, dict]:
        self._admit(P, line, ments)
        vs = mention_variants(ments)
        if len(vs) == 1:
            return self.t.score(P, line, ments)
        return pick_mentions([(self.t.score(P, line, v), ch) for v, ch in vs])

    def prefetch(self, prompts: list, policy: str = "R1", budget: float = 30, **kw) -> None:
        """Read every prompt once with a recorder, then score all recorded lines in large batches; the real reads then
        hit the memo. A line whose text depends on earlier scores misses it and is scored alone, so answers are equal."""
        import signal

        for prompt, *_ in prompts:
            self.check_prompt(prompt)
        if budget <= 0:
            raise TimeoutError("prefetch budget exhausted")
        rec = Recorder()
        started = time.monotonic()
        old_handler = signal.getsignal(signal.SIGALRM)
        old_timer = signal.getitimer(signal.ITIMER_REAL)

        def stop(*_):
            raise TimeoutError(f"prefetch over {budget:g} s")

        try:
            signal.signal(signal.SIGALRM, stop)
            signal.setitimer(signal.ITIMER_REAL, min(budget, old_timer[0]) if old_timer[0] else budget)
            judge = claim_nli.JUDGE
            try:
                # Discovery collects tagger calls only. The claim judge runs on the
                # real reading; loading it here could pause the discovery deadline.
                claim_nli.JUDGE = None
                for prompt, multi, *wit in prompts:
                    try:
                        read(prompt, rec, policy, multi=multi, **{**kw, **({"witnesses": wit[0]} if wit else {})})
                    except TimeoutError, MemoryError:
                        raise
                    except Exception:
                        pass
            finally:
                claim_nli.JUDGE = judge
            for P, line, m in rec.calls:
                self._admit(P, line, m)
            self.t.prefetch([(P, line, v) for P, line, m in rec.calls for v, _ in mention_variants(m)])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
            if old_timer[0]:
                signal.setitimer(
                    signal.ITIMER_REAL, max(1e-6, old_timer[0] - (time.monotonic() - started)), old_timer[1]
                )


class Oracle:
    """Gold labels of the row: a line takes the statement whose text it contains or is part of; placeholders map to
    gold witnesses through the entity's forms and the row's aliases. Rules first does not override gold labels."""

    gold_labels = True

    def use(self, r: dict) -> None:
        self.f2i = {f: x for x, fs in r.get("aliases", {}).items() for f in fs}
        ctx = normalize.fold_line(
            r.get("multi_label_prompt") or r.get("binary_prompt") or ""
        )  # names kept in the prompt
        self.st = [
            (
                rules_reader.norm(
                    typos(
                        people.normalise(
                            re.sub(  # as prepare reads the line; no emphasis
                                r"[\u200b\u200c\u200d\u2060\ufeff]|(?<!\w)[*_]{1,2}(?=\S)|(?<=\S)[*_]{1,2}(?!\w)",
                                "",
                                normalize.fold_line(st["text"]),
                            ),
                            keep_names=True,
                            names_from=ctx,
                        )
                    )
                ),
                st,
            )  # as read() folds the prompt
            for st in r["statements"]
        ]
        self.gold_ids = {x for e in r["edges"] for x in e[:2]} | {st["speaker"] for st in r["statements"]}

    def gold_id(self, ent: people.Entity) -> str | None:
        for f in [ent.canon] + ent.forms:
            if f in self.gold_ids:
                return f
            if f in self.f2i:
                return self.f2i[f]
            if re.search(r"\b(?:Jr|Sr|St)$", f) and f + "." in self.gold_ids:  # "Ian Jr" read, "Ian Jr." in gold
                return f + "."
            if people.untitled(f) in self.gold_ids:  # bare-name gold ("Judge Holly" read, "Holly" in gold)
                return people.untitled(f)
        low = {g.lower(): g for g in self.gold_ids if g}
        return next((low[f.lower()] for f in [ent.canon] + ent.forms if f.lower() in low), None)

    def statement(self, line: str) -> dict | None:
        ln = rules_reader.norm(line)
        hits = [(len(k), st) for k, st in self.st if k and (k in ln or (len(ln) > 8 and ln in k))]
        return max(hits, key=lambda h: h[0])[1] if hits else None

    def score(self, P: str, line: str, ments: list, ctx: dict) -> tuple[dict, dict]:
        names = list(dict.fromkeys(n for _, _, n in ments))
        st = self.statement(ctx["orig"])
        if not st:
            return dict.fromkeys(names, 0.0), {}
        gid = {n: self.gold_id(ctx["ents"][n]) for n in names}
        who = {st["speaker"], *st.get("co_speakers", [])} - {None, ""}  # joint testimony has co-speakers
        spk = {n: float(gid[n] in who) for n in names}
        pair = {}
        for n in names:
            for t in names:
                if gid[n] in who:  # a self-pair carries its label too ("A says that A is mendacious")
                    lab = st["label"] if gid[t] in st["targets"] else "NONE"
                    pair[(n, t)] = {x: float(x == lab) for x in LABELS}
        return spk, pair


class OraclePairs(Oracle):
    """Gold pair labels with the parser's speaker: the speaker of a line is the one guess_speaker picks from its names
    and references, as the rules would, not the gold speaker; every name of the line carries the gold statement's
    labels towards its targets, so a wrong speaker shows as wrong edges. Speaker errors the oracle hides count here."""

    def score(self, P: str, line: str, ments: list, ctx: dict) -> tuple[dict, dict]:
        names = list(dict.fromkeys(n for _, _, n in ments))
        if not names:
            return {}, {}
        ln, spans, ppl = ctx["orig"], ctx.get("spans"), ctx.get("ppl")
        ph_of = {e.eid: n for n, e in ctx["ents"].items()}
        guess = guess_speaker(ln, sorted(spans), ppl, ctx.get("keep", frozenset())) if spans and ppl else None
        who = ph_of.get(guess, names[0]) if guess is not None else names[0]
        spk = {n: float(n == who) for n in names}
        st = self.statement(ln)
        if not st:
            return spk, {}
        gid = {n: self.gold_id(ctx["ents"][n]) for n in names}
        pair = {}
        for n in names:
            who_gold = {st["speaker"], *st.get("co_speakers", [])}  # a self-pair is labelled only when the guessed
            for (
                t
            ) in names:  # speaker is the gold speaker too — a misread speaker who is merely a target is no self-attack
                lab = st["label"] if gid[t] in st["targets"] and (t != n or gid.get(who) in who_gold) else "NONE"
                pair[(n, t)] = {x: float(x == lab) for x in LABELS}
        return spk, pair


JOINT_VERB = (
    rf"\b(?:{rules_reader.SPEECH}|{TESTIFY}|agree|agreed|agrees|both|each|together|jointly|concur|concurred|concurs|"
    r"say|claim|state|testify|report|assert|insist|argue|declare|allege|swear|maintain|contend|note|affirm|"
    r"tell|told|aver|avers|averred|profess|professes|professed|attest|attests|attested|make|makes|made|give|"
    r"gives|gave|provide|provides|provided|offer|offers|offered|submit|submits|submitted|in unison|"
    r"depose|deposes|deposed|put forward|puts forward|present|presents|presented)\b"
)


def joint_subject(ln: str, ms: list) -> list:
    """The entity ids of a joint subject: two or more names before the line's first speech or agreement verb, joined
    only by commas, "and", "&" or "both" ("Ms. Ivanov and Zaylee agree that C", "Amy, Bo and Cy both say that ...")."""
    if TRAILING_TAG.search(ln):  # "Ann and Bo provided false testimony, Cy said": Cy's line, not a joint one
        return []
    lead_both = JOINT_LEAD.match(ln)  # "Both Ann and Bo say", "In concert, Ann and Bo profess": no verb yet
    v = next(
        (
            match
            for match in re.compile(JOINT_VERB, re.I).finditer(ln, lead_both.end() if lead_both else 0)
            if not any(a <= match.start() < b for a, b, _ in ms)
        ),
        None,
    )
    if not v:
        return []
    head = [(a, b, e) for a, b, e in ms if b <= v.start()]
    if len(head) < 2:
        return []
    between = [ln[head[k][1] : head[k + 1][0]] for k in range(len(head) - 1)]
    tail = ln[head[-1][1] : v.start()]
    lead = ln[: head[0][0]]
    if not all(re.fullmatch(r"\s*(?:,|and|&|,\s*and)\s*", x, re.I) for x in between):
        return []
    if not re.search(
        r"\b(?:and)\b|&", between[-1], re.I
    ):  # a list ends "... and Z": "Deposition, Isaiah stated" is not one
        return []
    cleft = re.match(r"(?i)\W*it\s+(?:is|was)\s", ln) and re.fullmatch(r"(?i)\s*who\s*(?:both\s*)?", tail)
    if (
        tail.strip()
        and not cleft
        and not (
            re.fullmatch(r"\s*[^\W\d_]+\s*", tail)  # "both", or a one-edit typo ("boht")
            and people.joint_marker(tail.strip())
        )
        and not (
            JOINT_ASIDE.fullmatch(ln[head[-1][1] : v.start()] + ln[v.start() : v.end()] + ",")
            if re.fullmatch(r"(?i)together|jointly|in unison|both", v.group(0))  # "A and B, appearing ... together,"
            else JOINT_ASIDE.fullmatch(tail)
        )
    ):  # "A and B, testifying jointly, state"
        return []
    if not JOINT_LEAD.fullmatch(lead):
        return []
    return list(dict.fromkeys(e for _, _, e in head))

    # "He is also a liar, Norah adds" (the pronoun is the accused there)


def guess_speaker(ln: str, ms: list, ppl: people.People, keep: frozenset[str]) -> int | None:
    """The likely speaker of a line, for references in the next one: a known frame, the only name, the name in a speaker
    tag after a quote, a name that opens the line before a verb, the name after "according to", the name before a
    speech verb, the agent of a passive ("was rejected by B"; the last one), the name after "by", else the first name."""
    if ppl is not None:
        known = {form for entity in ppl.ents for form in entity.forms}
        framed = rules_reader.speech_names(ln, known=known)
        if framed:
            a, b, _ = framed[0]
            established = next((e for x, y, e in ms if (x, y) == (a, b)), None)
            if established is not None:
                return established
    s = rules_reader.speaker_of(ln, keep, pairs=getattr(ppl, "pairs", frozenset()))
    if s:
        e = next((e for a, b, e in ms if ln[a:b] == s or ppl.name(e) == s), None)
        if e is not None:
            return e
    m = re.match(
        r"(?i)^\W*(?:the|this|that)\s+[^,;]{5,120}?,\s*((?:witness\s+)?(?-i:[A-Z])[\w'’.\u2010\u2011-]*"
        rf"(?:\s+(?-i:[A-Z])[\w'’.\u2010\u2011-]*){{0,2}})\s+(?:\w+ly\s+)?(?:{rules_reader.SPEECH})\b",
        ln,
    )  # "The story
    # A told about B, C declared ...":
    if m:  # a fronted topic; the main clause's subject after the comma speaks
        e = next((e for a, b, e in ms if ln[a:b].lower() == m.group(1).lower()), None)
        if e is not None:
            return e
    letters = [c for c in ln if c.isalpha()]
    if len(letters) > 8 and sum(c.isupper() for c in letters) > 0.8 * len(letters):  # a line in capitals is read
        keep_at = {k for a, b, _ in ms for k in range(a, b)}  # in lower case outside its names ('"...," NORA MUTTERED')
        ln = "".join(c if k in keep_at else c.lower() for k, c in enumerate(ln))
    ids = list(dict.fromkeys(e for _, _, e in ms))
    if len(ids) <= 1:
        return ids[0] if ids else None
    for a, b, e in ms[1:] if re.search(r"(?i)\bor\s+so\b", ln) else ():  # L1: "Ada is a liar — or so Hope would
        # have the court believe", "..., or so Hope claims"
        if OR_SO_BEFORE.search(ln[max(0, a - 40) : a]) and OR_SO_AFTER.fullmatch(ln[b : b + 80]) and b + 80 >= len(ln):
            return e
    for m in re.finditer(r",\s+(?:and|but|while|whereas)\s+", ln):  # a clause joined to the named speaker after
        kind = rules_reader.named_second(
            ln[: m.start()], m.group(0), ln[m.end() :]
        )  # it ("The witness stated that X ..., and Y
        later = [(a, b, e) for a, b, e in ms if a >= m.end()]  # added that ...") is that speaker's, not the witness
        if not kind or not later:  # referred to or the first name's
            continue
        if kind == "tag":
            return later[-1][2]
        a, b, e = later[0]  # the name opens the clause and a verb of saying follows it: not "..., and Y was said to
        if all(
            rules_reader.TITLE_WORD.match(w) or w.lower() in ("the", "witness") for w in ln[m.end() : a].split()
        ) and SAY_AFTER.match(ln[b:]):  # have been left confused", "contrary to what Y suggested", "and Y was
            return e  # the one who had hauled it"
        break

    def after(b: int) -> str:  # the text after a name, past the dot of a suffix ("Mallory Sr. said")
        return ln[b + 1 :] if ln[b : b + 1] == "." and re.search(r"\b(?:Sr|Jr|St)$", ln[:b]) else ln[b:]

    for q in QUOTE_CLOSE.finditer(ln) if re.match(r"\W*[\"“'‘]", ln) else ():
        for a, b, e in ms:  # '"A is lying," said B', '"A lied." B added', '"…," stated Officer B firmly'
            if a >= q.end() and (
                POST_VERB_FIRST.fullmatch(ln[q.end() : a])
                or (POST_NAME_FIRST.fullmatch(ln[q.end() : a]) and POST_VERB.match(after(b)))
            ):
                return e
    if (
        re.fullmatch(r"\W*(?:(?:the\s+)?witness\s+)?", ln[: ms[0][0]])
        and any(  # "Daisy is sure the car was blue,
            re.search(r"\b(?:like|unlike|than)\s+(?:what\s+)?$", ln[:a]) for a, _, e in ms[1:] if e != ms[0][2]
        )
    ):
        return ms[0][2]  # not black like Collins claimed": the one compared with is no speaker
    for a, b, e in ms[1:]:  # "Cassie stands to gain financially from the outcome, as Nyah-Zuna pointed out"
        if re.search(r",\s+as\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]) and re.fullmatch(
            rf"(?i)\s+(?:\w+ly\s+)?(?:{TAG_VERB}|{TESTIFY}|pointed out|noted|observed|remarked|put it|explained)"
            r"(?:\s+(?:to the (?:court|jury|panel|judge)|in court|under oath|on the stand))?\W*",
            ln[b:],
        ):
            return e
    m0 = re.match(r"\W*what\s+(?:(?:the\s+)?witness\s+)?$", ln[: ms[0][0]], re.I)  # "What Mackenzie described was
    if (
        m0
        and re.match(r"\s+(?:\w+ly\s+)?[a-z]+(?:ed|s)?\b[^,;]{0,40}?\b(?:was|is)\b", ln[ms[0][1] :])
        and not re.search(r"\b(?:was|is)\s+(?:\w+ly\s+)?\w+(?:ed|en)\b", ln[ms[0][1] :])
    ):  # a ... by Briella"; not "was declared by B",
        # "was dismissed as lies by B"
        return ms[0][2]
    for a, b, e in ms[1:]:  # "Isla claimed to have seen it, but Lillian stated it was a false account"
        if (
            re.search(r",\s+(?:and|but)\s+(?:(?:the\s+)?witness\s+)?\W?$", ln[:a])
            and (rules_reader.REFER_BACK.search(ln[b:]) or rules_reader.REFER_DOUBT.search(ln[b:]))
            and all(x < a for x, _, _ in ms if x != a)
            and re.match(
                r"\W?\s+(?:(?:\w+ly|further|also|then|later|again|even|too)\s+)?(?:[a-z]+(?:ed|es|s)|said|told|"
                r"swore|knew)\b",
                ln[b:],
            )
        ):
            return e
    a0, b0, e0 = ms[0]  # "Anabella submitted that ...", "In the record, Teagan attested that ...": the subject of a
    if (
        LEAD.fullmatch(ln[:a0])
        or re.fullmatch(
            r"\W*(?:[\w'’\u2010\u2011-]+\s+){0,3}[\w'’\u2010\u2011-]+,\s*(?:(?:the\s+)?witness\s+)?", ln[:a0]
        )
    ) and re.match(
        r"(?i)\s+(?:(?:has|had)\s+)?(?:\w+ly\s+)?(?:(?!(?:was|were|is|are|has|had|have|did|does)\b)[a-z]+"
        r"(?:ed|es|s)|said|told|swore|wrote)\s+that\b|\s+put\s+it\b[^:]{0,20}:",
        after(b0),
    ):  # verb + that
        return e0
    lead_cue = re.match(
        r"(?i)\W*(?:according\s+to|per|based\s+on|in\s+the\s+(?:\w+\s+)?(?:view|opinion|words|"
        r"assessment|estimation|judge?ment|eyes)\s+of|to\s+[A-Z]|as\s+\w+ed\s+by|by\s|as\s+(?:witness\s+)?"
        r"[A-Z])\b",
        ln,
    )  # "By B, ...", "As B told the jury, ..."
    for a, b, e in ms[:1]:  # "To Rhett, the tale spun by Liberty was ...", "In the words of Meadow, Allison swore"
        if (LEAD_CUE.search(ln[:a]) or LEAD_SOURCE.search(ln[:a])) and re.match(
            r"(?i)(?:['’]s\s+(?:own\s+|[a-z]+\s+)?(?:account|testimony|statement|words|deposition|evidence|report|view|version|"
            r"recollection|estimation|assessment|reckoning|judge?ment|opinion|admission))?(?:\s*,|\s+it\s+(?:was|is)\b)",
            after(b),
        ):
            return e  # also "By B's account, ...", "According to the testimony provided by B, ..."
        if re.match(r"(?i)\W*as\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]) and re.match(  # "As B told the jury, ..."
            rf"(?i)\s+(?:(?:has|had)\s+)?(?:\w+ly\s+)?(?:{TAG_VERB}|clarif\w*|observed|wrote)\b", after(b)
        ):
            return e
    for a, b, e in ms:  # "B lied ..., A told the inquest.", "What B claimed, A noted, contradicts ...", "That B
        if (
            not lead_cue
            and re.search(r"[,;]\s*(?:(?:the\s+)?witness\s+)?$", ln[:a])
            and (
                re.match(  # swore ..., A
                    rf"(?i)\s+(?:(?:would|will|could|might|must|can)\s+)?(?:\w+ly\s+)?{TAG_VERB}\b[^,;]{{0,80}}?(?:[,;]|[\W_]*$)",
                    after(b),
                )
                or re.match(
                    r"(?i)\s+(?:\w+ly\s+)?(?!(?:was|were|is|are|has|had|does|did)\b)[a-z]+(?:ed|s)\s*,", after(b)
                )
                or (
                    re.match(
                        r"(?i)\s+(?:\w+ly\s+)?(?!(?:was|were|is|are|has|had|does|did)\b)"
                        r"[a-z]+(?:ed|s)\s*[.!?]?[\"”']?\s*$",
                        after(b),
                    )
                    and not re.search(rf"(?i)\b(?:{rules_reader.SPEECH}|{TESTIFY})\s+(?:that\b|:|[\"“])", ln[:a])
                )
            )
        ):
            # flatly stated."; any bare verb tag before a comma, or at the end of a line with no reporting verb
            # before it ("..., Kaliyah revealed."; not "Leah ... said that in that interview, Noah lied")
            return e
    for a, b, e in ms:  # an appositive or relative clause between the speaker and the verb
        if (LEAD.fullmatch(ln[:a]) or re.search(r"[,;]\s*$", ln[:a])) and APPOSITIVE.match(after(b)):
            return e
    for a, b, e in ms:  # '..., noted Skylar.' (the line's last name)
        if TAG_END.search(ln[:a]) and (
            re.fullmatch(r"(?i)(?:\s+(?:under\s+oath|in\s+court|on\s+the\s+stand))?\W*", after(b))
            or re.match(r"\s*[,;]", after(b))
        ):
            return e
    w0 = ln[ms[0][0] : ms[0][1]]
    lead_subject = (
        LEAD.fullmatch(ln[: ms[0][0]])
        and POST_VERB.match(after(ms[0][1]))
        and not (  # "Jeremiah
            " " not in w0 and people.dict_word(w0) and not people.is_first_name(w0) and w0 not in pool_set()
        )
    )  # recounted"
    for (
        a,
        b,
        e,
    ) in ms:  # "The view expressed by B is that ...", "Implied by B was the belief that ...", "Documents
        if (
            (not lead_subject or a == ms[0][0])
            and re.search(r"(?i)\b(?:by|from)\s+(?:(?:the\s+)?witness\s+)?$", ln[:a])
            and re.match(
                r"(?i),?\s+(?:(?:was|is|were|are)\s+(?:(?:the|a|an)\s+\w+\s+)?that\b|(?:shows?|showed|indicates?|indicated|"
                r"demonstrates?|demonstrated|suggests?|suggested|reveals?|revealed|proves?|proved)\s+that\b)",
                after(b),
            )
        ):
            return e  # that ..."
        if re.search(r"(?i)\bby\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]) and re.match(
            r"['’]s\s+(?:own\s+)?account\b", after(b)
        ):
            return e  # "It is evident, by witness B's account, that ..."
    for (
        a,
        b,
        e,
    ) in ms:  # "... is confirmed by the evidence presented by B", "the court hears from witness B that ...",
        if (
            re.search(
                r"(?i)\b(?:was|were|is|are|been|being)\s+(?:\w+ly\s+)?[a-z]+(?:ed|en)\s+by\s+(?:(?:an?|the)\s+)?[\w\u2010\u2011-]+\s+"
                r"(?:[a-z]+ed\s+)?(?:from|of|by)\s+(?:(?:the\s+)?witness\s+)?$",
                ln[:a],
            )
            or (
                re.search(
                    r"(?i)\b(?:hears?|heard|learn(?:s|ed|t)?|received?)\s+(?:(?:testimony|evidence|an?\s+(?:account|statement))\s+)?"
                    r"from\s+(?:(?:the\s+)?witness\s+)?$",
                    ln[:a],
                )
                and re.match(r"(?i)\s+(?:[a-z]+ing\s+)?that\b", after(b))
            )
            or (
                re.fullmatch(r"(?i)\W*it\s+(?:was|is)\s+(?:(?:the\s+)?witness\s+)?", ln[:a])
                and re.match(r"(?i)\s+who\b", after(b))
            )
        ):
            return e  # "It was B who said ..."
    for (
        a,
        b,
        e,
    ) in ms:  # "The evidence presented by B contradicted what C had stated", "Statement made by B that ..."
        if (
            (
                SOURCE_BY.search(ln[:a])
                or re.fullmatch(
                    r"(?i)\W*(?:the|a|an)\s+(?:[\w\u2010\u2011-]+\s+){0,2}?[\w\u2010\u2011-]+\s+[a-z]+(?:ed|en)\s+"
                    r"by\s+(?:(?:the\s+)?witness\s+)?",
                    ln[:a],
                )
            )
            and re.fullmatch(
                r"(?i)\W*(?:the\s+|a\s+|an\s+)?(?:[\w\u2010\u2011-]+\s+){0,2}?[\w\u2010\u2011-]+\s+(?:[a-z]+(?:ed|en)\s+)?(?:by|from)\s+"
                r"(?:(?:the\s+)?witness\s+)?",
                ln[:a],
            )
            and (
                POST_VERB.match(after(b).lower())
                or re.match(r"\s+that\b", after(b))
                or re.match(
                    r"(?i)\s+(?:was|is|were|are)\s+(?:\w+ly\s+|not\s+)*"
                    r"(?:consistent|inconsistent|incompatible|at\s+odds|"
                    r"in\s+conflict|irreconcilable|contradictory)\b",
                    after(b),
                )
            )
        ):
            return e
    for a, b, e in ms:  # "The statement given by B was that ...": B's own statement, its content follows
        if (
            SOURCE_BY.search(ln[:a])
            and re.fullmatch(
                r"(?i)\W*(?:(?:the|a|an)\s+)?(?:[\w\u2010\u2011-]+\s+){0,3}?(?:by|from)\s+"
                r"(?:(?:the\s+)?witness\s+)?",
                ln[:a],
            )
            and re.match(
                r"(?i),?\s+(?:(?:was|is|were|are)\s+(?:that\b|:|[\"“])|(?:shows?|showed|"
                r"indicates?|indicated|demonstrates?|demonstrated|suggests?|suggested|"
                r"reveals?|revealed|proves?|proved)\s+that\b)",
                after(b),
            )
        ):
            return e  # "Evidence presented by B shows that ..."
        if re.search(r"(?i)\bby\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]) and re.match(r",\s+that\b", after(b)):
            return e  # "It must be noted, by Witness B, that ..."
        if re.search(
            r"(?i)\bby\s+(?:(?:an?|the)\s+)?(?:assertion|claim|statement|testimony|account|remark|evidence)s?\s+"
            r"(?:[a-z]+ed\s+)?(?:from|of|by)\s+(?:(?:the\s+)?witness\s+)?$",
            ln[:a],
        ):  # "refuted by evidence
            # presented by B"
            return e  # "The veracity of A was challenged by an assertion from B"
        if re.search(r"(?i)\bfor\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]) and re.match(
            r"(?i)\s+to\s+(?:\w+ly\s+)?(?:claim|say|state|assert|suggest|argue|maintain|insist|allege|contend)\b",
            after(b),
        ):
            return e  # "It is hardly inaccurate for B to claim that ..."
    for (
        a,
        b,
        e,
    ) in ms:  # "B is recorded as having stated that"; an end tag "..., per B." before the speech-verb rule
        if RECORDED_AS.match(after(b)) or (SOURCE_TAG.search(ln[:a]) and re.fullmatch(r"[^,;]{0,40}?[\W_]*", after(b))):
            return e
    a0, b0, e0 = ms[0]  # "What A was compelled to state was that ...": A, unless a passive names B after "was"
    if re.fullmatch(r"(?i)\W*what\s+(?:(?:the\s+)?witness\s+)?", ln[:a0]) and re.search(
        r"(?i)\b(?:was|is)\b", after(b0)
    ):
        return next(
            (
                e
                for a, b, e in ms
                if a > b0
                and GEN_PASSIVE.search(ln[b0:a])
                and not re.search(r"(?i)\b(?:that|the\s+fact)\b", ln[b0:a])
                and not (NONFINITE_BY.search(ln[:a]) or SOURCE_BY.search(ln[:a]))
            ),
            e0,
        )
    for a, b, e in ms:  # "The court heard witness Jenna describe ..."
        if re.search(
            r"(?i)\b(?:court|jury|judge|panel|tribunal|bench|inquest|hearing)\s+heard\s+(?:(?:the\s+)?witness\s+)?$",
            ln[:a],
        ) and re.match(
            r"(?i)\s+(?:\w+ly\s+)?(?!(?:on|in|at|the|a|an|to|from|with|for|of|and|but|about|"
            r"that|this|his|her|their|its|it|was|is|were|are|as|by)\b)[a-z]+\b",
            after(b),
        ):
            return e
    agent = [
        (a, b, e)
        for a, b, e in ms
        if (PASSIVE_BY.search(ln[:a]) or GEN_PASSIVE.search(ln[:a]))
        and not NONFINITE_BY.search(ln[:a])
        and not SOURCE_BY.search(ln[:a])
        and not (ln[:a].lower().endswith("to ") and re.search(r"\bby\b", ln[b:], re.I))
    ]  # "attributed to A by B"
    for _a, b, e in agent:  # "It is alleged by witness A that B holds ...": the agent before a that-clause
        if re.match(r"(?i),?\s+(?:to\s+the\s+effect\s+)?that\b", after(b)):  # "given by A to the effect that"
            return e
    for a, b, e in ms:  # "Though B was sober, A countered that ...", "Asked about B's evidence, A answered ..."
        if SUBORD_LEAD.search(ln[:a]) and (POST_VERB.match(after(b)) or REL_AFTER.match(after(b))):
            return e
    for a, b, e in ms:  # "Witness B contested the validity of the information offered by A", "B formally disputed ..."
        word = ln[a:b]  # "Evidence indicates that A said ...", "Claims made ...": a sentence word read as a name
        if (
            LEAD.fullmatch(ln[:a])
            and POST_VERB.match(ln[b:])
            and not (
                " " not in word and people.dict_word(word) and not people.is_first_name(word) and word not in pool_set()
            )
        ):  # "Saige" is in the dictionary and in the names
            return e
        break
    for (
        a,
        b,
        e,
    ) in ms:  # after the line-start rule ("Sadie dwelled on Ella's position that"): "It is the opinion of witness A that ...", "It was A's position that ..."
        if (HELD.search(ln[:a]) and re.match(r",?\s+that\b", after(b), re.I)) or HELD_AFTER.match(after(b)):
            return e
    for a, _b, e in ms:  # "..., according to B", "Per B, ...", "Based on B's account, ..."
        if re.search(r"(?:\baccording to|^\W*per|^\W*ba?s?e?d on)\s+(?:(?:the\s+)?witness\s+)?$", ln[:a], re.I):
            return e
    for a, b, e in ms:
        v = re.match(
            rf"(?:['’](?:s(?=\s+(?:\w+ed|said|told|swore|wrote)\s+(?:that\b|[,:\"“])))?)?,?\s+(?:who\s+)?"
            rf"(?:(?:has|had|have)\s+)?(?:\w+ly\s+)?(?:{rules_reader.SPEECH}|{TESTIFY}|(?=[a-z]+(?:ed|es|s)\b){TAG_VERB})\b",
            after(b),
            re.I,
        )  # "Gabriel claims",
        # "A flatly stated"
        if (
            v
            and not (
                re.search(r"\b(?:what|which|whatever)\s+(?:(?:the\s+)?witness\s+)?$", ln[:a], re.I)
                and re.match(
                    r"\s+(?:was|were|is|are|has|had)\b(?!\s+(?:that\b|:))", after(b)[v.end() :], re.I
                )  # "What A
            )
            and not re.search(r"^\W*that\s+$", ln[:a], re.I)
            and not re.search(  # asserted was that ..." is A's testimony
                r"(?i)(?<!\bwas\s)(?<!\bis\s)\b(?:what|whatever|anything|everything|nothing|something|a\s+word|than)\s+"
                r"(?:(?:the\s+)?witness\s+)?$",
                ln[:a],
            )
        ):  # "put any faith in what Levi has said"
            return e  # not "what A said was found by B" (a subject clause), not "That A holds ... was maintained by B"
    for a, _b, e in ms:  # after the speech-verb rule: "..., as documented by Witness B", "..., per B."
        if SOURCE_TAG.search(ln[:a]):
            return e
    for a, b, e in ms:  # "X's hoax was, in B's view, ...", "in the view of B", "..., as B observed"
        if (
            (
                re.search(r"(?i)\b(?:in|from)\s+$", ln[:a])
                and re.match(
                    r"(?i)['’]s\s+(?:own\s+)?(?:view|opinion|eyes|estimation|judge?ment|assessment|mind|reckoning|telling)\b",
                    ln[b:],
                )
            )
            or (
                re.search(r"(?i)(?:^|[,;]\s*)in\s+$", ln[:a])
                and re.match(  # "..., in Jose's account, ..."
                    r"(?i)['’]s\s+(?:own\s+)?(?:account|words)\b", ln[b:]
                )
            )
            or re.search(
                r"(?i)\b(?:in|from)\s+the\s+(?:\w+\s+)?(?:view|opinion|eyes|estimation|judge?ment)\s+of\s+$", ln[:a]
            )
            or (
                re.search(r"(?i)(?:^|[,;]\s*)as\s+(?:(?:the\s+)?witness\s+)?$", ln[:a])
                and re.match(
                    rf"(?i)\s+(?:(?:has|had)\s+)?(?:\w+ly\s+)?(?:{TAG_VERB}|clarif\w*|observed|put it|saw it)\b",
                    after(b),
                )
            )
        ):
            return e
    for a, b, e in ms:  # "B's testimony was untrustworthy to A"; "... the point A pressed"
        if (
            (
                HOLDER_TO.search(ln[:a])
                and not re.search(r"\bby\b", ln[b:], re.I)  # not "attributed to A by B"
                and not re.search(r"(?i)\bby\b", ln[max(0, a - 70) : a])  # "attributed by A to B"
                and not (
                    LEAD.fullmatch(ln[: ms[0][0]])
                    and re.match(r"(?i)\s+(?:was|is|were|are|seemed|appeared)\b", after(ms[0][1]))
                )
            )
            or (  # "Witness A was not generous to B"
                REL_VERB.search(ln[:a])
                and (POST_VERB.match(after(b)) or REL_AFTER.match(after(b)))
                and not any(x > a for x, _, _ in agent)
            )
        ):  # "A discrepancy in what A said was identified by B"
            return e
    if agent:  # "A's claim was dismissed by B", "The opposite of what was said by A was asserted by B": the last agent,
        # or the one a that-clause follows ("It was noted by A that ... had been provided by C")
        return next((e for a, b, e in agent if re.match(r",?\s+that\b", ln[b:], re.I)), agent[-1][2])
    for a, _b, e in ms:
        if re.search(r"(?i)\baccording to(?: the \w+(?: \w+)? (?:of|by|from))?\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]):
            return e  # "..., according to the account given by witness B"
        if (
            re.search(r"\bfrom\s+(?:witness\s+)?$", ln[:a], re.I)
            or (re.search(r"(?i)\bby\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]) and GEN_PASSIVE.search(ln[:a]))
        ) and not (SOURCE_BY.search(ln[:a]) or NONFINITE_BY.search(ln[:a])):  # "by B" after a passive only
            return e
    by_ = [
        (a, b, e)
        for a, b, e in ms
        if SOURCE_BY.search(ln[:a]) or re.search(r"(?i)\bby\s+(?:(?:the\s+)?witness\s+)?$", ln[:a])
    ]
    free = [
        (a, b, e)
        for a, b, e in ms
        if (a, b, e) not in by_ and not re.search(r"(?i)\b(?:about|concerning|regarding|against)\b[^,;]{0,30}$", ln[:a])
    ]
    return free[0][2] if free else by_[0][2] if by_ else ms[0][2]  # the first other name; "the account given by
    # witness Kenna about Renata": no other name, the source speaks (no subject preference)


def group_subject(ln: str, groups: dict[str, list[int]]) -> tuple[int, int, list[int]] | None:
    """(start, end, members) when the line's subject is a defined group that speaks ("The committee says that ..."),
    the longest noun first ("the committee panel" is never "the committee"); any other frame of one speaker after."""
    for g in sorted(groups, key=len, reverse=True):
        noun = r"\s+".join(map(re.escape, g.split()))
        m = re.match(rf"\W*(?P<r>the\s+{noun})\s+(?:\w+ly\s+)?(?:{rules_reader.SPEECH}|{TESTIFY})\b", ln, re.I)
        if m:
            return m.start("r"), m.end("r"), groups[g]
    gs = rules_reader.group_speaking(
        ln, groups
    )  # "According to the panel, ...": the frames the parser reads for one person
    return (gs[0], gs[1], groups[gs[2]]) if gs else None


def build_people(
    p: rules_reader.Puzzle, coref: str, mav: people.Maverick | None, fuzzy: bool, witnesses: list | None = None
):
    """The puzzle's people and its testimony lines, read with the chosen coreference.

    Returns (people, lines, mentions per line, the reference each line opens with or None, the further references
    per line, the names the claim and group nouns keep from merging). Roster lines (a bare list of names) become
    rosters, not testimony lines."""
    pairs = rules_reader.name_pairs(p.lines, witnesses or [])
    keep = rules_reader.claim_keep(p.claim, p.lines, pairs)
    keep |= rules_reader.group_nouns_said("\n".join(p.lines + [p.rule or ""])) - set(witnesses or [])
    rosters, lines = [], []
    if witnesses:  # the item's own list of all witnesses, read as a roster
        rosters.append([w for w in witnesses if isinstance(w, str) and w.strip()])
    for ln in p.lines:
        names = roster_names(ln, pairs)
        if names:
            rosters.append(names)
        else:
            lines.append(ln)
    references = frozenset(m.group("q").casefold() for ln in lines if (m := ALL_OTHERS.search(ln)))
    ppl = people.People(
        lines,
        rosters,
        keep,
        fuzzy=fuzzy,
        pool=pool(),
        attack=p.attack,
        reference_forms=references,
        listed=getattr(p, "head_rosters", ()),
    )
    lines = [ln for k, ln in enumerate(lines) if k not in ppl.nick_lines]
    ments = [ppl.mentions(ln) for ln in lines]
    speakers = [None] * len(lines)
    for k, ln in enumerate(lines):
        speakers[k] = guess_speaker(ln, ments[k], ppl, keep)
    refs: list = [None] * len(lines)
    if coref == "rules":
        refs = people.references(lines, ments, speakers)
    elif coref == "maverick" and mav is not None:
        refs = mav.resolve(lines, ments)
    elif coref == "combo" and mav is not None:  # rules where they resolve, Maverick where they find nothing
        rr, mr = people.references(lines, ments, speakers), mav.resolve(lines, ments)
        refs = [a or b for a, b in zip(rr, mr)]
    extra: list[list] = [[] for _ in lines]  # references inside sentences (Maverick over the passage)
    if coref == "agree" and mav is not None:  # rules, unless the pronoun's gender contradicts the rule's antecedent
        refs = people.references(lines, ments, speakers)
        allm = mav.resolve_all(lines, ments)
        for k, rs in enumerate(allm):
            first = refs[k]
            m0 = next((r for r in rs if r[0] == 0), None)
            if first and m0 and m0[2] != first[2] and _clash(ln_word(lines[k]), ppl.name(first[2])):
                refs[k] = m0
            first = refs[k]
            extra[k] = [r for r in rs if not (first and r[0] < first[1] and first[0] < r[1])]
    if coref in ("maverick", "combo") and mav is not None:
        for k, rs in enumerate(mav.resolve_all(lines, ments)):
            first = refs[k]
            extra[k] = [r for r in rs if not (first and r[0] < first[1] and first[0] < r[1])]
            if coref == "maverick" and not first:
                refs[k] = next((r for r in extra[k] if r[0] == 0), None)
                extra[k] = [r for r in extra[k] if r is not refs[k]]
    return ppl, lines, ments, refs, extra, keep


POSTPOSED_ANY = os.environ.get("PART_POSTPOSED_ANY", "1") != "0"
INVERTED_REPORTS = (
    os.environ.get("PART_INVERTED_REPORTS", "1") != "0"
)  # inverted and dash report frames, closing tags that keep the claim


def rules_pair(text: str, pms: list, P: str) -> tuple[str | None, str] | None:
    """(speaker, target) placeholders when rules_reader.read_rules reads the rewritten line as an attack with the rule's own
    word P (policy "literal": articles and "not" forms as the rules match them), else None. A line that ends in a
    that-clause "T is P" in another frame ("Under questioning, A revealed that T is P", "He also says that T is P")
    gives (None, target): the scorer's speaker attacks T, unless the frame does not commit to it (a negation, a
    question, a denial, hearsay). Lines with a stray single capital letter are left alone: it would read as a slot."""
    if not P or not pms:
        return None
    order = list(dict.fromkeys(n for _, _, n in pms))
    if len(order) > 26:
        return None
    letter = {n: chr(65 + k) for k, n in enumerate(order)}
    out, pos, gaps = "", 0, []
    for a, b, n in sorted(pms):
        if a < pos:
            continue
        gaps.append(text[pos:a])
        out += text[pos:a] + letter[n]
        pos = b
    gaps.append(text[pos:])
    out += text[pos:]
    if any(re.search(r"(?<![\w'’.])[A-Z](?![\w'’])", g) for g in gaps):
        return None
    inv = {v: k for k, v in letter.items()}
    got = rules_reader.read_rules(out, P, "literal")
    if got and got[1] == "attack":
        sp, tg = inv.get(got[0]), inv.get(got[2] or "")
        return (sp, tg) if sp and tg else None
    m = re.match(
        r"^\W*([A-Z]) (is|was|are|were|has been|had been) (?:also |too |equally |likewise )?([^,]+?)(?:\s+(?:too|as well|also))?,?\s+"
        r"(?:witness\s+)?([A-Z]) (?:also )?(?:adds|added|says|said|notes|noted|insists|insisted|claims|claimed|"
        r"states|stated|maintains|maintained)\W*$",
        out,
    )  # "She is also untrustworthy, Dominic adds"
    if m:
        got = rules_reader.read_rules(f"A says that B {m.group(2)} {m.group(3)}", P, "literal")  # the rules' slots
        if got and got[1] == "attack":
            sp, tg = inv.get(m.group(4)), inv.get(m.group(1))
            if sp and tg:
                return sp, tg
    if INVERTED_REPORTS:  # a closing tag that keeps the claim (", no question", ", that's what she's saying")
        out = TAIL_TAG.sub("", out)
    m = POSTPOSED_ANY and re.match(  # "B diddled, according to A", "B lies, A alleged" (any predicate)
        rf"^\W*([A-Z]) ([^,;:]+?),\s+(?:according to (?:[Ww]itness\s+)?([A-Z])|(?:[Ww]itness\s+)?([A-Z]) (?:also )?"
        rf"(?:{rules_reader.SPEECH}{'|put it plainly|was adamant' if INVERTED_REPORTS else ''})"
        rf"{'|(?:' + POSTPOSED_INV + r') (?:[Ww]itness\s+)?([A-Z])' if INVERTED_REPORTS else '()'})\W*$",
        out,
    )  # "B took the court in, recalled A"; "B gipped, A put it plainly"
    if m:
        got = rules_reader.read_rules(f"A says that B {m.group(2)}", P, "literal")
        if got and got[1] == "attack":
            sp, tg = inv.get(m.group(3) or m.group(4) or m.group(5)), inv.get(m.group(1))
            if sp and tg and sp != tg:
                return sp, tg
    m = INVERTED_REPORTS and re.match(  # a dash frame ("Per A - B has been P", "A - B remains P.")
        r"^\W*(?:[Pp]er\s+)?(?:[Ww]itness\s+)?([A-Z])\s+[-–—]\s+([A-Z] [^:;]+?)\W*$", out
    )
    if m:
        got = rules_reader.read_rules("A says that " + m.group(2).replace(m.group(2)[0], "B", 1), P, "literal")
        if got and got[1] == "attack":
            sp, tg = inv.get(m.group(1)), inv.get(m.group(2)[0])
            if sp and tg and sp != tg:
                return sp, tg
    m = re.match(
        r"(.*\b(?:that|tht)|.*?:)\s+[\"“'‘]?([A-Z] (?:is|was|are|were|has been|had been) [^\"”]+?)[\"”'’]?\.?$", out
    )
    if not m and rules_reader.LIT_VARIANTS:  # a non-copular clause ("... that B made it all up")
        m = re.match(r"(.*\b(?:that|tht)|.*?:)\s+[\"“'‘]?([A-Z] [^\"”]+?)[\"”'’]?\.?$", out)
    if not m or NOT_COMMITTED.search(m.group(1)) or rules_reader.embedded(m.group(1)):
        return None  # "He also says that B is P"; not "Nobody says that B is P", "Ann denies that B is P"
    got = rules_reader.read_rules("A says that " + m.group(2), P, "literal")  # the clause read in the rules' own frame
    tg = inv.get(got[2] or "") if got and got[1] == "attack" else None
    return (None, tg) if tg else None


LIT_ATTACK = generator.POLICIES["R1"]  # the attack labels whose mass a rule-word line gives to PRED under LITU


def lit_rule_word(line: str, P: str, pair: dict) -> dict:
    """Policy LITU: on a line that states the rule's own relation ("T is P", "T1 and T2 were all P", with P
    exactly as the rule words it), every attack the tagger reads is the rule's relation: the mass of the R1 attack
    labels moves to PRED, so a tagger WORD/SINC/CRED reading of the rule's phrase counts. Other lines keep the tagger's
    PRED alone. A line without the copula form ("the testimony of T was fundamentally P", "T was deliberately P")
    is left to the tagger."""
    if not generator.lit_rule_match(line, P):
        return pair
    return {
        k: {
            x: (sum(v for y, v in d.items() if y in LIT_ATTACK) if x == "PRED" else (0.0 if x in LIT_ATTACK else v))
            for x, v in d.items()
        }
        for k, d in pair.items()
    }


def lit_phrase_only(line: str, P: str, pair: dict) -> dict:
    """Policy LITF: a line without the rule's own phrase P states no literal attack, so its PRED mass goes to
    zero (a tagger PRED reading of "is dishonest" under the rule "unless ... they are liars"). Applied only to puzzles
    whose testimony uses P verbatim somewhere."""
    pn = " ".join((P or "").casefold().split())
    if not pn or generator.lit_phrase_match(line, P):
        return pair
    return {k: {x: (0.0 if x == "PRED" else v) for x, v in d.items()} for k, d in pair.items()}


def liv_read_pair(
    ln: str, prompt: str, p: rules_reader.Puzzle, pair: dict, s: str, ppl, ents: dict, thr: float
) -> dict:
    """LIV's positive main-clause reading over live scored pairs; all other pairs stay intact.

    PART_LIV=1 also applies it under LIT, so a run can select it without changing --policy.
    """
    from monologos import (
        assertion_gate,  # imported lazily: assertion_gate imports pipeline
    )

    phrases = assertion_gate.phrases_of(prompt, p)
    if not phrases:
        return pair
    other_names = frozenset(
        w.casefold()
        for e in ppl.ents
        for f in [e.canon, *e.forms]
        for w in re.findall(r"[\w'’\u2010\u2011-]+", str(f))
        if w.casefold() not in assertion_gate.STOPWORDS
    )

    def forms(x: str) -> list[str]:
        e = ents.get(x)
        return [e.canon] if e else [x]

    out = dict(pair)
    for a, t in pair:
        if a != s or t == s:
            continue
        # Eligibility uses the same precision as the stored pair trace.
        if round(pair[(a, t)].get("PRED", 0.0), 3) <= 0:
            continue
        rd = assertion_gate.read_pair(ln, forms(t), phrases, forms(a), other_names)
        if rd == "attack":
            out[(a, t)] = {x: float(x == "PRED") for x in LABELS}
    return out


def polarity_guard(text: str, pair: dict, P: str, labs: set, thr: float, add: bool = True) -> dict:
    """Where polarity.reading reads "T is W" in the rewritten line with confidence and disagrees with the
    scorer under the run's policy, its label replaces the scorer's. It takes an attack away (a denial or a negated
    attack word: NEG; a virtue: SUPPORT) and, with add (rules first), adds one only for the rule's own word (PRED);
    another attack word or a negated virtue stays with the scorer."""
    out = dict(pair)
    for (a, t), d in pair.items():
        lab = polarity.reading(text, t, P)
        if lab is None or (lab in labs and (lab != "PRED" or not add)):
            continue
        if (sum(v for k, v in d.items() if k in labs) > thr) != (lab in labs):
            out[(a, t)] = {x: float(x == lab) for x in LABELS}
    return out


SPEECH_VERBS = (  # the report verbs of hearsay_guard, named (HEARSAY_VERB) and unnamed (_HS_VERB) reporters alike
    "said|says|say|told|tells|stated|states|remarked|remarks|claimed|claims|"
    "asserted|asserts|reported|reports|mentioned|mentions|declared|declares|insisted|insists|swore|swears|"
    "testified|testifies|confided|confides|whispered|whispers|wrote|writes|alleged|alleges|maintained|maintains|"
    "explained|explains|noted|notes|added|adds|recounted|recounts|admitted|admits"
)
HEARSAY_VERB = re.compile(  # a reported person's own speech verb right after the name ("Bella said: ...")
    rf"\s*,?\s*(?:(?:has|had|have)\s+)?(?:{SPEECH_VERBS})\b(?!\s+(?:that\s+)?(?:he|she|they)\b)"
)


def named_report(text: str, pms: list, s: str, t: str, lo: int, t0: int) -> bool:
    """A name B (not s, not C) after position lo and before the mention of C at t0 is followed by its own speech verb
    (HEARSAY_VERB) and is no co-speaker of s ("A and B say" is joint testimony)."""
    for y0, y1, y in pms:
        if y in (s, t) or not (lo < y0 and y1 <= t0):
            continue
        gap = text[max(b for x, b, n in pms if n == s and x < y0) : y0]
        joint = len(gap) < 80 and re.fullmatch(  # every word ends at a separator: no backtracking blow-up
            r"\s*,?\s*(?:[^\W\d_][\w'’\u2010\u2011-]*(?:\s*,\s*|\s+))*(?:and|&|as well as)\s*", gap
        )
        if HEARSAY_VERB.match(text, y1) and not joint:
            return True
    return False


def hearsay_guard(text: str, pms: list, pair: dict, s: str, labs: set, thr: float, P: str = "") -> dict:
    """The line's speaker s reports another person's words ('A reported: "B said: 'C is P'"', "A alleges that B
    stated that C is P", "According to A, B claimed that C is P"): s does not accuse C (the generators' gold: OTHER,
    nested reports and quotes deeper than one), so the attack s -> C is taken away. B is no co-speaker ("A and B say"
    is joint testimony) and stands after s's first mention and before C. PART_HEARSAY=1 under the literal policies
    also takes reports by an unnamed reporter (unnamed_report), and takes the attack away only when every mention of C
    the rule phrase P follows is reported ("her colleague said that C is P, and I agree that C is P" stays an
    attack); otherwise C's first mention after s decides."""
    out = dict(pair)
    first_s = min((a for a, _, n in pms if n == s), default=None)
    if first_s is None:
        return out
    lit = HEARSAY_UNNAMED and labs == {"PRED"}
    for (a, t), d in pair.items():
        if a != s or sum(v for k, v in d.items() if k in labs) <= thr:
            continue
        t0 = min((x for x, _, n in pms if n == t and x > first_s), default=None)
        if t0 is None:
            continue
        if not lit:
            if named_report(text, pms, s, t, first_s, t0):
                out[(a, t)] = {x: float(x == "OTHER") for x in LABELS}
            continue
        ms = sorted((x, b) for x, b, n in pms if n == t and x > first_s)
        rel = [i for i, (x, b) in enumerate(ms) if asserts_p(text, pms, b, P)] or [0]
        if all(
            named_report(text, pms, s, t, ms[i - 1][0] if i else first_s, ms[i][0])
            or unnamed_report(text, pms, s, t, first_s, ms[i][0])
            for i in rel
        ):
            out[(a, t)] = {x: float(x == "OTHER") for x in LABELS}
    return out


# PART_HEARSAY=1: hearsay through a reporter who is not a named witness (lines the generated sets label SINC; LIT):
# "Witness A says that her roommate told her that C is P", "A heard from a neighbour that C is P", "A says that,
# according to his boss, C is P", "A's friend said that C is P". The reporter asserts P, the speaker only reports it,
# so s -> C is no attack. A report the speaker endorses ("as her roommate told her, C is P") and the speaker's own
# telling ("A told her that C is P", "A says she told them that C is P") stay attacks. Only under the literal policies
# (attack labels {PRED}: LIT, LITU, LITF); under R1 and the other policies the generators' gold keeps such a line
# SINC, an attack (the generators' hearsay forms).
HEARSAY_UNNAMED = os.environ.get("PART_HEARSAY") == "1"
_HS_DET = r"(?:a|an|the|his|her|their|my|our|its|one|some|another|this|that)"
_HS_FN = r"(?!(?:and|or|but|nor|that|this|who|whom|which|he|she|they|it|i|we|you|him|her|them|me|us|not|never)\b)"
_HS_W = rf"{_HS_FN}[^\W\d_][\w'’\u2010\u2011-]*"  # a content word of the reporter's noun phrase
_HS_OWN = r"(?:words|testimony|statement|statements|account|evidence|version|story|answer|answers|deposition|report)"
# a source that is no reporter: the speaker's own evidential base or a document ("according to my own observations")
_HS_EVID = (
    rf"(?:{_HS_OWN}|accounts|versions|stories|depositions|reports|observations?|records?|notes?|files?|"
    r"diar(?:y|ies)|documents?|data|findings?|memor(?:y|ies)|experiences?|knowledge|eyes|ears|views?|"
    r"opinions?|understanding|analys[ie]s|investigations?|research|readings?|impressions?|sense|"
    r"judge?ments?|recollections?|beliefs?|calculations?|estimates?|reckoning|count|logs?|minutes|"
    r"transcripts?|letters?|emails?|e-mails?|messages?|texts?|papers?|charts?|footage|recordings?|"
    r"photos?|photographs?|tapes?|video|videos|facts?|proof|information|info|sources?)"
)
_HS_HEAD = rf"(?!{_HS_EVID}\b){_HS_W}"  # the reporter's head noun: a person, no evidential base
_HS_NP = rf"{_HS_DET}\s+(?:{_HS_W}\s+){{0,3}}?{_HS_HEAD}"  # "a colleague", "their own former boss"
_HS_OBJ = r"(?:him|her|them|me|us|you|(?:the|a|an)\s+[^\W\d_][\w\u2010\u2011-]*(?:\s+[^\W\d_][\w\u2010\u2011-]*)?)"
_HS_TELL = "told|tells|informed|informs|assured|assures"  # verbs that take the hearer as object: "told her that"
_HS_VERB = (
    rf"(?:(?:{_HS_TELL})\s+{_HS_OBJ}|"
    rf"(?:{'|'.join(v for v in SPEECH_VERBS.split('|') if v not in _HS_TELL.split('|'))})\b)"
)
# a coordinated reporter is a co-speaker: "A together with her colleague said", "A and a friend said" (joint testimony)
_HS_JOINT = r"(?<!\band\s)(?<!\bwith\s)(?<!\bwell\sas\s)(?<!&\s)(?<!\bplus\s)(?<!\balongside\s)(?<!\bboth\s)"
UNNAMED_REPORT = [
    re.compile(
        rf"(?i)(?<![\w'’])(?<!\bas\s){_HS_JOINT}{_HS_NP}\s+(?:(?:has|had|have)\s+)?{_HS_VERB}\s+"
        rf"(?:to\s+(?:him|her|them|me|us)\s+)?(?:that\s+)?$"
    ),  # "... her roommate told her that "
    re.compile(
        rf"(?i)(?<![\w'’])heard\s+(?:it\s+)?(?:from\s+{_HS_NP}\s+)?(?:that\s+)?$"
    ),  # "... heard from a friend that "
    re.compile(rf"(?i)(?<![\w'’])according\s+to\s+{_HS_NP}\s*,?\s*$"),  # "..., according to her boss, "
    re.compile(
        rf"(?i)^['’]s\s+(?!{_HS_EVID}\b)(?:[^\W\d_][\w\u2010\u2011-]*\s+){{0,2}}?(?!{_HS_EVID}\b)[^\W\d_][\w\u2010\u2011-]*\s+"
        rf"(?:(?:has|had|have)\s+)?{_HS_VERB}\s+(?:that\s+)?$"
    ),  # "A's friend said that "
]
_P_STOP = frozenset("a an the is are was were be been being of to in on at for and or not no very".split())


def asserts_p(text: str, pms: list, b: int, P: str) -> bool:
    """A word of the rule phrase P (its stem: grammatical variants count) follows this mention of C, before the next
    name and within the clause: the mention is an assertion of P about C. Without P no mention counts."""
    stems = [
        w[:3] if len(w) <= 4 else w[: max(4, len(w) - 2)]
        for w in re.findall(r"[^\W\d_]+", P.casefold())
        if w not in _P_STOP
    ]
    if not stems:
        return False
    nxt = min((x for x, _, _ in pms if x >= b), default=len(text))
    clause = re.split(r"[.;!?]", text[b:nxt][:120], maxsplit=1)[0].casefold()
    return any(re.search(rf"(?<![^\W\d_]){re.escape(st)}", clause) for st in stems)


def unnamed_report(text: str, pms: list, s: str, t: str, first_s: int, t0: int) -> bool:
    """The text between the last name before this mention of C (the speaker, another name or an earlier mention of
    C, from s's first mention on) and C is a report by someone who is not the speaker (UNNAMED_REPORT)."""
    prev = max((b for x, b, n in pms if first_s <= x and b <= t0), default=None)
    if prev is None:
        return False
    gap = text[prev:t0][-160:]
    return any(p.search(gap) for p in UNNAMED_REPORT)


# an accusation put as a question ("Can anyone believe B?") is no attack (question_guard); PART_QUESTION_OTHER=0 turns
# the guard off and the tagger's reading stands (the task does not settle which convention holds)
QUESTION_OTHER = os.environ.get("PART_QUESTION_OTHER", "1") != "0"
QUOTE_Q = re.compile(
    r'["“]((?:[^"“”.!?]|[.!?](?!\s))*?\?)\s*["”]'
)  # a quoted question: "Does anyone believe that B ...?"
_OPENER = r"(?:(?:look|honestly|well|sure|so|listen|now|okay|ok|seriously|frankly|come on|really|and|but|oh|yeah|right)\s*,?\s+)*"
INTERROGATIVE = re.compile(  # a clause that asks: it opens (after interjections) on an auxiliary or a wh-word
    r"(?i)\s*" + _OPENER + r"(?:(?:do|does|did|can|could|would|will|should|shall|is|are|was|were|has|have|had|am|may|"
    r"might|must|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|doesn['’]t|don['’]t|didn['’]t|can['’]t|couldn['’]t|won['’]t|"
    r"wouldn['’]t|shouldn['’]t|haven['’]t|hasn['’]t|who|whom|whose|how|why|where|when|which)\b|what\s+(?:is|are|was|"
    r"were|do|does|did|can|could|would|should|will|makes?|kind|sort|reason|evidence|proof)\b)"
)
TRUE_Q = re.compile(
    r"(?i)\s*" + _OPENER + r"(?:isn['’]t it|is it not|wasn['’]t it|was it not)\s+(?:true|the case|a fact)"
)
ASK_WHETHER = re.compile(
    r"(?i)[^.;!?\"“]{0,80}?\b(?:asked|asks|wondered|wonders|questioned|questions|queried|queries)\b"
    r"[^.;!?\"“]{0,90}?\b(?:whether|if|how|why)\b"
)

PASSIVE_ASK = re.compile(
    r"(?i)\b(?:was|were|is|are|been|being|be|get|got|when|once|after)\s+(?:\w+\s+)?(?:asked|questioned|queried)\b"
)


def question_guard(text: str, pms: list, pair: dict, s: str, labs: set, thr: float) -> dict:
    """An accusation the speaker s puts as a question is no attack (the generators' and the panel's convention:
    221 of 223 natural question accusations read OTHER): T stands inside a quoted question that s says ('A asked the
    investigators: "Does anyone actually believe that T is telling the truth?"', 'A replied: "Can anyone truly trust
    what T says?"'; the whole quote is one question) or after "s asked (...) whether/if/how" ("A asked the panel whether it
    is even possible to believe the story that T has presented"). The question follows a mention of s with no other
    name between, and every mention of T after that mention of s is inside a question."""
    out = dict(pair)
    s_at = sorted(b for a, b, n in pms if n == s)
    if not s_at:
        return out
    spans: list[tuple[int, int, int]] = []  # (end of s's mention, start, end of the question)
    for m in QUOTE_Q.finditer(text):
        starts = [m.start(1)] + [m.start(1) + c.end() for c in re.finditer(r",\s+", m.group(1))]
        ask = next((p for p in starts if INTERROGATIVE.match(text, p) and not TRUE_Q.match(text, p)), None)
        if ask is None:
            continue  # the question is the clause that asks ('"Given what we know, how can anyone believe B?"');
        # '"Selah just wasn't playing with a full deck, you know what I mean?"' and '"Isn't it true that B ...?"' assert
        before = [b for b in s_at if b <= m.start()]
        if before and not any(before[-1] <= a < m.start() for a, _, n in pms if n != s):
            spans.append((before[-1], ask, m.end(1)))
    for b in s_at:
        m = ASK_WHETHER.match(text, b)
        if m and not any(b <= a < m.end() for a, _, n in pms if n != s) and not PASSIVE_ASK.search(m.group(0)):
            nxt = re.search(r'[.;!]\s|["“]', text[m.end() :])
            spans.append((b, m.end(), m.end() + nxt.start() if nxt else len(text)))
    if not spans:
        return out
    lead = min(b for b, _, _ in spans)
    for (a, t), d in pair.items():
        if a != s or sum(v for k, v in d.items() if k in labs) <= thr:
            continue
        t_at = [x for x, _, n in pms if n == t and x >= lead]  # "Asked whether T could be believed, A replied: ..."
        if t_at and all(any(lo <= x < hi for _, lo, hi in spans) for x in t_at):
            out[(a, t)] = {x: float(x == "OTHER") for x in LABELS}
    return out


_GROUP = r"(?:witnesses|people|persons|individuals|testifiers|ones|deponents)"
ALL_OTHERS = re.compile(  # a quantified accusation: "everyone else here is P", "all the other witnesses are P"
    r"\b(?P<q>(?:every(?:one|body) else|every other (?:witness|person|individual|one|deponent)|"  # more wordings
    rf"(?:all|each|each and every one|every one|any) of (?:the )?(?:other|remaining) {_GROUP}|"
    rf"(?:all )?(?:the )?(?:other|remaining) {_GROUP}|all others|each of the others|"
    rf"the rest of (?:them|the {_GROUP}|those who [\w ]{{1,40}}?))"
    r"(?:\s+(?:who|that)\s+[^,.;:!?]{1,60}?|\s+(?:here|present|in (?:this|the) (?:room|case|court|matter|proceedings?)|"
    r"on the stand|before the court))?)\s+(?P<v>is|are|was|were)\s+(?P<pred>[^.!?]+)",
    re.I,
)


def soften_caps(prompt: str) -> str:
    """Names written in capitals inside mixed-case lines ("Under oath, DEV affirmed that ALAN is a false
    narrator", "It was IRIS who insisted ...") read as names in title case ("Dev", "Alan", "Iris"), so the speaker
    rules see them as they see other names; at least two such names in the puzzle, each in a person's slot somewhere
    (people.CAPS_RUN, as people.runs reads them). The scorer ignores case (rule S13)."""
    lines = prompt.split("\n")
    words: set[str] = set()
    for ln in lines:
        if people.upper_line(ln):
            continue
        for m in people.CAPS_RUN.finditer(ln):
            ws = m.group(0).split()
            if (
                (
                    people.person_slot(ln, m.start(), m.end())
                    or re.match(r"\s+who\b|['’]s\b", ln[m.end() : m.end() + 6])
                    or re.search(r"\b(?:by|to|of)\s+$", ln[max(0, m.start() - 4) : m.start()])
                )
                and not any(
                    w in people.ACRONYMS
                    or rules_reader.stopword(w.capitalize())
                    or re.fullmatch(people._ROMAN + "|" + people._DEGREES, w)
                    for w in ws
                )
                and not re.search(r"(?i)\b(?:he|she|they|it|we|i|you|who)\s+$", ln[max(0, m.start() - 8) : m.start()])
            ):
                words.update(ws)
    if len(words) < 2:
        return prompt
    rx = re.compile(
        r"(?<![\w'’\u2010\u2011-])(?:"
        + "|".join(map(re.escape, sorted(words, key=len, reverse=True)))
        + r")(?![\w\u2010\u2011-])"
    )
    title = lambda w: re.sub(r"[^\W\d_]+", lambda x: x.group(0).capitalize(), w)
    return "\n".join(ln if people.upper_line(ln) else rx.sub(lambda m: title(m.group(0)), ln) for ln in lines)


def dotted(n: str, prompt: str) -> str:
    """The name with its dot back when the prompt writes it so ("Mallory Sr." at a sentence end lost its dot to the
    sentence split)."""
    return n + "." if re.search(r"\b(?:Sr|Jr|St|Esq)$", n) and re.search(re.escape(n) + r"\.", prompt) else n


def spelled(n: str, raw: str) -> str:
    """The name in the raw prompt's own spelling, mixed case first ("O'Neil" in a roster over "O'NEIL")."""
    pat = rf"(?<![\w'’\u2010\u2011-]){re.escape(n)}(?![\w\u2010\u2011-]|['’]\w\w)"
    if re.search(pat, raw):  # the spelling of the prompt as given, before the fold
        return n
    occ = [m.group(0) for m in re.finditer(pat, raw, re.I)]
    if not occ and "-" in n:  # a hyphen normalize made plain ("Anne\u2010Marie" read as Anne-Marie): the prompt's
        hy = re.escape(n).replace(r"\-", "[-\u2010\u2011\ufe63\u2212]")  # own hyphen in the answer
        occ = [
            m.group(0) for m in re.finditer(rf"(?<![\w'’\u2010\u2011-]){hy}(?![\w\u2010\u2011-]|['’]\w\w)", raw, re.I)
        ]
    return next(
        (o for o in occ if not o.isupper() and not normalize.sponge_word(o)),
        occ[0] if people.STRICT_SURFACE and occ else n,
    )  # strict: a form written in the prompt


def line_references(
    ln: str,
    ms: list,
    rf: tuple | None,
    ex: list,
    k_ln: int,
    *,
    ppl,
    ments: list,
    coref: str,
    groups: dict,
    gender_ok: bool,
    prev_se: int | None,
    prev_targets: list[int],
    recent: list[int],
    edges: dict,
    intro: tuple[int, int, int] | None,
    named: int,
) -> dict:
    """Who the references of testimony line k_ln point to, by the rules: a pronoun or "the same witness" in front
    (the speaker before, or the one just accused for "in turn"), "the former"/"the latter", "they both", a closing tag
    ("..., he answered"), "that witness", "she adds", or a group that speaks ("The committee says").

    ms are the line's name mentions, rf the people pass's reference in front and ex its other references, as
    (start, end, entity). Returns the mentions left (a group subject takes its span), rf, ex, joins (starts of the
    second span of a reference to two people), branch (which rule set rf, for the trace), m (the front reference's
    match), adds (the reading of "..., she adds") and group_co (the other members of a speaking group)."""
    joins: set[int] = set()
    m = people.REF.match(ln)
    if m and any(m.end() <= a <= m.end() + 1 for a, _, _ in ms):
        m = None  # "The witness the arresting officer reported": the named (role) witness, no reference
    if m and named_tag(ln, ms):
        m = None  # "The witness stated that ..., according to Emma": the tag names the witness
        if rf and rf[0] == 0:
            rf = None  # and the people pass's reading of "The witness" as the speaker before goes too
    if m is None and coref != "maverick":
        m = front_ref(ln, ms)  # "He, pointing to the documents, asserted ...", "After a pause, she told ..."
    branch = ("fn" if rf else "none") if m else None  # people.references' answer, or none
    if (
        m
        and not (m.group(2) or m.group(3))
        and prev_se is not None
        and coref != "maverick"
        and not (coref == "agree" and rf and rf[2] != prev_se and _clash(ln_word(ln), ppl.name(prev_se)))
    ):
        ref = prev_se  # "He", "She", "They", "The same witness": the speaker decoded before
        branch = "prev"
        if in_turn(ln[:40]) and prev_targets and not (gender_ok and gender_clash(m.group(1), prev_targets[0], ppl)):
            ref = prev_targets[0]  # "She in turn says": the one just accused answers (gender check off)
            branch = "in_turn"
        elif prev_targets and named_adds(ln, ms) is not None:  # "He is also a liar, Norah adds": Norah speaks, the
            tagger = named_adds(ln, ms)  # pronoun is someone Norah accused before, else the one just accused
            before = [t for (s_, t) in reversed(list(edges)) if s_ == tagger] + prev_targets
            ref = next((x for x in before if not gender_clash(m.group(1), x, ppl)), prev_targets[0])
            branch = "named_adds"
        elif m.group(1) and m.group(1).capitalize() in ("He", "She") and also(ln):  # "She also says", "She alsso says"
            want, g = m.group(1).lower(), people.gender(ppl.name(prev_se))  # "he" / "she"
            alt = people.title_name_gender(ppl.name(prev_se))
            if g and g != want:
                ref = next((x for x in reversed(recent) if people.gender(ppl.name(x)) == want), ref)
                branch = "also_gender"
            elif alt and alt != want:  # "Major Lorelei": maybe a man; a clear fit among the two before wins
                ref = next(
                    (
                        x
                        for x in list(reversed(recent))[1:3]
                        if people.gender(ppl.name(x)) == want and not people.title_name_gender(ppl.name(x))
                    ),
                    ref,
                )
                branch = "also_title"
        elif m.group(1) and any(e == prev_se and a >= m.end() for a, _, e in ms):  # "Rhea said ... . He,
            want = m.group(1).lower()  # when pressed, accused Rhea ...": not the one it accuses; the latest
            ref = next(
                (
                    x
                    for x in reversed(recent)
                    if x != prev_se
                    and (  # speaker before, gender-fitting first
                        people.gender(ppl.name(x)) == want
                    )
                ),
                next((x for x in reversed(recent) if x != prev_se), ref),
            )
            branch = "not_self"
        rf = (m.start(), m.end(), ref)
    elif m and (m.group(2) or m.group(3)) and intro and named - intro[2] <= 3 and coref != "maverick":
        rf = (m.start(), m.end(), intro[1] if m.group(2) else intro[0])  # the latter / former of the intro line
        branch = "intro"
    ad = ADDS.search(ln)
    adds = None
    if ad and coref != "maverick" and not any(a < ad.end(1) and ad.start(1) < b for a, b, _ in ms):
        # "She is also P, he adds": the pronoun first is the one just accused, the speaker is the accuser before
        want = ad.group(1).lower()
        cand = [x for x in reversed(recent) if not rf or x != rf[2]]
        fit = [x for x in cand if want == "they" or people.gender(ppl.name(x)) in (None, want)]
        if fit or cand:
            ex = [r for r in ex if not (r[0] < ad.end(1) and ad.start(1) < r[1])] + [
                (ad.start(1), ad.end(1), (fit or cand)[0])
            ]
            adds = ex[-1]
    if coref != "maverick":  # "The second claimed ...", "... told the panel that the former has lied"
        two = last_two(ments, k_ln)
        for a_, b_, which in latfor(ln, ms) if two else []:
            e_ = two[0] if which in ("former", "first") else two[1]
            if a_ == 0 or (m is not None and a_ == m.start()):
                if rf is None:
                    rf = (a_, b_, e_)
                    branch = branch or "latfor"
            elif not any(x < b_ and a_ < y for x, y, _ in list(ms) + ex + ([rf] if rf else [])):
                ex = ex + [(a_, b_, e_)]
        for a_, b1, a2, b_ in plural_refs(ln, ms) if two else []:
            if a_ == 0 or (m is not None and a_ == m.start()):  # "They both said", "The pair stated"
                if rf is None or rf[0] == a_:
                    rf = (a_, b1, two[0])
                    ex = [r for r in ex if not (r[0] < b_ and a_ < r[1])] + [(a2, b_, two[1])]
                    joins.add(a2)
                    branch = "plural"
            elif PLURAL_SLOT.search(ln[:a_]) and not any(  # mid-line only in a target slot
                x < b_ and a_ < y for x, y, _ in list(ms) + ex + ([rf] if rf else [])
            ):
                ex = ex + [(a_, b1, two[0]), (a2, b_, two[1])]
                joins.add(a2)
    if coref != "maverick" and prev_se is not None:
        for a_, b_, p_ in tag_pronouns(ln, ms):  # "'Daisy is not telling the truth,' he answered"
            if not any(x < b_ and a_ < y for x, y, _ in list(ms) + ex + ([rf] if rf else [])):
                e_ = prev_se
                if gender_clash(p_, prev_se, ppl):
                    e_ = next((x for x in reversed(recent) if people.gender(ppl.name(x)) == p_.lower()), prev_se)
                ex = ex + [(a_, b_, e_)]
        for a_, b_ in prev_witness(ln, ms):  # "Jeremiah stated that that witness was lying"
            if not any(x < b_ and a_ < y for x, y, _ in list(ms) + ex + ([rf] if rf else [])):
                ex = ex + [(a_, b_, prev_se)]
    grp = group_subject(ln, groups) if groups else None
    group_co = []
    if grp:
        ms = [x for x in ms if not (x[0] < grp[1] and grp[0] < x[1])]
        ex = [x for x in ex if not (x[0] < grp[1] and grp[0] < x[1])]
        rf, group_co, branch = (grp[0], grp[1], grp[2][0]), grp[2][1:], "group"
    return {
        "ms": ms,
        "rf": rf,
        "ex": ex,
        "joins": joins,
        "branch": branch,
        "m": m,
        "adds": adds,
        "group_co": group_co,
    }


def read(
    prompt: str,
    scorer,
    policy: str,
    coref: str = "rules",
    ph_mode: str = "names",
    repair: bool = False,
    mav: people.Maverick | None = None,
    spk_min: float = 0.0,
    fuzzy: bool = True,
    multi: bool | None = None,
    thr: float = 0.5,
    multi_spk: float | None = None,
    rules_first: bool = True,
    roster: str = "out",
    witnesses: list | None = None,
    guard: bool = True,
    identity_on: bool = True,
    band: tuple[float, float] | None = None,
) -> tuple[object, dict]:
    """thr: attack probability above which a pair is an attack. multi_spk: every name whose speaker probability reaches
    it also speaks the line (joint or two joined testimonies); None keeps one speaker per line. rules_first: a line the
    rules read as "S says that T is P" (P the rule's attack word) is S's attack on T whatever the scorer gives (not
    with gold labels). roster: "out" answers only witnesses who testify (the training convention); "in" also answers a
    witness named only in a roster line when believed (ladder.levels's gold_alt_roster). witnesses: the item's list of all
    witnesses (a test-file field), read as one more roster. identity_on: look-alike names the people pass kept apart
    (identity.py) are solved merged and apart, and the likelier reading answers when the two disagree (on by default;
    --no-identity turns it off). band (lo, hi): a speaker-target pair whose attack probability lies strictly between
    lo and hi is an uncertain attack; the answer is the most probable one over the readings of the uncertain attacks
    (probabilistic argumentation, constellation approach: each attack holds with its probability, independently);
    None keeps the threshold. With no pair inside the band the answer equals the threshold answer.

    Stages: (1) normalise and parse the prompt, build its people and placeholder names; (2) per testimony line,
    resolve its references (line_references), score its pairs and apply the guards (effect), and collect attacks,
    speakers and claimers; (3) "everyone else" lines and the claim NLI check; (4) answer: the grounded extension,
    over the readings of uncertain attacks (band), uncertain references and look-alike names (identity).
    Returns the answer and the trace of the reading."""
    # (1) normalise, parse, people
    if not isinstance(prompt, str):  # a null or non-text prompt reads as empty
        prompt = ""
    prompt = prompt.encode("utf-8", "replace").decode("utf-8").replace("\x00", " ")  # lone surrogates, NUL bytes
    raw = prompt
    prompt = normalize.fold(prompt)  # invisible characters, quotation styles, marks, joins, abnormal case
    prompt = soften_caps(prompt)
    p = parse(prompt, multi, witnesses)
    labs = generator.RUN_POLICIES[policy]
    ppl, lines, ments, refs, extra, keep = build_people(p, coref, mav, fuzzy, witnesses)
    ph = people.placeholders(ppl, prompt, pool(), ph_mode)
    back = {v: k for k, v in ph.items()}
    ents = {ph[e.eid]: e for e in ppl.ents}
    groups = groups_of(people.normalise(prompt, keep_names=True), ppl) if coref != "maverick" else {}
    group_co: list[int] = []  # the other members of a group that speaks the current line
    P = p.attack or ""
    pn_lit = " ".join(P.casefold().split())
    p_used = bool(pn_lit) and any(
        re.search(r"(?<![a-z])" + re.escape(pn_lit) + r"(?![a-z])", " ".join(x.casefold().split())) for x in p.lines
    )  # LITF's guard
    speakers: list[int] = []
    edges: dict[tuple[int, int], float] = {}
    band_pairs: dict[tuple[int, int], float] = {}  # band: every speaker-target pair above lo, with its probability
    claimers: set[int] = set()
    sentences = []
    line_ents: list[set[int]] = []  # the entities that speak each decoded line (sentences[k])
    prev_se = None
    recent: list[int] = []  # decoded speakers, latest last (for "They both")
    prev_targets: list[int] = []  # accused in the last decoded line ("She in turn says ...")
    intro: tuple[int, int, int] | None = None  # (first, last, line index) of "A and B were heard next"
    quantified: list[tuple[int, str, str]] = []  # (speaker, rewritten line, original line) of "everyone else is P"
    named = 0
    reflog: list[dict] = []  # per line: the rules' reading of its references, and the fallback's (reference_reader.py)
    read.reflog = reflog  # the last call's records, read by tests
    read.people = (ppl, lines, ments)  # and its people, testimony lines and mentions
    use_fb = reference_reader.FALLBACK is not None and coref == "rules" and not isinstance(scorer, Recorder)
    ref_unc: list[dict] = []  # references read two ways: (sentence index, P(primary), both readings' contributions)
    fixed: dict = {"edges": {}, "band": {}, "speakers": [], "claimers": set()}  # contributions of the certain lines

    def effect(ln: str, ms: list, spans: list) -> dict | None:
        """One line's reading with these spans, applied to nothing: the speaker decoded, the co-speaker of "They
        both", the attacks, speakers and claimers the line contributes, the targets it accuses."""
        text, pms = people.rewrite(ln, spans, ph, joins=joins) if joins else people.rewrite(ln, spans, ph)
        spk, pair = scorer.score(P, text, pms, {"orig": ln, "ents": ents, "spans": spans, "ppl": ppl, "keep": keep})
        if not spk:
            return None
        rr = rules_pair(text, pms, P) if rules_first and not getattr(scorer, "gold_labels", False) else None
        if rr:  # the rules read "S says that T is P" with the rule's own word: an attack, whatever the scorer said
            fs, ft = rr
            if fs is not None:
                spk = {n: (1.0 if n == fs else min(v, 0.5)) for n, v in spk.items()} | {fs: 1.0}
            else:
                fs = max(spk, key=spk.__getitem__)
            pair = {**pair, (fs, ft): {x: float(x == "PRED") for x in LABELS}}
        if guard and not getattr(scorer, "gold_labels", False):
            pair = polarity_guard(text, pair, P, labs, thr, add=rules_first)
        s = max(spk, key=spk.__getitem__)
        if guard and not getattr(scorer, "gold_labels", False):
            pair = hearsay_guard(text, pms, pair, s, labs, thr, P)
            if QUESTION_OTHER:  # the current convention for accusing questions (switch: PART_QUESTION_OTHER=0)
                pair = question_guard(text, pms, pair, s, labs, thr)
        if policy in ("LITU", "LITF") and not getattr(scorer, "gold_labels", False):
            pair = lit_rule_word(ln, P, pair)
            if policy == "LITF" and p_used:
                pair = lit_phrase_only(ln, P, pair)
        if policy == "LIV" or (policy == "LIT" and os.environ.get("PART_LIV") == "1"):
            pair = liv_read_pair(ln, prompt, p, pair, s, ppl, ents, thr)
        if spk[s] < spk_min:
            return None
        se = back[s]
        pl = plural_pair(spans, joins)  # "They both said": both people of the line before speak
        plural = not pl and PLURAL.match(unfuzz(ln)) and len([x for x in dict.fromkeys(reversed(recent))]) >= 2
        co = next((x for x in reversed(recent) if x != se), None) if plural else None
        line_spk = [s] + ([x for x in spk if x != s and spk[x] >= multi_spk] if multi_spk is not None else [])
        ph_of = {back[x]: x for x in spk}
        if pl and se in pl:
            line_spk += [ph_of[e] for e in pl if e != se and e in ph_of and ph_of[e] not in line_spk]
        line_spk += [
            ph_of[e] for e in joint_subject(ln, ms) + agree_tail(ln, ms) if e in ph_of and ph_of[e] not in line_spk
        ]  # "A and D say"; "..., and B confirmed it"
        for c in group_co:  # "The committee says ...": every member says it, the speaker's pairs are theirs
            pc = ph.get(c)
            if pc is None or pc in line_spk:
                continue
            for (a_, t_), d_ in list(pair.items()):
                if a_ == s:
                    pair[(pc, t_)] = d_
            line_spk.append(pc)
        claim_line = rules_reader.commits_to(ln, p.claim)  # "says that the defendant denied that C": not C
        out: dict = {
            "text": text,
            "p_speaker": spk[s],
            "se": se,
            "co": co,
            "line_spk": line_spk,
            "pairs": {},
            "edges": {},
            "band": {},
            "speakers": [],
            "claimers": set(),
        }
        for s1 in line_spk:
            e1 = back[s1]
            out["speakers"].append(e1)
            for (a, t), d in pair.items():
                if a != s1:
                    continue
                pa = sum(v for k, v in d.items() if k in labs)
                if s1 == s:
                    out["pairs"][ppl.name(back[t])] = {"p_attack": pa, "label": max(d, key=d.__getitem__)}
                if pa > thr:  # a self-attack stays an edge
                    out["edges"][(e1, back[t])] = max(out["edges"].get((e1, back[t]), 0.0), pa)
                if band and pa > band[0]:
                    out["band"][(e1, back[t])] = max(out["band"].get((e1, back[t]), 0.0), pa)
            if claim_line:
                out["claimers"].add(e1)
        if co is not None:  # "They both also say that X is P": the speaker before shares the accusation
            out["speakers"].append(co)
            for (a_, t), d in pair.items():
                pa = sum(v for k, v in d.items() if k in labs)
                if a_ == s and pa > thr:
                    out["edges"][(co, back[t])] = max(out["edges"].get((co, back[t]), 0.0), pa)
            if claim_line:
                out["claimers"].add(co)
        out["prev_targets"] = [
            back[t]
            for (a_, t), d in pair.items()
            if a_ == s and back[t] != se and sum(v for k, v in d.items() if k in labs) > thr
        ]
        return out

    def merge(into: dict, eff: dict) -> None:
        for key in ("edges", "band"):
            for pr_, v in eff[key].items():
                into[key][pr_] = max(into[key].get(pr_, 0.0), v)
        for e in eff["speakers"]:
            if e not in into["speakers"]:
                into["speakers"].append(e)
        into["claimers"] |= eff["claimers"]

    # (2) each testimony line: references, pair scores, guards
    joins: set[int] = set()  # starts of the second span of a reference to two people (this line)
    gender_ok = IN_TURN_GENDER or gendered_puzzle(lines, ments, ppl)
    for k_ln, (ln, ms, rf, ex) in enumerate(zip(lines, ments, refs, extra)):
        prev_before = prev_se
        r = line_references(
            ln,
            ms,
            rf,
            ex,
            k_ln,
            ppl=ppl,
            ments=ments,
            coref=coref,
            groups=groups,
            gender_ok=gender_ok,
            prev_se=prev_se,
            prev_targets=prev_targets,
            recent=recent,
            edges=edges,
            intro=intro,
            named=named,
        )
        ms, rf, ex, joins, branch, m = r["ms"], r["rf"], r["ex"], r["joins"], r["branch"], r["m"]
        adds, group_co = r["adds"], r["group_co"]
        rule_rf, rule_ex = rf, list(ex)
        fb = None
        if use_fb:  # the reader where the rules abstain, and a cross-check on the risky kinds (reference_reader.py)
            rf, ex, fb = reference_reader.FALLBACK.consult(
                lines,
                k_ln,
                ms,
                rf,
                ex,
                branch,
                ppl,
                recent=recent,
                prev_se=prev_before,
                prev_targets=prev_targets,
                adds=adds,
                m=m,
            )
        reflog.append(
            {
                "k": k_ln,
                "line": ln,
                "branch": branch,
                "rule": rule_rf,
                "rule_ex": rule_ex,
                "rf": rf,
                "ex": list(ex),
                "fb": fb,
                "prev_se": prev_before,
                "recent": list(recent),
                "prev_targets": list(prev_targets),
                "adds": adds,
            }
        )
        ids = list(dict.fromkeys(e for _, _, e in ms))
        if len(ids) == 2 and INTRO.search(unfuzz(ln)):
            intro = (ids[0], ids[1], named)
        spans = list(ms) + ([rf] if rf else []) + [r for r in ex if not any(r[0] < b and a < r[1] for a, b, _ in ms)]
        if not spans:  # a line without names ("The bus was red") keeps the previous speaker for references
            continue
        named += 1  # lines with a name or reference since the start: the distance to an intro line
        prev_se = None
        eff = effect(ln, ms, spans)
        if eff is None:
            continue
        se, co, line_spk, text = eff["se"], eff["co"], eff["line_spk"], eff["text"]
        prev_se = se
        if ALL_OTHERS.search(text):
            quantified.append((se, text, ln))
        recent.append(se)
        rec = {
            "line": ln,
            "text": text,
            "speaker": ppl.name(se),
            "p_speaker": round(eff["p_speaker"], 3),
            "pairs": {t: {**v, "p_attack": round(v["p_attack"], 3)} for t, v in eff["pairs"].items()},
        }
        if fb:  # the fallback read this line's reference
            rec["ref_fb"] = {k_: v for k_, v in fb.items() if k_ != "alt"}
        if len(line_spk) > 1:
            rec["also"] = [ppl.name(back[x]) for x in line_spk[1:]]
        if co is not None:
            rec["also"] = rec.get("also", []) + [ppl.name(co)]
        merge({"edges": edges, "band": band_pairs, "speakers": speakers, "claimers": claimers}, eff)
        if fb and fb.get("alt"):  # the other reading of this line's reference, with the same rules and scorer
            a_rf, a_ex = fb["alt"]["rf"], fb["alt"]["ex"]
            a_spans = (
                list(ms)
                + ([a_rf] if a_rf else [])
                + [r for r in a_ex if not any(r[0] < b and a < r[1] for a, b, _ in ms)]
            )
            other = effect(ln, ms, a_spans) if a_spans else None
            empty = {"edges": {}, "band": {}, "speakers": [], "claimers": set()}
            ref_unc.append(
                {
                    "k": len(sentences),
                    "p": fb["p_primary"],
                    "prim": eff,
                    "alt": other or empty,
                    "names": [fb.get("pick_primary"), fb.get("pick_alt")],
                }
            )
        else:
            merge(fixed, eff)
        sentences.append(rec)
        line_ents.append({back[x] for x in line_spk} | ({co} if co is not None else set()))
        prev_targets = eff["prev_targets"]
    # (3) "everyone else is P" lines and the claim in other words
    for se, text, ln in quantified:  # every other testifier, if the predicate is an attack (scored on one probe target)
        others = [x for x in speakers if x != se]
        if not others:
            continue
        m = ALL_OTHERS.search(text)
        t_ph = ph[others[0]]
        synth = (
            text[: m.start("q")]
            + t_ph
            + " "
            + ("is" if m.group("v").lower() in ("is", "are") else "was")
            + " "
            + m.group("pred")
            + text[m.end("pred") :]
        )
        sm = [
            (x.start(), x.end(), x.group(0))
            for x in re.finditer("|".join(map(re.escape, sorted({ph[se], t_ph}, key=len, reverse=True))), synth)
        ]
        _, pair = scorer.score(P, synth, sm, {"orig": ln, "ents": ents, "prev": ""})
        d = pair.get((ph[se], t_ph), {})
        pa = sum(v for k, v in d.items() if k in labs)
        if pa > thr:
            for x in others:
                edges[(se, x)] = max(edges.get((se, x), 0.0), pa)
                fixed["edges"][(se, x)] = max(fixed["edges"].get((se, x), 0.0), pa)
    claim_fb = None
    if claim_nli.JUDGE is not None and not claimers and not p.multi and p.claim:  # the claim in other words
        cand = [
            k
            for k, rec in enumerate(sentences)  # a line with the claim verbatim was read by the rules: not it
            if not any(v["p_attack"] > thr for v in rec["pairs"].values())
            and not rules_reader.mentions_claim([rec["line"]], p.claim)
        ]
        try:
            got = claim_nli.JUDGE.pick(p.claim, [(sentences[k]["line"], sentences[k]["speaker"]) for k in cand])
        except TimeoutError, MemoryError:  # the prompt's time limit is the run's, not the claim fallback's
            raise
        except Exception as e:
            got, claim_fb = None, {"error": f"{type(e).__name__}: {e}"[:200]}
        if got is not None:
            k = cand[got[0]]
            claimers |= line_ents[k]
            fixed["claimers"] |= line_ents[k]
            claim_fb = {"line": sentences[k]["line"], "p": round(got[1], 4)}

    # (4) the answer
    if repair:
        edges = pairs.acyclic(edges)
    att = set(edges)
    listed = [n for ln in p.lines for n in (roster_names(ln, ppl.pairs) or [])] + [
        w for w in witnesses or [] if isinstance(w, str)
    ]
    silent0 = {ppl.find(n) for n in listed} - {None} - set(speakers) if roster == "in" else set()

    for e in ppl.ents:
        e.canon = spelled(dotted(e.canon, prompt), raw)
    named = None if p.multi else rules_reader.about_name(p.question, wide=True)
    eid = ppl.find(named) if named else None

    unc = {e: pa for e, pa in band_pairs.items() if band and band[0] < pa < band[1]}
    base = att - set(unc)

    def solve(
        m: dict[int, int], att_set: set | None = None, spk_set: list | None = None, cl_set: set | None = None
    ) -> object:
        """The answer once entity x stands for m[x] (look-alike names read as one person; {} keeps them apart)."""
        f = lambda x: m.get(x, x)
        att_m = {(f(a), f(b)) for a, b in (att if att_set is None else att_set)}  # self-attacks stay edges
        spk = {f(x) for x in (speakers if spk_set is None else spk_set)}
        args = spk | {x for e in att_m for x in e}
        silent = {f(x) for x in silent0} - spk
        bel = rules_reader.grounded(args | silent, att_m) & (spk | silent)  # roster "in": listed silent witnesses too
        if eid is not None:  # "Can Alice be believed?": the answer is whether that witness is believed
            return "yes" if f(eid) in bel else "no"
        cl = claimers if cl_set is None else cl_set
        if p.multi:
            return sorted(ppl.answer_name(e) for e in bel)  # names as the prompt spells them (people.answer_name)
        return "yes" if {f(x) for x in cl} & bel else "no"

    prob: dict = {}

    def solve_edges(m: dict[int, int]) -> object:
        """The most probable answer over the readings of the uncertain attacks (the threshold answer without any)."""
        if not unc:
            return solve(m)
        dist: Counter = Counter()
        first: dict[str, object] = {}
        for chosen, pr in edge_readings(unc):
            a = solve(m, base | chosen)
            k = json.dumps(a, sort_keys=True, ensure_ascii=False)
            dist[k] += pr
            first.setdefault(k, a)
        best = max(dist, key=lambda k: dist[k])
        thr_ans = json.dumps(solve(m), sort_keys=True, ensure_ascii=False)
        prob.update(
            {
                "uncertain": [[ppl.name(a), ppl.name(b), round(p_, 3)] for (a, b), p_ in sorted(unc.items())],
                "p_answer": round(dist[best] / sum(dist.values()), 4),
                "answers": len(dist),
                "changed": best != thr_ans,
            }
        )
        return first[best]

    def solve_refs(m: dict[int, int]) -> object:
        """The most probable answer over the readings of the uncertain references (each line read with either
        referent, independently; reference_reader.readings); without any, the plain answer."""
        if not ref_unc:
            return solve_edges(m)
        dist: Counter = Counter()
        first: dict[str, object] = {}
        for choice, pr in reference_reader.readings([u["p"] for u in ref_unc]):
            st = {
                "edges": dict(fixed["edges"]),
                "band": {},
                "speakers": list(fixed["speakers"]),
                "claimers": set(fixed["claimers"]),
            }
            for u, c in zip(ref_unc, choice):
                merge(st, u["prim"] if c == 0 else u["alt"])
            e_c = pairs.acyclic(st["edges"]) if repair else st["edges"]
            a = solve(m, set(e_c), st["speakers"], st["claimers"])
            k = json.dumps(a, sort_keys=True, ensure_ascii=False)
            dist[k] += pr
            first.setdefault(k, a)
        best = max(dist, key=lambda k: dist[k])
        refp["readings"] = [
            {"line": sentences[u["k"]]["line"][:120], "referents": u["names"], "p": round(u["p"], 4)} for u in ref_unc
        ]
        refp.update(
            {"certain": len(dist) == 1, "p_answer": round(dist[best] / sum(dist.values()), 4), "answers": len(dist)}
        )
        return first[best]

    refp: dict = {}
    id_cands = identity.candidates(ppl, lines, set(speakers)) if identity_on else []
    idt = None
    if id_cands:
        ans, idt = identity.decide(id_cands, solve_refs)
        idt["pairs"] = [{**c, "keep": ppl.name(c["keep"]), "merge": ppl.name(c["merge"])} for c in idt["pairs"]]
    else:
        ans = solve_refs({})
    g = {
        "speakers": sorted(ppl.name(e) for e in speakers),
        "attacks": sorted([ppl.name(a), ppl.name(b)] for a, b in att),
        "claimers": sorted(ppl.name(e) for e in claimers),
        "sentences": sentences,
        "entities": [{"canon": e.canon, "forms": e.forms} for e in ppl.ents],
    }
    if idt:
        g["identity"] = idt
    if claim_fb:
        g["claim_fallback"] = claim_fb
    if prob:
        g["prob"] = prob
    if refp:
        g["ref_readings"] = refp
    return ans, g


EXACT_MAX = 10  # uncertain attacks enumerated exactly up to 2^10 readings; beyond, SAMPLES readings are drawn
SAMPLES = 512


def edge_readings(unc: dict) -> list[tuple[set, float]]:
    """Readings of independent uncertain attacks: (the attacks that hold, probability). Exact up to EXACT_MAX
    attacks; beyond, SAMPLES draws from a generator seeded by the attacks themselves (reproducible), weight 1 each."""
    import itertools
    import random

    es = sorted(unc)
    if len(es) <= EXACT_MAX:
        out = []
        for bits in itertools.product((0, 1), repeat=len(es)):
            pr = 1.0
            for b, e in zip(bits, es, strict=True):
                pr *= unc[e] if b else 1 - unc[e]
            out.append(({e for b, e in zip(bits, es, strict=True) if b}, pr))
        return out
    rng = random.Random(json.dumps([[*e, round(unc[e], 4)] for e in es]))
    return [({e for e in es if rng.random() < unc[e]}, 1.0) for _ in range(SAMPLES)]
