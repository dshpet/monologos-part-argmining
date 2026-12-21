"""Report frames of the pipeline's reader: who reports a line when the speaker is not in front (trailing tags, postposed
verbs, passive and by-phrases, appositives, recorded-as and held-by frames, joint asides, agreement tails), and the
Recorder that traces which frame fired."""

from __future__ import annotations

import re

from monologos import (
    people,
    rules_reader,
)


class Recorder:
    """A scorer that records its calls: the first name speaks, nobody attacks."""

    def __init__(self):
        self.calls: list[tuple] = []

    def score(self, P: str, line: str, ments: list, ctx: dict) -> tuple[dict, dict]:
        self.calls.append((P, line, ments))
        names = list(dict.fromkeys(n for _, _, n in ments))
        return {n: float(k == 0) for k, n in enumerate(names)}, {}


JOINT_ASIDE = re.compile(  # an aside between the names and the verb that says they speak together
    r"\s*,\s*[^,.;:!?]{0,60}?\b(?:jointly|together|one voice|as one|in unison|collectively|in concert|united|both)\b"
    r"[^,.;:!?]{0,30}?(?:,\s*)?",
    re.I,
)


JOINT_LEAD = re.compile(  # what may open a joint testimony before its names
    r"\W*(?:(?:in (?:a single|one|a joint|a shared) (?:statement|voice|testimony|account)|in concert|together|jointly|"
    r"in unison|as one|speaking (?:together|jointly|as one)|"
    r"in (?:a|an|one|their) (?:combined|unified|joint|collaborative|shared|common|single|concerted|mutual) "
    r"(?:statement|voice|testimony|account|deposition|declaration|affidavit|submission)|"
    r"speaking (?:[\w\u2010\u2011-]+\s+){0,4}?(?:in unison|together|jointly|as one|with one voice)|pooling their [\w\u2010\u2011-]+)\s*,\s*)?"
    r"(?:(?:the\s+)?(?:two\s+|three\s+|both\s+)?witness(?:es)?\s+|both\s+|the (?:two|three) of them,?\s+|"
    r"it\s+(?:is|was)\s+)?",
    re.I,
)  # "It is Makai and Isla who both claim"


TRAILING_TAG = re.compile(
    rf",\s*[\"”']?\s*(?:(?:{rules_reader.SPEECH}|said|says|added|adds|told)\s+[A-Z][\w'’.\u2010\u2011-]*|"
    rf"[A-Z][\w'’.\u2010\u2011-]*(?:\s+[A-Z][\w'’.\u2010\u2011-]*)?\s+(?:{rules_reader.SPEECH}|said|says|added|adds))\W*$"
)


AGREE_TAIL = re.compile(
    r"(?:,|;)\s*(?:and|but)\s+(?P<n>[^\W\d_][\w'’.\u2010\u2011-]*(?:\s+[^\W\d_][\w'’.\u2010\u2011-]*){0,2})\s+"
    r"(?:confirmed|agreed|concurred|corroborated|seconded|echoed)(?:\s+(?:it|this|that|so|the same|"
    r"with (?:her|him|them|it|this)))?\W*$"
)


def agree_tail(ln: str, ms: list) -> list:
    """ "A said that C, and B confirmed it": B speaks the line too (a co-speaker, as the generators' gold has it);
    "The two of them, A and B, told ...": both speak."""
    m = AGREE_TAIL.search(ln)
    out = [e for a, _, e in ms if m and a == m.start("n")]
    t = re.match(r"(?i)\W*the (?:two|three|four) of them\s*,\s*", ln)  # "The two of them, A and B, told ..."
    if t:
        head = [(a, b, e) for a, b, e in ms if a >= t.end()]
        k = 0
        while k < len(head) and re.fullmatch(
            r"\s*(?:,|and|&|,\s*and)?\s*", ln[(head[k - 1][1] if k else t.end()) : head[k][0]]
        ):
            k += 1
        if k >= 2 and re.match(r"\s*,?\s*(?:both\s+)?[a-z]", ln[head[k - 1][1] :]):
            out += [e for *_, e in head[:k]]
    return out


QUOTE_CLOSE = re.compile(
    r"(?:(?<=[,.!?])[\"”'’]|[\"”'’](?=\s*,)|[\"”](?=\s))\s*,?\s*"
)  # a quote's end (a line opens with it)


POST_VERB_FIRST = re.compile(
    r"(?i)(?:\w+ly\s+)?[a-z][\w\u2010\u2011-]*(?:\s+(?:out|up|on|in|to))?\s+(?:(?:the\s+)?witness\s+)?"
)


POST_NAME_FIRST = re.compile(r"(?i)(?:(?:the\s+)?witness\s+)?")


POST_VERB = re.compile(  # a finite verb after a name: "B added", "B formally disputed", not "B was", "B's"
    r"\s+(?:\w+ly\s+|also\s+|then\s+|later\s+|further\s+)?(?!(?:was|were|is|are|has|had|have|be|being|been|can|could|"
    r"would|will|shall|should|may|might|must|did|does|do|and|or|nor|but|who|whose|whom|which|that|as|at|in|on|of|for|to|"
    r"from|with|by)\b)(?:said|told|wrote|swore|saw|knew|thought|held|took|gave|made|put|felt|spoke|heard|[a-z][\w\u2010\u2011-]*(?:ed|es|s))\b"
)


LEAD = re.compile(r"(?i)\W*(?:(?:the\s+)?witness\s+)?")


PASSIVE_BY = re.compile(  # "was rejected by", "is asserted by the testimony of witness", "was put forward by"
    r"(?i)\b(?:was|were|is|are|been|being)\s+(?:not\s+)?(?:\w+ly\s+)?[a-z][\w\u2010\u2011-]*(?:\s+(?:as\s+)?(?:out|up|on|forward|false|true|wrong|"
    r"incorrect|unreliable|untrue|such))?(?:\s+an?\s+[\w\u2010\u2011-]+)?\s+(?:by|(?<=attributed\s)to)\s+"  # "as such", "a dissembler"
    r"(?:the\s+(?:testimony|account|statement|words?|perspective)\s+of\s+)?"
    r"(?:(?:the\s+)?witness\s+)?$"
)


SOURCE_BY = re.compile(  # "the testimony provided by B", "anything coming from B": B is the source, not the speaker
    r"(?i)\b(?:testimony|testimonies|statements?|accounts?|evidence|claims?|assertions?|allegations?|data|narratives?|"
    r"versions?|story|stories|words|reports?|information|answers?|depositions?|recollections?|subscription|anything|"
    r"everything|something|nothing|whatever|what\s+was\s+said)\s+(?:(?!(?:was|were|is|are|been|being|be)\b)\w+\s+)?"
    r"(?:provided|given|made|offered|supplied|"
    r"presented|put\s+forward|submitted|rendered|delivered|furnished|produced|coming|advanced|proffered|tendered|"
    r"recounted|related|told|issued|written|signed)?\s*(?:by|from)\s+(?:(?:the\s+)?witness\s+)?$"
)


SUBORD_LEAD = re.compile(  # "Though B was sober, A countered that ...": the main clause's subject speaks
    r"(?i)^\W*(?:though|although|even\s+though|while|whilst|whereas|when|despite|in\s+spite\s+of|asked\s+about|"
    r"when\s+asked\s+about|after|before|because|since|given|if|once|as\s+for|as\s+to|regarding|concerning|"
    r"with\s+regard\s+to|turning\s+to|[a-z]+ing)\b[^,;:]*,\s*(?:(?:the\s+)?witness\s+)?$"
)  # "As for B's


# credibility, A"; "Observing B, Judge A concluded", "Reckoning that B was ..., Witness A felt"
HOLDER_TO = re.compile(  # "B's testimony was untrustworthy to A", "... was clearly evident to A"
    r"(?i)\b(?:is|was|were|are|seemed|seems|appeared|appears|became|remained)\b[^,.;]{0,50}?\b(?:clear|evident|obvious|"
    r"apparent|plain|noticeable|untrustworthy|unconvincing|suspicious|doubtful|dubious|questionable|unbelievable|incredible|"
    r"implausible|unpersuasive|unreliable|false|wrong|absurd|laughable|transparent|unacceptable|troubling|concerning)\b"
    r"[^,.;]{0,20}?\bto\s+(?:(?:the\s+)?(?:\w+ing\s+)?witness\s+)?$"
)  # not "was semiattached to B"


TAG_END = re.compile(  # "..., noted Skylar." (a trailing speaker tag without a quotation)
    rf"(?i),\s*(?:\w+ly\s+)?(?:{people.REPORT_VERB}|testified|pressed|countered)\s+"
    r"(?:(?:to\s+)?the\s+(?:court|jury|panel|judge)\s+)?(?:(?:the\s+)?witness\s+)?$"
)  # "..., told the court A"


REL_VERB = re.compile(  # "... was the point A pressed", "..., which A had already dismissed as unreliable";
    r"(?i)(?:\b(?:point|thing|matter|issue|which|whom|something|conduct\s+that|(?:is|was)\s+(?:precisely\s+|exactly\s+)?what)|"
    r"[,;]\s*an?\s+(?:pattern|fact|point|"
    r"thing|matter)\s+that)\s+"  # "is
    r"(?:(?:the\s+)?witness\s+)?$"
)  # what A put to the jury", "is something A has described"


REL_AFTER = re.compile(
    r"(?i)\s+(?:(?:has|had|have|must|would|could|should|will|can|did|does)\s+)?(?:\w+ly\s+)?"
    r"(?!(?:was|were|is|are|be|been|being|has|had|have|does|did)\b)[a-z][\w\u2010\u2011-]*(?:ed|es|s|t)\b"
)


TAG_VERB = people.TAG_VERB


APPOSITIVE = re.compile(  # "A, the lollipop lady on the crossing, pointed out that ...", "A, whose own statement ..."
    rf"(?i),\s+(?:who|whose|which|an?|the|his|her|their)\b[^,]{{0,160}},\s+(?:\w+ly\s+)?(?:{TAG_VERB}|"
    r"(?!(?:was|were|is|are|has|had|does|did)\b)[a-z]+(?:ed|s))\b"
)  # "A, an actuary brought in last month, judged"


LEAD_CUE = re.compile(  # "To Rhett, ...", "In the words of Meadow, ...", "As concluded by Witness Journey, ..."
    r"(?i)^\W*(?:according\s+to|(?:as\s+)?per|in\s+the\s+(?:\w+\s+)?(?:view|opinion|words|assessment|estimation|judge?ment|"
    r"eyes)\s+of|from\s+the\s+(?:perspective|point\s+of\s+view|standpoint)\s+of|to|for|as\s+\w+ed\s+by)\s+"
    r"(?:(?:the\s+)?witness\s+)?$"
)


GEN_PASSIVE = re.compile(  # a passive verb before "by B" in the same clause ("was characterized as apocryphal by")
    r"(?i)\b(?:was|were|is|are|been|being|be)\b(?:(?!\bby\b)[^,;]){0,60}?\bby\s+(?:(?:the\s+)?witness\s+)?$"
)


NONFINITE_BY = re.compile(  # "as having been slanted by B", "to have been maintained by B": not the line's agent
    r"(?i)\b(?:having|to\s+have|to)\s+been\s+(?:\w+ly\s+)?[\w\u2010\u2011-]+\s+by\s+(?:(?:the\s+)?witness\s+)?$"
)


SOURCE_TAG = re.compile(  # "..., as pointed out by Witness B", "..., per B.", "a conclusion reached by Witness B"
    r"(?i)(?:\bas\s+(?:\w+ed|pointed\s+out|noted)\s+by|[,;]\s*(?:as\s+)?per|[,;]\s*(?:a|an|the)\s+(?:[\w\u2010\u2011-]+\s+){0,2}?"
    r"(?:conclusion|point|fact|observation|matter|hypothesis|theory|suggestion|view|assessment|position|finding|claim|"
    r"argument|inference|reading|interpretation|pattern|tendency)\s+(?:\w+ly\s+)?(?:[a-z]+ed|upheld|made|drawn|put\s+forth|"
    r"put\s+forward|"
    r"advanced|offered|proposed|witnessed|stressed|supported)\s+(?:to\s+)?(?:\w+ly\s+)?by|[,;]\s*(?:\w+ly\s+)?[a-z]+(?:ed|en)\s+"
    r"(?:to\s+)?(?:\w+ly\s+)?by|\b(?:the|a)\s+(?:conclusion|finding|assessment|"
    r"observation|inference)\s+(?:reached|drawn|made|offered)\s+by)\s+"
    r"(?:(?:the\s+)?witness\s+)?$"
)


RECORDED_AS = re.compile(
    r"(?i)\s+(?:is|was)\s+(?:recorded|reported|quoted|noted|minuted)\s+as\s+(?:having\s+)?[a-z]+(?:ed|ing)\b"
)


LEAD_SOURCE = re.compile(  # "According to the testimony provided by B, ...", "By B, it was asserted ...", "In the
    # remarks made by B, it was declared ...", "As told by Witness B, ...", "Testified by B, it was reported ..."
    r"(?i)^\W*(?:(?:ac+or+ding\s+to|per|as\s+per|based\s+on|from|in|by|going\s+by|pursuant\s+to)\s+(?:the|a|an|his|her|their)?\s*"
    r"(?:[\w\u2010\u2011-]+\s+){0,2}?(?:testimony|testimonies|statements?|accounts?|remarks?|words|claims?|assertions?|evidence|"
    r"reports?|depositions?|views?|version)\s+(?:[\w\u2010\u2011-]+\s+)?(?:by|of|from)|by|as\s+\w+\s+by|[a-z]+ed\s+by)\s+"
    r"(?:(?:the\s+)?witness\s+)?$"
)


HELD = re.compile(  # "It is the opinion of witness A that", "It was A's position that"
    r"(?i)\b(?:opinion|view|position|contention|belief|assessment|judge?ment|conclusion)\s+of\s+"
    r"(?:(?:the\s+)?witness\s+)?$"
)


HELD_AFTER = re.compile(
    r"(?i)['’]s\s+(?:firm\s+|considered\s+)?(?:position|view|opinion|contention|belief|assessment|judge?ment|"
    r"conclusion)\s+(?:was\s+|is\s+)?that\b|['’]s\s+(?:claim|assertion|allegation|testimony|statement|account|argument|"
    r"contention|point)\s+(?:was|is)\s+"
    r"that\b"
)  # not "B's claim that" (contested by A); "Callan's assertion was that ..."


OR_SO_BEFORE = re.compile(r"(?i)\S\s*(?:[,;:—–]|\s-)\s*or\s+so\s+(?:(?:the\s+)?witness\s+)?$")  # L1: a source tag after


OR_SO_AFTER = re.compile(  # the claim; its name is the speaker ("— or so Hope would have the court believe")
    r"(?i)\s+(?:\w+ly\s+)?(?:would\s+have\s+(?:the\s+\w+|us|everyone|you|them)\s+believe|would\s+(?:like|want)\s+"
    r"(?:the\s+\w+|us|everyone|you|them)\s+to\s+believe|(?:claims?|claimed|says?|said|insists?|insisted|alleges?|alleged|"
    r"maintains?|maintained|asserts?|asserted|contends?|contended|reports?|reported|testifies|testified|swears?|swore))"
    r"[\W_]*"
)


def named_tag(ln: str, ms: list) -> bool:
    """The line ends on a tag that names its source ("..., according to Emma", "..., testified Sergeant Caleb")."""
    return (
        any(
            re.search(r"(?i),\s*according\s+to\s+(?:(?:the\s+)?witness\s+)?$", ln[:a]) or TAG_END.search(ln[:a])
            for a, b, _ in ms
            if re.fullmatch(r"[\W_]*", ln[b:])
        )
        or any(  # "..., Camila Amári indicated"
            re.search(r",\s*(?:(?:the\s+)?witness\s+)?$", ln[:a])
            and re.fullmatch(
                rf"(?i)\s+(?:\w+ly\s+)?(?:{people.REPORT_VERB}|testified|added|indicated|insisted|noted)\W*", ln[b:]
            )
            for a, b, _ in ms
        )
        and bool(re.match(r"(?i)\W*the\s+(?:witness|man|woman|person|individual)\b", ln))
    )  # not


SAY_AFTER = re.compile(
    rf"\s+(?:\w+ly\s+)?(?:{rules_reader.SPEECH}|added|emphasi[sz]ed|stressed|noted|agreed|insisted|"
    r"pointed out|invites|answered|protest\w*|was clear|was the one who said so|didn['’]t miss|"
    r"did not miss)\b"
)  # a named speaker's verb right after the name


def ln_word(line: str) -> str:
    return line.split()[0].lower() if line.split() else ""


def _clash(pron: str, name: str) -> bool:
    """A "he"/"she" whose antecedent's name has the other gender."""
    g = people.gender(name)
    return pron in ("he", "she") and g is not None and g != pron


def groups_of(text: str, ppl: people.People) -> dict[str, list[int]]:
    """groups: group noun -> its members' entity ids, from rules_reader.groups_of (one parser for both readers); a group
    counts when every member is a known person, two or more of them."""
    out: dict[str, list[int]] = {}
    for g, items in rules_reader.groups_of(text).items():
        ids = [ppl.find(x) for x in items]
        if len(ids) >= 2 and None not in ids and len(set(ids)) == len(ids):
            out[g] = ids
    return out


NOT_COMMITTED = re.compile(
    r"(?i)\b(?:no one|nobody|none|never|not|n't|no witness|whether|if|wonder\w*|ask\w*|"
    r"suspect\w*|might|may|maybe|perhaps|possibly|rumou?r\w*|unless)\b"
)


POSTPOSED_INV = (
    "said|says|recalled|alleged|stated|claimed|insisted|reported|added|noted|wrote|maintained|testified|"
    "declared|asserted|explained|confirmed"
)


TAIL_TAG = re.compile(
    r",\s*(?:no question|no joke|no doubt|no doubt about it|period|for sure|full stop|"
    r"that's what (?:she|he|they)(?:'s| is| are|'re) saying|that's what (?:she|he|they) (?:said|says))"
    r"\W*$"
)
