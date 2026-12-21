"""People pass for PART puzzles: every person mention found, aliases grouped into one entity, references resolved,
and the testimony rewritten with one placeholder name per entity.

Steps, each scored on its own by `pipeline.py passes`:
    normalise   zero-width characters dropped, mixed-script words (Latin with Cyrillic or Greek look-alikes) mapped to
                Latin, runs of spaces collapsed
    runs        candidate names: runs of capitalised or caseless-script words with titles ("Dr.", "Professor"),
                initials ("R. Hale"), particles ("van Hale"), suffixes ("Hale, PhD") and possessives stripped
    entities    forms grouped by their core (the name without titles and suffixes); a one-word core joins the
                single longer name that contains it; initials join the name they abbreviate; nicknames introduced in
                the text ("N is also known as K", "N, known as K", "N (K)") join N; roster lines seed the forms and
                give the canonical spelling
    mentions    every form of every entity matched in a line, longest first; case-insensitive where the occurrence is
                in upper case, starts the line, or the form is not a common English word (lexicon/en-common.txt)
    references  a sentence-initial "He", "She", "They", "The same witness", "This witness" (speaker of the line
                before), "The latter" (last person named in the line before), "The former" (first person named),
                by rules or by Maverick coreference over the whole testimony passage
    placeholders  each entity rewritten as one name from the organisers' training names not otherwise used in the
                puzzle, so the tagger sees the short names it was trained on; the map gives the answer back in the
                canonical spelling
"""

from __future__ import annotations

import functools
import os
import re
import unicodedata
from collections import Counter

from monologos import rules_reader
from monologos.name_rules import (  # noqa: F401  (re-exported: people.X stays valid)
    _DEGREES,
    _ROMAN,
    ABBR_TITLES,
    ACRONYMS,
    AL_PREFIX,
    ALIAS_CUE,
    ALIAS_CUE2,
    ALIAS_NOT,
    ALIAS_SUBJECTS,
    ALIAS_TAIL,
    ALIAS_TAIL2,
    CAPS_RUN,
    DATE_BEFORE,
    DOC_COMPOUND,
    FRAME_AFTER,
    FRAME_BEFORE,
    GARBLED_OF,
    GENERIC_NOUNS,
    ID_STRICT,
    JSON_STRING,
    LEGAL_ROLES,
    LOOKALIKE,
    MANY,
    MARKS,
    MENTION_RE,
    MONTHS,
    NAME_MONTHS,
    NAME_NEXT,
    NICK,
    NOT_NAME,
    NUMBERED,
    OPENER_NEXT,
    OPENERS,
    PARTICIPLE_OPENERS,
    PARTICLES,
    PLACE_FIRST,
    PLACE_LAST,
    POSSESSIVE,
    PROMPT_WORD,
    REF,
    RELATION,
    RELATION_NOUNS,
    REPORT_VERB,
    REVERSED_ALIAS,
    REVERSED_ALIAS2,
    ROLE_FRAME,
    ROLE_GAP,
    ROLE_HEAD,
    ROLE_HEAD_NOT,
    ROLE_NOT,
    ROLE_NOUNS,
    ROLE_REV,
    ROSTER_APART,
    SENT_BEFORE,
    SENT_START,
    SENTENCE_OPENERS,
    SPECIAL_NAME,
    STAMP,
    STREET,
    SUFFIX_AT,
    SUFFIX_RE,
    TAG_VERB,
    TESTIFIERS_APART,
    TESTIFIERS_APART_ALL,
    TITLE_RE,
    TITLE_SAME,
    TITLE_WORDS,
    WEEKDAYS,
    WORD,
    ZERO_WIDTH,
    Entity,
    _ed1,
    _mixed,
    bare_slot,
    bare_uses,
    caps_joins,
    caps_name,
    common,
    core,
    courtesy_gender,
    dict_word,
    english_words,
    gendered_apart,
    invisible,
    is_cap,
    joint_marker,
    lead_edit,
    letter_slot,
    loose_key,
    lower,
    lower_slot,
    mentioned_only,
    name_in_prompt,
    near_witness,
    person_slot,
    role_slot,
    space_fold,
    surface,
    text_key,
    title_of,
    titled_apart,
    unpossessed,
    untitled,
    upper_line,
    words,
)
from monologos.speech_patterns import known_forms


def written_name(w: str, before: str = "", after: str = "") -> bool:
    """A mixed-script word written as a name: name-shaped (a capital, then lower case) and its Latin reading
    is a first name or no English word ("Аnnа", "Мira", "Ivаn"; not "Thе", "Witnеss"). The prompt writes it so,
    and an answer name is the string the prompt writes; whether it is the same person as its Latin twin is
    identity.py's question (a "fold" pair), not the normaliser's."""
    f = w.translate(LOOKALIKE)
    if not (f[:1].isupper() and f[1:].islower() and f.isalpha()):
        return False
    if TITLE_RE.match(f) or f in WEEKDAYS | MONTHS:  # the people pass reads these by context, in Latin
        return False
    if f in NAME_MONTHS:  # "Witness Mаy says": a person as written; "born in Mаy", "Mаy 3": the month, in Latin
        return is_first_name(f) and not DATE_BEFORE.search(before) and not re.match(r"\s*,?\s*\d", after)
    return is_first_name(f) or (f.lower() not in common() and not dict_word(f))


def framed_name(w: str, before: str, after: str) -> bool:
    """A mixed-script word in a person's frame ("Witness Brоwn says", "Dr. Brоwn", "Ivаn Brоwn", "Brоwn
    stated", "Brоwn's testimony"): the name as written, whether or not its Latin reading is an English word. Sentence
    words in the same place ("Thеy say", "Nobоdy said", "The informаnt said") are no names."""
    f = w.translate(LOOKALIKE)
    canonical = f.capitalize()
    prev = re.search(r"([^\W\d_]+)\s+$", before)
    given_field = bool(prev and FRAME_BEFORE.search(before[: prev.start()]))
    first_field = bool(
        prev
        and is_first_name(prev.group(1).translate(LOOKALIKE))
        and (given_field or prev.group(1).capitalize() not in rules_reader.STOP)
        and (f[:1].isupper() or given_field)
        and FRAME_AFTER.match(after.translate(LOOKALIKE))
    )
    explicit = FRAME_BEFORE.search(before)
    if (
        explicit
        and not f[:1].isupper()
        and not re.match(r"\s*(?:$|[^\s\w])", after)
        and not FRAME_AFTER.match(after.translate(LOOKALIKE))
    ):
        explicit = None
    explicit = explicit or first_field
    if not (f.isalpha() and (explicit or f[:1].isupper())):
        return False
    if NOT_NAME.fullmatch(f) or TITLE_RE.match(canonical) or near_witness(f):
        return False
    if explicit:
        return True  # an explicit name field outranks dictionary and stop-word membership
    if canonical in rules_reader.STOP or canonical in ALIAS_SUBJECTS:
        return False
    if canonical in WEEKDAYS | MONTHS or (
        canonical in NAME_MONTHS and (DATE_BEFORE.search(before) or re.match(r"\s*,?\s*\d", after))
    ):
        return False
    return bool(FRAME_AFTER.match(after.translate(LOOKALIKE)))


def prompt_text(prompt: str) -> str:
    """The prompt's text for the name check: as written, as normalise reads it (look-alike letters), and its JSON
    string literals decoded ("Am\\u00e9lie" is Amélie: pipeline.prepare decodes JSON statement lists), each by text_key.
    Cached per prompt and STRICT_SURFACE: callers check many names against one prompt."""
    return _prompt_text(prompt, STRICT_SURFACE)


@functools.lru_cache(maxsize=64)
def _prompt_text(prompt: str, _strict: bool) -> str:
    parts = [prompt, normalise(prompt)]
    if "\\" in prompt:
        import json

        for m in JSON_STRING.finditer(prompt):
            if "\\" in m.group(1):
                try:
                    parts.append(json.loads('"' + m.group(1) + '"'))
                except ValueError:
                    pass
    return "\n".join(text_key(x) for x in parts)


def prompt_spelling(name: str, prompt: str) -> str | None:
    """name as the prompt spells it: name itself when name_in_prompt accepts it; else the one spelling of one to four
    consecutive words of the prompt (a possessive 's and edge punctuation dropped) with name's loose_key, as long as
    all such spellings share one answer_key ("Anya" from the submitted run 1 for the prompt's Cyrillic "Аnya"); else
    None. The prompt's text and word-window index are built once per prompt (_spelling_ctx), not once per name."""
    if not isinstance(name, str) or not answer_key(name.strip()):
        return None
    name = name.strip()
    ctx = _spelling_ctx(prompt if isinstance(prompt, str) else "", STRICT_SURFACE)
    if name_in_prompt(name, ctx.text):
        return name
    want = loose_key(name)
    n = len(want.split())
    found = ctx.windows(n).get(want, {}) if 0 < n <= 4 else {}
    return next(iter(found.values())) if len(found) == 1 else None


class _SpellingCtx:
    """prompt_text of one prompt and, per window length n, {loose_key: {answer_key: first spelling}} over its
    consecutive n-word spans (as written and with a possessive 's and edge punctuation dropped), in prompt order."""

    def __init__(self, prompt: str):
        self.prompt = prompt
        self.text = prompt_text(prompt)
        self.words = list(PROMPT_WORD.finditer(prompt))
        self._by_n: dict[int, dict[str, dict[str, str]]] = {}

    def windows(self, n: int) -> dict[str, dict[str, str]]:
        if n not in self._by_n:
            idx: dict[str, dict[str, str]] = {}
            w = self.words
            for i in range(len(w) - n + 1):
                span = self.prompt[w[i].start() : w[i + n - 1].end()]
                for form in (span, re.sub(r"['’]s$", "", span).rstrip(".'’-")):
                    idx.setdefault(loose_key(form), {}).setdefault(answer_key(form), form)
            self._by_n[n] = idx
        return self._by_n[n]


@functools.lru_cache(maxsize=8)
def _spelling_ctx(prompt: str, strict: bool) -> _SpellingCtx:  # strict: the key changes with STRICT_SURFACE
    return _SpellingCtx(prompt)


@functools.lru_cache(maxsize=256)
def _kept_names(src: str) -> frozenset[str]:
    """Lower-cased mixed-script words that src writes as a name (framed_name or written_name)."""
    if not src:
        return frozenset()
    src = "".join(" " if unicodedata.category(c) == "Zs" and c != " " else c for c in src if not invisible(c))
    src = unicodedata.normalize("NFC", ZERO_WIDTH.sub("", src))
    return frozenset(
        lower(m.group(0))
        for m in re.finditer(r"\w+", src)
        if _mixed(m.group(0))
        and (
            framed_name(m.group(0), src[max(0, m.start() - 30) : m.start()], src[m.end() : m.end() + 40])
            or written_name(m.group(0), src[max(0, m.start() - 20) : m.start()], src[m.end() : m.end() + 8])
        )
    )


def normalise(text: str, keep_names: bool = False, names_from: str = "") -> str:
    """Zero-width characters dropped, mixed-script words (Latin with Cyrillic or Greek look-alikes) read in Latin,
    runs of spaces collapsed. keep_names: a mixed-script word written as a name (written_name), or written once in a
    person's frame (framed_name) and so everywhere in the text, stays as written. names_from: the whole prompt when
    text is one line of it (strict: a name kept there is kept in the line in any case)."""
    if STRICT_SURFACE:  # every invisible character and white-space kind, not only zero-width spaces
        text = "".join(" " if unicodedata.category(c) == "Zs" and c != " " else c for c in text if not invisible(c))
    text = unicodedata.normalize("NFC", ZERO_WIDTH.sub("", text))

    def mixed(w: str) -> bool:
        scripts = {unicodedata.name(c, "?").split()[0] for c in w if c.isalpha()}
        return "LATIN" in scripts and len(scripts) > 1

    framed = (
        {
            m.group(0)
            for m in re.finditer(r"\w+", text)
            if mixed(m.group(0))
            and framed_name(m.group(0), text[max(0, m.start() - 30) : m.start()], text[m.end() : m.end() + 40])
        }
        if keep_names
        else set()
    )
    # a word kept as a name keeps every case variant ("bаker" after "Witness Bаker says"), strict only
    kept = (_kept_names(text) | _kept_names(names_from)) if keep_names and STRICT_SURFACE else frozenset()

    def fix(m: re.Match) -> str:
        w = m.group(0)
        around = text[max(0, m.start() - 20) : m.start()], text[m.end() : m.end() + 8]
        if not mixed(w) or (keep_names and (w in framed or written_name(w, *around) or lower(w) in kept)):
            return w
        if STRICT_SURFACE:  # any case, targets and reporters too, not only capitalised speaker frames
            lat = w.translate(LOOKALIKE)
            if not (
                lat.capitalize() in WEEKDAYS
                or ((lat.lower() in common() or dict_word(lat.lower())) and not is_first_name(lat))
            ):
                return w  # a capitalised name with letters of two scripts is a name as written, never read in Latin
            return lat  # "Wіtnеss", "Thе", "Acсоrdіng": a sentence word, read in Latin
        return w.translate(LOOKALIKE)

    text = re.sub(r"\w+", fix, text)
    return re.sub(r"[ \t]*\t[ \t]*| {2,}", " ", text)  # runs of spaces and any tab: one space


def location_label(line: str, a: int, b: int, t: str) -> bool:
    """A place between a time stamp and a colon ("12:30, Office: Sable said ...", "10:15, Interview Room 2: ..."):
    a label of common words and numbers that are no first names, not a speaker label ("12:30, Ruby: ...")."""
    m = STAMP.match(line)
    return bool(
        m
        and m.start(1) <= a
        and b <= m.end(1)
        and all(w.lower() in common() and not is_first_name(w) for w in re.findall(r"[^\W\d_]+", m.group(1)))
    )


def sentence_word(t: str, after: str) -> bool:
    """A capitalised word at a sentence or quotation start that is no name: one word, an English word that is no
    first name and no title, followed by a lower-case word that no speaker would follow it with ("Do not",
    "Claims made", "Accusations concerning", "Trust is"); "Justice explained", "Hope says", "Story, a clerk" stay
    names. The caller checks that the puzzle never writes the word as a name elsewhere."""
    return (
        " " not in t
        and (t.lower() in common() or (len(t) >= 6 and dict_word(t)))
        and not is_first_name(t)
        and not TITLE_RE.match(t)
        and not NAME_NEXT.match(after)
    )  # "Accordig to Rylan": a misspelt word


def is_first_name(w: str) -> bool:
    """A first name of NLTK's names corpus (either gender): "Will", "Grace", "May" stay names."""
    gender(w)  # loads the corpus
    return w.capitalize() in _NAMES


NO_FUZZY = os.environ.get("PART_NO_FUZZY") == "1"  # the one-edit typo merge (_fuzzy) off, as pipeline --no-fuzzy
STRICT_SURFACE = os.environ.get("PART_ID_STRICT_SURFACE") == "1"  # names: one person only for one visible spelling
# merge NFC forms, white-space kinds, invisible characters, edge quotes and declared aliases; never
# homoglyphs of another script, NFKC-only variants, diacritics, one-edit, transposed, doubled or prefix names; case
# variants merge (case folded after the other checks)


def ckey(form: str) -> str:
    """The key forms of one person share in the people pass: lower case; under STRICT_SURFACE the surface spelling,
    case folded last (case carries no identity; "ІVAN" with a Cyrillic І stays apart from "Ivan")."""
    return lower(surface(form)) if STRICT_SURFACE else form.lower()


def answer_key(name: str) -> str:
    """The identity key of an answer name, for deduplication and validation: under STRICT_SURFACE the surface spelling
    in lower case (case merges; "ﬁ", fullwidth, math letters and other scripts stay apart: lower, not casefold),
    else casefold. One function for every validator."""
    return lower(surface(name)) if STRICT_SURFACE else name.casefold()


TITLES_APART = False  # off; the generators vary one person's titles ("Officer Audrey", "Judge Audrey" in L3)
# two spellings that each testify stay two people (People._speakers_apart; the equal-count spelling variant in _fuzzy)
SPEAKERS_APART = TESTIFIERS_APART
# answers keep the prompt's own spelling, titles included (S13: "spelled as in the prompt"); PART_BARE_NAMES=1 gives
# bare names, the convention of the project's own generated data
BARE_ANSWERS = os.environ.get("PART_BARE_NAMES") == "1"


def same_spelling(form: str) -> str:
    """The key two spellings of one name share: zero-width characters dropped, look-alike letters of another
    alphabet mapped (normalise), Unicode NFC, case folded."""
    if STRICT_SURFACE:
        return lower(surface(form))  # lower, not casefold: casefold reads the ligature "ﬁ" as "fi"
    f = re.sub("[\u200b\u200c\u200d\u2060\ufeff]", "", form)
    return unicodedata.normalize("NFC", normalise(f)).casefold()


def non_person(line: str, a: int, b: int, text: str, pool: frozenset[str] | set[str] = frozenset()) -> bool:
    """A capitalised run that names a date or a street, not a person: "in March", "on June 5", "Elm St",
    "Elm Street", "Elm street"."""
    wds = text.split()
    pre, post = line[max(0, a - 40) : a], line[b : b + 40]  # windows: megabyte lines stay linear
    if len(wds) == 1 and text.capitalize() in MONTHS and text.capitalize() not in pool:
        return True
    if len(wds) == 1 and "-" in text and text.split("-")[0].capitalize() in WEEKDAYS | MONTHS:
        return True  # "The Thursday-night cleaner", "a Monday-morning shift"
    if (
        len(wds) == 1
        and text.capitalize() in NAME_MONTHS
        and not re.match(r"['’]s\b", post)
        and (
            re.match(r"\s+\d", post)
            or re.search(r"\d(?:st|nd|rd|th)?\s+(?:of\s+)?$", pre)
            or re.search(r"(?i)\b(?:in|since|until|till|early|late|mid|last|next|this)\s+$", pre)
        )
    ):
        return True  # "on June 5", "the 3rd of May", "in May"; not "Witness May says"
    if len(wds) >= 2 and wds[-1] in STREET:
        return True
    if (
        len(wds) >= 2
        and wds[-1] in PLACE_LAST
        and not any(is_first_name(w) or w in pool or not dict_word(w) and w not in PLACE_FIRST for w in wds[:-1])
    ):
        return True  # "Scotland Yard", "Station Records", "Interview Room", "Main Hall"; not "Ann Hall"
    if (
        len(wds) == 1
        and re.match(r"\s+an?\s+[A-Z]", post)
        and dict_word(text)
        and not is_first_name(text.capitalize())
        and text.capitalize() not in pool
    ):
        return True  # "You paid but Half a Crown"
    if (
        len(wds) == 1
        and text in LEGAL_ROLES
        and not re.match(rf"\s+(?:\w+ly\s+)?(?:{REPORT_VERB}|{rules_reader.SPEECH})\b", post)
    ):
        return True  # "eyewitness testimony confirming that Appellant was there"
    if re.match(r"\s+(?:street|avenue|road|lane|boulevard|drive|square)\b", post):
        return True
    if len(wds) == 1 and text.casefold() in (
        "the",
        "that",
        "this",
        "these",
        "those",
        "he",
        "she",
        "they",
        "it",
        "his",
        "her",
        "their",
        "was",
        "is",
        "and",
        "but",
    ):
        return True  # "THe", "tHE": a function word in noisy case is no name
    if len(wds) == 1 and re.search(r"(?i)\b(?:a|an)\s+$", pre):
        return True  # "a Judas in the pack": a figure of speech after an indefinite article
    if len(wds) == 1 and (
        re.search(r"(?i)\b(?:at|in|into|to|from|near|outside|inside|comes|came)\s+the\s+$", pre)
        or (re.search(r"(?i)\bthe\s+$", pre) and re.match(r"\s+and\s+(?:the\s+)?[A-Z]", post))
        or re.search(r"\b[Tt]he\s+[A-Z][\w'’\u2010\u2011-]*\s+and\s+the\s+$", pre)  # "... and the Stable-book"
        or re.search(r"(?i)\bshit\s+from\s+$", pre)
        or re.search(r"(?i)\b(?:your|his|her)\s+$", pre)
        and text.lower() in ("honour", "honor", "lordship", "ladyship", "worship", "grace", "excellency")
    ):
        return True  # "at the Angel and Crown", "comes the Hostler and the Stable-book", "shit from Shinola"
    if (
        len(wds) == 1
        and a <= 8
        and re.fullmatch(r"[\W_]*", line[:a])
        and dict_word(text)
        and text.capitalize() not in pool
        and DOC_COMPOUND.match(post)
    ):
        return True  # L3: "Oral argument by Farid posits ...", "Legal proceedings show ...": a noun compound, no person
    if len(wds) != 1 or text.capitalize() in pool or is_first_name(text.capitalize()):
        return False
    if (
        a <= 8
        and re.fullmatch(r"[\W_]*", line[:a])
        and dict_word(text)
        and re.match(r"\s+[a-z]", post)
        and not any(ch.isupper() for ch in line[b:])
        and not re.search(
            rf"(?i)\b(?:{REPORT_VERB}|{rules_reader.SPEECH}|say|speak|spoke|tell|is|are|was|were|be|been|being)\b",
            line[b:],
        )
    ):
        return True  # L5: a narrative noise line opened by a common noun, no other name and no verb of saying or
        # being in it ("Boots tracked mud", "Dust motes drifted in a shaft of light", "Afternoon shadows stretched")
    if (
        a <= 8
        and re.fullmatch(r"[\W_]*", line[:a])
        and dict_word(text)
        and re.match(r"\s+(?:[a-z]+(?:ed|en)\s+by|from)\s+(?:(?:the\s+)?witness\s+)?[A-Z]", post)
    ):
        return True  # L3: "Copy signed by Gil reads ...", "Filing recorded by Ivo shows ...", "Brief from Dana argues"
    parts = [x for x in text.lower().split("-") if x]
    if (
        a <= 8
        and re.fullmatch(r"[\W_]*", line[:a])
        and (
            (re.match(r"\s*,", post) and text.lower().endswith("ly") and dict_word(text))
            or (len(parts) > 1 and all(x in english_words() and not is_first_name(x.capitalize()) for x in parts))
        )
    ):
        return True  # "Plainly, ...", "Court-side, ...", "Cross-examination revealed ...": a sentence word
    if (
        a <= 8
        and re.fullmatch(r"[\W_]*", line[:a])
        and dict_word(text)
        and (re.match(r"\s*,", post) or re.match(r"\s+[a-z]", post))
        and (
            text.lower().endswith("ly")
            or text.lower() in SENTENCE_OPENERS
            or (
                re.match(r"\s*,\s*(?:(?:the\s+)?witness\s+)?[A-Z]", post)  # not "Trust, a clerk, says ..."
                and not re.match(
                    r"\s*,\s*[A-Z][\w'’.\u2010\u2011-]*(?:\s+[A-Z][\w'’.\u2010\u2011-]*)*\s*(?:,|\band\b)", post
                )
            )
        )
    ):  # not a
        # roster ("Killer, Callañ, Elena, ... have provided statements")
        return True  # "Extremely concerned, ...", "Folks, ...", "Further added that ...", "Always said ..."
    if (
        a <= 8
        and re.fullmatch(r"[\W_]*", line[:a])
        and (
            text.lower() in PARTICIPLE_OPENERS
            and re.match(r"\s+[a-z]", post)
            or text.lower().endswith("ing")
            and dict_word(text)
            and re.match(rf"\s+(?:{OPENER_NEXT})\b", post)
        )
    ):
        return True  # "Having worked alongside Zoe ..., Octavia testified", "Written statements arrived from ..."
    if (
        a <= 8
        and re.fullmatch(r"[\W_]*", line[:a])
        and dict_word(text)
        and re.match(
            r"\s+(?:notes|records|reports|logs|files|statements|documents|findings|accounts|testimony|minutes)\s+"
            r"(?!that\b|to\b|how\b|the\b|an?\b|his\b|her\b|their\b|on\b|about\b)[a-z]",
            post,
        )
    ):
        return True  # "Investigator notes indicate that Emory arrived ...": a noun compound, no person
    w = text.lower().translate(LOOKALIKE)  # "THHAT", "Taht", "SAУS": a garbled sentence word; "Says" written as
    if len(w) >= 4 and any(_ed1(w, f) for f in GARBLED_OF) and not (text.lower() in GARBLED_OF and w == text.lower()):
        # a dictionary word in a person's slot ("Witness Claim says", "that Claim is a fraudster": one edit from
        # "claims") is a word-like name, not garble
        return not (
            text.lower() in english_words()
            and re.match(
                rf"\s+(?:\w+ly\s+)?(?:is|was|are|were|has|had|have|did|does|do|can|cannot|could|would|will|must|may|"
                rf"might|{REPORT_VERB}|{rules_reader.SPEECH}|['’]s)\b",
                post,
            )
        )
    if (
        upper_line(line)
        and len(wds) == 1
        and len(text) >= 4
        and text.capitalize() not in pool
        and not is_first_name(text.capitalize())
        and not TITLE_RE.match(text)
        and not person_slot(line, a, b)
        and not re.search(  # a name in a source frame
            r"(?i)(?:according\s+to|per|as\s+\w+ed\s+by|in\s+the\s+(?:\w+\s+){0,2}?(?:words|view|opinion)\s+of|"
            r"based\s+on|by)\s+(?:(?:the|a|an)\s+)?(?:witness\s+)?$",
            line[:a],
        )
        and (garbled_common(text) or (len(text) >= 5 and dict_word(text)))
    ):
        return True  # a shouted token that is a common word or one slip from one ("ROUNDLY", "MAED"); not
        # "ACCORDING TO KANT, ...": a name the fronted source frame puts in a person's slot
    return False


_SLIPS: dict[str, str] | None = None


def garbled_opener(w: str) -> bool:
    """A sentence-opening function or speech word garbled by one typing slip ("Whhat", "Wht", "Whta",
    "Duriing", "Questionign"), not itself a word or a known name."""
    global _SLIPS
    if _SLIPS is None:
        _SLIPS = {}
        for o in OPENERS:
            for k in range(len(o)):
                _SLIPS.setdefault(o[:k] + o[k + 1 :], o)  # a letter dropped
    lw = w.lower()
    if len(lw) < 3 or lw in OPENERS or lw in common() or is_first_name(w.capitalize()):
        return False
    return lw in _SLIPS or any(_ed1(lw, o) for o in OPENERS if abs(len(o) - len(lw)) <= 1)


_CSLIPS: set[str] | None = None


def garbled_common(w: str) -> bool:
    """A word one typing slip from a common English word ("Anytthing", "Vrey", "Interiew"), not itself a word, a
    first name or a known name; used for words that open a sentence and are never written as a name elsewhere."""
    global _CSLIPS
    lw = w.lower()
    if (
        len(lw) < 4
        or not lw.isalpha()
        or not lw.isascii()
        or lw in common()
        or dict_word(w)  # "Thảo": no slip
        or is_first_name(w.capitalize())
    ):
        return False
    if _CSLIPS is None:
        _CSLIPS = {c[:k] + c[k + 1 :] for c in common() if len(c) >= 4 for k in range(len(c))}
    if lw in _CSLIPS:
        return True  # a letter dropped
    swaps = {lw[:k] + lw[k + 1] + lw[k] + lw[k + 2 :] for k in range(len(lw) - 1)}
    dels = {lw[:k] + lw[k + 1 :] for k in range(len(lw))}
    return bool((swaps | dels) & common())


def slot_names(lines: list[str]) -> set[str]:
    """Names an upper-case puzzle writes in a person's slot: the words after the role word or a title, up to the verb
    ("WITNESS MAE LEE SAYS" -> Mae, Lee; "WITNESS JO SAYS" -> Jo), capitalised. Short names count only here."""
    out: set[str] = set()
    for ln in lines:
        if not upper_line(ln) and not re.search(r"(?i)\bwitness\s+[A-Z]{2,}\b", ln):
            continue  # a name in capitals after the role word of a mixed-case line counts too
        toks = re.findall(rf"(?<![\w\u2010\u2011-]){WORD}", ln)
        for k, w in enumerate(toks[:-1]):
            if not (near_witness(w) or TITLE_RE.match(w.capitalize())):
                continue
            span = toks[k + 1 : k + 4]
            verb = next((j for j, x in enumerate(span) if re.fullmatch(rf"(?:{rules_reader.SPEECH})", x.lower())), None)
            for x in span[:verb] if verb is not None else span[:1]:  # a longer name only up to a speech verb:
                x = re.sub(r"['’][Ss]$", "", x)  # "WITNESS ANWEN DECLAED THAT" names Anwen alone; "STORMY'S": Stormy
                c = x.capitalize()
                if (
                    not x.isupper()
                    or len(x) < 2
                    or rules_reader.stopword(c)
                    or not (is_first_name(c) or x.lower() not in common())
                ):
                    break
                out.add(c)
    return out


def runs(
    line: str,
    keep: frozenset[str] = frozenset(),
    pool: frozenset[str] | set[str] = frozenset(),
    known=frozenset(),
    pairs: frozenset[str] = frozenset(),
) -> list[tuple[int, int, str]]:
    """Candidate name spans in a line (rules_reader.slot's runs, widened to initials, particles, suffixes and caseless
    scripts). A confirmed "Surname, Given" pair (`pairs`, rules_reader.name_pairs) joins over its comma: one name, surface
    form kept; a list comma stays a list."""
    toks = list(re.finditer(rf"(?<![\w\u2010\u2011-])(?<!\w['’]){WORD}(?![\w'’\u2010\u2011-])", line))
    protected = {line.index(",", a, b) for a, b in rules_reader.comma_name_spans(line, pairs)}
    nums = {m.start(1): m for m in NUMBERED.finditer(line)}  # "Agent 47": a number after a title word
    if nums:
        toks = sorted(
            toks + [m for k, m in ((k, re.compile(r"\d+").match(line, k)) for k in nums) if m], key=lambda m: m.start()
        )
    if upper_line(line):  # an upper-case line: name-like words only, adjacent ones one name ("MACKENZIE O'NEIL");
        out: list[tuple[int, int, str]] = []  # a mixed-case word in it ("DeSHAWN") is a name as written
        for m in toks:
            w = m.group(0)
            if near_witness(w) or not (
                caps_name(w, pool)
                or (
                    is_cap(w)
                    and not w.isupper()
                    and not w.islower()
                    and len(w) > 1
                    and not rules_reader.stopword(w.capitalize())
                )
                or (
                    is_first_name(w.capitalize())  # "MUHAMMAD SAYS ...": a first
                    and person_slot(line, m.start(), m.end(), speech=True)
                )
            ):  # name in caps
                # before a speech verb (opening the line or in a joint subject)
                continue
            if non_person(line, m.start(), m.end(), w, pool):  # "THHAT", "SAУS" in a shouted garbled line
                continue
            if (
                re.search(r"(?i)\bwitness(?:es)?\s*,?\s*$", line[: m.start()])
                and len(w) >= 4
                and w.capitalize() not in pool
                and not is_first_name(w.capitalize())
                and (garbled_common(w) or dict_word(w))
                and re.match(r"\s+[A-Z]{2,}\b", line[m.end() :])
                and not (
                    re.match(r"(?i)\s+and\s+(?-i:[A-Z])", line[m.end() :])
                    and re.search(
                        rf"(?i)\b(?:{rules_reader.SPEECH}|{REPORT_VERB}|say|speak|spoke|tell)\b", line[m.end() :]
                    )
                )
            ):
                continue  # "THE WITNESS ROUNDLY REJECTED ...": a common word after the role word before a
                # verb is an adverb, not a name ("Witness Grace says" keeps Grace: a first name); not a joint
                # speaker ("THE WITNESSES KANT AND ALIA SAY ..."): a name in a speaker slot whatever its case
            if (
                out
                and line[out[-1][1] : m.start()] == " "
                and len(out[-1][2].split()) < 3
                and unpossessed(w) in pool
                and not POSSESSIVE.search(out[-1][2])
                and unpossessed(out[-1][2].split()[-1]) in pool
            ):  # both known names: "MAE LEE", "VALE
                # RHIANNON'S", not "AVANI RECOUNTED" or "THTA BENJAMIN"; the possessive stays outside the name
                end = m.end() - (2 if POSSESSIVE.search(w) else 0)
                out[-1] = (out[-1][0], end, line[out[-1][0] : end])
            else:
                end = m.end() - (2 if POSSESSIVE.search(w) and len(w) > 3 else 0)  # "FAYE'S" -> FAYE
                out.append((m.start(), end, line[m.start() : end]))
        return caps_joins(line, out)
    out = []
    i = 0

    def particles_then_cap(j: int) -> int:
        """How many particle words from toks[j] lead, one space apart, to a capitalised word ("van der Berg",
        "de la Cruz"); 0 when they do not."""
        k = j
        while (
            k < len(toks)
            and k - j < 3
            and toks[k].group(0) in PARTICLES
            and (k == j or line[toks[k - 1].end() : toks[k].start()] == " ")
        ):
            k += 1
        ok = k > j and k < len(toks) and is_cap(toks[k].group(0)) and line[toks[k - 1].end() : toks[k].start()] == " "
        return k - j if ok else 0

    while i < len(toks):
        m = toks[i]
        w = m.group(0)
        particle = w in PARTICLES and particles_then_cap(i) > 0
        if not (is_cap(w) and not (len(w) > 1 and w.isupper() and not caps_name(w, pool))) and not particle:
            i += 1
            continue
        if (
            i
            and POSSESSIVE.search(toks[i - 1].group(0))
            and line[toks[i - 1].end() : m.start()] == " "
            and is_cap(toks[i - 1].group(0))
            and not (w in pool and not dict_word(w))
        ):
            i += 1  # the noun a possessive name owns ("Tilly's Daltonism", "Nova's Judas instincts")
            continue
        run = [m]
        j = i + 1
        while j < len(toks):
            gap = line[run[-1].end() : toks[j].start()]
            nxt = toks[j].group(0)
            prev = run[-1].group(0)
            if POSSESSIVE.search(prev) and len(prev) > 3:
                break  # a name ends at its possessive ("Inspector Tilly's Daltonism", "Adalyn Nova's Judas")
            if gap == " " and nxt.isdigit() and NUMBERED.match(line, run[-1].start()):
                run.append(toks[j])  # "Agent 47"
            elif gap == " " and ((is_cap(nxt) and not (len(nxt) > 1 and nxt.isupper())) or AL_PREFIX.match(nxt)):
                run.append(toks[j])  # "Ibrahim al-Rashid"
            elif gap == " " and (k := particles_then_cap(j)):  # "Anna van der Berg": the particles and the name
                run.extend(toks[j : j + k])
                j += k - 1
            elif (
                gap == " "
                and len(run) < 3
                and prev.isupper()
                and nxt.isupper()
                and len(nxt) > 1
                and not POSSESSIVE.search(prev)
                and prev.capitalize() in pool
                and unpossessed(nxt) in pool
            ):
                run.append(toks[j])  # a known name in capitals inside a mixed-case line: "ZAFIRA ISAIAH denies"
            elif (
                gap == ". "
                and is_cap(nxt)
                and (prev in ABBR_TITLES or (len(prev) == 1 and prev.isupper()))
                and not (near_witness(nxt) or (rules_reader.stopword(nxt) and prev not in ABBR_TITLES))
            ):  # "... that X.
                # Witness H says": two sentences; a dotted title keeps a stopword word in the name slot ("Dr. Can")
                run.append(toks[j])  # "Dr. Hale", "R. Hale", "Dr. Can"
            elif gap == ", " and is_cap(nxt) and not (len(nxt) > 1 and nxt.isupper()) and run[-1].end() in protected:
                run.append(toks[j])  # a confirmed "Surname, Given" pair is one name
            else:
                break
            j += 1
        a, b = run[0].start(), run[-1].end()
        sm = SUFFIX_AT.match(line, b)  # at an offset, no slice: megabyte lines stay linear
        if sm:
            b = sm.end()
        while j < len(toks) and toks[j].start() < b:
            j += 1
        text = line[a:b]
        pm = re.match(r"^(.+?)['’][sS]$", text)  # "Zafira's", "ZAFIRA ISAIAH'S"
        if pm:
            text = pm.group(1)
        wds = text.split()
        starts = [m.start() for m in re.finditer(r"\S+", text)]
        k, lead = 0, a  # k: words stripped so far; lead: where a sentence-start test looks (the run's start, or the
        # name slot after the role word)
        while (
            wds
            and not (
                len(wds) > 1
                and wds[0].lower() in PARTICLES
                and wds[0]
                not in (
                    "la",
                    "le",
                    "da",
                    "di",
                    "del",
                    "st",
                    "St",
                )  # "de Vries", "De Vries", "bin Laden", "ten Hag"
                and not near_witness(wds[1])
            )
            and (
                rules_reader.stopword(wds[0])
                or (near_witness(wds[0]) and (len(wds) > 1 or (k == 0 and a == 0)))
                or (
                    len(wds) > 1
                    and wds[0].lower() in common()
                    and not is_first_name(wds[0])
                    and wds[0].isascii()  # "José Smith": an accented word is no English sentence word
                    and re.search(r"(?:^|[.!?:;\"“‘'’(]\s*)$", line[:lead])
                    and wds[0] not in pool
                    and not TITLE_RE.match(wds[0])
                )
            )
        ):  # "Forget Sabel", "Everything Ace"
            role = near_witness(wds[0])
            wds = wds[1:]
            k += 1
            if role:
                lead = a + starts[k] if k < len(starts) else len(line)  # the word after the role word sits in the
            # frame's name slot (a title the title list does not know), not at a sentence start; a lone role word
            # that is the run itself stays when it is not the line's first word or follows a stripped role word
            # ("Witness Witness says", "that Witness is ...": a person named Witness)
        if len(wds) < len(text.split()):  # "According to Kofi": drop the sentence word, keep the rest
            cut = starts[k] if wds else len(text)  # not text.index ("Witness W": the W of "Witness")
            a, text = a + cut, text[cut:]
        if (
            len(wds) > 1
            and garbled_opener(wds[0])
            and re.search(r"(?:^|[.!?:;\"“‘'’(]\s*)$", line[:a])
            and wds[0] not in pool
        ):
            cut = len(text) - len(text.split(None, 1)[1])  # "Whhat Mariah said", "Questionign Victoria's"
            a, text = a + cut, text[cut:]
            if near_witness(text.split()[0]) and len(text.split()) > 1:  # "Wht Witness Arlo"
                cut = len(text) - len(text.split(None, 1)[1])
                a, text = a + cut, text[cut:]
        if (
            text
            and (is_cap(text) or text.split()[0] in PARTICLES)
            and text not in keep
            and core(text)
            and (not rules_reader.stopword(core(text)) or person_slot(line, a, a + len(text)))
            and (not re.fullmatch(r"[A-Z]\.?", text) or letter_slot(line, a, text))
            and (not TITLE_RE.match(text) or person_slot(line, a, a + len(text)))
            and text not in WEEKDAYS
            and not non_person(line, a, a + len(text), text, pool)
        ):  # a stopword or title word the text uses
            # as a speaker or target stays a name ("Dr. Can", "Witness Major says"); otherwise not a bare title
            # ("Sgt"), not "Tuesday", not a sentence word
            out.append((a, a + len(text), text))
        i = j
    for k in range(1, len(toks)):  # "witness ashby": a lower-case word after the role word is a name
        w, prev = toks[k].group(0), toks[k - 1].group(0)
        if (
            w.islower()
            and w.isalpha()
            and len(w) >= 3
            and near_witness(prev)
            and w not in common()
            and not rules_reader.stopword(w.capitalize())
            and line[toks[k - 1].end() : toks[k].start()] == " "
            and not re.fullmatch(rf"(?:{REPORT_VERB}|scoff\w*|repeat\w*|reveal\w*)", w, re.I)  # "witness
            and not any(a <= toks[k].start() < b for a, b, _ in out)
        ):  # contended" is a verb, not a name
            out.append((toks[k].start(), toks[k].end(), w))
    special = [
        (
            m.start(),
            m.end() - (2 if POSSESSIVE.search(m.group(0)) else 0),
            m.group(0)[:-2] if POSSESSIVE.search(m.group(0)) else m.group(0),
        )
        for m in SPECIAL_NAME.finditer(line)
        if not m.group("num") or person_slot(line, m.start(), m.end(), speech=True)
    ]  # "R.M. Moss's": no 's
    special += [
        (m.start(), m.end(), m.group(0))
        for m in CAPS_RUN.finditer(line)  # "RAJ NOWAK declared"
        if m.group(0) not in keep
        and person_slot(line, m.start(), m.end())
        and not any(
            w in ACRONYMS or rules_reader.stopword(w.capitalize()) or re.fullmatch(_ROMAN + "|" + _DEGREES, w)
            for w in m.group(0).split()
        )
        and not re.search(r"(?i)\b(?:he|she|they|it|we|i|you|who)\s+$", line[max(0, m.start() - 8) : m.start()])
        and not any(a <= m.start() < b for a, b, _ in special)
    ]  # not "She ALLSO says"
    if special:  # "Tommy 'Two Guns' Marino", "Sammy the Bull", "Inmate 4417", "Ana 3rd"
        out = [r for r in out if not any(a < r[1] and r[0] < b for a, b, _ in special)] + special
    framed = [
        r
        for r in rules_reader.speech_names(line, known=known)
        if not any(a < r[1] and r[0] < b for a, b in rules_reader.comma_name_spans(line, pairs))
        and not TITLE_RE.fullmatch(r[2])
        and not any(w in ("it", "be", "us", "me", "there", "this", "that") for w in r[2].split())  # L4: "Let it
        # be noted that Basil stated ...": a frame's sentence words, no name
        and not (len(r[2].split()) > 1 and near_witness(r[2].split()[0]))
        and not any(
            re.fullmatch(REPORT_VERB, w) and nxt[:1].isupper() for w, nxt in zip(r[2].split(), r[2].split()[1:])
        )
        and not any(
            r[0] < a and b == r[1] and not all(w.casefold() in PARTICLES for w in line[r[0] : a].split())
            for a, b, _ in out
        )
        and not any(
            r[2].casefold() not in known_forms(known)[0]
            and r[0] == a
            and b < r[1]
            and any(rules_reader.speech_modifier(w, fuzzy=True) for w in line[b : r[1]].split())
            for a, b, _ in out
        )
    ]
    if framed:
        out = [r for r in out if not any(a < r[1] and r[0] < b for a, b, _ in framed)] + framed
    out.sort()
    return out


class People:
    """Entities of one puzzle, built from its testimony lines (and roster lines, which only seed names)."""

    def __init__(
        self,
        lines: list[str],
        rosters: list[list[str]],
        keep: frozenset[str] = frozenset(),
        fuzzy: bool = False,
        pool: list[str] | None = None,
        attack: str | None = None,
        reference_forms: frozenset[str] = frozenset(),
        listed=(),
    ):
        self.pool = set(pool or [])
        cpool = self.pool | slot_names(lines)  # with the names an upper-case puzzle writes in a person's slot
        self.pairs = rules_reader.name_pairs(
            lines, [n for names in rosters for n in names]
        )  # confirmed "Surname, Given" pairs
        self.ents: list[Entity] = []
        self.by_form: dict[str, int] = {}
        self._cores: dict[str, set[int]] = {}  # lower-cased core of a form -> entity ids (for _find)
        self.keep = keep
        self.rosters = [list(r) for r in rosters]  # explicit list membership, kept for _listed_apart
        self.nick_lines: set[int] = set()
        seen: list[str] = []
        initial: list[tuple[str, bool, str, bool]] = []
        object_forms: list[str] = []
        established = frozenset(  # read-only: speech_names caches its folded forms per frozenset
            rules_reader.established_speech_names(lines, [n for ns in rosters for n in ns], attack)
        )
        self.entries: dict[str, int] = {}  # a roster entry as written -> its entity (entries are people)
        for names in rosters:
            for n in names:
                self.entries.setdefault(n, self._add(n, roster=True).eid)
        for (
            n,
            i,
        ) in self.entries.items():  # an entry is no other entry's derived core form ("Juniper" of "Judge Juniper")
            for e in self.ents:
                if e.eid != i and n in e.forms and self.entries.get(n) != e.eid:
                    e.forms.remove(n)
                    self.by_form[n] = i
        roster_snapshot = {e.eid: list(e.forms) for e in self.ents}
        self.declared: set[str] = set()  # forms a nickname or alias line joins (an explicit alias merges)
        self.declared_pairs: list[tuple[str, str]] = []  # (name, alias) as the text states them
        for k, ln in enumerate(lines):
            object_forms.extend(
                form
                for _, _, form in rules_reader.speech_names(ln, attack, established)[1:]
                if form.islower()
                and form.startswith("the ")
                and form.casefold() not in reference_forms
                and not PRONOUN.fullmatch(form)
            )
            for pat in NICK:
                m = pat.match(
                    ln
                )  # = search: a match anywhere extends to one at 0 ((?P<n>.+?) takes the prefix), in linear time
                rn = runs(m.group("n").strip(), keep, cpool, pairs=self.pairs) if m else []
                if (
                    m
                    and len(m.group("n").split()) <= 4
                    and is_cap(m.group("k"))
                    and not rules_reader.stopword(m.group("k"))
                    and (m.group("k").lower() not in common() or rn)
                ):  # "Romilly is also known as Rom": a name
                    n = m.group("n").strip()
                    n = rn[-1][2] if rn else n
                    e = self._add(n)
                    self._form(e, m.group("k"))
                    self.declared.update((n, m.group("k")))
                    self.declared_pairs.append((n, m.group("k")))
                    self.nick_lines.add(k)
                    break
            else:
                self._alias_line(k, ln, lines, keep, cpool)
            for a, b, t in runs(ln, keep, cpool, established, pairs=self.pairs):
                if t.casefold().startswith("the ") and any(t == f for _, _, f in rules_reader.speech_names(ln)):
                    object_forms.append(t)
                    continue  # explicit role aliases are resolved before adding object-like speakers
                if location_label(ln, a, b, t):
                    continue
                initial.append((t, not ln[:a].strip(" \"“'(-*"), ln[b : b + 40], bool(SENT_BEFORE.search(ln[:a]))))
        later = {t for t, ini, _, _ in initial if not ini}
        name_words = {w for t, *_ in initial for w in t.split()} | {
            w for e in self.ents for f in e.forms for w in f.split()
        }
        inside = {t for t, _, _, sent in initial if not sent}  # written as a name somewhere: not at a sentence start
        inside |= {w for t, *_ in initial if " " in t for w in t.split()}  # a word of a longer name ("Lopez", "True")
        rost = {f for e in self.ents for f in e.forms}
        for t, ini, after, sent in initial:
            if (
                ini
                and " " not in t
                and t not in later
                and t not in rost
                and (
                    t in SENT_START
                    or (
                        re.search(r"(?:ed|ing)$", t)
                        and len(t) > 5
                        and re.match(
                            r"\s*(?:,|(?:below|above|here|to|about|under|before|after|with|in|on|by|for|their|"
                            r"his|her|the)\b)",
                            after,
                        )
                    )
                )
            ):
                continue  # "Listed below are ...", "Please consider ...": a sentence word, not a name
            if sent and t not in inside and t not in rost and t not in cpool and sentence_word(t, after):
                continue
            if (
                sent
                and " " not in t
                and t not in rost
                and t not in cpool
                and (
                    garbled_opener(t)
                    or (
                        t not in inside
                        and garbled_common(t)
                        and not NAME_NEXT.match(after)
                        and not any(_ed1(t.casefold(), x.casefold()) for x in name_words if x != t)
                    )
                )
            ):  # "Raay" beside "Raya"
                continue  # "Duriing testimony, ..."; "Anytthing he said ..."
            if (
                sent
                and " " not in t
                and t not in rost
                and t not in cpool
                and t not in inside
                and dict_word(t)
                and re.search(r"(?:sis|tion|sion|ment|ness|ism|ology)$", t)
                and not is_first_name(t)
            ):
                continue  # "Analysis confirms Callista testified ...": an abstract noun opens the sentence  # "'Do not believe Veda'", "Claims made regarding ...", "Trust is misplaced"
            seen.append(t)
        # an all-caps dictionary word ("MENDACIOUS", "UNVERIFIABLE" in a shouted line) is a name only when the
        # puzzle also writes it as a name, it is a known name, or a roster lists it (found in a disagreement study)
        named = {t.lower() for t in seen if not t.isupper()} | {f.lower() for f in rost}
        for ln in lines:  # a person's slot: after the role word or a title, or with a possessive ("HAKIM's")
            # (?<!\w): no match starts inside a word (\w+ must end at the word's end), so the scan stays linear
            for m in re.finditer(r"(?:(?<!\w)(\w+)\.?\s+)?\b([A-Z][A-Z'’\u2010\u2011-]{2,})\b(['’]s\b)?", ln):
                if (
                    m.group(3)
                    or (m.group(1) and (near_witness(m.group(1)) or TITLE_RE.match(m.group(1).capitalize())))
                    or (
                        not upper_line(ln)
                        and person_slot(ln, m.start(2), m.end(2))  # "RAJ noted that ..."
                        and not re.search(
                            r"(?i)\b(?:he|she|they|it|we|i|you|who)\s+$", ln[max(0, m.start(2) - 8) : m.start(2)]
                        )
                    )
                ):
                    named.add(m.group(2).lower())
        seen = [
            t
            for t in seen
            if not (
                t.isupper() and " " not in t and dict_word(t) and t.lower() not in named and t.capitalize() not in cpool
            )
        ]
        reference_lines = self._reference_lines(lines)
        quoted = {
            t
            for t in seen
            if " " not in t and t not in rost and t.capitalize() not in cpool and mentioned_only(t, reference_lines)
        }  # words inside a declaration are not later references
        seen = [t for t in seen if t not in quoted]
        numbered = {t.split()[0] for t in seen if re.fullmatch(r"[A-Z][a-z]+ \d{1,5}", t)}  # "Detainee 23" named
        seen = [t for t in seen if t not in numbered]  # in a speech slot: a bare "Detainee" elsewhere is that person
        if len({t for t in seen if re.fullmatch(r"[B-HJ-Z]", t)}) >= 3:  # a puzzle whose people are letters:
            seen += [
                m.group(1)
                for ln in lines  # every lone capital letter (not A, I, an initial) is one of them
                for m in re.finditer(r"(?<![\w'’.\u2010\u2011-])([B-HJ-Z])(?![\w'’\u2010\u2011-]|\.\s*[A-Z][a-z])", ln)
            ]
        cores: dict[str, list[str]] = {}
        for t in seen:  # TITLES_APART: one group per core and title ("Insp. Larsen" and "Prof. Larsen" two people)
            cores.setdefault(core(t) + ("\x00" + title_of(t) if TITLES_APART and title_of(t) else ""), []).append(t)
        # a group whose forms carry both a male and a female courtesy title is two people ("Mr Smith /
        # Mrs Smith"): each titled name is one surface of its person, whatever order the forms merge in; the
        # ungendered forms (rank titles, bare names) follow the first-seen gendered group
        groups: dict[str, list[str]] = {}
        for ck, forms in cores.items():
            males = [f for f in forms if courtesy_gender(f) == "m"]
            females = [f for f in forms if courtesy_gender(f) == "f"]
            if not (males and females):
                groups[ck] = forms
                continue
            rest = [f for f in forms if courtesy_gender(f) is None]
            male_first = forms.index(males[0]) < forms.index(females[0])
            host, other = (males, females) if male_first else (females, males)
            groups[f"{ck}\x00{'m' if male_first else 'f'}"] = host + rest
            groups[f"{ck}\x00{'f' if male_first else 'm'}"] = other

        # a form that is only a title word ("Major says that ...") is the short form of the puzzle's one name
        # with that title ("Major Arwen"); with no such name it is a person named so (the word-like names), with
        # several the reference is ambiguous and names no person of its own (as the submitted run 2 reads it)
        def _norm_title(word: str) -> str:
            return TITLE_SAME.get(word.rstrip(".").lower(), word.rstrip(".").lower())

        titled_forms: dict[str, list[str]] = {}
        for fs in groups.values():
            for f in fs:
                toks = f.split()
                if len(toks) > 1:
                    titled_forms.setdefault(_norm_title(toks[0]), []).append(f)
        for ck in [k for k, fs in groups.items() if fs and all(len(f.split()) == 1 and TITLE_RE.match(f) for f in fs)]:
            hosts = titled_forms.get(_norm_title(groups[ck][0]), [])
            if not hosts:
                continue
            if len(hosts) == 1:
                hck = next(k for k, fs in groups.items() if hosts[0] in fs)
                groups[hck] = groups[hck] + [f for f in groups[ck] if f not in groups[hck]]
            del groups[ck]
        multi = [c for c in cores if len(c.split()) > 1] + [
            e.canon for e in self.ents if len(core(e.canon).split()) > 1
        ]
        by_word: dict[str, list[str]] = {}  # word -> multi-word names containing it
        for m in multi:
            for w in dict.fromkeys(core(m).split()):
                by_word.setdefault(w, []).append(m)
        roster_cores = {core(e.canon) for e in self.ents if e.roster}
        speaker_cores = {core(s).casefold() for ln in lines if (s := rules_reader.speaker_of(ln, keep, self.pairs))}
        for ck, forms in sorted(groups.items(), key=lambda x: -len(x[0].split())):
            c, _, ttl = ck.partition("\x00")
            for f in [f for f in forms if self.entry_of(f) is not None]:  # a roster entry as written is that person
                self._form(self.ents[self.entry_of(f)], f)
            forms = [f for f in forms if self.entry_of(f) is None]
            if not forms:
                continue
            gendered = next((f for f in forms if courtesy_gender(f)), None)
            e = self._find(c, ttl or None, gendered or forms[0])
            if e is None and len(c.split()) == 1:  # "Van" at a sentence start: the particle of "van Elijah"
                hosts = {
                    self._find(m, ttl or None, gendered or forms[0])
                    for m in by_word.get(c, []) + (by_word.get(c.lower(), []) if c.lower() in PARTICLES else [])
                    if not (", " in m and c.casefold() in speaker_cores)
                }
                hosts.discard(None)
                if len(hosts) == 1 and c not in roster_cores:
                    e = hosts.pop()
            if e is None and re.match(r"^[A-Z]\. ", c):  # "R. Hale"
                rest = c[3:]
                hosts = {
                    self._find(m, form=gendered or forms[0])
                    for m in multi
                    if core(m).casefold().endswith(" " + rest.casefold()) and core(m)[0] == c[0]
                }  # "M. LAYNA" in a line in capitals too
                hosts.discard(None)
                if len(hosts) == 1:
                    e = hosts.pop()
            if e is None:
                e = self._add(forms[0])
            for f in forms:
                self._form(e, f)
        if TESTIFIERS_APART_ALL:  # an alias or nickname line of the text declares one person
            self._speakers_soft(
                lines,
                attack,
                established,
                {e.eid for e in self.ents if any(f in self.declared for f in e.forms)},
                [n for ns in [*rosters, *listed] for n in ns],
            )
        else:
            declared = {
                e.eid for e in self.ents if e.forms != roster_snapshot.get(e.eid, e.forms)
            }  # alias / nickname lines
            self._speakers_apart(lines, attack, established, declared)
        self.bare: set[str] = set()
        self._bare_aliases(lines)
        self.roles: set[str] = set()  # lower-cased role phrases that name a person
        for k, ln in enumerate(lines):
            if k not in self.nick_lines:
                self._role_line(k, ln, lines, keep, cpool)
            if k not in self.nick_lines:
                self._relation_line(k, ln, keep, cpool)
            if k not in self.nick_lines:
                self._appos_role(k, ln, lines, keep, cpool)
        for form in object_forms:
            if not any(f.casefold() == form.casefold() for f in self.by_form):
                self._add(form)
        n_seen = Counter(seen)
        if fuzzy and not NO_FUZZY:  # names merge only at near certainty
            self.count = {e.eid: sum(n_seen[f] for f in e.forms) for e in self.ents}
            self.first = {}  # form -> its first position among the names as written
            for i, t in enumerate(seen):
                self.first.setdefault(t, i)
            self._fuzzy()
        else:  # format noise only, whatever the fuzzy flag
            self._edge_quotes()  # format noise only: quotation marks around a name are not a second spelling
        self._declared_links(lines)
        if ID_STRICT:
            self._coalesce_spellings()
        if ROSTER_APART:
            self._roster_apart([*rosters, *listed])
        for e in self.ents:
            if not e.canon and STRICT_SURFACE and len({ckey(f) for f in e.forms}) == 1 and len(set(e.forms)) > 1:
                # case variants of one spelling: the title-case form as written ("Ivan" over "ivan", "IVAN")
                e.canon = next((f for f in e.forms if f[:1].isupper() and not f.isupper()), "")
            if not e.canon and all(f.islower() for f in e.forms):  # only "witness ashby": answer "Ashby"
                e.canon = e.forms[0].capitalize()
            if not e.canon and all(f.isupper() for f in e.forms if len(f) > 1):  # only "ALLISON": answer "Allison",
                e.canon = re.sub(
                    r"(?<!\w)[^\W\d_]|(?<=\w['’\u2010\u2011-])[^\W\d_](?=[^\W\d_])",  # "O'NEIL": "O'Neil"
                    lambda m: m.group(0).upper(),  # the most words, then the first form
                    max(e.forms, key=lambda f: (len(f.split()), -e.forms.index(f))).lower(),
                )
            if not e.canon:
                mixed = any(not f.isupper() for f in e.forms)
                e.canon = max(
                    [
                        f
                        for f in e.forms
                        if f.lower() not in self.roles
                        and f not in getattr(self, "typo_forms", ())  # no role, no slip
                        and not (mixed and f.isupper() and TITLE_RE.match(f.split()[0].capitalize()))
                    ]
                    or e.forms,  # "CONSTABLE COOPER" never names a "Cooper" written in mixed case
                    key=lambda f: (
                        len(f.split()) - bool(SUFFIX_RE.search(f)),
                        not f.isupper(),
                        n_seen[f],
                        -e.forms.index(f),
                    ),
                )
        self._pattern = None
        self._first: dict[str, list[int]] | None = None  # first word of a form -> form ranks (many witnesses)
        self.speech_spelling = {}
        for ln in lines:
            for _, _, form in rules_reader.speech_names(ln, known=established):
                eid = self.by_form.get(form)
                if eid is not None and form.islower() and form.casefold() not in self.roles:
                    if not any(len(f.split()) > len(form.split()) for f in self.ents[eid].forms):
                        self.speech_spelling.setdefault(eid, form)

    @staticmethod
    def _quoted_names(line: str) -> list:
        """A declared full name with its quoted nickname inside: "Katherine 'Kate' Daniel".
        (start, end, the full name as written, the nickname, the surname tail)."""
        word = rf"[^\W\d_][\w{MARKS}’-]*"
        cap = rf"(?=[^\W\d_]){word}"
        # no match starts right after a letter (the run's first letter was tried with the same continuation): linear
        pattern = re.compile(
            rf"(?P<head>(?<![^\W\d_]){word})\s+['\"‘“](?P<nick>{word})['\"’”]\s+(?P<tail>{cap}(?:\s+(?=[A-Z]){word})*)"
        )
        return [
            (m.start(), m.end(), m.group(), m["nick"], m["tail"])
            for m in pattern.finditer(line)
            if m["head"][0].isupper() and m["tail"][0].isupper()
        ]

    @classmethod
    def _reference_lines(cls, lines: list[str]) -> list[str]:
        """Mask declared full names while retaining offsets and their surrounding syntax."""
        result = []
        for line in lines:
            for a, b, *_ in reversed(cls._quoted_names(line)):
                line = line[:a] + " " * (b - a) + line[b:]
            result.append(line)
        return result

    LIST_SEP = re.compile(
        r"\s*[,;&/|+•·]\s*(?:(?:and|or)\s+)?"
        r"|\s+(?:and|or|as\s+well\s+as|along\s+with|together\s+with|plus)\s+",
        re.I,
    )
    LIST_MARK = re.compile(r"^\s*(?:[-*•·–—]|\(?\d+[.)]|\(?[a-z][.)])\s+")

    BRACKETED = re.compile(r"\s*(?:\([^()]*\)|\[[^\[\]]*\]|\{[^{}]*\})")
    DESCRIBED = re.compile(r"(?:\s+[-–—]+\s+|\s*[–—]\s*|[\s,]+(?:who|whom|whose|which)\b).*$", re.I | re.S)

    @classmethod
    def _bare(cls, text: str) -> str:
        """A text without its bracketed asides ("Bill (a driver)", "Bill [a driver]"), nested ones included.
        DESCRIBED cuts an entry's other descriptions: a dash or a relative clause and what follows it."""
        prev = None
        while prev != text:
            prev, text = text, cls.BRACKETED.sub("", text)
        return text

    @classmethod
    def _entry_name(cls, item: str, first: bool) -> str:
        """The name a list entry gives, or "" for a piece that is no entry. Descriptions set off
        by brackets, a dash or a relative clause are cut first. A later entry is a name only: up to three
        words without a sentence word in any case ("bob", "Jim reyes") or capitalised words, quoted
        nicknames and name particles; a piece that goes on into a clause ("..., the bus was driven by Bill",
        "..., Bill was there") names nobody. Only the first entry carries the list's introduction ("The
        witnesses are Bill", "Witnesses: Bill", "According to Bill"), dropped up to its last lower-case word
        or colon before the name; _listed_apart matches its end."""
        item = cls.DESCRIBED.sub("", cls._bare(item)).strip(" .;:!?")
        if first:
            m = re.search(r"(?:^|\s)(?:[^\W\d_A-Z][\w’'-]*|\S*:)\s+(?=[^\W\d_a-z])(?!.*\s[^\W\d_A-Z][\w’'-]*\s)", item)
            return item[m.end() :] if m else item
        wds = item.split()
        if (len(wds) <= 3 and not any(rules_reader.stopword(w) for w in wds)) or all(
            w[0].isupper() or w[0] in "'\"‘“" or w.lower() in PARTICLES for w in wds
        ):
            return item
        return ""

    @classmethod
    def _list_lines(cls, lines: list[str]) -> list[str]:
        """The lines with each list restored as one line: an entry the parser split off onto its own line
        (a semicolon list, bullets, one entry per line) joins the line before it with a semicolon."""

        def entry_only(ln: str, in_list: bool) -> bool:
            """A line that is one list entry: a bulleted line, a name of up to three words (any case once a
            list has begun: "bob" after "Witnesses:"), or capitalised words only; descriptions aside, a short
            lower-case apposition after a comma among them ("Bill, a driver")."""
            text = cls.DESCRIBED.sub("", cls._bare(cls.LIST_MARK.sub("", ln))).strip(" .;:!?")
            head, _, rest = text.partition(",")
            if rest.strip() and len(rest.split()) <= 6 and rest.strip()[0].islower():
                text = head
            wds = text.split()
            short = len(wds) <= 3 and not any(rules_reader.stopword(w) for w in wds)
            return 0 < len(wds) <= 6 and (
                bool(cls.LIST_MARK.match(ln))
                or (short and (in_list or wds[0][0].isupper()))
                or all(w[0].isupper() or w[0] in "'\"‘“" or w.lower() in PARTICLES for w in wds)
            )

        out: list[str] = []
        in_list = False  # the previous line opened ("Witnesses:") or continued a list
        for ln in lines:
            item = entry_only(ln, in_list)
            if out and item:
                out[-1] = out[-1].rstrip().rstrip(";:") + "; " + cls.LIST_MARK.sub("", ln).strip()
            else:
                out.append(ln)
            in_list = item or ln.rstrip().endswith(":")
        return out

    @classmethod
    def _listed_apart(cls, lines: list[str], full: str, alias: str) -> bool:
        """A list that gives the declared person and the alias as separate entries ("The witnesses are
        William 'Bill' Sloane, Bill and Sienna") counts them as two people, whatever separates the entries
        (commas, "and", "or", semicolons, slashes, ampersands, "as well as", bullets, one entry per line),
        whatever their case and whatever description an entry carries ("Bill (a driver)", "Bill, who is ...").
        An entry is a name at the head of a separated piece (_entry_name): a comma inside a sentence
        ("According to William 'Bill' Sloane, the bus was driven by Bill") makes no second entry."""

        def names(k: str, e: str, first: bool) -> bool:
            """The entry is the name, or ends with it after an introduction (first entry: "the witnesses are
            bill", "THE WITNESSES ARE BILL") or a title ("Judge Bill")."""
            f = e.casefold()
            before = e.split()[: -len(k.split())]
            return f == k or (f.endswith(" " + k) and (first or all(w[0].isupper() for w in before)))

        full_k, alias_k = full.casefold(), alias.casefold()
        for ln in cls._list_lines(lines):
            raw = [s for s in cls.LIST_SEP.split(cls._bare(ln)) if s.strip(" .;:!?")]
            if len(raw) < 2:
                continue
            entries = [cls._entry_name(s, i == 0) for i, s in enumerate(raw)]
            at_alias = {i for i, e in enumerate(entries) if e and names(alias_k, e, i == 0)}
            at_full = {i for i, e in enumerate(entries) if e and names(full_k, e, i == 0)}
            if any(i != j for i in at_alias for j in at_full):
                return True
        return False

    def _declared_links(self, lines: list[str]) -> None:
        """Declared aliases: a name the text itself declares as another name of a person — a quoted
        nickname inside the full name ("Katherine 'Kate' Daniel"), on a testimony line or seeded by a
        roster — joins that person's entity. Of a declaration the four spelled-out forms join (the
        ladder's own alias set: the given name, the given name with the surname, the nickname, the
        nickname with the surname); the quoted full form is the entity's own form. A declared form
        joins wherever it appears, as a speaker or inside a claim: the attribution frame is no
        identity evidence. A name declared for two people, a name that is a word of another person's
        name, a separate roster entry or list item and a form introduced with a title stay apart. An occurrence
        inside a longer name is that name, not a reference to the shorter one. The line keeps its
        testimony: only the entity partition changes ("also known as" and "goes by" lines join
        through NICK and _alias_line)."""
        declarations: dict[str, tuple[str, str]] = {}  # full name -> (nickname, tail)
        for text in list(lines) + [f for e in self.ents for f in e.forms]:
            for _, _, full, nick, tail in self._quoted_names(text):
                declarations.setdefault(full, (nick, tail))
        if not declarations:
            return
        candidates: dict[str, set[str]] = {}
        for full, (nick, tail) in declarations.items():
            head = full.split()[0]
            for alias in (head, head + " " + tail, nick, nick + " " + tail):
                candidates.setdefault(alias, set()).add(full)
        adds: list[tuple[int, str]] = []  # (host entity, alias form written but not yet a form)
        merges: list[tuple[int, int]] = []  # (alias entity, host entity)
        reference_lines = self._reference_lines(lines)
        all_forms = {f for e in self.ents for f in e.forms}
        for alias, fulls in sorted(candidates.items()):
            if len(fulls) != 1:
                continue  # the name is declared for two people: no identity evidence
            full = next(iter(fulls))
            host = self.by_form.get(full)
            if host is None:
                continue  # the declared full name is not a form of an entity here
            alias_eid = self.by_form.get(alias)
            if alias_eid == host:
                continue  # already one entity
            if self._listed_apart(lines + ["; ".join(r) for r in self.rosters], full, alias):
                continue  # an enumeration names the declared person and the alias as two items: two people
            longer_forms = [
                f
                for f in all_forms | set(candidates)
                if f != alias and re.search(rf"(?<![\w'’\u2010\u2011-]){re.escape(alias)}(?![\w'’\u2010\u2011-])", f)
            ]
            occupied = [
                [
                    (m.start(), m.end())
                    for f in longer_forms
                    for m in re.finditer(rf"(?<![\w'’\u2010\u2011-]){re.escape(f)}(?![\w'’\u2010\u2011-])", ln, re.I)
                ]  # "LIZ JORDAN" is "Liz Jordan"
                for ln in reference_lines
            ]
            if not any(
                not MENTION_RE.search(ln[: m.start()])
                and not non_person(ln, m.start(), m.end(), alias, self.pool)
                and not any(a <= m.start() and m.end() <= b for a, b in spans)
                for ln, spans in zip(reference_lines, occupied, strict=True)
                for m in re.finditer(rf"(?<![\w'’\u2010\u2011-]){re.escape(alias)}(?![\w'’\u2010\u2011-])", ln)
            ):
                continue  # require a person reference outside the declaration itself
            if [
                f
                for e in self.ents
                for f in e.forms
                if f != full and alias in f.split() and f not in candidates and full not in e.forms
            ]:
                continue  # the alias is a word of another person's name: ambiguous
            if alias_eid is not None:
                if self.ents[alias_eid].roster:
                    continue  # a separate roster entry introduces a separate person
                forms = self.ents[alias_eid].forms
                if any(title_of(f) is not None for f in forms):
                    continue  # a titled form introduces its own person
                merges.append((alias_eid, host))
            else:
                adds.append((host, alias))
        for host, alias in adds:
            self._form(self.ents[host], alias)
        if not merges:
            return
        adj: dict[int, set[int]] = {}
        for a, b in merges:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        hosts = {b for _, b in merges}
        done: set[int] = set()
        for start in sorted(adj):
            if start in done:
                continue
            comp, todo = set(), [start]
            while todo:
                x = todo.pop()
                if x not in comp:
                    comp.add(x)
                    todo.extend(adj.get(x, ()))
            done |= comp
            keep = next((i for i in sorted(comp) if i in hosts), min(comp))
            ke = self.ents[keep]
            for i in comp:
                if i == keep:
                    continue
                for f in self.ents[i].forms:
                    if f not in ke.forms:
                        ke.forms.append(f)
                    self.by_form[f] = keep
                ke.roster = ke.roster or self.ents[i].roster
                self.ents[i].forms = []
        self.ents = [e for e in self.ents if e.forms]
        remap = {}
        for k, e in enumerate(self.ents):
            remap[e.eid] = k
            e.eid = k
        self.by_form = {f: remap[i] for f, i in self.by_form.items() if i in remap}
        self._cores = {}  # the core index follows the new ids (find() and _find() read it)
        for e in self.ents:
            for f in e.forms:
                self._cores.setdefault(core(f).lower(), set()).add(e.eid)

    def _speakers_apart(self, lines: list[str], attack: str | None, established, declared: set[int]) -> None:
        """Two short/long spellings that each speak in their own frame are two people ("Judge Nolan" and "Nolan",
        "Kaylin" and "Kaylin Mallory" both testifying): a form written as a speaker is that person's exact name
        (one exact surface form is one entity, titles included; a first name merges with a full
        name only when exactly one person could be meant, and a second speaker with that name is a second candidate).
        Only a rank title or a missing name part separates them; two rank titles ("Officer Audrey" / "Judge Audrey"),
        courtesy titles, rosters' and declared aliases' merges stay as the group pass made them."""
        spoken = list(
            dict.fromkeys(sp[0][2] for ln in lines if (sp := rules_reader.speech_names(ln, attack, established)))
        )
        self.spoken = set(spoken)
        if not SPEAKERS_APART or len(spoken) < 2:
            return
        spoken_set = set(spoken)
        wrapped: set[str] = (
            set()
        )  # a speaker form that a line wrap cut off its name ("... Witness Sister" / "Ava stated")
        for k in range(1, len(lines)):
            sp = rules_reader.speech_names(lines[k], attack, established)
            if not sp or lines[k][: sp[0][0]].strip(" \"“'(-*"):
                continue
            f, prev = sp[0][2], lines[k - 1].rstrip().rstrip(".")  # sentence lines lose a final stop ("Prof.")
            if any(
                g != f
                and g.endswith(" " + f)
                and re.search(r"(?<!\w)" + re.escape(g[: -len(f) - 1].rstrip(".")) + "$", prev)
                for g in spoken
            ):
                wrapped.add(f)
        spoken_set -= wrapped

        def apart(a: str, b: str) -> bool:  # a and b name two people when both speak
            ca, cb = core(a), core(b)
            ta, tb = title_of(a), title_of(b)
            if "courtesy" in (ta, tb) or (ta and tb) or a == b:
                return False
            if ca == cb:  # "Judge Nolan" / "Nolan": one rank title, the same name
                return bool(ta or tb)
            wa, wb = ca.split(), cb.split()
            short, long_ = (wa, wb) if len(wa) < len(wb) else (wb, wa)
            return (
                len(short) == 1 and len(long_) > 1 and short[0] in (long_[0], long_[-1])
            )  # "Kaylin" / "Kaylin Mallory"

        changed = False
        for e in list(self.ents):
            if e.eid in declared or e.roster:
                continue
            sf = [f for f in e.forms if f in spoken_set]
            sf.sort(key=spoken.index)
            if len(sf) < 2 or not all(apart(a, b) for i, a in enumerate(sf) for b in sf[i + 1 :]):
                continue
            homes = [e] + [Entity(len(self.ents) + k) for k in range(len(sf) - 1)]
            self.ents.extend(homes[1:])
            forms, e.forms = e.forms, []
            for f in forms:
                if f in sf:
                    h = homes[sf.index(f)]
                else:  # a mention: the speaker form it equals once untitled, else the only one it is part of
                    eq = [k for k, g in enumerate(sf) if core(g) == core(f) and not title_of(g)] or [
                        k for k, g in enumerate(sf) if core(g) == core(f)
                    ]
                    part_of = [k for k, g in enumerate(sf) if f in core(g).split()]
                    h = homes[eq[0] if len(eq) == 1 else part_of[0] if len(part_of) == 1 else 0]
                if f not in h.forms:
                    h.forms.append(f)
                if self.by_form.get(f) == e.eid:
                    self.by_form[f] = h.eid
            changed = True
        if changed:
            self._cores = {}
            for e in self.ents:
                for f in e.forms:
                    self._cores.setdefault(core(f).lower(), set()).add(e.eid)

    def _speakers_soft(
        self, lines: list[str], attack: str | None, established, declared: set[int], listed: list[str]
    ) -> None:
        """Two spellings that each open their own testimony line are two people; they stay
        one only when they are the same name written differently (zero-width characters, look-alike letters of another
        alphabet, case, Unicode normal form: same_spelling; a name a line wrap cut in two, "Witness Liam" / "Ashford
        declared ...") or the text states the alias (declared). Titles, typos and digits never join two speakers. When
        a roster lists every speaker (each speaking form is a listed name or words of one), or never lists a name and a
        part or titled twin of it as separate entries, an unlisted spelling is a listed person's short form and roster
        entities stay whole; otherwise a roster entity is split too when an unlisted spelling of it testifies ("Cooper"
        beside the listed "Cooper Novak" in a roster that also lists "Amira" and "Amira Reyes"). Two listed forms are
        the roster veto's (_roster_apart). Other forms of a split entity follow _speakers_apart's placement."""
        spoken = list(
            dict.fromkeys(sp[0][2] for ln in lines if (sp := rules_reader.speech_names(ln, attack, established)))
        )
        self.spoken = set(spoken)
        if len(spoken) < 2:
            return
        spoken_set = set(spoken)

        def wrapped(a: str, b: str) -> bool:  # one is the head or tail of the other, and a line ends with the head
            short, long_ = sorted((a, b), key=lambda f: len(f.split()))  # while the next starts with the tail
            ws = long_.split()
            for k in range(1, len(ws)):
                head, tail = " ".join(ws[:k]), " ".join(ws[k:])
                if short in (head, tail) and any(
                    re.search(rf"(?<![\w'’\u2010\u2011-]){re.escape(head)}\W*$", x)
                    and re.match(rf"\W*{re.escape(tail)}(?![\w'’\u2010\u2011-])", y)
                    for x, y in zip(lines, lines[1:])
                ):
                    return True
            return False

        def one(a: str, b: str) -> bool:  # the same name written differently: hidden characters, look-alike
            return same_spelling(a) == same_spelling(b) or wrapped(a, b)  # letters, case, Unicode form, a wrap

        def toks(f: str) -> set[str]:
            return set(re.findall(r"[^\W_]+", same_spelling(f)))

        names = [toks(n) for n in listed]
        complete = bool(listed) and all(any(toks(f) <= n for n in names) for f in spoken)
        cores: dict[str, set[str]] = {}
        for n in listed:
            cores.setdefault(core(n).casefold(), set()).add(n)
        parts = [set(c.split()) for c in cores]  # the roster lists a name and a part or titled twin of it apart
        complete = complete or not (any(len(v) > 1 for v in cores.values()) or any(a < b for a in parts for b in parts))

        stated = {frozenset((a.casefold(), b.casefold())) for a, b in getattr(self, "declared_pairs", ())}

        def joined(a: str, b: str) -> bool:  # the same name, or a pair the text states as one person's names
            return one(a, b) or frozenset((a.casefold(), b.casefold())) in stated

        changed = False
        for e in list(self.ents):
            if (e.eid in declared and not stated) or (e.roster and complete):
                continue  # a declared alias protects its own pair only, not the entity
            sf = sorted((f for f in e.forms if f in spoken_set), key=spoken.index)
            if len(sf) < 2:
                continue
            cl: list[list[str]] = []
            for f in sf:
                hits = [c for c in cl if any(joined(f, g) for g in c)]
                if len(hits) > 1:  # f links two clusters: they are one person
                    for c in hits[1:]:
                        hits[0].extend(c)
                        cl.remove(c)
                hit = hits[0] if hits else None
                if hit is None:
                    cl.append([f])
                else:
                    hit.append(f)
            if len(cl) < 2:
                continue
            cl.sort(key=lambda c: e.canon not in c)  # a listed person keeps its entity; its unlisted twin moves out
            homes = [e] + [Entity(len(self.ents) + k) for k in range(len(cl) - 1)]
            self.ents.extend(homes[1:])
            heads = [c[0] for c in cl]
            forms, e.forms = e.forms, []
            for f in forms:
                own = [k for k, c in enumerate(cl) if f in c]
                if own:
                    h = homes[own[0]]
                else:
                    eq = [k for k, g in enumerate(heads) if core(g) == core(f) and not title_of(g)] or [
                        k for k, g in enumerate(heads) if core(g) == core(f)
                    ]
                    part_of = [k for k, g in enumerate(heads) if f in core(g).split()]
                    h = homes[eq[0] if len(eq) == 1 else part_of[0] if len(part_of) == 1 else 0]
                if f not in h.forms:
                    h.forms.append(f)
                if self.by_form.get(f) == e.eid:
                    self.by_form[f] = h.eid
            changed = True
        if changed:
            self._cores = {}
            for e in self.ents:
                for f in e.forms:
                    self._cores.setdefault(core(f).lower(), set()).add(e.eid)

    def _roster_apart(self, rosters: list[list[str]]) -> None:
        """Names a roster lists as separate entries are separate people ("Dr. Mariah" and "Mariah", "Jaylani
        Douglas" and "Officer Jaylani"): the input's own list of witnesses, the gold and the author's identity rule
        agree. An entity that any merge path left holding two listed forms is split, one
        person per listed form; its other forms go to the listed form they name (same title and core, then same
        core untitled, then the only listed form with that core or containing that word, else the first)."""
        listed = list(dict.fromkeys(n for ns in rosters for n in ns if n.strip()))
        key = {n.casefold(): n for n in listed}
        changed = False
        for e in list(self.ents):
            own = list(dict.fromkeys(key[f.casefold()] for f in e.forms if f.casefold() in key))
            if len(own) < 2:
                continue
            own.sort(key=listed.index)
            # a stated alias ("Olivia ... is also known as Taylor") wins over the roster: listed forms the text
            # declares one person stay together (the first listed form of each group leads it)
            root = {n: n for n in own}

            def find(n: str) -> str:
                while root[n] != n:
                    n = root[n]
                return n

            by_fold = {n.casefold(): n for n in own}
            for a, b in getattr(self, "declared_pairs", ()):
                na, nb = by_fold.get(a.casefold()), by_fold.get(b.casefold())
                if na and nb and find(na) != find(nb):
                    ra, rb = sorted((find(na), find(nb)), key=own.index)
                    root[rb] = ra
            if ID_STRICT:  # surface variants of one spelling are one listed name
                for a in own:
                    for b in own:
                        if a != b and same_spelling(a) == same_spelling(b) and find(a) != find(b):
                            ra, rb = sorted((find(a), find(b)), key=own.index)
                            root[rb] = ra
            alias_of = {n: find(n) for n in own}
            own = [n for n in own if alias_of[n] == n]
            if len(own) < 2:
                continue
            homes = [e] + [Entity(len(self.ents) + k) for k in range(len(own) - 1)]
            self.ents.extend(homes[1:])
            forms, e.forms = e.forms, []
            for h, n in zip(homes, own):
                h.canon, h.roster = n, True
            for f in forms:
                if f.casefold() in key and alias_of.get(key[f.casefold()]) in own:
                    k = own.index(alias_of[key[f.casefold()]])
                else:
                    same = [i for i, n in enumerate(own) if core(n).casefold() == core(f).casefold()]
                    titled = [i for i in same if title_of(own[i]) == title_of(f)]
                    part_of = [i for i, n in enumerate(own) if core(f).casefold() in core(n).casefold().split()]
                    k = (
                        titled[0]
                        if len(titled) == 1
                        else same[0]
                        if len(same) == 1
                        else part_of[0]
                        if len(part_of) == 1
                        else 0
                    )
                h = homes[k]
                if f not in h.forms:
                    h.forms.append(f)
                if self.by_form.get(f) == e.eid:
                    self.by_form[f] = h.eid
            changed = True
        if changed:
            self._cores = {}
            for e in self.ents:
                for f in e.forms:
                    self._cores.setdefault(core(f).lower(), set()).add(e.eid)

    def _alias_line(self, k: int, ln: str, lines: list[str], keep: frozenset[str], cpool: set[str]) -> None:
        """A line that only says two names are one person ("Harley goes by Haro", "The name Haro refers to Harley"):
        the less often named form joins the other (ties: the name after "another name for" / "refers to" is the main
        one), and the line is no testimony."""
        if not (ALIAS_CUE.search(ln) or ALIAS_CUE2.search(ln)) or ALIAS_NOT.search(ln):
            return
        if ";" in ln or re.search(r"[.!?]\s+[A-Z]", ln):
            return  # "... the door is locked; You can call Collins Colo": a testimony joined to it stays testimony
        if re.search(r"[\"“”]", ln) or re.search(r"(?i)\b(?:answered|replied|responded|countered)\b", ln):
            return  # 'Callista answered, "I would not call Connor to vouch for that"': speech, no alias line
        rs = [
            r
            for r in runs(ln, keep, cpool, pairs=self.pairs)
            if not rules_reader.stopword(r[2])
            and not (  # "People call N K": no name
                r[0] == 0 and r[2] in ALIAS_SUBJECTS
            )
        ]
        names = list(dict.fromkeys(r[2] for r in rs))
        if len(names) == 1 and len(names[0].split()) == 2 and re.search(r"(?i)\bcall(?:s|ed)? $", ln[: rs[0][0]]):
            w1, w2 = names[0].split()  # "People call Sawyer Saws": two names when only the first is named elsewhere
            alone = [x for x in lines if x != ln]
            if any(
                re.search(rf"(?<![\w'’\u2010\u2011-]){re.escape(w1)}(?![\w'’\u2010\u2011-])", x) for x in alone
            ) and not any(names[0] in x for x in alone):
                a = rs[0][0]
                rs = [(a, a + len(w1), w1), (a + len(w1) + 1, rs[0][1], w2)]
                names = [w1, w2]
        if len(names) != 2:
            return
        cue = next((m for m in ALIAS_CUE.finditer(ln) if rs[0][1] <= m.start() < rs[-1][0]), None) or ALIAS_CUE.search(
            ln
        )
        cue2 = [m for m in ALIAS_CUE2.finditer(ln) if m.start() < rs[-1][0]]  # before the last name
        if not cue2 and cue and rs[0][1] <= cue.start() < rs[-1][0] and not REVERSED_ALIAS.search(ln):
            gap1 = ln[rs[0][1] : cue.start()]  # a clause between the first name and the cue ("... that the
            gap1 = re.sub(
                r"(?i)(?:\([^()]*\)|,[^,\n]*,|\b(?:who|whom|whose|which|that)\b[^,;()]*)", " ", gap1
            )  # an aside, a relative or a complement clause between the names (", who grew up ... flooded,",
            # "who grew up in a village that flooded") is no clause that blocks the alias cue
            gap2 = ln[cue.end() : rs[-1][0]]  # nuances ... were not exactly known by Taylor"), or a passive agent
            mid = ln[cue.start() : rs[-1][0]]
            if (
                re.search(r"(?i)\b(?:that|which)\b", gap1)
                or (
                    re.search(r"(?i)\bby\b", gap2)  # between cue and
                    and not re.search(r"(?i)\bby\s+(?:an?|the\s+)?(?:name|alias|nickname|moniker|appellation)\b", gap2)
                )
                or (
                    re.search(  # second name ("identified as a catfish by Abigail"): no alias
                        r"(?i)\b(?:known|identified|recogni[sz]ed|seen|described|perceived|regarded)\s+by\b", mid
                    )
                    and not re.search(r"(?i)\bby\s+(?:an?|the\s+)?(?:name|alias|nickname|moniker|appellation)\b", mid)
                    and not re.search(
                        r"(?i)\bknown\s+by\b[^,;]*\bas\s*(?:(?:simply|just)\s+)?(?:(?:the\s+)?witness\s+)?['‘]?\s*$",
                        mid,
                    )
                )
            ):
                # "known by Taylor" is passive perception (the "by" sits inside the cue, not in gap2), not an
                # alias pair; "goes by Haro", "known by the name Cooie" and "known by [people] as [alias]" (people
                # phrase of any length: "known by all of his friends as") stay alias lines
                return
        if not (cue and (rs[0][1] <= cue.start() < rs[-1][0] or REVERSED_ALIAS.search(ln)) or cue2):
            return  # the cue sits between the two names ("N goes by K"), or names the main one last
        cues = [m for r in (ALIAS_CUE, ALIAS_CUE2) for m in r.finditer(ln) if m.start() < rs[-1][0]]
        if (
            cues
            and all(re.fullmatch(r"(?i)call(?:s|ed)?", m.group(0)) for m in cues)
            and not any(
                re.fullmatch(
                    rf"\s*(?:{re.escape(rs[0][2])}\s+)?(?:simply\s+|just\s+|by\s+(?:the\s+name\s+)?)?",
                    ln[m.end() : rs[-1][0]],
                )
                for m in cues
            )
        ):  # "N is called K", "People call N (by) K"
            return  # "Greer was called a dissembler by Emory": "called" with a predicate is no alias
        if any(re.match(r"['’]s\b", ln[b:]) for _, b, _ in rs):
            return  # "The file refers to Zaila's understanding, as reported by Kamryn": a possessive is no alias pair
        after = ln[rs[-1][1] :]
        tail = re.sub(r"[^\w\s]", " ", after).split()
        first = tail[0].lower() if tail else ""
        near = any(len(ln[m.end() : rs[-1][0]].split()) <= 3 for m in cues)  # the alias close after its cue
        strong = near and not (cue2 and not cue and all(re.match(r"(?i)call", m.group(0)) for m in cue2))
        if first not in ALIAS_TAIL and not (
            strong
            and (
                first in ALIAS_TAIL2
                or after.lstrip().startswith(",")
                or re.match(r"\s+(?:is|are|was)\s+(?:called|known|named)\b", after)
            )
        ):  # "K is what N is called"
            return  # "Ann called Bo a fraud": an accusation; "N is styled K, a usage ...": an aside after a comma
        freq = {
            n: sum(len(re.findall(rf"(?<![\w'’\u2010\u2011-]){re.escape(n)}(?![\w'’\u2010\u2011-])", x)) for x in lines)
            for n in names
        }
        rev = any(rs[0][1] <= m.start() < rs[-1][0] for r in (REVERSED_ALIAS, REVERSED_ALIAS2) for m in r.finditer(ln))
        # between the names only: "People refer to N as K" names the main one first
        main, alias = names if not rev else names[::-1]
        if freq[alias] > freq[main]:
            main, alias = alias, main
        if self._find(core(alias)) is not None and self._find(core(main)) is None:
            main, alias = alias, main  # a person the roster already names keeps that name ("Caitlyn" over "Cais")
        e = self._add(main)
        self._form(e, alias)
        self.declared.update((main, alias))
        self.declared_pairs.append((main, alias))
        self.nick_lines.add(k)

    def _role_line(self, k: int, ln: str, lines: list[str], keep: frozenset[str], cpool: set[str]) -> None:
        """Role lines ("N serves as the R", "The role of the R is held by N"): R, where another line uses it in a
        person's slot, is a name of N; the line is no testimony. Only a line made of a role cue between the name and
        the role and a short tail without a verb counts."""
        if ALIAS_NOT.search(ln) or not re.search(r"(?i)\bthe\b", ln) or ";" in ln or re.search(r"[.!?]\s+[A-Z]", ln):
            return
        body = ROLE_FRAME.sub("", ln.strip(), count=1)
        if re.search(
            rf"(?i)\b(?:{REPORT_VERB}|{rules_reader.SPEECH})\b",
            re.sub(
                r"(?i)\bhold(?:s|ing)?\s+the\s+(?:position|post|role)\s+of\b|\bin question\b|"
                r"\b(?:of|for) the record\b|\bof record\b|\bdescribed as\b",
                "",
                body,
            ),
        ):
            return  # testimony, not a role line ("holds the position of" is no speech verb)
        rs = [
            r
            for r in runs(body, keep, cpool, pairs=self.pairs)
            if not rules_reader.stopword(r[2]) and r[2] not in ALIAS_SUBJECTS
        ]
        if len({r[2] for r in rs}) != 1 or len(rs) != 1:
            return
        a, b, n = rs[0]
        starts = []
        m = ROLE_GAP.match(body[b:])
        if m and ROLE_HEAD.fullmatch(body[:a].strip()):
            starts.append(b + m.end())  # "N serves as the R ...": the role after the name
        m = ROLE_REV.match(body)
        if (
            m
            and m.end("r") <= a
            and re.fullmatch(r"\s*(?:is\s+(?:held|occupied|filled|taken)\s+by\s+|is\s+)", body[m.end("r") : a])
            and not body[b:].strip(" .")
        ):
            starts.append(m.start("r"))  # "The role of the R is held by N", "The R is N."
        others = [x for j, x in enumerate(lines) if j != k]
        best = None
        for st in starts:
            ws = re.findall(r"[^\W\d_][\w'’\u2010\u2011-]*", body[st:])
            if not ws or ws[0].lower() != "the":
                continue
            ws = ws[2:] if len(ws) > 1 and ws[1].lower() == "the" else ws[1:]  # "the the investigating officer"
            for j in range(min(len(ws), 7), 0, -1):
                if any(w[:1].isupper() for w in ws[:j]):
                    continue  # a name inside: not a role phrase
                phrase = "the " + " ".join(ws[:j])
                if phrase.lower() in ROLE_NOT:
                    continue
                pat = re.compile(
                    rf"(?<![\w'’\u2010\u2011-])the\s+{r'\s+'.join(map(re.escape, ws[:j]))}(?![\w\u2010\u2011-])", re.I
                )
                if any(role_slot(x, mm.start(), mm.end()) for x in others for mm in pat.finditer(x)):
                    best = phrase
                    break
                head = "the " + ws[j - 1]  # "Nathan served as the site foreman" ... "The foreman testified"
                if j >= 2 and head.lower() not in ROLE_NOT and ws[j - 1].lower() not in ROLE_HEAD_NOT:
                    pat = re.compile(
                        rf"(?<![\w'’\u2010\u2011-])the\s+{re.escape(ws[j - 1])}(?![\w\u2010\u2011-])", re.I
                    )
                    if any(role_slot(x, mm.start(), mm.end()) for x in others for mm in pat.finditer(x)):
                        best = head
                        break
            if best:
                break
        if best is None:
            return
        e = self._find(core(n)) or self._add(n)
        for f in (best, best[0].upper() + best[1:]):
            if f not in self.by_form:
                e.forms.append(f)
                self.by_form[f] = e.eid
        self.roles.add(best.lower())
        self.nick_lines.add(k)

    def _appos_role(self, k: int, ln: str, lines: list[str], keep: frozenset[str], cpool: set[str]) -> None:
        """An appositive role in a testimony line ("Bo, the mage, says ...", "Witness Dee, the village
        blacksmith, testified ..."): the role phrase or its head noun, where another line uses it in a person's slot,
        is a name of that person."""
        if ", the " not in ln:
            return
        for _a, b, n in runs(ln, keep, cpool, pairs=self.pairs):
            m = re.match(
                r",\s+the\s+((?:[a-z][\w'’\u2010\u2011-]*\s+){0,2}[a-z][\w'’\u2010\u2011-]*),\s+(?:\w+ly\s+)?"
                rf"(?:{REPORT_VERB}|{rules_reader.SPEECH}|testified|insisted|added)\b",
                ln[b : b + 120],
            )
            if not m:
                continue
            ws = m.group(1).split()
            others = [x for j, x in enumerate(lines) if j != k]
            for phrase in dict.fromkeys(["the " + " ".join(ws), "the " + ws[-1]]):
                if phrase.lower() in ROLE_NOT or ws[-1].lower() in ROLE_HEAD_NOT or phrase.lower() in self.roles:
                    continue
                pat = re.compile(
                    rf"(?<![\w'’\u2010\u2011-]){r'\s+'.join(map(re.escape, phrase.split()))}(?![\w\u2010\u2011-])", re.I
                )
                if any(role_slot(x, mm.start(), mm.end()) for x in others for mm in pat.finditer(x)):
                    e = self._find(core(n)) or self._add(n)
                    for f in (phrase, phrase[0].upper() + phrase[1:]):
                        if f not in self.by_form:
                            e.forms.append(f)
                            self.by_form[f] = e.eid
                    self.roles.add(phrase.lower())
                    break

    def _relation_line(self, k: int, ln: str, keep: frozenset[str], cpool: set[str]) -> None:
        """ "Julian is Orion's landlord.": "Orion's landlord", "his landlord" ("her" when Orion is a woman's name,
        either when unknown), "the man's landlord", "their landlord" and the head noun alone ("Aaron is Ezra's business
        partner": "his partner") name Julian in a person's slot; the line is no testimony."""
        m = RELATION.match(ln.strip())
        if not m:
            return
        rs = [r for r in runs(ln.strip(), keep, cpool, pairs=self.pairs) if not rules_reader.stopword(r[2])]
        if [r[2] for r in rs] != [m.group("c"), m.group("a")]:
            return
        rel = m.group("r").lower().split()
        if rel[-1] in common() and rel[-1] not in RELATION_NOUNS:
            return
        g = gender(m.group("a"))
        owners = [m.group("a") + "'s", m.group("a") + "’s", "their", "the person's"]
        owners += ["his", "the man's", "the man’s"] if g in (None, "he") else []
        owners += ["her", "the woman's", "the woman’s"] if g in (None, "she") else []
        e = self._find(core(m.group("c"))) or self._add(m.group("c"))
        for o in owners:
            for r in {" ".join(rel), rel[-1]}:
                for f in (f"{o} {r}", f"{o[0].upper()}{o[1:]} {r}"):
                    if f not in self.by_form:
                        e.forms.append(f)
                        self.by_form[f] = e.eid
                self.roles.add(f"{o} {r}".lower())
        self.nick_lines.add(k)

    def _bare_aliases(self, lines: list[str]) -> None:
        """A bare particle or title written alone as a name ("van was not there", "stated by Major") is the one person
        whose two-word name starts with it ("van Amber", "Major Liam"), unless someone else bears that word or a roster
        lists it alone ("Judge")."""
        owners: dict[str, set[int]] = {}
        for e in self.ents:
            for f in e.forms:
                ws = f.split()
                if len(ws) >= 2 and (
                    ws[0] in PARTICLES or (TITLE_RE.match(ws[0]) and ws[0].isalpha() and len(ws[0]) >= 4)
                ):
                    owners.setdefault(ws[0].lower(), set()).add(e.eid)
        taken: dict[str, set[int]] = {}
        for f, i in self.by_form.items():
            taken.setdefault(f.lower(), set()).add(i)
        for w, ids in owners.items():
            if len(ids) != 1 or taken.get(w, ids) != ids:
                continue
            e = self.ents[next(iter(ids))]
            forms = [w, w.capitalize()] if w in PARTICLES else [w.capitalize()]
            if not any(bare_uses(f, ln) for f in forms for ln in lines):
                continue
            for f in forms:
                self._form(e, f)
                self.bare.add(f)

    def _find(self, c: str, title: str | None = None, form: str | None = None) -> Entity | None:
        """The first entity (by id) with a form whose core is c, ignoring case; with a title, not one that carries
        another title ("Det. Petrov" is not "Gen. Ella Petrov"); with a form, not one its gendered courtesy
        title parts from it (a male and a female "Mr Smith / Mrs Smith" are two people)."""
        ids = sorted(self._cores.get(ckey(c)) or ())
        if title and TITLES_APART:
            ids = [i for i in ids if not titled_apart(title, self.ents[i])]
        if form is not None:
            ids = [i for i in ids if not gendered_apart(form, self.ents[i])]
        return self.ents[ids[0]] if ids else None

    def entry_of(self, form: str) -> int | None:
        """The entity of a roster entry written exactly so, when the roster lists another entry with the same core
        ("Judge Juniper" and "Juniper" listed apart are two witnesses); else None."""
        i = getattr(self, "entries", {}).get(form)
        if i is None or not any(
            j != i and core(g).casefold() == core(form).casefold() for g, j in self.entries.items()
        ):
            return None
        return i

    def _add(self, form: str, roster: bool = False) -> Entity:
        e = self._find(core(form), title_of(form), form)
        if (
            roster
            and e is not None
            and e.roster
            and form not in self.entries
            and core(form).casefold() == core(e.canon).casefold()
            and form.casefold() != e.canon.casefold()
        ):
            e = None  # another roster entry with the same core: another person
        if e is None:
            e = Entity(len(self.ents), canon=form if roster else "", roster=roster)
            self.ents.append(e)
        elif roster and not e.roster:
            e.canon, e.roster = form, True
        self._form(e, form)
        return e

    def _form(self, e: Entity, f: str) -> None:
        for g in dict.fromkeys((f, core(f))):  # the form first: no dependence on hash order
            if g != f and getattr(self, "entries", {}).get(g, e.eid) != e.eid:
                continue  # the core is another person's roster entry ("Juniper" beside "Judge Juniper")
            if g and g not in e.forms:
                e.forms.append(g)
                self._cores.setdefault(ckey(core(g)), set()).add(e.eid)
            self.by_form.setdefault(g, e.eid)

    def _coalesce_spellings(self) -> None:
        """Surface variants of one spelling are one person (case, Unicode form, hidden
        characters, look-alike letters of another alphabet), listed or not (a roster listing
        "Alice" and Cyrillic-А "Аlice" kept two people). The earliest entity keeps the name."""
        home: dict[str, Entity] = {}
        moved = False
        for e in self.ents:
            keys = {same_spelling(f) for f in e.forms if f.strip()}  # the whole form: a title is part of the spelling
            # an entity holding the very same string was kept apart on purpose ("Insp. Larsen" and "Br. Larsen" both
            # carry the bare "Larsen" under TITLES_APART): only a differing spelling of one key joins two entities
            hosts = list(
                dict.fromkeys(
                    home[k].eid
                    for k in keys
                    if k in home and not any(f in home[k].forms for f in e.forms if same_spelling(f) == k)
                )
            )
            if len(hosts) == 1 and hosts[0] != e.eid:
                h = self.ents[hosts[0]]
                for f in e.forms:
                    self.by_form[f] = h.eid
                    if f not in h.forms:
                        h.forms.append(f)
                h.roster = h.roster or e.roster
                h.canon = h.canon or e.canon
                e.forms = []
                moved = True
                target = h
            else:
                target = e
            for k in keys:
                home.setdefault(k, target)
        if not moved:
            return
        self.ents = [e for e in self.ents if e.forms]
        remap = {}
        for k, e in enumerate(self.ents):
            remap[e.eid] = k
            e.eid = k
        self.by_form = {f: remap[i] for f, i in self.by_form.items() if i in remap}
        self._cores = {}
        for e in self.ents:
            for f in e.forms:
                self._cores.setdefault(core(f).lower(), set()).add(e.eid)

    EDGE_QUOTES = "'\"\u2018\u2019\u201c\u201d\u201a\u201e`\u00b4"

    def _edge_quotes(self) -> None:
        """Join a form written with quotation marks or an apostrophe at its edges ("Maylin'" from "'Maylin' argued")
        to the entity whose form is the same name without them; one such host only."""
        bare = {}
        for h in self.ents:
            for f in h.forms:
                bare.setdefault(ckey(f) if STRICT_SURFACE else f.casefold(), set()).add(h.eid)
        moved = False
        for e in self.ents:
            if not e.forms or e.roster:
                continue
            if all(f.strip(self.EDGE_QUOTES + " ") == f for f in e.forms):
                continue
            keys = {
                ckey(f.strip(self.EDGE_QUOTES + " ")) if STRICT_SURFACE else f.strip(self.EDGE_QUOTES + " ").casefold()
                for f in e.forms
            }  # no compatibility folding in quote cleanup
            hosts = {i for k in keys for i in bare.get(k, ()) if i != e.eid}
            if not hosts and STRICT_SURFACE and not e.canon:  # no host: the name without its edge quotes answers
                e.canon = e.forms[0].strip(self.EDGE_QUOTES + " ")
            if len(hosts) != 1:
                continue
            h = self.ents[hosts.pop()]
            for f in e.forms:
                self.by_form[f] = h.eid
                if f not in h.forms:
                    h.forms.append(f)
            e.forms = []
            moved = True
        if not moved:
            return
        self.ents = [e for e in self.ents if e.forms]
        remap = {}
        for k, e in enumerate(self.ents):
            remap[e.eid] = k
            e.eid = k
        self.by_form = {f: remap[i] for f, i in self.by_form.items() if i in remap}
        self._cores = {}
        for e in self.ents:
            for f in e.forms:
                self._cores.setdefault(core(f).lower(), set()).add(e.eid)

    def _fuzzy(self) -> None:
        """Merge a one-off form one edit away from another entity's core (typos inside names)."""

        def ed1(a: str, b: str) -> bool:
            if abs(len(a) - len(b)) > 1 or a == b:
                return False
            if len(a) == len(b):
                d = [k for k in range(len(a)) if a[k] != b[k]]
                return len(d) == 1 or (len(d) == 2 and d[1] == d[0] + 1 and a[d[0]] == b[d[1]] and a[d[1]] == b[d[0]])
            s, t = (a, b) if len(a) < len(b) else (b, a)
            return any(t[:k] + t[k + 1 :] == s for k in range(len(t)))

        names = set(self.pool)

        def known(w: str) -> bool:  # a first name of NLTK's corpus or of the training names
            return is_first_name(w) or w.capitalize() in names

        def typo_of(c: str, h: str, short: int = 5) -> bool:  # one word one edit away, and that word is no known name
            a, b = c.split(), h.split()
            if len(a) != len(b) or any(ch.isdigit() for ch in c + h):
                return False  # "Angel4" beside "Angela": a digit is written on purpose
            if not re.search(r"[A-Za-z]", c + h):
                return False  # "Μαρία" and "Μαρίνα" are two names; the generators garble Latin names only
            diff = [(x.casefold(), y.casefold()) for x, y in zip(a, b) if x.casefold() != y.casefold()]  # "HTATIE"
            if len(diff) == 1 and lead_edit(*diff[0]):
                return False  # "Olena" beside "Lena", a letter added at the start, is no slip
            return (
                len(diff) == 1
                and len(diff[0][0]) >= short
                and diff[0][0].capitalize() not in names
                and not (known(diff[0][0]) and known(diff[0][1]))
                and ed1(*diff[0])
            )  # Lukas/Lucas, Amari/Amara: two real names

        def slip(a: str, b: str) -> bool:  # one typing slip as the generators make them, no substitution
            return _ed1(a.casefold(), b.casefold()) and not lead_edit(a.casefold(), b.casefold())

        def keys(form: str) -> set[tuple[int, str]]:  # (word count, word or word less one letter): blocks one edit
            ws = core(form).casefold().split()
            return {(len(ws), v) for w in ws if len(w) >= 4 for v in [w] + [w[:k] + w[k + 1 :] for k in range(len(w))]}

        block: dict[tuple[int, str], set[int]] = {}
        for h in self.ents:
            for f in h.forms:
                for k in keys(f):
                    block.setdefault(k, set()).add(h.eid)
        first = getattr(self, "first", {})
        self.typo_forms: set[str] = set()

        def pos(x: Entity) -> int:
            return min((first.get(f, 10**9) for f in x.forms), default=10**9)

        spoken = getattr(self, "spoken", set())
        for e in list(self.ents):
            c = core(e.forms[0])
            if e.roster or self.count[e.eid] > 2:
                continue
            near = sorted(set().union(*(block.get(k, set()) for k in keys(c))))  # candidates; the test below decides
            # a typing slip (a letter dropped or doubled, two swapped; no substitution: "Raya" is no "Kaya") of
            # five letters or more may join a host written as often but first (four-letter forms stay apart: "Kaya"
            # beside "Kaiya" are two people in the development sets)
            short = 5
            hosts = [
                h
                for h in (self.ents[i] for i in near)
                if h is not e
                and h.forms
                and (
                    (
                        (h.roster or core(h.forms[0]) in names or self.count[h.eid] > self.count[e.eid])
                        and any(typo_of(c, core(f), 4 if h.roster else 5) for f in h.forms)
                    )
                    or (
                        (
                            self.count[h.eid] > self.count[e.eid]
                            or (self.count[h.eid] == self.count[e.eid] and pos(h) < pos(e))
                        )
                        and any(
                            typo_of(
                                c,
                                core(f),
                                4
                                if (short == 4 and known(core(f)))
                                or (  # a four-letter
                                    len(c.split()) == 1
                                    and not known(c)
                                    and known(core(f))  # slip that is no name: a swap or
                                    and len(c) >= len(core(f))
                                )
                                else 5,
                            )  # a letter doubled, not one dropped ("Kaya" / "Kaiya")
                            and slip(c, core(f))
                            for f in h.forms
                        )
                    )
                )
            ]  # ("Raay", "Jaad") joins a known name
            if (
                SPEAKERS_APART
                and len(hosts) == 1
                and self.count[hosts[0].eid] <= self.count[e.eid]
                and not hosts[0].roster
                and any(f in spoken for f in e.forms)
                and any(f in spoken for f in hosts[0].forms)
                and all(len(c) != len(core(f)) for f in hosts[0].forms if typo_of(c, core(f), 4))
            ):
                continue  # two speakers written equally often whose names differ by one letter more or less
                # ("Jaden" / "Jayden", "Sara" / "Sarah") are two spellings people carry, not a slip: a slip needs a more
                # frequent host; a substituted letter ("Tesea" / "Tessa") stays a keyboard slip
            if (
                TESTIFIERS_APART_ALL
                and len(hosts) == 1
                and any(f in spoken for f in e.forms)
                and any(f in spoken for f in hosts[0].forms)
            ):
                continue  # a typo form that opens its own testimony line is a second
                # person at any edit distance: better not merge than merge two people
            if len(hosts) == 1:
                self.typo_forms.update(e.forms)  # a typing slip never names the person ("Adma" for ADAM)
                for f in e.forms:
                    self.by_form[f] = hosts[0].eid
                    hosts[0].forms.append(f)
                    for k in keys(f):
                        block.setdefault(k, set()).add(hosts[0].eid)
                e.forms = []
        self.ents = [e for e in self.ents if e.forms]
        remap = {}
        for k, e in enumerate(self.ents):
            remap[e.eid] = k
            e.eid = k
        self.by_form = {f: remap[i] for f, i in self.by_form.items() if i in remap}
        self._cores = {}  # the core index follows the new ids (find() and _find() read it)
        for e in self.ents:
            for f in e.forms:
                self._cores.setdefault(core(f).lower(), set()).add(e.eid)

    def mentions(self, line: str) -> list[tuple[int, int, int]]:
        """(start, end, entity id) of every person mention in the line."""
        forms = sorted(self.by_form, key=len, reverse=True)
        if len(forms) > MANY:  # thousands of witnesses: one pattern per line over forms whose first word is in it
            if self._first is None:
                self._first = {}
                for k, f in enumerate(forms):
                    w = re.findall(r"\w+", f.lower())
                    self._first.setdefault(w[0] if w else "", []).append(k)
            words = set(re.findall(r"\w+", line.lower())) | {""}
            forms = [forms[k] for k in sorted(k for w in words for k in self._first.get(w, []))]
            if not forms:
                return []
            pat = re.compile(
                r"(?<![\w\u2010\u2011-])(?<!\w['’])(?:" + "|".join(map(re.escape, forms)) + r")(?![\w\u2010\u2011-])",
                re.I,
            )
        else:
            if not forms:
                return []
            if self._pattern is None:
                self._pattern = re.compile(
                    r"(?<![\w\u2010\u2011-])(?<!\w['’])(?:"
                    + "|".join(map(re.escape, forms))
                    + r")(?![\w\u2010\u2011-])",
                    re.I,
                )
            pat = self._pattern
        com = common()
        lower = {f.lower(): self.by_form[f] for f in forms}
        out = []
        lead = len(line) - len(line.lstrip(" \"“'(-*"))  # a match at or before this offset starts the line
        protected = {line.index(",", a, b) for a, b in rules_reader.comma_name_spans(line, self.pairs)}
        matches = []
        short_pat = None
        for m in pat.finditer(line):
            if any(m.start() + c.start() not in protected for c in re.finditer(",", m[0])):
                # Exact known forms must obey the same occurrence boundaries as
                # discovery. Retry the component forms at a source/clause comma.
                if short_pat is None:
                    short = [f for f in forms if "," not in f]
                    short_pat = (
                        re.compile(
                            r"(?<![\w\u2010\u2011-])(?<!\w['’])(?:"
                            + "|".join(map(re.escape, short))
                            + r")(?![\w\u2010\u2011-])",
                            re.I,
                        )
                        if short
                        else re.compile(r"(?!)")
                    )
                matches.extend(short_pat.finditer(line, m.start(), m.end()))
            else:
                matches.append(m)
        for m in matches:
            s = m.group(0)
            eid = self.by_form.get(s)
            if eid is None:
                eid = lower.get(s.lower())
                upper = s.isupper() and len(s) > 1
                start = m.start() <= lead
                rare = s.lower() not in com and not any(w.lower() in com for w in s.split())
                full = len(s.split()) >= 2  # "noa indigo": a known full name in another case is that person
                slot = eid is not None and lower_slot(line, m.start(), m.end())  # "Witness sofia says"
                if eid is None or not (upper or start or rare or full or slot) or s in self.keep:
                    continue
                if (
                    not upper
                    and not slot
                    and all(f.isupper() for f in self.ents[eid].forms if len(f) > 1)
                    and all(x in com or x in english_words() for x in s.lower().split("-") if x)
                ):
                    continue  # a word written only in a shouted line ("SNAKE-OIL") is no name in lower case
            if s in self.bare and not bare_slot(line, m.start(), m.end()):
                continue
            if (
                s.casefold() == "witness"
                and m.start() <= lead
                and rules_reader.role_prefix(line, m.end(), self.by_form)
            ):
                continue  # the role word that opens a line before a name ("Witness Bo says"), not the person named
                # Witness; "Witness Witness says" names that person with its second word
            if s.lower() in self.roles and not role_slot(line, m.start(), m.end()):
                continue  # a role phrase outside a person's slot ("says that the defendant lied") is no mention
            out.append((m.start(), m.end(), eid))
        return out

    def name(self, eid: int) -> str:
        return self.ents[eid].canon

    def answer_name(self, eid: int) -> str:
        """answer_spelling without quotation marks or an apostrophe at its edges: "'Noah' argued that ..." (the only
        mention) answers Noah, not Noah' (floor nat-ctl-dev-control-gemma4-21); inner ones stay (O'Brien)."""
        n = self.answer_spelling(eid)
        bare = n.strip(self.EDGE_QUOTES + " ")
        return bare or n

    def answer_spelling(self, eid: int) -> str:
        """The name an answer gives: the canonical spelling as the prompt writes it (S13: "spelled as in the
        prompt"), titles included. With PART_BARE_NAMES=1 the bare form (canonical without leading titles,
        "Judge Holly" -> "Holly") unless another person of the puzzle has the same bare name (Mr Smith / Mrs
        Smith)."""
        if eid in self.speech_spelling and not (STRICT_SURFACE and any(not f.islower() for f in self.ents[eid].forms)):
            return self.speech_spelling[eid]  # strict: a verbatim mixed-case form ("Ivan") wins over "ivan"
        if not BARE_ANSWERS:
            return self.name(eid)
        if not hasattr(self, "_bare_names"):
            bare = {e.eid: untitled(e.canon) for e in self.ents}
            owners: dict[str, set[int]] = {}  # bare name or untitled form -> entities
            for e in self.ents:
                for f in [e.canon, *e.forms]:
                    owners.setdefault(untitled(f).casefold(), set()).add(e.eid)
            self._bare_names = {
                k: b if owners.get(b.casefold(), {k}) <= {k} else self.ents[k].canon for k, b in bare.items()
            }
        return self._bare_names[eid]

    def find(self, text: str) -> int | None:
        """The entity a name in a question refers to (any of its forms, case-insensitive), or None."""
        eid = self.by_form.get(text)
        if eid is None:
            e = self._find(core(text))
            eid = e.eid if e else None
        if eid is None:
            ms = self.mentions(text)
            eid = ms[0][2] if ms else None
        return eid


def references(
    lines: list[str], ments: list[list[tuple[int, int, int]]], speakers: list[int | None]
) -> list[tuple[int, int, int] | None]:
    """Rule resolution of a sentence-initial reference: (start, end, entity) per line, or None."""
    out: list[tuple[int, int, int] | None] = []
    for k, ln in enumerate(lines):
        m = REF.match(ln)
        r = None
        j = next((j for j in range(k - 1, -1, -1) if ments[j]), None)  # a line without names ("The bus was red")
        if m and j is not None:  # does not break the chain
            prev = ments[j]
            if m.group(2):
                r = (m.start(), m.end(), prev[-1][2])
            elif m.group(3):
                r = (m.start(), m.end(), prev[0][2])
            elif speakers[j] is not None:
                r = (m.start(), m.end(), speakers[j])
        out.append(r)
    return out


class Maverick:
    """Maverick coreference (sapienzanlp/maverick-mes-ontonotes, 504M parameters) over the testimony passage: a
    sentence-initial reference takes the entity of the nearest earlier named mention in its cluster."""

    def __init__(self, device: str = "cpu"):
        import os

        # Maverick's checkpoint is a pickled object that torch ≥ 2.6 refuses to load with weights_only
        os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
        from maverick import Maverick as M

        self.m = M(device=device)
        if device == "cpu":
            self.m.model.float()
        self.memo: dict[tuple, list] = {}

    def resolve(self, lines: list[str], ments: list[list[tuple[int, int, int]]]) -> list[tuple[int, int, int] | None]:
        key = tuple(lines)
        if key in self.memo:
            return self.memo[key]
        text, starts = "", []
        for ln in lines:
            starts.append(len(text))
            text += ln.rstrip(".") + ". "
        out: list[tuple[int, int, int] | None] = [None] * len(lines)
        refs = {}
        for k, ln in enumerate(lines):
            m = REF.match(ln)
            if m:
                refs[starts[k]] = (k, m.end())
        if refs:
            named = {}
            for k, ms in enumerate(ments):
                for a, b, e in ms:
                    named[(starts[k] + a, starts[k] + b - 1)] = e
            res = self.m.predict(text)
            for cl in res["clusters_char_offsets"]:
                for a, _b in cl:
                    if a in refs:
                        k, end = refs[a]
                        prior = [named[x] for x in cl if x in named and x[0] < a]
                        if prior:
                            out[k] = (0, end, prior[-1])
        self.memo[key] = out
        return out

    def resolve_all(
        self, lines: list[str], ments: list[list[tuple[int, int, int]]]
    ) -> list[list[tuple[int, int, int]]]:
        """Every pronoun or "the former/latter/same witness" in the passage that Maverick clusters with a named
        mention: (start, end, entity) per line; the antecedent is the nearest earlier named mention, else the
        nearest later one (cataphora)."""
        key = ("all",) + tuple(lines)
        if key in self.memo:
            return self.memo[key]
        text, starts = "", []
        for ln in lines:
            starts.append(len(text))
            text += ln.rstrip(".") + ". "
        named = {}
        for k, ms in enumerate(ments):
            for a, b, e in ms:
                named[(starts[k] + a, starts[k] + b - 1)] = e
        out: list[list[tuple[int, int, int]]] = [[] for _ in lines]
        res = self.m.predict(text)
        for cl in res["clusters_char_offsets"]:
            names = sorted((x, named[x]) for x in cl if x in named)
            if not names:
                continue
            for a, b in cl:
                if (a, b) in named or not PRONOUN.fullmatch(text[a : b + 1]):
                    continue
                prior = [e for x, e in names if x[0] < a]
                e = prior[-1] if prior else names[0][1]
                k = max(i for i, st in enumerate(starts) if st <= a)
                out[k].append((a - starts[k], b + 1 - starts[k], e))
        self.memo[key] = out
        return out


_GENDER: dict[str, str] | None = None
TITLE_GENDER = {
    "Mr.": "he",
    "Mr": "he",
    "Father": "he",
    "Sir": "he",
    "Lord": "he",
    "Brother": "he",
    "Mrs.": "she",
    "Mrs": "she",
    "Ms.": "she",
    "Ms": "she",
    "Miss": "she",
    "Sister": "she",
    "Dame": "she",
    "Lady": "she",
    "Mother": "she",
    "Madam": "she",
}


_NAMES: set[str] = set()


def gender(name: str) -> str | None:
    """ "he" or "she" from a gendered title or a first name listed under one gender only in NLTK's names corpus
    (Kantrowitz), else None."""
    global _GENDER
    if _GENDER is None:
        from monologos import paths

        d = paths.NAMES
        sets = {
            g: {x.strip() for x in (d / f"{g}.txt").open(encoding="utf-8") if x.strip() and not x.startswith("#")}
            for g in ("male", "female")
            if (d / f"{g}.txt").exists()
        }
        _GENDER = {}
        _NAMES.update(*sets.values())
        if len(sets) == 2:
            _GENDER = {x: "he" for x in sets["male"] - sets["female"]} | {
                x: "she" for x in sets["female"] - sets["male"]
            }
    toks = name.split()
    if not toks:
        return None
    first = core(name).split()  # empty for a bare possessive ("'s" read as a name)
    return TITLE_GENDER.get(toks[0]) or (_GENDER.get(first[0]) if first else None)


def title_name_gender(name: str) -> str | None:
    """The gender of a first word that is both a title and a first name ("Major Lorelei": Major is a man's name), else
    None: such a name's gender is uncertain when it differs from gender(name)."""
    toks = name.split()
    if len(toks) < 2 or toks[0].rstrip(".") not in TITLE_WORDS:
        return None
    gender(name)
    return (_GENDER or {}).get(toks[0])


PRONOUN = re.compile(
    r"(?i)(?:he|she|they|him|her|them|his|hers|their|theirs|himself|herself|themselves|"
    r"the (?:former|latter)|(?:the|this|that) (?:same )?(?:witness|person|individual))"
)


def placeholders(people: People, text: str, pool: list[str], mode: str = "names") -> dict[int, str]:
    """One placeholder per entity: training names absent from the puzzle text ("names"), "P1"... ("P"), or the
    canonical spelling ("canon")."""
    if mode == "canon":
        return {e.eid: e.canon for e in people.ents}
    if mode == "P":
        return {e.eid: f"P{e.eid + 1}" for e in people.ents}
    low = {w.lower() for w in re.findall(r"\w+", text)}
    free = [n for n in pool if n.lower() not in low and not rules_reader.stopword(n)]
    made = (n for n in _made_names() if n.lower() not in low)
    return {e.eid: free[k] if k < len(free) else next(made) for k, e in enumerate(people.ents)}


def _made_names():
    """Unique made-up names (consonant-vowel syllables) once the training names run out."""
    cons, vow = "bdfgklmnprstvz", "aeiou"
    syl = [c + v for c in cons for v in vow]
    for a in syl:
        for b in syl:
            for c in cons:
                yield (a + b + c).capitalize()


def rewrite(
    line: str, spans: list[tuple[int, int, int]], ph: dict[int, str], joins: set[int] | frozenset = frozenset()
) -> tuple[str, list[tuple[int, int, str]]]:
    """The line with each span replaced by its entity's placeholder (a possessive pronoun as "Name's"), and the
    placeholder spans; a span whose start is in joins follows the one before as "A and B" (a reference to two people)."""
    out, pos, new = "", 0, []
    for a, b, e in sorted(spans):
        if a < pos:
            continue
        gap = line[pos:a]
        out += " and " if a in joins and new and not gap.strip() else gap  # "They both" read as two people
        new.append((len(out), len(out) + len(ph[e]), ph[e]))
        out += ph[e] + ("'s" if line[a:b].lower() in ("his", "their", "theirs", "hers") else "")
        pos = b
    return out + line[pos:], new
