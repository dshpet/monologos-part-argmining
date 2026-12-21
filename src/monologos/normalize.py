"""normalize: surface noise out of a prompt before pipeline parses it, meaning kept.

Each step changes only what it targets, so a prompt without such noise comes back unchanged (`fold(p) == p`):
  1. line separators (CRLF, CR, LINE/PARAGRAPH SEPARATOR, NEL, VT, FF) become "\\n";
  2. fullwidth ASCII forms and Latin ligatures take their NFKC form;
  3. invisible characters go: format controls (zero-width, joiners, word joiner, BOM, soft hyphen, bidi marks,
     embeddings and isolates, invisible operators, Tag characters), variation selectors, the combining grapheme
     joiner and the combining overlays and underlines (strikethrough keeps its text: a mark removes no testimony);
  4. Unicode spaces become " ";
  5. hyphens and dashes fold to "-", "\u2013" and "\u2014";
  6. quotation marks of every style become \u201c \u201d and \u2018 \u2019 by their role in the line (opening or closing);
  7. editorial and literary marks go where they carry no words: line-start runs (pilcrow, section numbers,
     manicules, hedera, diple, asteriskos, antisigma, paragraphos, two-dot punctuation, obelos signs, bullets,
     bracketed item numbers), section-division lines (asterism, coronis, hedera, dinkus), footnote references,
     line-end ellipses, interrobangs and percontation points, cruces, Harklean obelus/metobelus, Leiden brackets;
     a ditto mark (swung dash, \u3003) at a line start repeats the previous line's speaker frame;
  8. words broken by a hyphen at a line end or before a lost line end are joined when the joined word is a
     word or a name of the puzzle;
  9. statements run together are split before a new "Witness X <verb>" frame; glued words ("saysthat",
     "Amayahsays") are split at a known name or speech verb;
 10. lines in abnormal case (UPPER, lower without capitals, Title Case of every word, sponge case) are recased:
     lower case, then names capitalised; single abnormal tokens in normal lines likewise. Names are answered in
     their normal form (format noise).
`fold_line` is the context-free part (steps 1\u20137 on one line) for texts read outside a whole prompt.
"""

from __future__ import annotations

import re
import unicodedata

from monologos import people

NEWLINES = re.compile("\r\n|[\r\u2028\u2029\u0085\x0b\x0c]")
OVERLAYS = {chr(c) for c in (0x0332, 0x0333, 0x0334, 0x0335, 0x0336, 0x0337, 0x0338, 0x20D2, 0x20D3, 0x20E5, 0x20E6)}


def _invisible(ch: str) -> bool:
    o = ord(ch)
    return (
        unicodedata.category(ch) == "Cf"
        or 0xFE00 <= o <= 0xFE0F
        or 0xE0100 <= o <= 0xE01EF
        or o == 0x034F
        or ch in OVERLAYS
        or o == 0x180E
    )


_NFKC = re.compile("[\uff01-\uff60\ufb00-\ufb06]")
_NFKC_PUNCT = re.compile("[\uff01-\uff20\uff3b-\uff40\uff5b-\uff60]")  # STRICT_SURFACE: letters and ligatures stay
HYPHENS = str.maketrans(
    {
        "\u2010": "-",
        "\u2011": "-",
        "\ufe63": "-",
        "\u2212": "-",
        "\u2e3a": "\u2014",
        "\u2e3b": "\u2014",
        "\u2015": "\u2014",
        "\ufe58": "\u2014",
        "\u2012": "\u2013",
        "\ufe31": "\u2014",
        "\ufe32": "\u2013",
    }
)
DQ = set("\u201c\u201d\u201e\u201f\u00ab\u00bb\u300c\u300d\u301d\u301e\u301f\u275d\u275e\u2e42")
SQ = set("\u201a\u201b\u2039\u203a\u275b\u275c\u300e\u300f")
OPEN_BEFORE = set(" \t([{\u2014\u2013-:/") | DQ | SQ | {"\u2018", '"', "'"}

# line-start marks: their meaning (paragraph, section, attention, noteworthy line, repeated or misplaced line, change
# of speaker, spurious or doubtful line) removes no testimony; ASCII marks only within a run with another mark
LEAD_MARKS = (
    "\u00b6\u204b\u261e\u261b\u261a\u261c\u261d\u261f\u2767\u2619\u2766\u2e16\u203b\u03fd\u03ff\u037d"
    "\u205c\u205b\u2e0f\u2e10\u2e11\u205a\u2e0e\u2022\u25e6\u25aa\u00b7\u2023\u2219\u2043\u00f7\u2e13"
    "\u2a2a\u2020\u2021\u2014\u2013\u2053\u2058\u2059\u2e19"
)
ASCII_LEAD = "-*>"
BRACKET_NUM = re.compile(
    r"[(\[{\u27e8\u3008\u300a\u3010\u3014\u2985\u27e6\uff3b\u2045\u2e22\uff08\u00ab\u2039]"
    r"\s*\d{1,4}\s*[)\]}\u27e9\u3009\u300b\u3011\u3015\u2986\u27e7\uff3d\u2046\u2e23\uff09"
    r"\u00bb\u203a]\s*"
)
SECTION_NUM = re.compile(r"\u00a7{1,2}\s*\d{1,4}\s*[.:)]?\s*|\u00a7\s+")
SECTION_LINE = re.compile(r"^[\s\u2042\u2766\u2767\u2619\u2e0e\u2e10\u2e19\u203b*\u2051\u2e4b]+$")
TRAIL_MARKS = re.compile(
    r"(?:\s*(?:\u2026|\u22ef|\u1801|\u2025|\u2024{2,3}|\.\s\.\s\.|[*\u2020\u2021\u2e4b\u2051"
    r"\u00b9\u00b2\u00b3\u2074-\u2079\u2070\u203d\u2e2e]))+$"
)
NAME_NOTE = re.compile(r"(?<=\w)[\u2020\u2021\u2e4b\u2051\u00b9\u00b2\u00b3](?=[\s.,;:!?)\u201d\u2019]|$)")
INLINE_DROP = re.compile("[\u2020\u070b\u070c\u27e6\u27e7\u27e8\u27e9\u2e18]")
DITTO = re.compile(r"^[\u2053\u3003]\s*")
SPEECH = people.rules_reader.SPEECH if hasattr(people, "rules_reader") else r"says|said|stated"
FRAME_END = re.compile(rf"^(?P<frame>.*?\b(?:{SPEECH}|averred|avers|recalled|recalls))\s+that\b", re.I)
EXOTIC = re.compile(r"[^\x00-\x7f]")


def _quotes(line: str) -> str:
    if not any(c in DQ or c in SQ for c in line):
        return line
    if all(c not in SQ for c in line) and _balanced_curly(line):
        return line
    line = re.sub(r"\u00ab\s+([^\u00ab\u00bb]*?)\s+\u00bb", "\u00ab\\1\u00bb", line)  # French spacing inside
    line = re.sub(r"\u2039\s+([^\u2039\u203a]*?)\s+\u203a", "\u2039\\1\u203a", line)
    out = []
    for k, c in enumerate(line):
        if c in DQ or c in SQ:
            before = line[k - 1] if k else " "
            after = line[k + 1] if k + 1 < len(line) else " "
            opening = (before in OPEN_BEFORE or k == 0) and not after.isspace()
            if c in DQ:
                out.append("\u201c" if opening else "\u201d")
            else:
                out.append("\u2018" if opening else "\u2019")
        else:
            out.append(c)
    return "".join(out)


def _balanced_curly(line: str) -> bool:
    """Only \u201c and \u201d occur, alternating from an opening mark."""
    depth = 0
    for c in line:
        if c in DQ and c not in "\u201c\u201d":
            return False
        if c == "\u201c":
            if depth:
                return False
            depth = 1
        elif c == "\u201d":
            if not depth:
                return False
            depth = 0
    return depth == 0


def _lead(line: str) -> str:
    """Strip a run of line-start marks; ASCII marks ("-", "*", ">", "(1)") go only in a run with another mark."""
    k = len(line) - len(line.lstrip())
    exotic = False
    while k < len(line):
        rest = line[k:]
        b = BRACKET_NUM.match(rest)
        s = SECTION_NUM.match(rest)
        if rest[0] == " ":
            k += 1
        elif rest[0] in LEAD_MARKS and (len(rest) == 1 or rest[1] in " \u2014-"):
            k += 1
            exotic = True
        elif b:
            k += b.end()
            exotic = exotic or bool(EXOTIC.search(b.group()))
        elif s:
            k += s.end()
            exotic = True
        elif rest[0] in ASCII_LEAD and rest[1:2] == " ":
            k += 1
        elif re.match(r"\d{1,4}[.)]\s", rest):
            k += re.match(r"\d{1,4}[.)]\s", rest).end()
        else:
            break
    return line[k:] if exotic else line


_FW_LETTER = re.compile("[\uff21-\uff3a\uff41-\uff5a]")
_FW_ASCII = {c: c - 0xFEE0 for c in range(0xFF01, 0xFF5F)}
_SENT_START = re.compile(r"(?:^|[.!?:;\"“‘'(\[\n]|^\W+)\s*$")


def fold_fullwidth_words(s: str) -> str:
    """STRICT_SURFACE: a word written in full-width letters is read in ASCII when it is a sentence word
    (an English word that is no first name, outside a person's frame): lower case anywhere ("ｓａｙｓ", "ｔｈａｔ"),
    capitalised only at a sentence start ("Ｗｉｔｎｅｓｓ"). A name stays as written ("Ｄａｎ", "Witness Ｂａｋｅｒ says"),
    and so does every case variant of a word kept as a name."""
    ctx = s.translate(_FW_ASCII)
    words = [m for m in re.finditer(r"[^\W\d_]+", s) if _FW_LETTER.search(m.group())]
    fold, kept = {}, set()
    for m in words:
        a, b = m.span()
        f = ctx[a:b]
        lw = f.lower()
        word = (lw in people.common() or people.dict_word(lw)) and not people.is_first_name(f.capitalize())
        name = people.framed_name(f, ctx[max(0, a - 30) : a], ctx[b : b + 40])
        if (
            word
            and not name
            and (f.islower() or (f[:1].isupper() and f[1:].islower() and _SENT_START.search(ctx[max(0, a - 6) : a])))
        ):
            fold[a] = f
        else:
            kept.add(lw)
    if not fold:
        return s
    out, k = [], 0
    for m in words:
        a, b = m.span()
        if a in fold and fold[a].lower() not in kept:
            out += [s[k:a], fold[a]]
            k = b
    return "".join(out) + s[k:]


def fold_line(s: str) -> str:
    """Steps 1\u20137 on one line (no ditto, no names): characters and marks only."""
    if not EXOTIC.search(s) and not NEWLINES.search(s):
        return s
    s = NEWLINES.sub("\n", s)
    s = (_NFKC_PUNCT if people.STRICT_SURFACE else _NFKC).sub(lambda m: unicodedata.normalize("NFKC", m.group()), s)
    if people.STRICT_SURFACE and _FW_LETTER.search(s):
        s = fold_fullwidth_words(s)
    s = "".join(c for c in s if not _invisible(c))
    s = "".join(" " if unicodedata.category(c) == "Zs" else c for c in s)
    if people.STRICT_SURFACE:  # a hyphen inside a word stays as written ("Anne\u2010Marie" is not "Anne-Marie")
        s = re.sub(
            r"[^\w\u2010\u2011]+|[\u2010\u2011](?!\w)|(?<!\w)[\u2010\u2011]", lambda m: m.group().translate(HYPHENS), s
        )
    else:
        s = s.translate(HYPHENS)
    out = []
    for ln in s.split("\n"):
        if not EXOTIC.search(ln):
            out.append(ln)
            continue
        ln = _quotes(ln)
        if SECTION_LINE.match(ln) and EXOTIC.search(ln):
            out.append("")
            continue
        ln = _lead(ln)
        ln = (
            TRAIL_MARKS.sub("", ln)
            if EXOTIC.search(TRAIL_MARKS.search(ln).group() if TRAIL_MARKS.search(ln) else "")
            else ln
        )
        ln = NAME_NOTE.sub("", ln)
        ln = INLINE_DROP.sub("", ln)
        if "\u00bf" in ln:  # Spanish question marks: the testimony stays (README: marks remove none)
            ln = re.sub(r"\u00bf([^?]*)\?", r"\1", ln).replace("\u00bf", "")
        out.append(ln)
    return "\n".join(out)


# ---------------------------------------------------------------- context: names, joins, case


def known_names(text: str) -> set[str]:
    """Names the puzzle writes in a speaker or target position, in normal case. A name in a speaker frame
    ("Witness Beckham says") counts even when it is also a frequent word; elsewhere a frequent word counts only
    as a first name. A name broken by a hyphen inside ("Len-non") also counts joined."""
    names, sure = set(), set()
    sp = rf"(?:{SPEECH}|averred|recalled|told|asked)"
    nm = r"([A-Z][a-z][\w'\u2019-]*)"
    for m in re.finditer(rf"\b[Ww]itness(?:es)?\s+{nm}(\s+(?:[A-Z][\w'\u2019-]*\s+)?{sp}\b)?", text):
        (sure if m.group(2) else names).add(m.group(1))
    for m in re.finditer(rf"(?m)^\W*{nm}\s+{sp}\b", text):
        names.add(m.group(1))
    for m in re.finditer(rf"\b[Aa]ccording\s+to\s+{nm}\s*,", text):
        sure.add(m.group(1))
    for m in re.finditer(rf"\b(?:[Ii]t\s+was\s+{nm}\s+who|,\s+added\s+{nm}\b)", text):
        sure.add(m.group(1) or m.group(2))
    for m in re.finditer(rf"\b(?:{STRONG_SPEECH})\s+that\s+{nm}\s+(?:is|was|has|lied|lies)\b", text):
        sure.add(m.group(1))
    for m in re.finditer(r"\bthat\s+([A-Z][a-z][\w'\u2019-]*)\s+(?:is|was|has|lied|lies)\b", text):
        names.add(m.group(1))
    for m in re.finditer(r"(?:testify|witnesses are|people are)\s*:\s*([^\n.]+)", text, re.I):
        names.update(x for x in re.findall(r"\b[A-Z][a-z][\w'\u2019-]*", m.group(1)))
    out = sure | {n for n in names if n.lower() not in people.common() or people.is_first_name(n)}
    return out | {re.sub(r"-(?=[a-z])", "", n) for n in out if re.search(r"[a-z]-[a-z]", n)}


_JOIN = re.compile(r"(?:\b|(?<=[a-z])(?=[A-Z]))([A-Za-z][a-z]*)-(?:\n|[ ]\n?|(?=[a-z]))([a-z]+)(?![a-z])")


def _dehyphen(text: str, names: set[str]) -> str:
    """A word broken by a hyphen at a line end ("truth-\\nful"), or whose line end was lost ("truth- ful",
    "Witn-ess"), is joined when the joined word is a name of the puzzle or a word; a compound of two words stays
    hyphenated ("follow-up", "follow-\\nup")."""
    low = {n.lower(): n for n in names}
    whole = set(re.findall(r"(?<![\w-])[A-Za-z]+(?![\w-])", text))
    whole |= {x.lower() for x in whole}

    def join(m: re.Match) -> str:
        a, b = m.group(1), m.group(2)
        w = a + b
        if w.lower() in low:
            return low[w.lower()] if w[0].isupper() else w
        if w in whole or w.lower() in whole and w[1:].islower():
            return w  # the puzzle writes the word whole elsewhere ("Wit- ness", "decei-tful")
        gap = m.group(0)[len(a) + 1 : len(m.group(0)) - len(b)]
        parts = _isword(a) and _isword(b)
        if not gap:  # "Witn-ess", "decei-tful": the puzzle writes the word whole elsewhere; "flim-flam" stays
            return w if w in whole else m.group(0)
        if a[:1].isupper() and len(a) >= 2 and not parts:
            return w  # "Ast-\\nrid": a capitalised name broken at a line end (a hyphenated name capitalises both)
        word = w.lower() in people.words() or w.lower() in people.common() or people.dict_word(w.lower())
        return w if word and ("\n" in gap or not parts) else m.group(0)  # "kit-\\nchen": a line-end break

    return _JOIN.sub(join, text)


def _isword(x: str) -> bool:
    x = x.lower()
    return len(x) >= 2 and (x in people.common() or x in people.words())


GLUE_SUFFIX = (
    "says",
    "said",
    "stated",
    "states",
    "claims",
    "claimed",
    "insisted",
    "declared",
    "testified",
    "that",
    "is",
    "was",
)
_SPEECH_WORDS = set(re.findall(r"[a-z]+", SPEECH)) | {"averred", "recalled"}


_COPULA_SUF = ("is", "was")
_SPEECH_OPENER = re.compile(r"""\s+that\b|\s*:|\s*["\u201c\u2018']""")
_COPULA_OPENER = re.compile(
    r"\s+(?!(?:is|isn't|was|wasn't|are|were|has|had|have|lies|lied|says|said|stated|that|and|"
    r"or|who|whom)\b)[a-z][a-z'-]*\b"
)  # a predicate word ("deceitful", "not", "a"), not a verb


def _unglue(text: str, names: set[str]) -> str:
    """Split a glued word ("Amayahsays that", "saysthat", "Tessais lying") only when the split reading is the only
    grammatical one: the token is followed by what its verb needs (a "that" clause, a colon or a quotation for a
    speech verb; in a "that" clause, a predicate word that is not another verb for "is"/"was"), and no occurrence of the same token anywhere in the
    prompt reads as a whole name ("Witness Ealasaid says", "that Glynis is", "Barris lies"). A known-name prefix or a
    "Witness" slot alone never splits (Ealasaid, Glynis, Barris)."""
    low = {n.lower(): n for n in names}
    whole: dict[str, bool] = {}

    def candidate(lw: str, after: str, pre_ctx: str):
        for suf in GLUE_SUFFIX:
            if not (lw.endswith(suf) and len(lw) > len(suf) + 1):
                continue
            lp = lw[: -len(suf)]
            if suf == "that":
                if lp in _SPEECH_WORDS:  # "saysthat": a verb and its complementiser, never a name
                    return suf
                continue
            if suf in _COPULA_SUF:
                if lp in low and len(lp) >= 3 and _COPULA_OPENER.match(after) and re.search(r"\bthat\s+$", pre_ctx):
                    return suf
                continue
            if len(lp) >= 3 and _SPEECH_OPENER.match(after) and (lp in low or re.search(r"\b[Ww]itness\s+$", pre_ctx)):
                return suf
        return None

    def every_split(lw: str) -> bool:  # a token that reads whole anywhere stays whole everywhere
        if lw not in whole:
            ok = True
            for m in re.finditer(rf"(?i)(?<![A-Za-z]){re.escape(lw)}(?![A-Za-z])", text):
                if candidate(lw, text[m.end() : m.end() + 40], text[max(0, m.start() - 9) : m.start()]) is None:
                    ok = False
                    break
            whole[lw] = ok
        return whole[lw]

    def split(m: re.Match) -> str:
        w = m.group(0)
        lw = w.lower()
        if lw in people.common() or lw in people.words() or len(w) < 6:
            return w
        suf = candidate(lw, m.string[m.end() : m.end() + 40], m.string[max(0, m.start() - 9) : m.start()])
        if suf is None or not every_split(lw):
            return w
        return f"{w[: -len(suf)]} {w[-len(suf) :]}"

    return re.sub(r"[A-Za-z]{6,}", split, text)


NEW_FRAME = re.compile(
    rf"(?<=[a-z.!?,;])(?P<sep>[.!?]?(?:,\s*(?:and\s+)?|;\s*|\s+|))(?=Witness\s+[A-Z][\w'\u2019-]*"
    rf"(?:\s+[A-Z][\w'\u2019-]*)?\s+(?:{SPEECH})\b)"
)
NO_SPLIT_BEFORE = re.compile(
    r"(?i)\b(?:the|a|an|that|to|by|of|from|with|and|or|another|each|every|said|says|stated|"
    r"told|than|whom)\W*$"
)


def _split_runs(text: str) -> str:
    out = []
    for ln in text.split("\n"):
        if not re.search(r"(?:[a-z][.!?]?|[a-z],(?:\s+and)?)\s*Witness\s+[A-Z]", ln) or (
            ln.count("Witness") < 2 and not re.search(r"[a-z.!?]Witness\b", ln)
        ):
            out.append(ln)
            continue
        parts, last = [], 0
        for m in NEW_FRAME.finditer(ln):
            left = ln[last : m.start()]
            sep = m.group("sep")
            if (
                re.fullmatch(r"[.!?;]\s*", sep)
                and sep.strip() == ";"
                or re.fullmatch(r"[.!?]\s+", sep)
                or (sep.strip() == "" and sep and left[-1:] in ".!?;")
            ):
                continue  # a sentence end with its space: the parser's own sentence split reads it
            tail = re.split(r"[.!?;]\s+", left)[-1]
            if m.start() == 0 or not re.search(rf"\b(?:{SPEECH})\b", tail) or NO_SPLIT_BEFORE.search(left):
                continue
            if left.count("\u201c") > left.count("\u201d") or left.count('"') % 2:
                continue  # inside a quotation
            parts.append(left + (m.group("sep").strip()[:1] if m.group("sep").strip()[:1] in ".!?" else ""))
            last = m.end()
        parts.append(ln[last:])
        out.extend(p.rstrip(" ,;") if k < len(parts) - 1 else p for k, p in enumerate(parts))
    return "\n".join(out)


_TOKEN = re.compile(r"[^\W\d_][\w'\u2019-]*")
NAME_POS = re.compile(r"(?i)(?:\bwitness(?:es)?\s+|\bthat\s+|\bto\s+|^\W*|,\s*|\band\s+)$")


def _case_kind(ln: str) -> str | None:
    letters = [c for c in ln if c.isalpha()]
    words = [w for w in _TOKEN.findall(ln) if len(w) >= 2]
    if len(letters) < 8 or len(words) < 3:
        return None
    up = sum(c.isupper() for c in letters) / len(letters)
    if up > 0.9:
        return "upper"
    odd = [w for w in words if sponge_word(w)]
    if len(odd) >= max(3, len(words) // 2):
        return "sponge"
    if (
        all(w[0].isupper() for w in words)
        and len(words) >= 4
        and any(w.lower() in ("that", "is", "says", "the", "are", "a", "not", "of") for w in words)
    ):
        return "title"
    if up == 0 and re.match(rf"\W*(?:witness\s+\S+(?:\s+\S+)?\s+(?:{SPEECH})\b|[^\W\d_]+\s+(?:{SPEECH})\s+that\b)", ln):
        return "lower"  # a statement frame written without capitals, not a wrapped line's lower-case half
    return None


def _recase_line(ln: str, names: dict, kind: str = "") -> str:
    lo = ln.lower()
    out, last = [], 0
    for m in _TOKEN.finditer(lo):
        w = m.group()
        out.append(lo[last : m.start()])
        last = m.end()
        before = lo[: m.start()]
        if w in names and (w not in people.common() or NAME_POS.search(before)):
            out.append(names[w])
        elif (
            kind in ("upper", "sponge")
            and len(w) >= 2
            and not (w in people.common() or w in people.words() or people.dict_word(w))
        ):
            out.append(w[:1].upper() + w[1:])  # "LIEUTENANT K\u00c9\u00d1NA": an unknown word in capitals may be a name
        else:
            out.append(w)
    out.append(lo[last:])
    s = "".join(out)
    return re.sub(r"^(\W*)([a-z])", lambda m: m.group(1) + m.group(2).upper(), s)


def _case(text: str) -> str:
    lines = text.split("\n")
    kinds = [_case_kind(ln) for ln in lines]
    normal = "\n".join(ln for ln, k in zip(lines, kinds) if k is None)
    names = {n.lower(): n for n in known_names(normal)}
    lowered = any(k == "lower" for k in kinds)
    abnormal = "\n".join(ln for ln, k in zip(lines, kinds) if k or lowered and not re.search("[A-Z]", ln))
    if abnormal:  # names from the positions of the abnormal lines themselves
        keep = _SPEECH_WORDS | FRAME_WORDS | NOT_NAMES | {"who", "added", "according", "under", "oath", "in", "court"}
        rec = re.sub(
            r"[^\W\d_]+", lambda m: m.group() if m.group() in keep else m.group().capitalize(), abnormal.lower()
        )
        for n in known_names(rec):
            names.setdefault(n.lower(), n)
    names = {k: v for k, v in names.items() if k not in ("witness", "the", "a", "an", "that", "is", "not", "and")}
    out = []
    for ln, k in zip(lines, kinds):
        if k == "upper" or people.upper_line(ln):
            out.append(ln)  # a line in capitals: the reader reads capitals itself (soften_caps, upper_line)
            continue
        if k:
            out.append(_case_tokens(_recase_line(ln, names, k), names))  # then names in their slots
            continue
        out.append(_case_tokens(ln, names))
    if any(k == "lower" for k in kinds):  # a name read in one slot is a name in every line without capitals
        sure = {n.lower(): n for n in known_names("\n".join(out))} | names
        sure = {k: v for k, v in sure.items() if k not in NOT_NAMES | FRAME_WORDS | _SPEECH_WORDS and len(k) >= 3}
        if sure:
            rx = re.compile(
                r"(?<![\w'\u2019-])(" + "|".join(map(re.escape, sorted(sure, key=len, reverse=True))) + r")(?![\w-])"
            )
            out = [
                rx.sub(lambda m: sure[m.group(1)], ln) if k == "lower" or not re.search("[A-Z]", src) else ln
                for ln, src, k in zip(out, lines, kinds)
            ]
            first = re.compile(
                r"(?m)(?:^|(?<=[,:]\s)|(?<=\band\s)|(?<=\bthat\s))([a-z]{3,})(?=\s+(?:"
                + "|".join(map(re.escape, sure.values()))
                + r")\b)"
            )
            out = [
                first.sub(
                    lambda m: (
                        m.group(1).capitalize()
                        if m.group(1) not in NOT_NAMES | FRAME_WORDS | _SPEECH_WORDS
                        and not people.rules_reader.stopword(m.group(1).capitalize())
                        else m.group(1)
                    ),
                    ln,
                )
                if k == "lower" or not re.search("[A-Z]", src)
                else ln
                for ln, src, k in zip(out, lines, kinds)
            ]
    return "\n".join(out)


STRONG_SPEECH = (
    r"says|said|stated|states|claims|claimed|testified|testifies|insisted|insists|declared|declares|"
    r"asserted|asserts|maintained|maintains|averred|avers|reported|reports|noted|notes|recalled"
)
NOT_NAMES = {
    "it",
    "he",
    "she",
    "they",
    "we",
    "i",
    "you",
    "this",
    "that",
    "there",
    "what",
    "which",
    "who",
    "whoever",
    "everyone",
    "everybody",
    "someone",
    "somebody",
    "nobody",
    "noone",
    "anyone",
    "anybody",
    "each",
    "every",
    "none",
    "all",
    "both",
    "either",
    "neither",
    "one",
    "the",
    "a",
    "an",
    "his",
    "her",
    "their",
    "its",
    "my",
    "your",
    "our",
    "is",
    "was",
    "not",
    "no",
    "witness",
    "also",
    "too",
    "then",
    "now",
    "later",
    "again",
    "further",
    "still",
    "once",
    "twice",
    "herself",
    "himself",
    "themselves",
    "itself",
    "never",
    "always",
    "defendant",
    "suspect",
    "accused",
    "court",
    "jury",
}
FRAME_WORDS = {"witness", "witnesses", "that", "is", "are", "was", "were", "not", "according", "to"}


def sponge_word(w: str) -> bool:
    """Alternating case inside a word ("sAbOtEuR", "tHaT"); "McGarcia", "DeShawn", "LaToya" are names."""
    letters = [c for c in w if c.isalpha()]
    if len(letters) < 3 or w.islower() or w.isupper() or w.istitle():
        return False
    if re.match(r"(?:Mc|Mac|O['\u2019]|D['\u2019]|De|Di|Da|Du|La|Le|Van|Von|St)[A-Z][a-z]+$", w):
        return False  # "McAmelia", "DeShawn", "O'Neil": a name's own capitals
    switches = sum(a.isupper() != b.isupper() for a, b in zip(letters, letters[1:]))
    return (
        letters[0].islower()
        or switches >= 4
        or switches == 3
        and (w.lower() in people.common() or people.dict_word(w.lower()))
    )  # "ThAt"; "McGarcia" is a name


_TITLE_SPEECH = "|".join(sorted(w.capitalize() for w in _SPEECH_WORDS))


def _case_tokens(ln: str, names: dict) -> str:
    """Abnormal tokens in a normal line: an UPPER or sponge word, a lower-case name in a name position."""
    if not re.search(
        r"[A-Z]{2}|[a-z][A-Z]|(?:^|\b[Ww]itness\s+|\bthat\s+)[a-z]|[a-z,]\s+(?:That|"
        + _TITLE_SPEECH
        + r")\b|\b[Aa]ccording\s+to\s+[a-z]",
        ln,
    ):
        return ln

    def fix(m: re.Match) -> str:
        w = m.group()
        lw = w.lower()
        st = m.start()
        before = ln[:st] if st <= 120 else "x " + ln[st - 120 : st]  # a window: "x" keeps "^\\W*$" false
        after = ln[m.end() : m.end() + 120]
        upper = len(w) >= 3 and w.isupper()
        sponge = sponge_word(w) and lw not in names
        frame = lw not in NOT_NAMES and (
            re.search(r"\b[Ww]itness\s+$", before)
            and re.match(rf"\s+(?:{STRONG_SPEECH})\b", after, re.I)
            or re.search(rf"\b(?:{STRONG_SPEECH})\s+that\s+$", before, re.I)
            and re.match(r"\s+(?:is|was|has|had|lied|lies)\b", after, re.I)
            or re.search(r"(?i)\baccording\s+to\s+$", before)
            and re.match(r"\s*,", after)
            or re.search(r"(?i)\baccording\s+to\s+[^\W\d_]+\s*,\s*$", before)
            and re.match(r"\s+(?:is|was|has|had|lied|lies)\b", after, re.I)
            or re.match(r"^\W*$", before)
            and re.match(rf"\s+(?:{STRONG_SPEECH})\s+that\b", after, re.I)
        )
        if (upper or sponge) and frame and w not in people.ACRONYMS:
            return names.get(lw, w.capitalize())  # "Witness KAYLANI says": a name in a speaker's or target's slot
        if (
            upper
            and not sponge
            and len(w) < 5
            and not re.search(r"\b[A-Z]{2,}\W+$", before)
            and not re.match(r"\W+[A-Z]{2,}\b", after)
            and lw not in names
            and lw not in _SPEECH_WORDS
        ):
            return w  # an acronym ("DNA", "CCTV") in a normal line stays
        if upper or sponge:
            if lw in names:
                return names[lw]
            if sponge and (lw in people.common() or people.dict_word(lw)) or lw in _SPEECH_WORDS or lw in FRAME_WORDS:
                return lw.capitalize() if re.match(r"^\W*$", before) else lw
            return w.capitalize() if sponge else w  # an UPPER emphasis word ("DRUNK", "NETWORK") stays
        if w.islower() and lw in names and NAME_POS.search(before) and lw not in people.common():
            return names[lw]
        if w.islower() and frame and not lw.endswith("ly"):
            return names.get(lw, w.capitalize())  # "Witness nova says", "says that ruby is": a person's name
        if (
            w.istitle()
            and lw in (_SPEECH_WORDS | {"that"})
            and re.search(r"[a-z,]\s+$", before)
            and not re.search(r"[.!?:]\s*$", before)
        ):
            return lw  # "Mira Recalled That Ines": a frame word in title case inside a sentence
        if (
            w == "witness"
            and re.match(r"^\W*$", before)
            and re.match(rf"\s+[^\W\d_][\w'\u2019-]*(?:\s+[^\W\d_][\w'\u2019-]*)?\s+(?:{SPEECH})\b", after, re.I)
        ):
            return "Witness"
        return w

    return _TOKEN.sub(fix, ln)


def _rule_phrase(text: str) -> str:
    """The rule's attack phrase written in other cases: every form takes the lower-case form."""
    m = re.search(r"testimony\s+that\s+they\s+are\s+(.+?)\.\s", text, re.I)
    if not m:
        return text
    ph = " ".join(m.group(1).split())
    if not re.fullmatch(r"[\w' -]+", ph) or len(ph) < 3:
        return text
    pat = re.compile(r"(?<!\w)" + r"[ \t]+".join(re.escape(w) for w in ph.split()) + r"(?!\w)", re.I)
    forms = {x.group() for x in pat.finditer(text)}
    lower = sorted(f for f in forms if f == f.lower())
    if len(forms) <= 1:
        return text
    target = lower[0] if lower else ph.lower()

    def sub(x: re.Match) -> str:
        f = x.group()
        if " " not in f.strip() and f.istitle():
            return f  # "Witness Mendacious": a one-word capitalised form may be a name
        return target

    return "\n".join(ln if people.upper_line(ln) or ln.isupper() else pat.sub(sub, ln) for ln in text.split("\n"))


def _ditto(lines: list[str]) -> list[str]:
    """A ditto mark (\u2053 swung dash, \u3003 ditto mark) in a speaker's place repeats the frame of the line above
    ("Witness Amari stated"); a list marker or "Statement N:" before it stays."""
    out: list[str] = []
    pre_rx = r"^[\s\u00a0\u200b\u2060\ufeff]*(?:[-*>\u2022]\s+|\d{1,4}[.)]\s+|statement\s*\d+\s*:\s*)*"
    for ln in lines:
        pre = re.match(pre_rx, ln, re.I).group()
        m = DITTO.match(ln[len(pre) :])
        if m:
            prev = next((p for p in reversed(out) if p.strip()), "")
            f = FRAME_END.match(re.sub(pre_rx, "", prev, flags=re.I))
            if f:
                ln = pre + f.group("frame") + " " + ln[len(pre) + m.end() :]
        out.append(ln)
    return out


WRAP_END = re.compile(
    r"(?i)\b(?:the|a|an|that|who|to|by|of|from|with|and|or|is|are|was|were|not|in|on|at|for|as|into|"
    r"about)$"
)


def _unwrap(text: str, odd_breaks: bool = False) -> str:
    """Lines wrapped inside a sentence are joined: the next line starts in lower case after a line without a
    closing mark, or the line ends on a word that cannot end a sentence ("that", "says", "the")."""
    head, sep, body = text.partition("\n\n")  # the rule paragraph: the reader joins its own wrapped lines
    if not sep:
        head, body = "", text
    out: list[str] = []
    joins = 0
    for ln in body.split("\n"):
        prev = out[-1] if out else ""
        frame = re.match(
            rf"(?i)\W*(?:witness\s+)?[^\W\d_][\w'\u2019-]*(?:\s+(?!who\b)[^\W\d_][\w'\u2019-]*)?\s+(?:{SPEECH})\s+that\b",
            ln,
        )
        if re.match(r"(?i)\s*(?:statement\s*\d+\s*:|\(?\d{1,4}[.):]\s|[-*\u2022>]\s)", ln):
            out.append(ln)  # a numbered or bulleted item: the reader reads items and their wraps itself
            continue
        first = re.split(r"(?<=[.!?])\s", ln, maxsplit=1)[0]  # the wrapped sentence's tail; what follows is its own
        if (
            prev.strip()
            and ln.strip()
            and not re.search(r"[.!?:;\"\u201d\u2019)\]]\s*$", prev)
            and not frame
            and (
                re.match(r"[a-z]", ln)
                and (
                    not re.search(rf"(?i)\b(?:{SPEECH})\b|\baccording\s+to\b|[:\"\u201c\u2018']", first)
                    or re.match(r"(?:was|is|were|are)\s+[A-Z]", ln)
                )  # "It\nwas X who said"
                or WRAP_END.search(prev.rstrip())
                and re.match(r"[A-Za-z]", ln)
            )
            or (prev.strip() and re.search(r"(?:^\W*|[.!?]\s+)Witness\s*$", prev) and re.match(r"[A-Z]", ln))
            or (
                re.search(r"\b(?:Dr|Prof|Mr|Mrs|Ms|Mx|St|Sr|Jr|Fr|Rev|Capt|Sgt|Lt|Col|Gen|Gov|Sen|Rep|Hon)\.$", prev)
                and re.match(r"[A-Z][a-z]", ln)
            )
            or (  # "Dr.\nNolan": a title before its name
                re.search(r"(?:^|[.!?]\s+)\W*[A-Z][^.!?,\n]{1,60},\s*$", prev) and re.match(r"[A-Za-z]", ln)
            )
            or (
                prev.strip()
                and re.search(
                    r"(?:^|[.!?]\s+)\W*(?:[A-Z][^.!?,\n]{1,40},\s+)?[A-Z][\w'\u2019-]*(?:\s+[A-Z][\w'\u2019.-]*){0,2}\s*$",
                    prev,
                )
                and re.match(rf"(?:{SPEECH})\s+that\b", ln)
            )
            or (  # "Sage\nasserted that": a speaker before the verb
                prev.strip()
                and re.match(r"[A-Za-z]", ln)
                and not frame
                and (
                    re.search(rf"\b(?:{SPEECH})\s+that(?:\s+[A-Z][\w'\u2019.-]*){{1,2}}\s*$", prev)  # "that Sister"
                    or re.search(r"(?:^|[.!?]\s+)\W*Witness(?:\s+[A-Z][\w'\u2019.-]*){1,2}\s*$", prev)
                    and re.match(rf"(?:[A-Z][\w'\u2019.-]*\s+)?(?:{SPEECH})\b", ln)
                )
            )
        ):
            out[-1] = prev.rstrip() + " " + ln.lstrip()
            joins += 1
        else:
            out.append(ln)
    lines = sum(1 for ln in body.split("\n") if ln.strip())
    if not odd_breaks and joins < max(2, 0.2 * lines):
        return text  # a stray break in ordinary text: the reader reads it as written
    # Wrapped text: a line without a closing mark continues on the next, unless that line opens a new item or a
    # new witness frame ("Witness X says") after a line that could end a statement.
    done: list[str] = []
    for ln in out:
        prev = done[-1] if done else ""
        if (
            prev.strip()
            and ln.strip()
            and not re.search(r"[.!?:;\"\u201d\u2019)\]]\s*$", prev)
            and not re.match(r"(?i)\s*(?:statement\s*\d+\s*:|\(?\d{1,4}[.):]\s|[-*\u2022>]\s)", ln)
            and not re.search(r"\?\s*$|^\s*(?:Final question|Question|End your answer|E\.g\.)", ln)
            and (
                WRAP_END.search(prev.rstrip())
                or not re.match(rf"\W*Witness\s+[A-Z][\w'\u2019.-]*(?:\s+[A-Z][\w'\u2019.-]*)?\s+(?:{SPEECH})\b", ln)
            )
        ):
            done[-1] = prev.rstrip() + " " + ln.lstrip()
        else:
            done.append(ln)
    return head + sep + "\n".join(done)


def fold(prompt: str) -> str:
    """The prompt with surface noise removed (steps 1\u201310); unchanged when it has none."""
    if re.search("[\u2053\u3003]", prompt):  # before the line marks go: the ditto mark repeats the frame above
        prompt = "\n".join(_ditto(NEWLINES.sub("\n", prompt).split("\n")))
    s = fold_line(prompt)
    names = known_names(s)
    if re.search(r"-\n|[A-Za-z]- [a-z]|[a-z]-[a-z]", s):
        s = _dehyphen(s, names)
    if (
        re.search(
            r"[^.!?:;\s]\n[a-z]|Witness\n|\b(?:in|on|at|of|to|by|for|the|a|an)\n|\b(?:that|Witness)(?:\s+[A-Z][\w'\u2019.-]*){1,2}\n",
            s,
        )
        or WRAP_END.search(s.split("\n")[0])
        or re.search(rf"(?i)\b(?:that|the|says|{SPEECH})\n", s)
    ):
        s = _unwrap(s, bool(NEWLINES.search(prompt)))
    if re.search(r"[a-z](?:says|said|stated|that|is|was)\b", s):
        s = _unglue(s, names | known_names(s))
    s = re.sub(
        r"(?<=[a-z])(?=[Ww]itness\s+[A-Z][\w'\u2019-]*\s+(?:" + STRONG_SPEECH + r")\b)", lambda m: " ", s
    )  # "charlatanWitness Tessa says", "Charlatanwitness Tessa says": a lost space
    s = re.sub(r"(?m)(?<=[a-z])witness(?=\s+[A-Z][\w'\u2019-]*\s+(?:" + STRONG_SPEECH + r")\s+that\b)", "Witness", s)
    if re.search(r"[a-z]Witness\b|Witness.*Witness", s):
        s = _split_runs(s)
    s = _unglue(s, names | known_names(s))
    if re.search(r"(?m)^\W*\*\s", s):  # footnote markers ("a phony*") where the puzzle has "* note" lines
        s = re.sub(r"(?m)(?<=[^\W\d_])\*(?=[.!?]?\s*$)", "", s)
    if len({t for t in _TOKEN.findall(s) if sponge_word(t)}) >= 2:  # alternating case is noise, never a writer's choice
        s = _case(s)
    s = _rule_phrase(s)
    return s
