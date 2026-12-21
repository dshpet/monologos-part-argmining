"""Templates whose {A} slot is not the grammatical speaker of the statement about {B} ("The witness stated that {B} had
attempted to pull the wool over {A}'s eyes", "... whenever {A} is under scrutiny"): gold names {A} the speaker, while
no reader can find {A} saying anything. A dependency parse (spaCy en_core_web_sm, slots filled with Maria and Tom)
accepts {A} as the speaker when it is

    subject       the subject of the main verb, or of a clause that hangs on it only by coordination, a complement
                  or parataxis ("Maria said that ...", "'...,' Maria said")
    speech        the subject of a speech or attitude verb anywhere ("As Maria stated, ...", "What Maria said was
                  ...", "a point Maria confirmed", "The court heard Maria state that ...")
    agent         the agent of the main passive verb ("It was stated by Maria that ...")
    source        "according to Maria", "Maria's view / testimony / account ...", "the view of Maria", "In Maria's
                  eyes", "Maria: ...", "It was Maria who ...", "..., claimed witness Maria"

and flags every other template. A flagged template is a candidate: an unbiased speaker question (who makes the
statement about Tom) to open-weight judges decides the drop (runs/gen4-r5/speaker/). The parse is a filter with false
alarms; the judges are the decision.

    uv run python spec/speaker_slot.py VERDICTS.jsonl --out CANDIDATES.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from functools import cache

FILL = {"{A}": "Maria", "{B}": "Tom", "{D}": "Rick", "{C}": "the car was red", "{P}": "a liar", "{L}": "Tom and Rick"}
SPEECH = set("""say state testify claim assert argue maintain insist declare note observe remark explain add tell swear
affirm allege contend report mention indicate suggest concede admit acknowledge confirm recount attest aver opine put
describe characterize characterise call write recall point emphasize emphasise stress believe think feel conclude
depose counter retort reply respond answer submit charge accuse deny doubt question vouch convey comment understand
consider regard judge find relate announce proclaim express voice quote continue clarify elaborate inform warn assure
certify vow protest object dispute challenge criticize criticise praise defend support back corroborate contradict
refute reject dismiss discredit impeach label brand dub term deem view see hold know recognise recognize reckon
suspect speak talk testify concur agree disagree insinuate imply hint lament complain caution stipulate posit
propose recollect remember characterize describe portray paint depict present cast frame acknowledge certify""".split())
SPEECH_N = set("""view views opinion testimony statement statements account accounts words assessment claim claims belief
position contention evidence assertion allegation allegations accusation remarks remark estimation judgment judgement
understanding recollection version perspective impression report answer response reply argument submission
declaration deposition affidavit observation observations conclusion suspicion doubts doubt telling
evaluation description characterization characterisation portrayal analysis reading take stance verdict charge
charges complaint objection criticism praise endorsement vouching defence defense support rebuttal retort insistence
conviction sense recounting narrative story affirmation confirmation admission concession denial denials questioning
estimate book""".split())
UPSTREAM = {"ROOT", "conj", "ccomp", "parataxis"}
SOURCE = [re.compile(x, re.I) for x in (
    r"\baccording to (?:the [\w-]+ of |the |)(?:\w+\s+){0,2}\{A\}",
    r"\{A\}['’]s\s+(?:own\s+)?(?:\w+\s+)?(?:" + "|".join(sorted(SPEECH_N)) + r")\b",
    r"\b(?:" + "|".join(sorted(SPEECH_N)) + r")\s+(?:\w+\s+)?(?:of|from|by)\s+(?:the\s+)?(?:witness\s+)?\{A\}(?!['’])",
    r"^\W*(?:witness\s+)?\{A\}\s*:",
    r"\bit (?:was|is) (?:witness\s+)?\{A\}(?![\w'’])",
    r"\b(?:in|to)\s+(?:witness\s+)?\{A\}['’]s\s+(?:\w+\s+)?(?:eyes|mind|view|opinion|words|estimation|judgment|judgement)\b",
)]


def fill(t: str) -> str:
    for k, v in FILL.items():
        t = t.replace(k, v)
    return t


@cache
def nlp():
    import spacy

    return spacy.load("en_core_web_sm", disable=["ner"])


def upstream(v) -> bool:
    while v.dep_ != "ROOT":
        if v.dep_ not in UPSTREAM:
            return False
        v = v.head
    return True


def role(tok) -> str | None:
    """Why the token (Maria) is the speaker, or None."""
    t = tok
    while t.dep_ in ("compound", "appos", "flat", "npadvmod") and t.head is not t and t.head.pos_ in ("PROPN", "NOUN") \
            and t.head.lower_ in ("witness", "maria"):
        t = t.head
    if t.dep_ == "compound" and t.head.lower_ == "witness":
        t = t.head
    h = t.head
    if t.dep_ in ("nsubj", "nsubjpass") and upstream(h):
        return "subject"
    if t.dep_ in ("nsubj", "nsubjpass", "compound") and h.pos_ in ("VERB", "AUX") and h.lemma_.lower() in SPEECH:
        return "speech"
    if t.dep_ == "pobj" and h.lower_ == "by" and h.dep_ == "agent" and (upstream(h.head) or
                                                                       h.head.lemma_.lower() in SPEECH):
        return "agent"
    if t.dep_ in ("dobj", "npadvmod", "attr", "appos", "nsubj") and h.dep_ == "ROOT" and h.lemma_.lower() in SPEECH \
            and not any(c.dep_ == "nsubj" and c is not t for c in h.children):
        return "inverted"  # '"...," claimed witness Maria'
    if t.dep_ == "attr" and upstream(h) and any(c.dep_ == "relcl" for c in t.children):
        return "cleft"
    for c in t.children:  # "Maria, who stated that ..."
        if c.dep_ == "relcl" and c.lemma_.lower() in SPEECH and any(x.lower_ in ("who", "whom") for x in c.children):
            return "relative"
    if t.dep_ == "poss" and h.lower_ in SPEECH_N:
        return "source"
    return None


def speaker_role(t: str) -> str | None:
    """Why {A} is the speaker of template t, or None (a candidate for the drop list)."""
    if any(rx.search(t) for rx in SOURCE):
        return "source"
    d = nlp()(fill(t))
    for tok in d:
        if tok.text == "Maria":
            r = role(tok)
            if r:
                return r
    return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("verdicts", help="panel verdict file (spec/panel_verdicts.py); its kept label templates are read")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    texts = sorted({r["text"] for r in map(json.loads, open(a.verdicts)) if r.get("kind") == "label"
                    and r["status"] == "keep"})
    docs = nlp().pipe([fill(t) for t in texts], batch_size=512)
    c: Counter = Counter()
    with open(a.out, "w") as f:
        for t, d in zip(texts, docs, strict=True):
            r = "source" if any(rx.search(t) for rx in SOURCE) else next(
                (x for x in (role(tok) for tok in d if tok.text == "Maria") if x), None)
            c[r] += 1
            if r is None:
                f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    print(json.dumps({"templates": len(texts), **{str(k): v for k, v in c.most_common()}}))


if __name__ == "__main__":
    main()
