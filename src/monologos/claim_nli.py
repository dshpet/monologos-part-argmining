"""Claim-paraphrase fallback for the binary subtask: when no line commits its speaker
to the claim word for word (rules_reader.commits_to), an entailment model reads the candidate lines (non-attack testimony
without the claim's own words: a line with them was read by the rules, and a denial, question or hearsay of the claim
is its deliberate non-commitment) and the line most likely to state the claim names the claimer, if its probability
reaches THRESHOLD.

The judge asks whether the line entails "<speaker> says that <claim>." Reported speech, questions, conditionals and
denials do not entail it; paraphrases do. Measured on a claim challenge set (transfer paraphrases 88/127 at 0.5,
neutral distractors 247/247 rejected) and on every development set (the fallback fires on 8 of 32,592 puzzles).
"""

from __future__ import annotations

import os
import re

DEFAULT_MODEL = "sileod/deberta-v3-large-tasksource-nli"
DEFAULT_REVISION = "212de447184bda8fb9415a2e5697846864ddf304"  # the revision the submitted runs loaded
MODEL = os.environ.get("PART_CLAIM_NLI", DEFAULT_MODEL)
THRESHOLD = 0.8
MAX_CHARS = 300  # a longer "line" is a parse failure (a whole roster or several statements), not one testimony
BLOB = re.compile(r"[^\W\d_]{26,}")  # a run-on name ("Quincyleonardojosie..."): the layout was not split
# a line with a disjunction, condition or question asserts no single statement; entailment models still score
# "C or D" high (0.67-0.93 on the challenge controls)
# hedged forms ("the will probably is authentic") commit to less than the claim (docs/claim-commitment.md, K6); in the
# development sets they are the generator's near misses, accepted by the entailment model at 0.95-0.99
HEDGE = re.compile(
    r"\b(?:or|either|neither|nor|unless|whether|if|probably|apparently|possibly|perhaps|maybe|likely|"
    r"allegedly|supposedly|seemingly|might|(?:may|could) (?:have|be))\b",
    re.I,
)
MAX_CANDS = 24


class Judge:
    """Entailment of "<speaker> says that <claim>." by a testimony line; the model loads on first use."""

    def __init__(self, model: str = MODEL, device: str = "cpu", threshold: float = THRESHOLD):
        self.model, self.device, self.threshold = model, device, threshold
        self._net = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        rev = DEFAULT_REVISION if self.model == DEFAULT_MODEL else None  # another model loads its latest revision
        self.tok = AutoTokenizer.from_pretrained(self.model, revision=rev)
        self._net = AutoModelForSequenceClassification.from_pretrained(self.model, revision=rev).to(self.device).eval()
        ent = [i for i, x in self._net.config.id2label.items() if str(x).lower().startswith("entail")]
        if not ent:
            raise ValueError(f"claim NLI model {self.model!r} has no entailment label: {self._net.config.id2label}")
        self.ent = ent[0]

    def entail(self, pairs: list[tuple[str, str]]) -> list[float]:
        """P(entailment) for (premise, hypothesis) pairs. The first call loads the model with driver.answer's per-puzzle
        SIGALRM timer paused, so a slow load never times a puzzle out (and is never interrupted and retried)."""
        if self._net is None:
            import signal

            left = signal.getitimer(signal.ITIMER_REAL)[0]
            if left:
                signal.setitimer(signal.ITIMER_REAL, 0)
            try:
                self._load()
            finally:
                if left:
                    signal.setitimer(signal.ITIMER_REAL, left)
        return self._score(pairs)

    def _score(self, pairs: list[tuple[str, str]]) -> list[float]:
        torch = self.torch
        out: list[float] = []
        for n in range(0, len(pairs), 32):
            chunk = pairs[n : n + 32]
            with torch.no_grad():
                enc = self.tok(
                    [a for a, _ in chunk],
                    [b for _, b in chunk],
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=256,
                ).to(self.device)
                out += torch.softmax(self._net(**enc).logits.float(), -1)[:, self.ent].tolist()
        return out

    def pick(self, claim: str, cands: list[tuple[str, str]]) -> tuple[int, float] | None:
        """cands: (line, speaker name). The index of the line that states the claim and its probability, or None."""
        ok = [k for k, (line, spk) in enumerate(cands) if usable(line, spk)]
        if not ok or not claim.strip():
            return None
        ok = sorted(ok, key=lambda k: -overlap(claim, cands[k][0]))[:MAX_CANDS]
        claim = claim.strip().rstrip(".?!")
        ps = self.entail([(cands[k][0], f"{cands[k][1]} says that {claim}.") for k in ok])
        best = max(range(len(ok)), key=lambda i: ps[i])
        return (ok[best], ps[best]) if ps[best] >= self.threshold else None


def usable(line: str, speaker: str) -> bool:
    return 0 < len(line) <= MAX_CHARS and not BLOB.search(line) and not BLOB.search(speaker) and not HEDGE.search(line)


STOP = frozenset(
    "a an the that this these those is was were are be been of to in on at by for with from as and or "
    "but it its he she they his her their".split()
)


def overlap(claim: str, line: str) -> int:
    """Content words the line shares with the claim (a crude stem: the first five letters); ranks candidates only."""

    def stems(s: str) -> set[str]:
        return {w[:5] for w in re.findall(r"[a-z']+", s.lower()) if w not in STOP and len(w) > 2}

    return len(stems(claim) & stems(line))


JUDGE: Judge | None = None  # set by driver.main (--claim-nli); None leaves claimers to the verbatim rule alone


def configure(model: str | None, device: str = "cpu", threshold: float = THRESHOLD) -> None:
    global JUDGE
    JUDGE = Judge(model, device, threshold) if model and model != "off" else None
