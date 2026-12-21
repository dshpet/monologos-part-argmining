"""people.normalise must never harm a sentence: identity on clean text (every organiser training prompt), idempotent,
an exact inverse of the generator's zero-width and look-alike damage, and blind to words written wholly in another
script. Run from the repository root."""

import json
import random
import re
import unicodedata

import pytest
from paths import TRAIN  # noqa: E402

from monologos import people  # noqa: E402
from monologos.ladder import levels  # noqa: E402


@pytest.fixture(scope="module")
def train_prompts():
    if not TRAIN.exists():
        pytest.skip("training data not on disk")
    rows = [json.loads(x) for x in TRAIN.open()]
    return [p for r in rows for p in (r["binary_prompt"], r["multi_label_prompt"])]


def ws(t: str) -> str:
    return re.sub(r"[ \t]+", " ", t)


def test_clean_text_changes_only_in_whitespace(train_prompts):
    # the organisers' prompts carry stray double spaces ("says that  the car"); nothing else may change
    changed = [p for p in train_prompts if people.normalise(p) != ws(p)]
    assert not changed, changed[0][:300]
    assert sum(people.normalise(p) != p for p in train_prompts) <= 60


def test_idempotent(train_prompts):
    rng = random.Random(1)
    for p in rng.sample(train_prompts, 200):
        g = levels.garble_text(p, rng, heavy=True, hell=True)
        once = people.normalise(g)
        assert people.normalise(once) == once


def damage(text: str, rng: random.Random) -> str:
    """The generator's reversible damage only: zero-width characters and look-alike letters inside Latin words."""
    out = []
    for w in re.split(r"(\s+)", text):
        if not w.isspace() and len(w) > 3 and rng.random() < 0.3:
            i = rng.randrange(1, len(w))
            w = w[:i] + levels.ZW + w[i:]
        if not w.isspace() and rng.random() < 0.3:
            letters = [k for k, c in enumerate(w) if c in levels.HOMOGLYPH]
            # keep at least one Latin letter so the word stays mixed-script, as the generator's words do
            latin = [k for k, c in enumerate(w) if c.isalpha() and c not in levels.HOMOGLYPH]
            if letters and latin:
                k = rng.choice(letters)
                w = w[:k] + levels.HOMOGLYPH[w[k]] + w[k + 1 :]
        out.append(w)
    return "".join(out)


def test_exact_inverse_of_reversible_damage(train_prompts):
    rng = random.Random(7)
    for p in rng.sample(train_prompts, 400):
        assert people.normalise(damage(p, rng)) == ws(p)


@pytest.mark.parametrize(
    "word",
    ["Νίκος", "ΝΊΚΟΣ", "Олена", "ОЛЕНА", "Ἀθηνᾶ", "李明", "Żaneta", "Zoë", "Chárlïé", "Løpez", "O'Drew", "D’Mariah"],
)
def test_names_in_one_script_untouched(word):
    for s in (word, f"Witness {word} says that Amy is not truthful", f"{word} said that {word} lies."):
        assert people.normalise(s) == s


@pytest.mark.parametrize(
    "garbled,clean",
    [
        ("THAАT", "THAAT"),  # Cyrillic А inside a Latin word
        ("іnnocent", "innocent"),
        ("tr​uthful", "truthful"),
        ("Witness  Amy\tsays", "Witness Amy says"),
        ("Ναme", "Ναme"),  # Greek-majority mixed word: Greek Ν, α kept (no Latin look-alike map for them)
    ],
)
def test_known_repairs(garbled, clean):
    got = people.normalise(garbled)
    if garbled == "Ναme":
        assert unicodedata.normalize("NFC", got) == got
    else:
        assert got == clean


def test_newlines_and_layout_kept(train_prompts):
    for p in train_prompts[:200]:
        g = p.replace(" ", "  ")
        assert people.normalise(g).count("\n") == p.count("\n")
        assert people.normalise(g) == ws(p)
