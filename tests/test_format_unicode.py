"""Format checks (driver.check_format, item_guard._check_prediction) on prompts written with Unicode spaces.
The answer "Katherine 'Kate' Daniel" (plain spaces, the gold spelling) must pass for a prompt that writes the name with
no-break spaces."""

import pytest

from monologos import (
    driver,  # noqa: E402
    item_guard,  # noqa: E402
)

NB = " "
PROMPT = (
    "The following is a reasoning puzzle. Now consider the following facts:\n\n"
    f"Witness{NB}Katherine{NB}'Kate'{NB}Daniel{NB}says{NB}that{NB}Bo{NB}is{NB}a{NB}liar\n"
    "Witness Bo says that the bus was red\n\nWho are the witnesses that are believed?"
)
ROW = {"id": "x", "binary_prompt": PROMPT, "multi_label_prompt": PROMPT}


@pytest.mark.parametrize("space", [NB, " ", " ", "  "])
def test_plain_space_answer_matches_a_unicode_space_prompt(space):
    row = {**ROW, "multi_label_prompt": PROMPT.replace(NB, space)}
    pred = {"id": "x", "binary": "no", "multi_label": ["Katherine 'Kate' Daniel"]}
    assert driver.check_format([row], [pred]) == []
    assert item_guard._check_prediction(pred, row) == pred


def test_invented_and_partial_names_still_fail():
    for name in ("Katherine 'Kate' Danielle", "Kate Daniel", "Zed"):
        pred = {"id": "x", "binary": "no", "multi_label": [name]}
        assert driver.check_format([ROW], [pred]) == [f"x: {name!r} not in the prompt"]
        with pytest.raises(ValueError, match="absent from its prompt"):
            item_guard._check_prediction(pred, ROW)


def test_file_level_checks_fail_loudly():
    good = {"id": "x", "binary": "no", "multi_label": ["Bo"]}
    assert driver.check_format([ROW], [good]) == []
    assert driver.check_format([ROW], [good, good])  # an id twice
    assert driver.check_format([ROW, {**ROW, "id": "y"}], [good])  # an id missing
    assert driver.check_format([ROW], [{**good, "extra": 1}])  # a field too many
    assert driver.check_format([ROW], [{**good, "binary": "Yes"}])
    assert driver.check_format([ROW], [{**good, "multi_label": "Bo"}])
