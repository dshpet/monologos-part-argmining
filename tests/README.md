# Tests

Run from the repository root with the `test` extra installed: `pytest -n 8` (or `pytest tests/test_X.py` for one file).
The first run unpacks `tests/fixtures-large.tar.gz` (fixtures over 1 MB) into `tests/fixtures/` (see `conftest.py`).

## What the files cover (by file-name prefix; each file's docstring says more)

- `parser_*`: the rules reader and the pipeline's parsing (line splits, rosters, quotes, titled names, the grammar of
  surface forms in `test_parser_space.py`), mostly one minimal case per fix.
- `names_*`, `name_*`, `identity`, `people_normalise`, `titles_and_aliases`: spellings, look-alikes, aliases, titles.
- `ladder_*`, `constructions`, `inferno`, `rewrite`, `labelnorm`, `run_policies`: the generators (`ladder.levels`,
  `ladder.sets`, `ladder.inferno`, `generator`) and their wording. They check coverage, invariants, gold answers and
  large graphs, and `test_ladder_mutation_gaps.py` adds the checks that mutation testing found missing.
- `tagger_*`: the pair tagger (batched scoring, error fixes, memory budgets, soft targets, training options).
- `claims_*`, `claim_*`, `context_pairs`: the claim of the question, claim commitment and the claim NLI fallback.
- `fallback_reader`, `exact_router`, `item_guard`, `run_guards`, `format_unicode`, `cli_defaults`: what a whole run
  needs, namely the certified router, failure answers, the per-item supervisor, answer-format checks and the switches
  `predict` sets.
- `assertion_*`, `hearsay*`, `postposed_*`, `speech_*`, `polarity`, `verbal_forms`, `rule_phrase_forms` and the other
  reading-rule files: which lines are attacks under LIT, and by whom.
- `reference_*`: the optional reference reader.
- `oracle_routing`: a development helper that measures what correcting a limited number of edges would gain.
- `evaluate_*`: scoring.

## Fixtures

`tests/fixtures/runs/…` mirrors the folders of the development work the fixtures were taken from (generated sets,
regression sets, calibration files). `tests/fixtures/*.py` are helper generators and checks the tests import.
`tests/fixtures/spec/` and the code under `tests/fixtures/runs/run2/` (`work-m5/part.py`, `ladder/genx.py`, …) are
copies of older generator and reader code that some tests run or compare against.

## Known failures

`tests/known-failures.tsv` lists the tests the released code does not pass, by node id, with a kind and a reason:
`xfail` (strict: an unexpected pass fails), `xfail-flaky` (property tests whose examples vary; not strict) or `skip`
(fixture not shipped). `conftest.py` applies these marks at collection. Parametrised cases of the reader's known
limits are marked in place instead (`LIMITS` in `test_parser_space.py`, one case of
`test_wrapped_alias_readers.py`). A few tests pin answers read with spaCy's noun tagger (the `nlp` extra) and skip
without it.

## Optional runs

- Mined speech verbs: `PART_LEXWORDS=1 pytest tests/test_speech_lexicon.py` (the file is skipped without the switch).
- The real tagger: `MONOLOGOS_TAGGER=DIR pytest tests/test_names_adversarial.py` runs `test_strict_surface_predict_path`
  with the tagger in DIR (skipped when DIR is missing or `MONOLOGOS_SKIP_TAGGER=1`).
- Hypothesis profiles from `conftest.py`: `--hypothesis-profile=fuzz` (5,000 examples unless a test sets its own) and
  `--hypothesis-profile=crosshair` (symbolic search; needs the `hypothesis-crosshair` package).
