# Contributing and extending

Issues and pull requests are welcome: bug reports with the puzzle that triggers them, new reading rules with a test,
new ladder families, other taggers. The module map is in [docs/architecture.md](docs/architecture.md), the data
files in [data/README.md](data/README.md).

## Set up

```bash
git clone https://github.com/dshpet/monologos-part-argmining && cd monologos-part-argmining
pip install torch --index-url https://download.pytorch.org/whl/cpu   # or the CUDA/ROCm wheel: torch first
pip install -e ".[dev]"                                              # every extra the tests need, and the pinned ruff
```

Python 3.14 or later, on Linux (the per-prompt time limits use POSIX timers).

## Checks before a pull request

```bash
ruff check src tests scripts postmortem/code && ruff format --check src tests scripts postmortem/code
pytest -n 8                       # about 8 minutes; CI runs the same, plus PART_LEXWORDS=1 on
                                  # tests/test_speech_lexicon.py, the post-mortem and lexicon tests, the Lean proofs
                                  # and a wheel install
```

**The submitted answers must not change.** `monologos predict` reproduces the submitted run byte for byte, and a
change to the reading code must leave its answers as they were:

```bash
QUICK=1 scripts/reproduce.sh      # 300 test puzzles against results/monologos_2.jsonl, about 18 minutes on one GPU
```

The byte-for-byte match holds on the stack named in the README; on another GPU or a CPU, compare with a run of the
unchanged code (`python -m monologos.evaluate agree A.jsonl B.jsonl`). New behaviour goes behind a switch that is off
by default (below), so `predict` keeps its answers and the new reading can still be measured.

`tests/known-failures.tsv` lists the tests the released code does not pass, with a reason. A change that makes one
pass removes its line (strict `xfail` marks fail on an unexpected pass).

## Where to change what

| To … | Change | Test with |
|---|---|---|
| read a new layout (headers, numbering, rosters, wrapped lines) | `rules_reader.py` (`parse`), `pipeline.prepare` / `pipeline.parse` | a minimal case in `tests/test_parser_*.py` |
| recognise a new speech verb or report frame | `speech_patterns.py` (`SPEECH_BASE`, `FRAMES`), `report_frames.py` | `tests/test_speech_*.py`, `tests/test_inverted_reports.py` |
| decide that a kind of line is or is not an attack under the rule | the guards in `pipeline.py` (`polarity_guard`, `hearsay_guard`, `question_guard`), `polarity.py`, `litforms.py` | `tests/test_hearsay*.py`, `tests/test_polarity.py` |
| resolve pronouns and "the latter" in testimony lines | `pipeline.line_references` | `tests/test_reference_*.py`, `tests/test_parser_cells.py` |
| resolve names, titles, aliases or pronouns differently | `people.py`, `name_rules.py`, `identity.py` | `tests/test_name*.py`, `tests/test_identity.py` |
| repair noise (typos, homoglyphs, spacing) | `normalize.py`, `text_repair.py` | `tests/test_noise_repair.py`, `tests/test_format_unicode.py` |
| count other labels as attacks | a policy in `generator.RUN_POLICIES`, chosen with `--policy` | `tests/test_run_policies.py` |
| use another tagger | train one (`python -m monologos.train`, `scripts/train_tagger.sh`) or bring a Hugging Face sequence classifier with the 14 labels of docs/architecture.md, then `--tagger DIR` | `monologos eval data/part/train.jsonl --tagger DIR` |
| add a ladder axis or level | `ladder/levels.py` (`AXES`, the level grammar); the factors of the covering arrays in `ladder/covering.py` (`FACTORS`), then `python -m monologos.ladder.covering build` | `python -m monologos.ladder.rowcheck`, `tests/test_ladder_*.py` |
| add a systematic set | `ladder/sets.py` (one subcommand per set, each with its coverage claim) | `tests/test_ladder_coverage.py` |
| add a wording family | `data/wording/<name>.judged.json` with the keys of the others; `PART_EXTRA_FAMILIES=<name>` | `python -m monologos.ladder.rowcheck` on sets made with it |
| change how a file is run (time limits, failure answers, output files, the format check) | `driver.py` | `tests/test_run_guards.py`, `tests/test_exact_router.py`, `tests/test_cli_defaults.py` |
| score or compare runs | `evaluate.py`, `stats.py` | `tests/test_evaluate_*.py` |

A test file covers one subject and says what in its docstring; a reading fix comes with the smallest puzzle or line
that shows it ([tests/README.md](tests/README.md)).

## Switches

A method switch is an environment variable read once at import, in the module that uses it:

```python
HEARSAY_UNNAMED = os.environ.get("PART_HEARSAY") == "1"  # pipeline.py: off unless set
```

Add each new switch to the table in [docs/architecture.md](docs/architecture.md#switches). A switch that belongs to
the submitted configuration is in `cli.RUN_DEFAULTS` (a test checks that every one of them is read somewhere); a new
switch stays out of it, off by default.

## Style

`ruff` (pinned in the `dev` extra) formats the code at 120 columns. Comments and docstrings say what the code does
and why, in plain statements; puzzle text and long regular expressions stay on one line.
