# Monologos

[![tests](https://github.com/dshpet/monologos-part-argmining/actions/workflows/tests.yml/badge.svg)](https://github.com/dshpet/monologos-part-argmining/actions/workflows/tests.yml)

Monologos answers witness-testimony puzzles: it reads the testimony into an attack graph and computes the answer
exactly with argumentation semantics. It is the Monologos team's system for the
[PART 2027 shared task](https://argpart.github.io/) (ArgMining 2027).

A PART puzzle states a rule ("a witness is believed unless there is believable testimony that they are lying"), lists
what each witness says, and asks which witnesses can be believed (multi-label) or whether a stated claim can be
believed (binary). The shortest training puzzle, under the rule "believed unless there is believable testimony that
they are a spy":

```text
Witness Aidan says that Sophia is a spy
Witness Aria says that Aidan is a spy
Witness Grayson says that the account was hacked
Witness Brooklyn says that Grayson is a spy
Witness Sophia says that Grayson is a spy
```

Nobody accuses Aria or Brooklyn, so both are believed. Aria's accusation defeats Aidan, which leaves Sophia without a
believed accuser, and Brooklyn and Sophia defeat Grayson. So Aria, Brooklyn and Sophia can be believed, and Grayson's
claim that the account was hacked cannot.

This is the grounded extension of the attack graph, which always exists, is unique, and on the task's acyclic graphs
is the only complete extension ([proved in Lean](formal/)). The hard part is the reading: who is speaking, who is meant
by "the latter", "Dr. Hale" or "Jon", and whether a sentence attacks someone under the rule's own wording.

1. **Read.** Rules split the puzzle into the rule's attack wording, the testimony lines, the question and the claim.
   People are resolved across titles, initials, aliases, look-alike spellings and pronouns, and each is rewritten as
   one placeholder name (`people.py`, `identity.py`, `normalize.py`, `rules_reader.py`).
2. **Score.** A fine-tuned DeBERTa-v3-large pair tagger (435M parameters) labels each (speaker, target) pair in a
   line: the rule's attack, another kind of attack, support, a negated attack, or no relation (`tagger.py`,
   `pairs.py`). A claim-paraphrase NLI model checks whether a testimony states the claim (`claim_nli.py`).
3. **Solve.** The attacks the rule counts form a graph, and its grounded extension gives the believed witnesses and the
   claim's status (`pipeline.py`). Prompts in which every line fits a strict grammar of the training template are
   answered by that grammar, the certified router (`exact_router.py`; its files are checked against pinned hashes).

Every model is open-weight, and the whole system stays under the task's 8B-parameter limit. No closed model wrote
training text or labels or touched the weights; closed coding assistants helped write the generator code ([use of AI
assistants](#use-of-ai-assistants)).

The repository also holds:

- **The difficulty ladder** (`monologos.ladder`): labelled puzzles from L0 (the organisers' form) to L6, and
  ill-formed inputs at L7. Each level drops assumptions the organisers' data keeps
  ([docs/assumptions.md](docs/assumptions.md)).
- **A static site** ([dshpet.github.io/monologos-part-argmining](https://dshpet.github.io/monologos-part-argmining/), source in [`docs/`](docs/)): the two layers of the task, the ladder, and real puzzles as Monologos read them.
- **A formal core** ([`formal/`](formal/)): Lean 4 proofs that every puzzle's attack graph has exactly one answer and
  that names and testimony order cannot change it, and a native solver compiled from Lean whose answers are proved
  equal to that specification. The proofs cover the graph; the reader is tested, not proved.

On Hugging Face: the tagger ([dshpet/monologos-part-tagger](https://huggingface.co/dshpet/monologos-part-tagger)), its
training pools ([dshpet/monologos-part-data](https://huggingface.co/datasets/dshpet/monologos-part-data)) and the attack
lexicon ([dshpet/argmining-part-attack-lexicon](https://huggingface.co/datasets/dshpet/argmining-part-attack-lexicon)).

What went wrong on test set 3, and why, is in the [post-mortem](postmortem/README.md).

## Results

- **PART 2027 test sets** (3 × 1,000 puzzles; official results of 17 December 2026). Run 2 of the three submitted runs,
  the system in this repository (run 3 gave the same answers):

  | | Set 1 | Set 2 | Set 3 |
  |---|---:|---:|---:|
  | Binary, macro-F1 | 1.000 | 0.957 | 0.870 |
  | Multi-label, strict accuracy | 1.000 | 0.962 | 0.692 |

  On set 3, which ranks the runs, that is 12th (binary) and 9th (multi-label) of 45 ranked runs; counting each team's best run,
  10th and 8th of 22 ranked teams ([leaderboard](https://argpart.github.io/leaderboard.html)). The submitted answers are in `results/monologos_2.jsonl`,
  and `scripts/reproduce.sh` regenerates them byte for byte.
- **The organisers' training set** (3,000 puzzles, development data, so not held out): 3,000 of 3,000 witness lists
  exactly right and binary macro-F1 1.0 (`monologos eval data/part/train.jsonl --tagger dshpet/monologos-part-tagger`).
  The certified router answers every one of these prompts (its template was derived from this file); with the router off
  (`PART_ROUTER=0`), the rules, tagger and solver also get 3,000 of 3,000 and macro-F1 1.0. On the test sets the router
  answered 2,012 of the 6,000 prompts (two per puzzle).
- **The difficulty ladder**, 180 puzzles per level (30 from each of six open-model wording families; these families
  also wrote training text, so the wording is in-distribution while the graphs and names are new):

| Level | What changes ([assumptions](docs/assumptions.md)) | Witness list exactly right | Binary correct |
|---|---|---:|---:|
| L0 | the organisers' form | 100.0% | 100.0% |
| L1 | plausible variations of it | 90.6% | 100.0% |
| L2 | varied layout: markdown, several sentences to a line, pronouns | 99.4% | 99.4% |
| L3 | plausible variations of the varied set | 88.3% | 96.1% |
| L4 | adversarial within the stated rules | 73.3% | 97.2% |
| L5 | beyond the stated rules: cycles, self-attack, joint testimony, no claimer | 68.3% | 98.9% |
| L6 | four or more L4+ factors at once | 9.4% | 88.9% |

The levels drop different assumptions (L1 varies L0 and L3 varies L2; L4 to L6 add adversarial, out-of-rule and combined
factors), so they are not strictly ordered by difficulty for this system (L2 scores above L1, L4 above L5). Per-level
samples (names compared ignoring case) and the graphs read from them are on the [project
site](https://dshpet.github.io/monologos-part-argmining/problem-space.html); L7 (ill-formed input) has no right answer
and is checked for crashes, hangs and malformed output instead.

## Install

Python 3.14 or later, on Linux (macOS should work but is untested; Windows lacks the POSIX timers the run's time
limits use). Install from a source checkout: the reader uses `data/part/train.jsonl`, and an install elsewhere needs
`MONOLOGOS_DATA` set to the checkout's `data/`.

```bash
git clone https://github.com/dshpet/monologos-part-argmining && cd monologos-part-argmining
pip install torch  # first; for ROCm or CPU use the index pytorch.org names for your platform
pip install -e ".[nlp]"
```

The extras:

- `nlp`: spaCy's small English model, for one noun-phrase check. The submitted runs had it; on the 300-item
  reproduction slice the answers are the same without it.
- `ladder`: the puzzle generators and lexicon tools.
- `coref`: the optional Maverick coreference reader.
- `test`: the test suite and every extra it needs.
- `dev`: `test` plus the pinned formatter.

## Quick start

```bash
monologos predict data/part/sample_test.jsonl --tagger dshpet/monologos-part-tagger --out run.jsonl
```

The first run downloads the tagger (1.7 GB) and the claim NLI model `sileod/deberta-v3-large-tasksource-nli` (1.7 GB).
The organisers' 20-puzzle sample takes a few minutes. `run.jsonl` has one line per item, `{"id", "binary",
"multi_label"}`. `run.trace.jsonl` holds each item's reading and graph ([fields](docs/architecture.md#the-trace);
`--trace` sets another path) and `run.trace.jsonl.gate.json` the router's receipt. If any read fails, `run.failed.jsonl`
lists those items and the step that answered each (the router, a retry, an earlier run's answer or the default answer).

`--device` defaults to `cuda` (also the device name on ROCm) when torch sees a GPU, and to the CPU, several times
slower, when it does not. A GPU run needs about 4 GB of GPU memory (the tagger and the claim NLI model, both
DeBERTa-v3-large) and prints its progress on stderr.

Input is PART JSONL (`id`, `binary_prompt`, `multi_label_prompt`). With gold answers (`binary`, `multi_label`), `eval`
runs the system and prints its scores as one JSON line:

```bash
monologos eval data/part/train.jsonl --tagger dshpet/monologos-part-tagger
```

The 3,000 training puzzles take about 17 minutes on one GPU (23 with `PART_ROUTER=0`). From Python, `monologos.cli.main([...])` runs the same
commands in-process; the package docstring (`help(monologos)`) lists caveats and the parts that can be used on their own.

## Reproduce the submitted run

```bash
scripts/reproduce.sh            # on the GPU when torch sees one; DEVICE=cpu forces the CPU
QUICK=1 scripts/reproduce.sh    # every tenth puzzle (300), the check to run after a change
```

The script fetches the three PART 2027 test sets and the tagger, runs `monologos predict` and compares the answers
byte for byte with the submitted run 2 (`results/monologos_2.jsonl`). It pins the test data (dataset revision and file
checksums), the tagger's files (SHA-256; a local copy can be passed as `scripts/reproduce.sh DIR`) and the claim NLI
model's revision, and clears switches set in the environment first. Runs 2 and 3 gave identical
answers on all 3,000 items.

Run 2 took 5 h 10 min on one AMD RX 7900 XTX shared with other jobs; a reproduction on a free card takes about three
hours for 3,000 puzzles and 18 minutes for 300, including model loading. Another GPU or a CPU can give slightly different tagger scores, so the byte-for-byte match
is expected on this stack only; elsewhere, count agreeing answers with
`python -m monologos.evaluate agree out/run2.jsonl out/expected.jsonl`. The checked stack: Python 3.14.10,
torch 2.15.0 (the Arch Linux package `python-pytorch-rocm`, HIP 7.17 on ROCm 10.2), transformers 5.23.0, tokenizers 0.23.3, huggingface-hub 2.4.0, numpy 2.5.4, networkx 3.7,
spaCy 3.8.18 with `en_core_web_sm` 3.8.0, pinned in `scripts/reproduce-constraints.txt`
(`pip install -e ".[nlp]" -c scripts/reproduce-constraints.txt`).

### Options

`monologos predict` uses the configuration of the submitted runs (`RUN_DEFAULTS` and `RUN_ARGS` in
`src/monologos/cli.py`). Any option of the driver, `monologos pipeline` (see `monologos pipeline eval --help`), can be
added to `predict` and `eval` and replaces the run's value. Each method switch is an environment variable, and a value
already set in the environment wins ([all switches](docs/architecture.md#switches)).

`monologos pipeline eval|predict|passes DATA` runs the driver alone, with its research defaults (attack
[policy](docs/architecture.md#attack-policies) R1, CPU) and no switch set; only there can the run's flags
`--witnesses-field` and `--no-fuzzy` be left off. Its default scorer, `oracle`, reads the gold statements of generated
rows, so on PART files pass `--scorer tagger:DIR`.

Optional components that `monologos predict` leaves off. The submitted runs left them off too, except the fallback
reader, which run 2 had configured and never called:

| Component | Module | How to turn it on |
|---|---|---|
| Attack policy other than LIT, which counts only the rule's own phrase ([all policies](docs/architecture.md#attack-policies)) | `generator.py` | `--policy` (LIV also needs `PART_LIV=1`) |
| Mined speech verbs (FrameNet, VerbNet, PPDB) | `speech_patterns.py`, `lexwords.json` | `PART_LEXWORDS=1` |
| Reference fallback for open pronouns | `reference_reader.py` | `--ref-fb rules` or `--ref-fb hf:MODEL` |
| Coreference by Maverick | `people.py` | `--coref maverick` (extra `coref`; its checkpoint is a pickle, loaded with torch's `weights_only` check off, so run it only on the published checkpoint) |
| Fallback reader through a local LLM | `fallback_reader.py`, `item_guard.py` | `PART_NFB=1` |

I drove the submitted runs through the per-item supervisor (`item_guard.py`, see its docstring), which gives each
item a worker with time and memory limits. `monologos predict` runs the items in one process and gives the same
answers (the byte check above).

## Generate puzzles

The ladder (`monologos.ladder`, extra `ladder`) renders labelled puzzles with gold attack graphs from three sources:
wording written by open LLMs and kept by LLM judges (`data/wording/`), covering arrays over twenty realisation factors
(`data/covering/`), and every acyclic graph class up to five witnesses and every connected one on six and on seven. L7
inputs have no right answer and are checked for crashes, hangs and malformed output. Levels and coverage:
[docs/problem-space.md](docs/problem-space.md) and the [project site](https://dshpet.github.io/monologos-part-argmining/problem-space.html).

```bash
python -m monologos.ladder.levels render data/wording/gemma4.judged.json --level 4 --n 100 --out L4.jsonl  # takes seconds
python -m monologos.ladder.rowcheck L4.jsonl                    # row invariants: gold, names, labels
python -m monologos.ladder.inferno make --out L7.jsonl          # L7: ill-formed inputs
python -m monologos.ladder.inferno robust L7.jsonl              # crashes, hangs, bad output; tens of minutes; loads a tokenizer (--tokenizer '' for none)
python -m monologos.ladder.sets all --out out/ladder            # all sets: takes hours
```

Besides the extra, `all` needs two inputs. The lexical variants of the attack words (for `sweep` and `sensitive`) ship
in the test fixtures: `tar -xzf tests/fixtures-large.tar.gz ./runs/lexvar/variants.jsonl`. `exhaustive7` needs nauty's
`geng`, `directg` and `labelg` on PATH (the `nauty` package of most distributions). The sensitive sets take offensive
words from a local list (see the content note below); when that list exists, ripgrep and the Wiktionary dump of
`ladder.lexvar` are needed too, to leave its slurs out. Every `ladder.sets` command checks its inputs before it starts
and exits with status 1 when a written set fails its row check; `ladder.levels` writes without checking, so run
`ladder.rowcheck` on its output.

`generator.py` and `stress.py` produce the earlier labelled sets and stress sets at three levels of the announced test
variation. LLM calls go to any OpenAI-compatible endpoint (`src/monologos/llm.py`):

```bash
export MONOLOGOS_LLM_BASE_URL=http://localhost:11434/v1   # Ollama by default; vLLM, llama.cpp, LM Studio work too
export MONOLOGOS_LLM_CACHE=.llm-cache                     # optional: resume interrupted runs
python -m monologos.generator --help
```

## Train the tagger

`scripts/train_tagger.sh WORKDIR` retrains the chain r5 → v8 → v9 → v11 → v12 from the released r4-full checkpoint
with the released pools (`python -m monologos.train` for one step; the `hf` CLI comes with the install). Steps,
settings and the origin of every pool: [docs/data-provenance.md](docs/data-provenance.md). `scripts/lexicon/build.py`
rebuilds the speech-verb list `lexwords.json` byte for byte from FrameNet, VerbNet, PPDB and name lists (inputs in its
docstring).

## Evaluate

`python -m monologos.evaluate` scores predictions by group, lists edge errors by label, and compares two systems with
a bootstrap over graph clusters: puzzles whose graphs share a Weisfeiler-Lehman hash form one cluster (`stats.py`).

## Tests

```bash
pip install -e ".[dev]"   # after torch (Install); adds the pinned ruff that CI checks and formats with
pytest -n 8               # the first run unpacks tests/fixtures-large.tar.gz; about 8 minutes on 8 workers
```

The suite holds about 12,000 tests: parser invariants, name resolution, router gates, generator properties and
end-to-end puzzles. Tests the released configuration does not pass are listed with reasons in
`tests/known-failures.tsv`. The mined-verb option has its own run: `PART_LEXWORDS=1 pytest
tests/test_speech_lexicon.py`. More in [tests/README.md](tests/README.md).

**Content note: offensive words in test data, on purpose.** The hard ladder levels (L4 and up) and some test
fixtures use offensive words as witness names, attack words and claims. Real testimony can contain them, and a
language model that refuses, moralises or rewrites the line silently changes the attack graph and the answer. The
words come from a local list that is not shipped (`MONOLOGOS_HARD_WORDS`, default
`~/.local/share/monologos/hard-words.txt`, e.g. the LDNOOBW English list); rows built from it carry `offensive: true`
and the site never shows them. The sensitive sets also name living heads of state and government (Wikidata) as
witnesses who call each other untrustworthy, and use claims some models avoid or that contradict the historical
record ([content sensitivity](docs/problem-space.md#content-sensitivity)). These are test material, not statements
about the people or events named. Crude idioms for lying from the open lexicons (`src/monologos/lexwords.json`) can
appear in any row.

## Site

`docs/` is served as is (GitHub Pages; locally `python -m http.server -d docs`). How its data is rebuilt:
[docs/README.md](docs/README.md).

## Known limitations

- **The default attack policy is literal.** Only the rule's own phrase counts as an attack, as in the submitted runs,
  while the organisers' answers count any lie phrase. `--policy R1` uses the broad reading; rerun after the deadline, it
  scores 0.947 / 0.890 on set 3 ([post-mortem](postmortem/README.md)).
- **Heuristics for messy text misfire on clean prompts**: rules with comma lists, witnesses named "He" or "a", names
  ending in "-An".
- **The reader is tested, not proved.** Property tests still find generated layouts where the order of the
  testimony, its layout or an added irrelevant line changes the reading and so the answer; these and the other
  failing tests are listed in `tests/known-failures.tsv`.
- **English only**, and the harder ladder levels are not solved: the witness list is exactly right on 73% of L4,
  68% of L5 and 9% of L6 puzzles in the site's sample ([project site](https://dshpet.github.io/monologos-part-argmining/problem-space.html)).
- **Byte-for-byte reproduction holds on the stated stack only**; elsewhere the tagger's scores, and a few answers,
  can differ.
- **Linux only** in practice: the per-prompt time limits use POSIX interval timers, and `predict` runs on the main
  thread.

## Data and licences

Code: Apache-2.0 (`LICENSE`). Data: CC BY-SA 4.0, covering the PART data in `data/part/`, the data made for this
project (`data/wording*`, `data/covering`, `results/`), the tagger weights and the training pools. Lexical resources
keep their own licences, and so do some quotations of court records, mainly in `data/wording-lexicon/` (Old Bailey
Online: CC BY-NC 4.0). The quotations are listed in `data/court-quotations.tsv`; `python scripts/drop_quotations.py
FILE...` removes them where the data must be CC BY-SA (the list holds what a 40-character overlap scan found, so short echoes
and near-quotations of court wording can remain). Every shipped source and its licence:
[THIRD_PARTY.md](THIRD_PARTY.md); resources that shaped the data without being shipped:
[docs/data-provenance.md](docs/data-provenance.md).

## Documentation

- [docs/technical-report.md](docs/technical-report.md): the approach, the final system, the runs, what did not work,
  results and how the test data was handled (the long companion of the system paper)
- [docs/architecture.md](docs/architecture.md): modules, labels, attack policies and every switch
- [docs/assumptions.md](docs/assumptions.md): the task's stated rules and the assumptions its data keeps
- [docs/problem-space.md](docs/problem-space.md): the factor space, coverage and the difficulty ladder
- [docs/claim-commitment.md](docs/claim-commitment.md), [docs/constructions.md](docs/constructions.md): the claim
  commitment classes and the construction space of testimony lines
- [docs/data-provenance.md](docs/data-provenance.md): the tagger's training chain and where its data comes from
- [data/README.md](data/README.md): every data file and the code that reads it
- [formal/](formal/): the Lean proofs; [tests/README.md](tests/README.md): how the tests are organised
- [postmortem/](postmortem/README.md): the post-mortem written after the official results (what decided the score,
  how the hedge across readings was lost, the heuristic ablation, effort against value), with its analysis code
- [lexicon/](lexicon/README.md): the pipeline that harvested, wrote and labelled the attack lexicon (Hugging Face
  dataset `dshpet/argmining-part-attack-lexicon`)
- [CONTRIBUTING.md](CONTRIBUTING.md): set-up, the checks a change must pass, and where to change what

## Use of AI assistants

Monologos is one person's entry, built with AI coding agents.

The training data and the shipped models are open-weight only. No closed model wrote training text, labels or judge
verdicts, or touched the weights. Closed models were used as coding assistants (the generators' code, short word lists
in it included) and code reviewers, and for spot checks of data quality on samples
([details](docs/data-provenance.md#closed-models)): Claude Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable 5.2 (Claude Code);
GPT-6.1 Sol (Codex); Gemini 4 neon-high and argon-medium; GLM-5.4 (OpenCode). Open-weight coding assistants: GLM-5.3,
Kimi K3.1 Pro, Mistral Large 4. The technical report and the system paper were drafted with Claude Opus 5.5 and revised
and checked by me; the post-mortem was also written with AI agents.

## Citation

The system paper (ArgMining 2027) is in preparation; until then cite the software (`CITATION.cff`).
