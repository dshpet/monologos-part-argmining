<!-- SPDX-License-Identifier: Apache-2.0 -->
# PART post-mortem: analysis code

The scripts behind the numbers of the Monologos PART post-mortem (ArgMining 2027 shared task): score uncertainty, residual errors, the policy curve, the heuristic ablation, ladder coverage, label-free warning signs and run cost. Test scores are computed against the organisers' official test answers unless another key is named; ladder scores use the generated gold of each policy. [REPRODUCE.md](REPRODUCE.md) lists each script's command and the numbers it reproduces.

The scripts were written after the official results. `solve.py` and `keycheck.py` came before the organisers released the test answers later that day; the rest use those answers.

## Requirements

Python 3.12 or later with `numpy`, `scikit-learn` and `pytest` (checked with Python 3.14, numpy 2.5.5, scikit-learn 1.10.0, pytest 9.2.0). `score_abl.py` and `ladder_edges.py` also import the system's `monologos.generator` (`--system PATH`), `namemodel.py` imports its `monologos.name_rules`, and `memo_cli.py` its `monologos.cli`. These four scripts need Python 3.14, and so does `listcollide.py`, which parses the system's source, because the system uses PEP 758 syntax (`except A, B:`). `fetch_data.sh` needs `curl` and `xz`. The GPU scripts (`run_arm.sh`, `run_units.sh`, `units.sh`) need the system's own dependencies, a GPU build of torch, the system's tagger model and Linux with systemd (`systemd-run` caps their memory).

Run the scripts from this folder: `python SCRIPT.py ...`. Tests: `python -m pytest -q test_postmortem.py`.

## Data layout

`paths.py` holds every input path. The data root is `data/` in this folder; set `PART_PM_DATA` to use another folder. Files that one script writes for another go to `out/` (or `PART_PM_OUT`).

```
data/
  gold/      part_test_set_1_1k.jsonl  part_test_set_2_1k.jsonl  part_test_set_3_1k.jsonl   official answers
  test/      *.jsonl                                                                       test inputs (prompts)
  train/     train.jsonl                                                                   organiser training data
  leaderboard.json                                                                         published leaderboard
  runs/      monologos_1.jsonl  monologos_2.jsonl  monologos_2.trace.jsonl  prerelease_R1.jsonl
  reruns/    run3code_R1_set3.jsonl  run3code_R1_set3.trace.jsonl  run3code_R1_set3.status.jsonl
             ladderfixes_LIT_set3.jsonl  ladderfixes_LIT_set3.status.jsonl
  ablation/  ladder.jsonl  test23.jsonl  gate-ladder-LIT.jsonl
             test23/ARM-POLICY.jsonl (+ .trace.jsonl)   ladder/ARM-POLICY.jsonl (+ .trace.jsonl)
```

### Organiser data (Hugging Face dataset `michiel/argpart`)

The official answers were published on 17 Dec 2026 at commit `7bb3138ec839c9cfda7b633b51415380a7994eb6`. Put its three test files in `data/gold/` and its training file in `data/train/`:

```
REV=7bb3138ec839c9cfda7b633b51415380a7994eb6
for k in 1 2 3; do
  curl -fL -o data/gold/part_test_set_${k}_1k.jsonl \
    https://huggingface.co/datasets/michiel/argpart/resolve/$REV/data/part_test_set_${k}_1k.jsonl
done
curl -fL -o data/train/train.jsonl https://huggingface.co/datasets/michiel/argpart/resolve/$REV/data/train.jsonl
```

SHA-256 of the files used here:

```
1c8269101a9df538052a034c9f191c2c5b0842832aa2173b1d22624e9bb445d5  part_test_set_1_1k.jsonl
9a9f2cedbab817c4b1b0ba92ceba1474cd00734a4e51354dc68a5e13d89bb75d  part_test_set_2_1k.jsonl
8f3ea11ec2c9165f46e27c5b99a219969f143515cbd2c400b81febab4d9e322d  part_test_set_3_1k.jsonl
2b9703fb586ffa5015f00b02e931757cc1deabf720855e6105afa7f4a8a36e80  train.jsonl
```

`data/test/` holds the test inputs: the three test files as released without answers (commit `8874f7ef030b061d0ad1241ca602a0a50f948dfa`, 7 Dec 2026), or one file joining them. The scripts read only `id`, `binary_prompt` and `multi_label_prompt` there, and these fields are the same in the files with answers, so a copy of `data/gold/` also serves. `data/ablation/test23.jsonl` is the test-set 2 and 3 items of the same inputs, in file order.

`data/leaderboard.json` is the organisers' published leaderboard, <https://argpart.github.io/leaderboard.json> (state of 17 Dec 2026); `keycheck.py` compares against its Monologos rows.

### Team outputs

- `runs/monologos_1.jsonl`, `runs/monologos_2.jsonl`: the submitted runs 1 and 2. `runs/monologos_2.trace.jsonl`: the trace the system wrote with run 2 (per item and prompt: speakers, attack edges, claimers, read sentences). `runs/prerelease_R1.jsonl`: the pre-release pipeline under policy R1, compliant and never sent.
- `reruns/`: post-deadline decodes of set 3 by the run-3 code, under policy R1 (answers, trace, per-item status) and, with the dropped ladder fixes, under policy LIT (answers, per-item status). A status row gives an item's seconds and its worker's peak memory. The R1 answers equal the release code's base arm under R1 on all 1,000 items (`fidelity.py`), so `run_arm.sh` regenerates them.
- `ablation/`: the heuristic ablation. `ladder.jsonl` is the ladder sample (1,260 generated puzzles, 180 per level L0-L6, with labelled edges); `test23/` and `ladder/` hold each arm's answers, and the traces of `base` that the scripts read, written by the GPU scripts; `gate-ladder-LIT.jsonl` is the release gate's LIT predictions on the ladder sample (`fidelity.py` only).

These are not organiser data. They are published in the Hugging Face dataset [`dshpet/monologos-part-data`](https://huggingface.co/datasets/dshpet/monologos-part-data), folder `postmortem/`, one `.xz` file per file above (90 MB; 1.2 GB unpacked). Of the ablation traces only the `base` ones the scripts read are published; the GPU scripts write the others. `./fetch_data.sh` downloads them (revision `a62eb7f7ed3a` of the dataset, the release; set `REV` for another) and the organiser files into `data/` and checks their SHA-256 sums. The scripts also run on any outputs laid out as above.

### The system

The system is this repository, <https://github.com/dshpet/monologos-part-argmining>. `--system PATH` takes a checkout of it; the scripts import its `src/`. The ablation ran on the release code with [`ablation-switches.patch`](ablation-switches.patch) applied, which adds the `PART_ABL` switches (off by default) and a whole-run tagger cache. The GPU scripts export a commit with `git archive`, so commit the patch on a local branch and pass that commit as `ABL`:

```
git -C /path/to/system switch -c ablation
git -C /path/to/system apply "$PWD/ablation-switches.patch" && git -C /path/to/system commit -qam "ablation switches"
ABL=$(git -C /path/to/system rev-parse HEAD)
```

## Scripts

Scoring and keys
- `paths.py`: the data layout above and loaders.
- `score.py`: leaderboard metrics per test set (binary macro-F1, binary accuracy, multi-label exact, multi-label mean F1) against the official answers or another key.
- `amplification.py`: how many names each wrong witness list is off, missing and wrongly added.
- `solve.py`: the independent reader (regex reading and grounded semantics) that writes a key under the literal (`own`) or any-phrase (`any`) reading.
- `strict.py`: the strict reader of the test format (literal or lexicon attack phrases).
- `keycheck.py`: which reading of the attack phrases reproduces the published scores of runs 1 and 2, and how many items each key changes.

Analyses
- `margins.py`: bootstrap CIs of the set-3 scores (by block, or by graph with `--graph-groups`), and the paired gain.
- `residual.py`: for each wrong item, the first stage where the run's graph differs from the reader's, self-consistency, and single oracle fixes.
- `classify.py`: error classes from `residual.py` output.
- `arm_diff.py`: items fixed and broken by each ablation output against the base arm (the policy curve).
- `prevalence.py`: share of items with each failure-triggering construction in the test sets and the ladder sample.
- `frameshare.py`: share of testimony lines in the organisers' two frames, in test sets 2-3 and per ladder level, and how many of them name a witness outside the training names (`data/train/train.jsonl`).
- `warning_signs.py`: four label-free checks and how many wrong items they flag (`--train-frames`: training-data frames only).
- `cost.py`: seconds per item and peak memory of the set-3 reruns.
- `selfattack.py`: where each predicted self-attack came from (a stated line, a frame naming someone else, free wording) on test sets 2-3 and the ladder sample, read from the original line.
- `speakerframe.py`: test attack edges whose speaker differs from the speaker the line's own frame names.
- `namemodel.py --system PATH`: whether a span model (GLiNER2.5, 0.29B; needs the `gliner2` package and its weights) finds the test's hard witness names, with the classes taken from the system's own predicates; per-example predictions go to `out/namemodel.jsonl`.
- `listcollide.py PATH/TO/src/monologos`: a static scan of the reader's string collections and `re.compile` calls, and the tokens of those collections inside witness names, in the test and in the ladder sample.

Ablation
- `score_abl.py`: ablation table: each arm under LIT and R1 on test sets 2-3 and on the ladder sample.
- `ladder_edges.py`: missed and added edges on the ladder sample by relation and level.
- `fidelity.py`: the base arm against run 2, the gate's ladder predictions and the R1 rerun; the tagger cache against no cache.
- `run_arm.sh` (GPU): one arm on one data file, LIT and R1 decoded in one run.
- `run_units.sh` (GPU): a list of units (arm, data, policy), several processes at once; `units-1.txt` is the policy curve and the cache check.
- `units.sh` (GPU): as `run_units.sh`, through `memo_cli.py`; `units-2.txt` and `units-3.txt` are the other arms on test sets 2-3 and on the ladder.
- `memo_cli.py`: the release CLI with two pure name helpers memoised (same answers, faster).
- `test_postmortem.py`: tests (no private paths in any file; scoring, readers and line counts on toy inputs).

The GPU scripts read `TAGGER` (the tagger model folder), `PYTHON`, `WORK`, `OUTROOT`, `DATAROOT` and `DEVICE` from the environment; their headers give the usage, for example:

```
TAGGER=/path/to/tagger ./run_arm.sh /path/to/system $ABL base data/ablation/test23.jsonl test23
TAGGER=/path/to/tagger ./run_units.sh /path/to/system $ABL units-1.txt 4
TAGGER=/path/to/tagger ./units.sh /path/to/system $ABL 6 units-2.txt units-3.txt
```
