<!-- SPDX-License-Identifier: Apache-2.0 -->
# Reproduction

Each CPU script except `namemodel.py` was rerun on 20 Dec 2026 with the data layout of [README.md](README.md) (official answers from commit `7bb3138`, `--system` a checkout of the release code with `ablation-switches.patch` applied), and its output compared with the numbers of `ANALYSES.md`, `ABLATION.md` and `POSTMORTEM.md` §3 and §6 one level up. Commands run in this folder; create the output folder first (`mkdir -p out`); `out/` is `PART_PM_OUT`. Score pairs are set-3 binary macro-F1 / multi-label exact unless the row says otherwise. `score.py` prints four numbers per set, `set:binary macro-F1/binary accuracy/multi-label exact/multi-label mean F1`; the pairs here are the first and third.

Rows 7 and 8 read the three test files joined: `cat data/test/part_test_set_*_1k.jsonl > out/test.jsonl`.

| # | script | command | number in the doc | number reproduced | equal |
|---|---|---|---|---|---|
| 1 | score.py | `python score.py data/runs/monologos_2.jsonl` | run 2: set 3 0.870 / 0.692; set 2 0.957 / 0.962; set 1 1.000 / 1.000 (ANALYSES §4, ABLATION) | 0.870 / 0.692; 0.957 / 0.962; 1.000 / 1.000 | yes |
| 2 | score.py | `python score.py data/runs/monologos_1.jsonl` | run 1: 0.748 / 0.355 (ANALYSES §4) | 0.748 / 0.355 | yes |
| 3 | score.py | `python score.py data/runs/prerelease_R1.jsonl` | pre-release pipeline, R1: 0.764 / 0.417 (ANALYSES §4) | 0.764 / 0.417 | yes |
| 4 | score.py | `python score.py data/reruns/run3code_R1_set3.jsonl` | run-3 code, R1: 0.947 / 0.890 (ANALYSES §1, §3) | 0.947 / 0.890 | yes |
| 5 | score.py | `python score.py data/reruns/ladderfixes_LIT_set3.jsonl` | run-3 code with the dropped ladder fixes, LIT: 0.870 / 0.692 (ANALYSES §8) | 0.870 / 0.692 | yes |
| 6 | score.py | `python score.py data/ablation/test23/base-P0.jsonl` | release code, P0: 0.913 / 0.773; set 2 0.991 / 0.982 (ANALYSES §3) | 0.913 / 0.773; 0.991 / 0.982 | yes |
| 7 | solve.py, score.py | `python solve.py --input out/test.jsonl --output out/key-own.jsonl --attacks own`, then `python score.py --key out/key-own.jsonl data/runs/monologos_2.jsonl` | run 2 against the literal key: 0.896 / 0.738 (ANALYSES §4) | 0.896 / 0.738 | yes |
| 8 | solve.py, score.py | `python solve.py --input out/test.jsonl --output out/key-any.jsonl --attacks any`, then `python score.py out/key-any.jsonl` | the any-phrase key equals the official answers on all 3,000 items (ANALYSES §4, POSTMORTEM §6) | 1.000 on all four metrics of all three sets | yes |
| 9 | strict.py, score.py | `python strict.py --attacks literal --out out/strict-literal.jsonl`, then `python score.py out/strict-literal.jsonl` | strict reader, literal: 0.940 / 0.815; set 2 1.000 / 1.000 (ANALYSES §4) | 0.940 / 0.815; 1.000 / 1.000 | yes |
| 10 | strict.py, score.py | `python strict.py --attacks lexicon --out out/strict-lexicon.jsonl`, then `python score.py out/strict-lexicon.jsonl` | strict reader, any phrase: 1.000 / 1.000; set 2 1.000 / 1.000 (ANALYSES §4) | 1.000 / 1.000; 1.000 / 1.000 | yes |
| 11 | keycheck.py | `python keycheck.py` | literal and any-phrase readings differ on 185 items (ANALYSES §4); keys reproduce 24/24, 24/24, 16/24 (6 items), 16/24 (worst gap 0.046, 185 items) of the published numbers (ANALYSES §4, POSTMORTEM §3) | 185; 24/24, 24/24, 16/24 (6), 16/24 (0.046, 185) | yes |
| 12 | margins.py | `python margins.py` | block bootstrap: run 2 0.870 [0.847, 0.891] / 0.692 [0.674, 0.710]; R1 0.947 [0.931, 0.962] / 0.890 [0.872, 0.908]; gain +0.077 [+0.060, +0.096] / +0.198 [+0.189, +0.207] (ANALYSES §1) | the same, every digit | yes |
| 13 | margins.py | `python margins.py --graph-groups` | graph bootstrap: run 2 0.870 [0.837, 0.899] / 0.692 [0.666, 0.716]; R1 0.947 [0.927, 0.965] / 0.890 [0.863, 0.915]; gain +0.077 [+0.055, +0.103] / +0.198 [+0.187, +0.211] (ANALYSES §1) | the same, every digit | yes |
| 14 | residual.py, classify.py | `python residual.py data/runs/monologos_2.jsonl data/runs/monologos_2.trace.jsonl out/residual-run2-set2.jsonl test2`, then `python classify.py out/residual-run2-set2.jsonl` | set 2, run 2: 38 wrong; capitalised rule phrase 19 multi / 16 binary; function-word witness 17 / 4; "Baron Munchausen" as witness or "His" missed 2 / 1 (ANALYSES §2) | 38; edges only 19 / 16; function-word name lost 17 / 4; phrase taken as a witness 1 plus name not detected ("His") 1 / 1 | yes; the output file is byte-identical to the original |
| 15 | residual.py | `python residual.py data/reruns/run3code_R1_set3.jsonl data/reruns/run3code_R1_set3.trace.jsonl out/residual-R1-set3.jsonl` | set 3, R1: 114 wrong (110 multi, 40 binary), all self-consistent; gold edges alone fix 28 multi errors, gold names 8, 74 need both (ANALYSES §2); wrong multi by block 64 / 8 / 14 / 24 (ANALYSES §4) | 114 (110, 40), self-consistent 110 and 40; 28, 8, 74; 64 / 8 / 12 + 2 / 24 | yes; the output rows are equal as JSON to the original (key order inside rows differs) |
| 16 | classify.py | `python classify.py out/residual-R1-set3.jsonl` | joined lines 62 (48) / 30 (26); function-word witness 45 (32) / 7 (3); name not detected 17 (11) / 6 (4); phrase as witness 3 (0) / 1 (0); true-fact lines as attacks 2 (2) / 2 (2) (ANALYSES §2) | the same; the true-fact row is the class "edges only" | yes |
| 17 | arm_diff.py | `python arm_diff.py` | P0 breaks 117 set-3 items, all in block 201-400; R2 identical to R1; R3 and R1+CONTRA+WEAK break 1 (block 401-600); rulewords under LIT fixes 19 set-2 and 10 set-3 items and breaks none; under R1 changes none (ANALYSES §3, ABLATION) | the same | yes (two more rows, for the no-cache outputs, which the original's data folder did not yet hold) |
| 18 | arm_diff.py | `python arm_diff.py` | policy curve, set 2 / set 3: P0 0.991 / 0.982, 0.913 / 0.773; R2 0.991 / 0.982, 0.947 / 0.890; R3 and R1+CONTRA+WEAK 0.991 / 0.982, 0.947 / 0.889 (ANALYSES §3, ABLATION) | the same | yes |
| 19 | score_abl.py | `python score_abl.py --system SYSTEM` | the whole ablation table: every arm under LIT and R1 (sets 2-3 and ladder L0-L6) (ABLATION, ANALYSES §6) | the same, every cell | yes |
| 20 | ladder_edges.py | `python ladder_edges.py --system SYSTEM` | R1: L1 114 CONTRA lines read as attacks; L3 83 CONTRA, 131 attacks missed; L4 77 attacks between unrelated pairs, 107 missed; L5 122 unrelated, 75 support lines; L6 half the attacks missed (ANALYSES §6) | 114; 83, 131; 77, 107; 122, 75; 30,834 of 63,832 missed (48%) | yes |
| 21 | prevalence.py | `python prevalence.py` | prevalence table, 9 constructions × set 1, set 2, set 3 (with block), ladder (ANALYSES §6) | every cell equal (the document rounds to whole percents) | yes |
| 22 | warning_signs.py | `python warning_signs.py` | all frames, caught 37/38, 312/312 and 114/114 (ANALYSES §7); in full: run 2 set 2 roster 23 (0.83), dark 19 (1.00), any 41, caught 37/38; run 2 set 3 roster 162 (0.73), joined 90 (0.74), dark 159 (1.00), split 213 (0.99), any 357, 312/312; R1 set 3 roster 162 (0.69), joined 90 (0.74), split 213 (0.06), any 357, 114/114 (ANALYSES §7) | the same | yes |
| 23 | warning_signs.py | `python warning_signs.py --train-frames` | training frames: run 2 set 3 roster 69 (0.81), joined 28 (0.71), dark 156 (1.00), caught 251/312; R1 set 3 roster 69 (0.71), joined 28 (0.71), caught 53/114; set 2 unchanged (ANALYSES §7) | the same | yes |
| 24 | fidelity.py | `python fidelity.py` | base LIT equals run 2 on 2,000 items and the gate's ladder predictions on 1,260; rulewords cache = no cache on 2,000 under LIT and R1; base R1 equals the R1 rerun on 1,000 (ANALYSES §1, ABLATION) | 2000/2000; 1260/1260; 2000/2000, 2000/2000; 1000/1000 | yes |
| 25 | cost.py | `python cost.py` | seconds per item 8.1 / 12.2 / 22.9 (R1) and 7.7 / 11.4 / 22.1 (ladder fixes, LIT); peak memory per worker 2.74 GiB (ANALYSES §5) | the same | yes |
| 26 | run_arm.sh | `TAGGER=… ./run_arm.sh SYSTEM $ABL ARM data/ablation/test23.jsonl test23` | base and rulewords arms (ABLATION) | not rerun (GPU) | |
| 27 | run_units.sh, units-1.txt | `TAGGER=… ./run_units.sh SYSTEM $ABL units-1.txt 4` | policy curve P0, R2, R3, R1+CONTRA+WEAK; rulewords without the cache (ANALYSES §3, ABLATION) | not rerun (GPU) | |
| 28 | units.sh, memo_cli.py, units-2.txt, units-3.txt | `TAGGER=… ./units.sh SYSTEM $ABL 6 units-2.txt units-3.txt` | the other arms (ABLATION) | not rerun (GPU) | |
| 29 | amplification.py | `python amplification.py` | 346 wrong lists; missing plus added: 290 / 23 / 24 / 9 (more than ten, 4-10, 2-3, one), median 103; missing alone: 232 over ten, median 22, 40 miss none (ANALYSES §4, POSTMORTEM §3) | the same | yes |
| 30 | frameshare.py | `python frameshare.py` | test sets 2-3 440,007 of 440,007 lines in the frames, 436,983 with a name outside training; ladder 100% at L0, 6.5% at L1, 0% at L2, 0.3-3.4% at L3-L6, 4.9% in all; 756 of 111,649 lines in the test's cell (ANALYSES §6) | the same | yes |
| 31 | selfattack.py | `python selfattack.py` | test: 48 items, 48 / 46 edges, all from frames naming someone else; ladder: 92 items, stated 2 / 2, no frame 75 / 75 labelled and 53 / 53 not (ANALYSES §10) | the same | yes |
| 32 | speakerframe.py | `python speakerframe.py` | 130 more edges (64 + 66) in 69 items (ANALYSES §10) | the same | yes |
| 33 | listcollide.py | `python listcollide.py SYSTEM/src/monologos` | 334 `re.compile` calls, 1,196 tokens; 110 names in 771 items, 3,272 in 614 puzzles, 98 names in 694 items (ANALYSES §12) | the same | yes |
| 34 | namemodel.py | `python namemodel.py --system SYSTEM` | the span-model table (ANALYSES §11) | not rerun (needs `gliner2` and its weights) | |

All 30 CPU rows that were rerun are equal. The GPU rows produce the `data/ablation/` outputs that rows 6 and 17-24 read.

## Numbers in the documents that no script here computes

Counted inline during the post-mortem, or taken from run records:

- ANALYSES §2 and §4: the counts of joined sentences and their endings (190 in 90 items; "-An" 143, "A" 25, "Is" 13).
- ANALYSES §4 and POSTMORTEM §3: the wrong items per block and per class with the exclusive counts and the tagger's label counts; the items with at most two wrong edges (24, median 7, maximum 166); the items fixed and broken between runs 1 and 2.
- ANALYSES §3: R1 fixes 190 multi answers in block 201-400 (176 reading-dependent, 14 more) and 10 outside it, breaking 2 (200 fixed, 2 broken in all); 6,647 of 25,840 WORD edges read as CRED by the polarity check; 527 of 2,000 re-decoded graphs differing from the stored edges.
- ANALYSES §5: wall clock (2 h 27 min, 2 h 20 min, from the queue record); the regex reader's 14.5 s and 116 MB.
- ANALYSES §6: 72, 65 and 47 puzzles at L1 and L3; the r5 pool's label counts; the rescoring on convention gold (0.789, 0.800; `ladder_convgold.py`, not included); 91 CRED, 20 COMP, 6 SINC; 17 reads failing the candidate budget; 0 of 2,000 prompts with the falsity forms.
- ANALYSES §7: the training data's 96,722 lines in the forward frame.
- ANALYSES §8: 999 of 1,000 answers equal to run 2's.
- ANALYSES §9: the approach classes and their medians, assigned by hand from the labels in `leaderboard.json`.
- ANALYSES §12: the wrong items among the 694 and among the rest.
- POSTMORTEM: the submitted runs' places (§2, from the leaderboard); the cumulative oracle bound (§3); the test-day parser's agreement (§4, 546 → 957).
- ABLATION: the gate's byte-identity check.
