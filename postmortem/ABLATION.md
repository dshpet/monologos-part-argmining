# Heuristic ablation

Built on 17–19 Dec 2026, after the official results, using the test answers the organisers released with them.

What did each reading heuristic built for messy text cost on the test, what did it buy on my own ladder, and what would the system score with all of them off?

The code is the release code with one added switch, `PART_ABL`, a comma-separated list of arms that is empty by default. With it empty, the output is byte-identical to submitted run 2. Run scripts: `code/run_arm.sh`, `code/run_units.sh` and `code/units.sh` (GPU); LIT and R1 scores: `code/score_abl.py`; the other policies and item-level differences: `code/arm_diff.py`.

| arm | what changes |
|---|---|
| base | nothing (the submitted configuration) |
| rulelist | the rule's whole comma list is its phrase ("a faker, not believable" becomes "a faker or not believable"); rules and the polarity guard accept any listed phrase |
| nojoin | no line is joined to the next for ending on a determiner (`dangle_join`, the `DANGLING` tail) |
| nogarble | no name is dropped for being one edit from "said" or "this" |
| slotnames | the word in a `Witness W says` or `, says witness W` slot is a name (passed as the item's roster) |
| rulewords | the capitalised words and runs of the rule phrase are never names ("a Baron Munchausen") |
| all | all five together: a template-first reading |

Each arm is decoded under LIT (the submitted policy) and R1 (any attack word and the credibility labels). Test sets 2–3 (2,000 items) are scored against the official answers. The ladder sample (1,260 puzzles, 180 per level L0–L6) is scored against gold derived from each row's edges under the same policy. Arms share tagger scores through a disk cache; one arm decoded with and without the cache gives identical answers and traces on all 2,000 items under both policies. The decoder is single-threaded and a whole arm took 4–5 hours, so arms run as one process per arm and policy, several at a time.

## Fidelity

`code/fidelity.py`. The base arm reproduces submitted run 2 on all 2,000 items of sets 2–3, and the pre-release gate's ladder predictions on all 1,260 puzzles. Its R1 decode of set 3 equals the earlier R1 rerun on all 1,000 items, so the decode is deterministic.

## Results

Multi-label strict accuracy on the ladder; binary macro-F1 ("F1") and strict accuracy ("exact") on sets 2–3.

| arm | policy | set 2 F1 | set 2 exact | set 3 F1 | set 3 exact | L0 | L1 | L2 | L3 | L4 | L5 | L6 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| base | LIT | 0.957 | 0.962 | 0.870 | 0.692 | 1.000 | 0.906 | 0.994 | 0.883 | 0.733 | 0.683 | 0.094 |
| base | R1 | 0.991 | 0.982 | 0.947 | 0.890 | 1.000 | 0.761 | 0.989 | 0.717 | 0.733 | 0.672 | 0.144 |
| rulelist | LIT | 0.957 | 0.962 | 0.882 | 0.707 | 1.000 | 0.906 | 0.994 | 0.883 | 0.728 | 0.683 | 0.094 |
| rulelist | R1 | 0.991 | 0.982 | 0.947 | 0.887 | 1.000 | 0.761 | 0.989 | 0.717 | 0.733 | 0.672 | 0.144 |
| nojoin | LIT | 0.957 | 0.962 | 0.900 | 0.741 | 1.000 | 0.906 | 0.994 | 0.883 | 0.733 | 0.661 | 0.094 |
| nojoin | R1 | 0.991 | 0.982 | 0.978 | 0.939 | 1.000 | 0.761 | 0.989 | 0.717 | 0.733 | 0.656 | 0.144 |
| nogarble | LIT | 0.957 | 0.962 | 0.873 | 0.698 | 1.000 | 0.906 | 0.994 | 0.883 | 0.733 | 0.683 | 0.100 |
| nogarble | R1 | 0.991 | 0.982 | 0.951 | 0.896 | 1.000 | 0.761 | 0.989 | 0.717 | 0.733 | 0.672 | 0.144 |
| slotnames | LIT | 0.966 | 0.980 | 0.879 | 0.734 | 1.000 | 0.900 | 0.994 | 0.878 | 0.728 | 0.661 | 0.094 |
| slotnames | R1 | 1.000 | 1.000 | 0.960 | 0.942 | 1.000 | 0.756 | 0.989 | 0.711 | 0.733 | 0.650 | 0.144 |
| rulewords | LIT | 0.989 | 0.981 | 0.887 | 0.702 | 1.000 | 0.906 | 0.994 | 0.883 | 0.733 | 0.683 | 0.094 |
| rulewords | R1 | 0.991 | 0.982 | 0.947 | 0.890 | 1.000 | 0.761 | 0.989 | 0.717 | 0.733 | 0.672 | 0.144 |
| all | LIT | 0.998 | 0.999 | 0.941 | 0.819 | 1.000 | 0.900 | 0.994 | 0.878 | 0.722 | 0.644 | 0.100 |
| all | R1 | 1.000 | 1.000 | 0.997 | 0.998 | 1.000 | 0.756 | 0.989 | 0.711 | 0.733 | 0.633 | 0.144 |

A unit is one arm decoded on one data set under one policy. Every unit has the same 17 fallback answers on the ladder as the base arm (19 for base LIT) and none on sets 2–3. Two units of the first pass, slotnames LIT on sets 2–3 and all R1 on the ladder, ran while another process shared the GPU and ended with GPU-error fallbacks; both were rerun alone, and the table gives the reruns.

The next table runs the base arm under further policies (the policy curve), on sets 2–3 only. The policies are defined in [POSTMORTEM §1](POSTMORTEM.md#1-task-and-system-in-brief).

| arm | policy | set 2 F1 | set 2 exact | set 3 F1 | set 3 exact |
|---|---|---:|---:|---:|---:|
| base | P0 | 0.991 | 0.982 | 0.913 | 0.773 |
| base | R2 | 0.991 | 0.982 | 0.947 | 0.890 |
| base | R3 | 0.991 | 0.982 | 0.947 | 0.889 |
| base | R1+CONTRA+WEAK | 0.991 | 0.982 | 0.947 | 0.889 |

## Item by item on set 3

`code/arm_diff.py`. An item counts as right when both its answers match; fixed / broken against the base arm under the same policy.

| arm | LIT | R1 | where (set-3 block) |
|---|---|---|---|
| rulelist | 15 / 0 | 0 / 3 | 201–400 |
| nojoin | 53 / 0 | 53 / 0 | 1–200, 801–1000 |
| nogarble | 6 / 0 | 6 / 0 | 1–200 |
| slotnames | 42 / 1 | 52 / 1 | all blocks but 601–800 (under LIT, not 201–400 either) |
| rulewords | 10 / 0 | 0 / 0 | 1–200, 401–600, 801–1000 |
| all | 131 / 0 | 112 / 0 | all blocks but 601–800 |

On set 2 the five switches together fix 37 items under LIT and 18 under R1, and break none.

## What the results say

- **The comma fix alone is small.** Reading the rule's whole comma list gains 15 set-3 items under LIT (0.692 → 0.707), although 152 items carry a comma rule. That is mainly because 138 of them also carry other rules' lie phrases, which LIT drops whatever the rule says. R1 already counts the listed phrases through the tagger's relation label, so there the fix gains nothing and costs 3 items (215, 272, 373). In those three the newly matched phrase sits on a line whose function-word speaker ("Is", "His") is lost, so the line is credited to its own target as a self-attack. With slot names on as well (`all`), the three are right. Against the official answers the comma bug mattered only together with the literal reading.
- **Article joins and slot names carry most of the gain.** No article joins fixes 53 items under either policy (blocks 1–200 and 801–1000); slot words read as names fix 42 under LIT and 52 under R1, each with one item broken.
- **Rule words matter only under LIT.** The rulewords arm fixes 19 set-2 items (the capitalised rule phrase "a Baron Munchausen" read as a witness) and 10 in set 3 under LIT. Under R1 it changes no answer: R1 finds those edges by their relation label, whatever the rule phrase says.
- **The template-first reading nearly solves set 3.** With all five switches under R1 the release code answers 998 of 1,000 set-3 items and all of set 2. The two items left (468 and 491) fail the same way without the switches and are right under LIT. In both, the subject of a true-fact line is also a witness's name ("Witness Vilho says that Ice is the solid state of water" beside a witness named Ice; "Witness Tadeja says that An electron has a negative electric charge" beside a witness named An); R1 counts the tagger's label on that line as an attack on the witness. Under LIT the same switches give 0.941 / 0.819; the literal reading costs the rest. With the real tagger this fixes 108 of the 110 multi-label errors of the R1 rerun that the oracle analysis traced to reading ([ANALYSES §2](ANALYSES.md#2-what-separates-the-r1-rerun-from-1000)).
- **The heuristics gained a few hard puzzles.** On the ladder, all five switches under LIT lose 1 puzzle of 180 at L1 and L3, 2 at L4 and 7 at L5, and gain 1 at L6; under R1 they lose 1 at L1 and L3 and 7 at L5. The loss comes from the two switches that take the template literally: no article joins (4 puzzles at L5 under LIT) and slot names (1 to 4 per level). L4 puzzles are adversarial within the stated rules (noise, homoglyphs, JSON layouts, idioms, thousands of witnesses); L5 puzzles go beyond them (cycles, self-attack, joint testimony, no claimer); L6 combines four or more hard factors at once (seven in its covering array). The only clear loss, 7 puzzles to 0 at L5 (sign test p ≈ 0.016), is on puzzles beyond the stated rules; within them the switches lose 1 or 2 per level. Against those few puzzles the heuristics cost 131 set-3 and 37 set-2 items under the submitted policy.
- **On the ladder the base arm scores lower under the broad reading** than under the literal one at L1 and L3. The cause is the ladder's gold for falsity lines, which predates my own label convention; see [ANALYSES §6](ANALYSES.md#6-did-the-ladder-contain-the-tests-failure-triggers).
- The policy rows are discussed in [ANALYSES §3](ANALYSES.md#3-where-the-reading-mattered-the-policy-curve).

The ablation switches parser heuristics only. The tagger, the lexicon and the generators have no arm without them.
