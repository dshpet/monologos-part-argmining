# Quantitative analyses

All analyses here were built on 17–20 Dec 2026, after the official results. The first reader and the key check (§4) were finished before the organisers released the test answers later on 17 Dec. Scores are against the official test answers (HF `michiel/argpart`, commit 7bb3138, published 17 Dec), which equal my reconstructed key on all 3,000 items.

Where a script in [`code/`](code/) reproduces a section, the section names it; numbers counted by hand are listed in [REPRODUCE](code/REPRODUCE.md#numbers-in-the-documents-that-no-script-here-computes). Binary = macro-F1; multi = strict accuracy (exact list). The decode policies (LIT, P0, R2, R1, R3) and most of the tagger's labels (PRED, WORD, CRED and others) are defined in [POSTMORTEM §1](POSTMORTEM.md#1-task-and-system-in-brief).

## 1. How certain the set-3 scores are

`code/margins.py --graph-groups`. Set 3 renders one attack graph several times: items n, n+200, n+400 and n+800 share a graph. The bootstrap therefore resamples graphs, with 10,000 draws. The 200 sibling groups and the 200 distinct graphs of block 601–800 are two strata, each drawn on its own.

| system | binary [95% CI] | multi [95% CI] |
|---|---|---|
| run 2 as submitted (LIT) | 0.870 [0.837, 0.899] | 0.692 [0.666, 0.716] |
| run-3 code, policy R1 | 0.947 [0.927, 0.965] | 0.890 [0.863, 0.915] |
| paired gain | +0.077 [+0.055, +0.103] | +0.198 [+0.187, +0.211] |

Resampling items within blocks of 200 (`code/margins.py` without the flag) treats the four sibling renderings as independent and gives narrower intervals (run 2: [0.847, 0.891] / [0.674, 0.710]); the graph-group intervals above are the ones to cite.

The decode has no run-to-run variation. The release code decoded set 3 under R1 again on 18 Dec, and all 1,000 answers equal the earlier R1 rerun (`code/fidelity.py`). The intervals are item sampling only. The other teams' scores are fixed numbers on the same items.

## 2. What separates the R1 rerun from 1.000

`code/residual.py` compares the system's trace graph (speakers, attack edges, claimers) with the reference solver's graph for every wrong item and names the first stage that differs; `code/classify.py` assigns classes. Every wrong answer is self-consistent: the grounded solver applied to the system's own graph gives the system's answer, so all errors are reading errors.

Set 1 is already 1.000 / 1.000. Set 2 (run 2, LIT; 38 wrong items):

| class | multi items | binary items |
|---|---|---|
| rule phrase with a capitalised word ("a Baron Munchausen"): its attack edges missed | 19 | 16 |
| witness named by a function word lost ("He", "a", "You", "Is", "The") | 17 | 4 |
| "Baron Munchausen" taken as a witness, "His" not detected | 2 | 1 |

Set 3 under R1 (114 wrong items: 110 multi, 40 binary). All but two multi errors involve the name list. An item can have several classes; the bracket counts items with that class only.

| class | multi (only) | binary (only) | blocks | mechanism |
|---|---|---|---|---|
| two fact lines read as one | 62 (48) | 30 (26) | 1–200, 801–1000 | a line ending in a determiner-like name is joined to the next: 190 joined sentences in 90 items, ending in "-An" (Ping-An, De-An: 143), "A" (25), "Is" (13), "My", "His" |
| witness named by a function word lost | 45 (32) | 7 (3) | all but 601–800 | most often "You" and "Is", then "Even", "In", "a", "On", "Oh", "So", "Ok", "Way", "One", "Ah", "To", "Do", "de", "e" |
| name not detected | 17 (11) | 6 (4) | mostly 1–200 | one edit from "said" or "this" (Sadi, Sajid, Samid, Saide, Siad, Saida, Thies); also "Okay", "Can", "His", "Per" |
| a phrase taken as a witness | 3 (0) | 1 (0) | | "Baron Munchausen", "Milky Way" |
| true-fact lines read as attacks | 2 (2) | 2 (2) | 401–600 | e.g. "Witness Vilho says that Ice is the solid state of water", beside a witness named Ice |

Replacing one part of the reading with the truth shows where the errors sit: the true edges alone fix 28 of the 110 multi errors, the true names alone fix 8, and the other 74 need both. Each class maps to one ablation switch ([ABLATION](ABLATION.md)): `nojoin`, `slotnames`, `nogarble`, `rulewords`. With the real code, the five switches together under R1 fix 108 of the 110 and break none (0.997 / 0.998). The two left are the true-fact lines in the last row of the table, whose subject is also a witness's name; R1 counts them as attacks on that witness, with or without the switches.

## 3. Where the reading mattered: the policy curve

Under the reference solver, the literal and any-phrase readings give different answers on exactly 185 items, all in set-3 block 201–400. In that block R1 fixes 190 multi answers: the 176 reading-dependent items it gets right, and 14 more that the literal reading would have got right only with the comma list read correctly. Outside the block R1 fixes 10 items and breaks 2 (block 401–600).

The same release code decoded under nested policies (decoded by `code/run_units.sh` over `code/units-1.txt`; scores and item-level differences by `code/arm_diff.py`):

| policy | labels added | set 2 binary / multi | set 3 binary / multi | set 3 against R1 |
|---|---|---|---|---|
| LIT | PRED | 0.957 / 0.962 | 0.870 / 0.692 | |
| P0 | + WORD | 0.991 / 0.982 | 0.913 / 0.773 | 117 items broken, all in block 201–400 |
| R2 | + SINC, CRED, BIAS, INCONS | 0.991 / 0.982 | 0.947 / 0.890 | identical answers |
| R1 | + COMP | 0.991 / 0.982 | 0.947 / 0.890 | |
| R3, R1+CONTRA+WEAK | + CONTRA (+ WEAK) | 0.991 / 0.982 | 0.947 / 0.889 | 1 item broken (block 401–600) |

WORD alone gives all of the set-2 gain, where both readings share one gold, so part of the broad policies' gain comes from making up for extraction errors. On set 3 WORD closes about 56% of the binary gap (0.043 of 0.077) and 41% of the multi gap (0.081 of 0.198) between LIT and R1; the credibility labels carry the rest. For the off-rule lie phrases of block 201–400 the tagger splits probability between WORD and CRED: "unworthy of belief", "not to be believed" and "not worthy of belief" get CRED as their top label, and even where WORD is the top label, the rule-based polarity check reads 6,647 of 25,840 such edges in the block (26%), negated virtues such as "not truthful", "unreliable" or "dishonest", as CRED and overrides the tagger. P0 drops those edges and R2 keeps them. COMP, CONTRA and WEAK together change one answer.

The curve is a rerun. Re-decoding the stored R1 trace by label was not faithful (527 of 2,000 graphs differed from the stored edges), because the pipeline's rules and polarity guard decide edges beyond the tagger's label.

## 4. Failure classes of the submitted run

### The reference key

`code/keycheck.py` scores runs 1 and 2 against candidate keys and compares them with the 24 numbers the organisers published for those runs (4 metrics × 3 sets × 2 runs). This was done before the official answers appeared.

| key | published numbers reproduced | items differing from the any-phrase key |
|---|---|---|
| any lie phrase from any rule counts | 24/24 | 0 |
| any real lie phrase counts, nonsense rule words only in their own item | 24/24 | 0 |
| own rule phrases plus the 41 training phrases | 16/24 | 6 |
| own rule phrases only (literal) | 16/24 (worst gap 0.046) | 185 |

A third reader written from scratch afterwards (own regexes, grounded labelling by IN/OUT propagation, no shared code) also equals the any-phrase key on all 3,000 items; it is not in the release. The official answers, published later, equal it too.

### By block

Set 3 is built in blocks of 200 items, one construction each; items n, n+200, n+400 and n+800 share one graph, and block 601–800 holds distinct graphs.

| block | run 1 binary / multi wrong | run 2 binary / multi wrong | run 2 causes (items) |
|---|---|---|---|
| set 1 | 0 / 0 | 0 / 0 | all answered by the certified router |
| set 2 | 61 / 315 | 21 / 38 | "Baron Munchausen" 20, function-word names 18 |
| set 3, 1–200 quote frame | 48 / 145 | 32 / 66 | quote frame 62, line joins 42, function words 13 |
| set 3, 201–400 phrase lists | 56 / 199 | 56 / 198 | comma rule 152, off-rule phrases 184 |
| set 3, 401–600 true-fact distractors | 42 / 148 | 5 / 16 | function words 12, "Baron" 4 |
| set 3, 601–800 nonsense names and words | 0 / 0 | 0 / 0 | |
| set 3, 801–1000 trust distractors | 45 / 153 | 11 / 28 | line joins 17, function words 12, "Baron" 4 |

Block 201–400 holds 198 of the 308 set-3 multi errors. Against a literal key, run 2 still gets only 48 of its 200 multi answers right there: the block is lost under either reading.

### By class (run 2, 350 wrong items)

"Exclusive" assigns each item to the first class in table order. One item, set 3's 0492, is in no row: the witness "Way" was merged into "the Milky Way".

| class | items | exclusive | mechanism |
|---|---|---|---|
| comma in the rule | 152 | 152 | the rule regex captures up to the first comma, full stop or semicolon followed by a space; the other listed phrases are tagged WORD (22,340 lines) or CRED (2,113), and LIT counts only PRED |
| off-rule phrases | 184 | 46 | lines with an unlisted lie phrase: 3,152 tagged WORD, 134 CRED, 9 PRED; the tagger read them right and LIT dropped them |
| "a Baron Munchausen" | 53 | 32 | the capitalised run becomes a person; nothing protects the rule phrase's words, so the line reads "Ace is a Aaron" and no rule or PRED label fires; 17 of the 21 set-2 binary errors |
| function-word names | 68 | 52 | four name filters drop "He", "The", "Is", "You", "Even", "Okay" and lower-case "a"; the speakerless attack goes to the top-scoring speaker, often the target itself, and self-attacks are kept |
| quote frame | 62 | 50 | "Sadi", "Thies", "Saida" are one edit from "said"/"this" and fail the garble filter (the typo filter of the post-mortem); the frame `"…", says witness X` has no speaker-slot rescue |
| line joins | 42 (+17 on trust lines) | 17 | `dangle_join` and `DANGLING` match a line-final article case-insensitively at a word boundary, so "Hai-An", "Min-A", "My" join the next line ("Hai-An Witness Tamāra") |

Binary: 125 binary errors, 4 of them binary-only (line joins inside the binary prompt). The claimers (the witnesses who state the claim) in the trace equal the key's in all 125, so claim detection caused none. In set 3, 73 of 104 binary errors are "yes" for a gold "no": missing attacks leave a claimer believed.

### Amplification

`code/amplification.py`. Counting names missing plus names wrongly added, 290 of the 346 wrong multi answers are more than ten names off, 23 are 4–10 off, 24 are 2–3 off and 9 are one off; the median is 103. Names missing alone: 232 answers miss more than ten, the median is 22, and 40 miss none. The 24 items with at most two wrong edges are still a median of 7 names off (maximum 166).

### Run 1 to run 2

On multi, run 2 fixed 278 set-2 and 344 set-3 items and broke 1 and 7. On binary it fixed 40 and 97 and broke 0 and 10. The work between 8 and 11 Dec raised set-3 strict accuracy by 0.34, mostly in the true-fact and trust blocks; block 201–400 went from 199 to 198 wrong. Run 3's changes moved 0 of 3,000 answers.

### Counterfactuals (set 3)

`code/score.py` computes the leaderboard metrics for each prediction file.

| system | binary / multi | note |
|---|---|---|
| run 2 as submitted (LIT) | 0.870 / 0.692 | official |
| run 2 against a literal key | 0.896 / 0.738 | what run 2 would have scored had the gold been literal |
| pre-release pipeline, policy R1 (the 1 Dec R1 slot, frozen before the test) | 0.764 / 0.417 | compliant, never sent |
| run 1 pipeline, LIT | 0.748 / 0.355 | official |
| run-3 code, policy R1 | 0.947 / 0.890 | against run 2: multi fixed on 200 items, broken on 2; wrong multi by block 1–200 / 201–400 / 401–600 / 801–1000 = 64 / 8 / 14 / 24 (run 2: 66 / 198 / 16 / 28) |
| run-3 code, policy P0 | 0.913 / 0.773 | section 3 |
| run-3 code with the dropped ladder changes, LIT | 0.870 / 0.692 | section 8 |
| run 2 with each class repaired by the true edges (cumulative oracle) | +off-rule 0.884 / 0.734; +comma 0.924 / 0.860; +"Baron" 0.944 / 0.886; +function words 0.955 / 0.924; +quotes and joins outside trust lines 0.992 / 0.986 | upper bound |
| strict reader of the organiser frames, literal (144 lines as sealed, written from the test) | 0.940 / 0.815 (set 2: 1.000 / 1.000) | sealed on 8 Dec, not submittable |
| same reader, any phrase | 1.000 / 1.000 (set 2: 1.000 / 1.000) | sealed on 8 Dec, not submittable |

The pre-release pipeline under R1 scores well below the run-3 code under R1. The broad-reading result needed both the work of 8–11 Dec and the broad reading.

## 5. Cost

`code/cost.py`.

| | run-3 code, R1 | run-3 code with the ladder changes, LIT |
|---|---|---|
| set-3 items (two prompts each, median 292 fact lines) | 1,000 | 1,000 |
| wall clock, one RX 7900 XTX, 50 workers of 20 items run in turn | 2 h 27 min | 2 h 20 min |
| seconds per item, median / p90 / max | 8.1 / 12.2 / 22.9 | 7.7 / 11.4 / 22.1 |
| peak memory per worker | 2.74 GiB | 2.74 GiB |

The independent regex reader that produced the reconstructed key answers all 3,000 test items in 14.5 s on one CPU core (116 MB). It was written with the test inputs in view.

## 6. Did the ladder contain the test's failure triggers?

`code/prevalence.py`. Share of items containing each construction that broke the test runs, in the test sets and in the ladder sample (1,260 puzzles, 180 per level L0–L6):

| construction | set 1 | set 2 | set 3 | ladder |
|---|---|---|---|---|
| quote frame line (`"…", says witness W`) | 0% | 0% | 20% (block 1–200: 100%) | 0% |
| `says they trust` line | 0% | 0% | 20% (block 801–1000: 100%) | 0% |
| several phrases listed in the rule | 0% | 0% | 15% (block 201–400: 76%) | 5% (L4–L6) |
| capitalised word in the rule phrase | 0% | 2% | 3% | 0% |
| witness named by a function word | 0% | 8% | 19% (24% of each block with real names) | 2.5% |
| line ending in a determiner-like word | 0% | 0% | 8% (block 1–200: 31%) | 6% |
| name one edit from "said"/"this" | 7% | 6% | 10% | 4% |
| attack phrase other than the rule's own | 0% | 0% | 19% (block 201–400: 94%) | 84% |
| over 100 fact lines | 0% | 65% | 100% | 15% |

Three set-3 constructions never occur in the ladder sample, and function-word names are 8 times rarer there. Its rules that list several phrases have one wording ("dishonest, unreliable or not to be believed", 61 puzzles).

`code/frameshare.py`. The template itself was rare on the ladder. All 440,007 testimony lines of test sets 2–3 are in the organisers' two frames (`Witness W says that …` or `… says they trust …`, and `"…", says witness W`). In the ladder sample the share is 100% at L0, 6.5% at L1, 0% at L2, and 0.3% to 3.4% at L3–L6: 4.9% of all testimony lines. The test's cell is the frame filled with an unseen name: 436,983 of the 440,007 lines name a witness outside the 474 training names. The ladder's L0, its only level in the frame, kept the training names, and the levels that changed names left the frame: 756 of the ladder's 111,649 lines (0.7%) are in that cell. The gated sample was scored by level, and levels added changes cumulatively, so this cell had no score of its own.

Above L0 the ladder trained and gated a reader of model-written prose, so a template-first reading had almost nothing to win there, and the heuristics for prose had almost nothing to lose. The ladder did contain paraphrased attacks (84%), but its gold for each policy is derived from its own edges, so it scored each reading against itself.

Release code on the ladder, each policy against its own gold (multi strict; edge errors by `code/ladder_edges.py`):

| level | LIT | R1 | main R1 edge error |
|---|---|---|---|
| L0 | 1.000 | 1.000 | none |
| L1 | 0.906 | 0.761 | 114 counter-claim (CONTRA) lines read as attacks |
| L2 | 0.994 | 0.989 | none to speak of |
| L3 | 0.883 | 0.717 | 83 CONTRA lines read as attacks; 131 attacks missed |
| L4 | 0.733 | 0.733 | 77 attacks between unrelated pairs; 107 attacks missed |
| L5 | 0.683 | 0.672 | 122 attacks between unrelated pairs; 75 support lines read as attacks |
| L6 | 0.094 | 0.144 | half the attacks missed in very long items (17 reads fail the candidate budget) |

On its own ladder the broad reading looked no easier than the literal one, and worse at L1 and L3. The cause is the boundary between disputing a statement (CONTRA, no attack under R1) and calling a witness's testimony false (an attack):

1. The ladder sample's gold predates my 4 Dec convention that falsity lines such as "B's testimony is false" are attacks by default. It labels bare falsity lines CONTRA. Of the 72 L1 and L3 puzzles right under LIT and wrong under R1, 65 have a line like "Aaron claimed that what Adalyn stated was untrue" read as an attack, and in 47 it is the only edge error.
2. The training data applied the convention narrowly: named falsity templates moved to attacks ("what Y said is untrue" is labelled an attack, CRED or CONTRA, in the training pool) while other wordings ("not true", "not the truth") did not. The shipped tagger still splits the boundary by wording.
3. Rescored on convention gold (an internal script, not released: it needs research code outside the system release), R1 rises from 0.761 to 0.789 at L1 and from 0.717 to 0.800 at L3, still below LIT (0.906, 0.883). The remaining losses are missed attacks: 91 CRED (mostly "What Y asserted is not the truth"), 20 COMP, 6 SINC.

The test never uses these forms (0 of 2,000 set 2–3 prompts).

## 7. Label-free warning signs

`code/warning_signs.py`. Four checks need only the test inputs and the system's own output:

- roster: a name in a `Witness W says` or `says witness W` slot is missing from the graph's speakers;
- joined: one trace sentence holds two fact lines;
- dark: fewer than half of the lines shaped "X is <phrase>" became attack edges;
- split: the LIT and R1 decodes of the same run disagree (the CLI decodes both in one run).

With only the frame of the organisers' training data (`Witness W says that …`, all 96,722 lines of its 3,000 items; `--train-frames`), which is what a team could have written before the test:

| run, set | wrong items | roster | joined | dark | split | wrong items caught |
|---|---|---|---|---|---|---|
| run 2, set 2 | 38 | 23 (0.83) | 0 | 19 (1.00) | not run | 37 / 38 |
| run 2, set 3 | 312 | 69 (0.81) | 28 (0.71) | 156 (1.00) | 213 (0.99) | 251 / 312 |
| run-3 code R1, set 3 | 114 | 69 (0.71) | 28 (0.71) | 0 | 213 (0.06) | 53 / 114 |

Each cell gives the items flagged and, in brackets, the share of them that were wrong. With the test's own frames added (the quoted form `"…", says witness W`), the checks catch 37 / 38, 312 / 312 and 114 / 114.

Roster and joined find reading failures. Dark and split measure how much the answer depends on the reading: they show the size of the bet, and say nothing about which side is right. On run 2 the split check marks 213 items (21% of set 3), and run 2 got 211 of them wrong. The checks were written after the errors were known; their recall on the data they were designed from does not show what they would catch on new data.

## 8. The dropped ladder fixes

Run 3 shipped without the ladder lane's last changes. Rerun after the deadline on set 3 under LIT (`code/score.py` on the rerun output), that tree gives the same answers as run 2 on 999 of 1,000 items and the same scores, 0.870 / 0.692; on the one changed item both answers are wrong.

## 9. Other teams' approaches

Source: the organisers' leaderboard of 17 Dec 2026 (one-line approach label per run, 59 runs, 45 compliant) and the two teams with public papers and code. Approach classes are assigned from the one-line labels, so they are coarse; "neurosymbolic" hides whether the front end is a regex, a prompted model or a trained one.

Compliant runs by approach class, set 3:

| class | runs | median binary | range | median multi | range |
|---|---|---|---|---|---|
| rule/regex parser + solver | 3 | 0.940 | 0.554–0.985 | 0.815 | 0.583–0.978 |
| "neurosymbolic" (no detail) | 2 | 0.954 | 0.940–0.967 | 0.875 | 0.815–0.934 |
| hybrid rules + model + solver (includes Monologos) | 4 | 0.870 | 0.748–0.882 | 0.603 | 0.355–0.692 |
| fine-tuned extractor + solver | 6 | 0.792 | 0.722–0.919 | 0.507 | 0.357–0.833 |
| prompted model extractor + solver | 19 | 0.723 | 0.494–0.935 | 0.326 | 0.002–0.828 |
| model end-to-end, no solver | 11 | 0.599 | 0.429–0.706 | 0.000 | 0.000–0.057 |

- A deterministic solver behind the extractor is the clearest dividing line. With one, 34 compliant runs have a median of 0.828 binary; without one, 11 runs have a median of 0.599 / 0.000, and none exceeds 0.706 / 0.057. Six teams (two of them non-compliant) submitted runs with and without a solver; the solver run scored higher for five of them and tied on binary for the sixth.
- Within the solver-based classes the ranges overlap widely, so the class label predicts little. The one-line labels of compliant extractors name models from 0.6B to 4B, and size does not order the results.
- A perfect literal reader scores 0.940 / 0.815 on set 3 (the literal key scored against the official answers). Two compliant runs score exactly that to seven digits; five compliant runs score above it on multi-label. Scores alone do not identify a run's reading: an imperfect literal reader can agree with the official answers on more items, as the ablation's literal arm does (0.819).
- Both public system descriptions send one line or a short chunk at a time to a language model (a fine-tuned 7B extractor in one, a prompted 4B extractor in the other) and hand the graph to an exact solver. One records, from the released test inputs and before the results, the same open question about off-rule attack phrases and the same 46 binary / 185 multi items at stake, and plans to ask the organisers and to cover both readings with two runs. The other re-extracts every sentence on which its binary-prompt and multi-prompt graphs disagree.

Monologos differs from the public descriptions in its lexicon-trained pair tagger and its rule-based reading layer; the comparison cannot isolate which design choice mattered, since the other teams' descriptions are mostly one line long.

## 10. Where the self-attacks came from

`code/selfattack.py`, `code/speakerframe.py`. Every predicted self-attack edge in the base arm's LIT traces (the release code, decoded as run 2) is traced to the sentence that produced it and classified by that sentence's original line, before placeholder names are substituted. There are three cases: the line is in an organiser frame that names the witness as both speaker and target (stated); the frame names someone else as the speaker; or the line has no organiser frame (generated free wording, checked against the row's labelled edges). The second column counts items; the other columns count self-attack edges, split by binary and multi-label prompt.

| input | items with a self-attack | edges: stated | edges: frame names someone else | edges: no frame, labelled | edges: no frame, not labelled |
|---|---|---|---|---|---|
| test sets 2–3 (binary / multi prompts) | 48 | 0 / 0 | 48 / 46 | — | — |
| ladder sample (binary / multi prompts) | 92 | 2 / 2 | 0 / 0 | 75 / 75 | 53 / 53 |

The organisers state that the graphs are acyclic, so all 94 test edges are errors. In every one the speaker slot holds a function word (You 30, Is 24, a 17, He 10, His 7, The 6): the reader dropped that name and credited the line to its own target, as in `Witness He says that Fjalar is not to be trusted` read as Fjalar → Fjalar. The same check over all test edges finds 130 more (in 69 items) whose assigned speaker differs from the frame's speaker, mostly on joined lines and hyphenated names; these were not checked against the answers.

A check of provenance (does the line's frame name this speaker?) removes the 94 test edges and keeps the 4 ladder self-attacks the lines state ("Witness Thomas says that Thomas is a fabricator"); the 256 self-attacks read from free wording on the ladder (150 of them labelled) have no frame and are outside its reach. Removing a wrong edge leaves the dropped witness's true edge (He → Fjalar) missing, so on its own the check repairs few answers. Reading the slot repairs them; the slot-names switch fixes 42 / 52 items ([ABLATION](ABLATION.md)). A flagged line is best sent to the strict template reader rather than deleted.

## 11. Would a span model have found the names?

`code/namemodel.py`. During development a span model, GLiNER2.5 (fastino/gliner2.5-multi-v1, 0.29B), was compared with the rule-based name pass. It scored below the rules on my own sets, and instead of running it, its disagreements were turned into rules. I ran it after the deadline on test lines in the organisers' frames, sorted into classes with the system's own predicates: a function word, a name the garble filter treats as a slip of a frame word ("said", "this", "there" and others; one letter dropped, doubled or swapped), and a hyphenated name ending in "-An"/"-A". Up to 150 slot occurrences per class are drawn at random (seed 0). A slot counts when a returned person span covers it exactly, or overlaps it.

| slot name | occurrences in sets 2–3 | sample (distinct names) | exact, threshold 0.5 | overlap, 0.5 |
|---|---|---|---|---|
| ends in "-An"/"-A" (Zhen-An, Min-A) | 441 | 150 (45) | 149 | 150 |
| garble filter (Saide, Sadi, Thies, Samid, Theres) | 117 | 117 (16) | 93 | 116 |
| function word (You, Is, On, Okay, a, My, He) | 154 | 150 (13) | 6 | 26 |
| control: an ordinary name | 288,116 | 150 (150) | 141 | 147 |

Threshold 0.3 changes only the function words (7 exact, 34 overlap). On six non-name uses of the same words ("Do you think that Ania is a liar?", "He says that Ania is a liar", "It is said that Ania lies" and three more) it does not mark the probe word as a person. The samples repeat names (13 distinct function words in 150 lines). The model recognises hyphenated names and frame-like names in context, and it does not recognise a pronoun or article in the speaker slot. Two of the three classes failed before name recognition, in the line joiner and the garble filter, so the model would have helped only if those steps had deferred to it. Function-word names are settled by the frame's slot.

## 12. The reader's own words in name slots

`code/listcollide.py`. A static scan of the system's answer path (`src/monologos/*.py` of the system release, without the generator and the stress tool) finds 334 `re.compile` calls and string collections (five or more short literals, or a split string) holding 1,196 distinct whitespace tokens. The scan misses regex alternatives, short lists, dictionaries and the JSON word lists, and includes some lists off the answer path.

| | distinct names containing a list token | items or puzzles with such a name |
|---|---|---|
| test sets 2–3, witness slots | 110 | 771 of 2,000 |
| ladder sample, labelled speakers | 3,272 | 614 of 1,260 |
| test names whose tokens occur in no ladder name | 98 | 694 of 2,000 |

The 694 items hold 214 of run 2's 346 wrong multi-label answers: 31% of them are wrong against 10% of the other 1,306 (set 2: 26 of 266 against 12 of 734; set 3: 188 of 428 against 120 of 572). The ladder did put list words into names: titles ("Judge", "Officer"), particles ("van"), the word names of the name battery ("Grace", "Will", "Honor") and a few frame words in prose levels ("That", "Says", "Lying"). The 98 test names it never produced include He, The, a, An, Is, You, My, Okay, Do, To, On, In, Said, Lie, Lies, Stole, Innocent and Mentor; 16 of them (Al, March, Said, Here and others) have no wrong item. These are candidate collision tests, not demonstrated failures: a list word acts only where its predicate looks at that position.

The test's names come from a large Latin-script list of world names: every one of the 271 items with a function-word witness (the words listed in `code/prevalence.py`) also has hyphenated romanised names (Chuan-Fu, Dong-Wook) and names with diacritics. Romanisation is where many short names coincide with English words (He, Du, An, Mi, Do, My, So, In, On, You). The name battery wrote Chinese, Ukrainian, Arabic, Hindi and Greek names in their own scripts, and its single-letter names left out A, I, O and U because they read as words. Whether the organisers chose the colliding names on purpose is not known.

## Not run

A plain-model baseline on the test (a local model answering the prompt, or listing the graph for the solver) was not run. Early in the project a 4B model on CPU scored 0.967 / 0.900 on 30 training puzzles by extraction (about 6 minutes per puzzle) and 0.375 / 0.00 on 10 by direct answers (binary accuracy 0.40). Set-3 puzzles have a median of 292 fact lines against 32 in set 1, so a test sample large enough to report needs many GPU hours.
