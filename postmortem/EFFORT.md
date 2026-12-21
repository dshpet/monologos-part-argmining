# Effort against value

Where the effort of the Monologos entry went between 25 Nov and the submission of run 3 (12 Dec 2026), and what each part was worth on the test. Built on 18 Dec, after the official results. Values are set-3 binary macro-F1 / multi-label strict accuracy unless a row says otherwise; post-deadline reruns are reported by score only. The decode policies (LIT, P0, R1) and the labels (WORD, CRED) are defined in [POSTMORTEM §1](POSTMORTEM.md#1-task-and-system-in-brief).

## Measures

| measure | source | how |
|---|---|---|
| logged decisions | my decision log, 25 Nov – 12 Dec, lines naming PART | assigned to a component by keyword |
| log units | the entry's working log (1,055 headings and top-level bullets) | same keyword rules; GPU flag = the unit names GPU work, rented GPUs, the GPU queue or training |
| spend | metered API usage file and 28 cost lines in the working log; rented cloud-GPU invoices as logged | one double count excluded |
| test value | the post-mortem's analyses ([ANALYSES](ANALYSES.md), [ABLATION](ABLATION.md)) | copied with their section; "not measured" where no arm or oracle isolates the component |

Keyword rules are noisy; the hand check at the end gives their accuracy. The decision log is not released, so the counts cannot be recomputed from this folder.

## Ledger

Dec = logged decisions. GPU = log units that mention GPU work. Spend = API and rented cloud-GPU spend in USD.

| component | Dec | log units | GPU | spend | measured value on the test |
|---|---|---|---|---|---|
| attack policy (which phrases count) | 5 | 19 | 4 | 0 | LIT instead of R1 cost 0.077 / 0.198 on set 3 (95% CI 0.055–0.103 / 0.187–0.211) and 0.034 / 0.020 on set 2. P0 would have recovered 0.043 / 0.081 (ANALYSES §1, §3) |
| label conventions on own data | 11 | 85 | 13 | 3.15 | no direct test exposure: none of these forms occur in sets 2–3 (0 of 2,000 prompts); any effect through training is unmeasured. On the ladder the falsity boundary put R1 below LIT (L1 0.761 against 0.906; ANALYSES §6) |
| names, identity, merging | 21 | 109 | 17 | 0.73 | Heuristic costs: function-word names 68 items (oracle +0.011 / +0.038); capitalised run read as a person 53 items (+0.020 / +0.026). Measured with the release code (ABLATION), slot words as names +0.009 / +0.042 under LIT (42 fixed, 1 broken) and +0.013 / +0.052 under R1; no one-edit typo filter +0.003 / +0.006 under LIT and +0.004 / +0.006 under R1 (6 items each). One-edit merging caused 32 of 37 missing speakers in a traced set-2 sample; run 2 fixed 278 set-2 multi items, the share from merging not measured |
| rules parser, rule phrase | 5 | 102 | 28 | 0 | Comma cut: 152 set-3 items, oracle +0.040 / +0.126 under LIT, 0 under R1; the fix alone on the release code +0.012 / +0.015 under LIT (15 items), 3 items worse under R1. Joins and quote frame: oracle +0.037 / +0.062; no article joins on the release code +0.030 / +0.049 (53 items) under LIT and +0.031 / +0.049 under R1. Rule-words arm under LIT +0.017 / +0.010 on set 3 (ABLATION) |
| claim judge (NLI) | 0 | 9 | 2 | 1.25 | No cost: claimers match the key in all 125 binary errors. Gain not measured |
| fallback and model readers | 3 | 33 | 13 | 2.17 | Not measured. Run 3's reader changes moved 0 of 3,000 answers |
| irony (a label class and a separate paper) | 5 | 0 | 0 | 0 | 0: removed from the final run; no irony in the test |
| formal verification | 2 | 13 | 1 | 0 | No error: every wrong answer is consistent under the grounded solver. Gain not measured |
| tagger training and gates | 15 | 232 | 111 | 50.58 | Not separable (no arm without it). It tagged off-rule lines WORD 3,152 and CRED 134: right for R1, discarded by LIT |
| attack lexicon, wording data | 10 | 62 | 16 | 43.23 | Not separable (no arm without it). Under LIT the labels it trained beyond the rule's own phrase were discarded; R1, which accepts them, scores +0.077 / +0.198 over LIT on the same code, an upper bound on what the labels could add, not the lexicon's isolated value |
| generators, ladder, assumptions | 16 | 123 | 23 | 12.74 | The dropped ladder changes moved 1 of 1,000 answers. The ladder held none of four set-3 failure constructions (ANALYSES §6, §8) |
| test-day census and fixes | 3 | 14 | 3 | 10.04 | 0 points (the test-derived track was sealed). It found the reading split and every failing class within 12 h |
| submission and compliance | 14 | 56 | 5 | 0 | Run 3 repeated run 2. An R1 slot would have scored 0.947 / 0.890 |
| reviews, audits, councils | 7 | 30 | 4 | 0 | Not measured. No review raised the reading slot |
| budget, paid services | 11 | 21 | 2 | 0 | Accounting only |
| infrastructure, agent lanes, memory | 9 | 117 | 55 | 0 | No score effect measured. Run 2 took 5 h 10 min and squeezed run 3 |
| dashboard | 1 | 5 | 0 | 0 | None |
| other projects | 0 | 2 | 0 | 0 | Not PART |
| release (before submission) | 2 | 2 | 0 | 0 | None |
| no keyword match | 0 | 21 | 0 | 0 | – |
| total | 140 | 1,055 | 297 | 123.89 | |

API spend $95.83 (metered usage file $32.55, cost lines in the log $63.28); rented cloud GPU $28.06 (tagger $25.96, readers $2.10). The API meter read $101.04 on 8 Dec, of which the ledger attributes $77.14, so about $24 has no component. The total is a lower bound: subscriptions for the coding agents and local compute are not priced.

The GPU queue keeps history only from 12 Dec: release work 33.1 h and the post-mortem 22.8 h between 12 and 18 Dec. GPU hours before the submission cannot be recovered, so the GPU column counts log mentions. Tagger work holds 111 of the 297 GPU-flagged units.

## How questions reached me

A reading of the session records, not released, adds one pattern. Questions put to me seldom carried a test-unit count or a point range, and almost never stakes, options and a recommendation together. Questions about names and label conventions carried numbers more often than questions about the reading policy, and those numbers were counts on my own sets, never test numbers.

## Did decisions go to low-stakes questions?

I tested this hypothesis: many decisions went to low-stakes questions such as name merging, while the reading question (whether an off-rule attack phrase counts; 185 set-3 items) never reached me as a decision with stakes.

The first part, that decisions went to low-stakes questions, is partly supported.

| topic | logged decisions | measured test value |
|---|---|---|
| names | 21 | Mixed. The one-edit merge rule was a real set-2 fault (32 of 37 traced missing speakers). Later name rulings (homoglyphs, case, scripts, titles, near-twin names) have no observed test case |
| label conventions | 11 | 0 test forms, and they made R1 look worse on the ladder |
| attack policy | 5 | 0.077 / 0.198 on set 3 |

Names and conventions took 32 of 140 logged decisions (23%); the policy took 5 (4%). Name merging was not low-stakes at first; the fine-grained name rulings after 8 Dec were.

The second part, that the reading question never reached me with stakes, is refuted. A narrower finding holds: the stakes were presented once, on the morning of test day, and dropped later. On the morning of 8 Dec the question came with a concrete case, the 185 items, and a recommendation of runs 1–2 broad and run 3 literal as the hedge, and the decision was deferred. About ninety minutes later an agent reversed the recommendation on two reassurances that did not hold (set 3 probably unranked; the plan already hedged). After the reversal no later question restated the items or the points. When the run slots were fixed (9–11 Dec) the question came back without numbers, and tagger v11 was given contrast data labelling synonyms of the rule phrase as non-attacks (decided 10 Dec; $7.00 of API spend).

## Lessons

1. State the number of test items and the range of points at stake in every decision request that can move the score. Questions on the reading policy rarely did.
2. Treat a hedge claim as a fact to check. The 8 Dec reversal said that the run plan already covered both readings; it had no phrase-matching slot, and run 3 later repeated run 2.
3. Restate an open high-stakes question each time the slots are set. The 185-item count appeared only on the morning of 8 Dec.
4. Rank questions by test exposure, not by how often they come up. Label conventions took 11 logged decisions for forms with 0 test occurrences.
5. Most of the money went to the tagger and the lexicon ($93.81 of $123.89), while the measured gain depended on the reading: choosing LIT discarded what R1 gains from their labels.

## Hand check

Analyst labels on random samples, against the keyword rules:

| sample | n | exact agreement | coarse agreement |
|---|---|---|---|
| log units | 25 | 17 (68%) | 21 (84%) |

Coarse groups: technical components; coordination (status, infrastructure, spend, reviews, dashboard); submission and after; other projects.

## Limitations

- Keyword classification agreed with the analyst on about two thirds of a small hand-checked sample (n = 25). That is an agreement rate, not an error bound on the category totals; small categories may be off by more.
- The irony row mixes a label class of the system with a separate paper.
- GPU hours before 12 Dec cannot be measured; the log proxy counts mentions, not hours.
- Spend is a lower bound (above).
- Test value is not separable for the tagger, the readers, the generators and the reviews. The heuristic ablation ([ABLATION](ABLATION.md)) measures parser switches, not these components.
- The account of 8 Dec and of how questions reached me rests on the agents' working log and an unreleased reading of the session records by one analyst.
