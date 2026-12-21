# Monologos at PART 2027: public post-mortem

This folder holds the post-mortem of team Monologos' entry in the ArgMining 2027 PART shared task, released beside the system's code. Monologos was one person: I worked alone, with AI coding agents. Every analysis here was made after the official results of 17 Dec 2026, with knowledge of the test inputs; all but the first reader and the key check also used the official answers; scores are against the official test answers, and post-deadline reruns are reported without a place in the ranking.

## What happened

1. The system reads each puzzle with rules and a 435M DeBERTa-v3 pair tagger, then answers with an exact grounded-semantics solver, so every error is a reading error.
2. Officially it placed 10th of 22 compliant teams on binary (set-3 macro-F1 0.870) and 8th on multi-label (strict accuracy 0.692); set 1 was perfect.
3. The decisive question was which phrases count as attacks: only the rule's own phrase, or any accusation of lying. The organisers' answers count any lie phrase.
4. All three runs used the literal reading. Decoded under the broad reading, the same code scores 0.947 / 0.890 on set 3.
5. On 1 Dec I had planned a hedge: three runs on three readings. All three planned readings were broad. The literal reading appeared on test day and replaced them, and run 3 ended as a byte-identical copy of run 2.
6. The reading rested on an agent's interpretation of one README sentence, recorded as my decision. A compliance rule put the strongest contrary evidence out of use, and the agents then treated it as refuted.
7. A parser bug cut rules at the first comma. It hit 152 of the 200 items of set-3 block 201–400, a block lost under either reading; fixing the cut alone fixes 15 items under the submitted reading and none under the broad one, where it breaks 3. Heuristics built for messy text also misread witnesses called "He" or "a", names such as "Hai-An" and "Sadi", and the rule phrase "a Baron Munchausen".
8. My evaluation ladder lacked four of the test's failure constructions and scored each reading against its own gold, so it could not show which reading the organisers meant.
9. I wrote the ladder's classes from how text varies in the world and did not derive any from the reader's own rules. Only 0.7% of its testimony lines put an unseen name into the organisers' frame, and my name tests wrote non-English names in their own scripts, while the test romanised them. In test sets 2–3, 98 witness names contain words from the parser's own word lists that no name in the ladder sample contains. They occur in 694 of the 2,000 items, and those items hold 214 of the 346 wrong multi-label answers (an association, not a demonstrated cause). Development errors pushed the name filters one way only, and ladder puzzles built to break the stated rules could veto a fix that enforced them.
10. Logged spend before submission was at least $123.89 (API and rented cloud GPU), $93.81 of it on the tagger and the attack lexicon, whose labels the literal policy discarded.
11. Of the statements the agents made as if settled, diagnoses mostly held. Readings of the rules and claims about the plan, which shaped the submission, held least.

## Files

| file | contents |
|---|---|
| [POSTMORTEM.md](POSTMORTEM.md) | the main document: task and system, official result, what decided the score, how the hedge was lost, how the evaluation missed the failing classes, what worked, lessons, limitations |
| [ANALYSES.md](ANALYSES.md) | the quantitative analyses: confidence intervals, the policy curve, failure classes, residual errors, cost, ladder coverage, label-free warning checks, other teams' approaches, self-attack provenance, a span-model check of the hard names, the reader's own words in name slots; with the scripts that reproduce them |
| [ABLATION.md](ABLATION.md) | the heuristic ablation: what each parser heuristic cost on the test and bought on the ladder |
| [EFFORT.md](EFFORT.md) | the effort-versus-value ledger: spend and logged decisions by component, and what each component bought on the test |
| [code/](code/) | the analysis scripts named in the documents; to rerun them, start with [code/README.md](code/README.md), then `./fetch_data.sh` and [REPRODUCE.md](code/REPRODUCE.md) |
