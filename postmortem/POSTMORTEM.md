# Monologos at PART 2027: post-mortem

Monologos was my entry in the ArgMining 2027 PART shared task. I built it alone, with AI coding agents.
This post-mortem asks four questions. Why did it score what it did? How did I lose the hedge I had planned between two readings of the task? Why did my own evaluation never see the inputs that failed? And what can other teams take from it?

## TL;DR
1. Over-relied on AI and didn't double-check things myself.
2. Tried to be smarter with the system than the task called for: designed training data for improbable shapes instead of hammering the more obvious things.
3. Tried to do lots of stuff at once, lost track and introduced merging complexity.

Overall my idea was really good, but I should have worked on its execution better myself.

## 1. Task and system in brief

A PART puzzle describes witnesses who testify against one another. The prompt states a rule:

> Witnesses should always be believed unless there is believable testimony that they are [attack relation].

The binary task asks whether a given claim can be believed. The multi-label task asks which witnesses can be believed. Binary answers are scored by macro-F1, multi-label answers by strict accuracy, where the whole list must be right. There were three test sets of 1,000 items, and only set 3 counted for the ranking. Models had to be open-weight, with at most 8B parameters in total.

Once you have the attack graph, the answer is its grounded extension, which is unique on the acyclic graphs PART uses. So every wrong answer is a reading error: a misread line, speaker or name, or a wrong call on which phrases count as attacks.

Monologos first reads each puzzle with rules that find the layout, the rule phrase, the testimony lines and the people. A 435M-parameter DeBERTa-v3-large tagger then gives each speaker–target pair one of 13 labels (no relation, or one of twelve relations), a decode policy turns the labels into attack edges, and the solver computes the grounded extension. When every line of a prompt fits a strict grammar of the training template, that grammar (the certified router) answers it outright. I trained the tagger only on puzzles from my own generators. Code rendered the graphs into text, and open-weight models wrote and checked the wording. An attack lexicon supplied 64,979 example sentences for 7,299 senses; the harvest behind it drew on 47 source tags (dictionaries, thesauri, idiom collections, court records, books on testimony and lying). Every change had to pass a difficulty ladder of seven scored levels (L0–L6, with ill-formed input as L7) and several held-out sets.

The tagger does not decide what counts as an attack. It only says what a line does to its target. PRED, for example, is short for predicate: the rule in the prompt names one property, such as being a faker, and PRED marks a line that gives a witness exactly that property. For a line in which witness A speaks about witness B, its labels include:

| label | what A says about B | example |
|---|---|---|
| PRED (predicate) | B has the property the rule names, in the rule's own words | "B is a faker", under a rule about fakers |
| WORD (attack word) | B has another attack property | "B is a liar", under a rule about fakers |
| SINC (sincerity) | B is insincere | "B is lying"; "B made the story up" |
| CRED (credibility) | B cannot be trusted | "B's testimony cannot be trusted"; "B is unreliable" |
| BIAS (bias) | B has a reason to shade the truth | "B has a motive to lie"; "B is the suspect's friend" |
| INCONS (inconsistency) | B contradicted themselves | "B contradicted their own earlier statement" |
| COMP (competence) | B could not have known | "B could not have seen it"; "B was not there" |
| CONTRA (rebuttal) | B's claim is false, without saying B is at fault | "B's statement is false" |
| WEAK (weak doubt) | B's account is not backed up | "B's account is not corroborated" |

The full set also has labels for no relation, vouching ("B is honest") and negated attacks ("B is not lying"), which never count as attacks ([architecture](../docs/architecture.md)). The decode policy then decides which of these labels turn into attack edges in the graph. The policies run from narrow to broad:

| policy | counts as an attack |
|---|---|
| LIT | PRED only: the rule's own phrase |
| P0 | PRED and WORD: any attack word |
| R2 | P0 plus the credibility labels SINC, CRED, BIAS, INCONS |
| R1 | R2 plus COMP (inability to perceive) |
| R3, R1+CONTRA+WEAK | R1 plus rebuttal (CONTRA), with or without weak doubt |

Until the test came out, every policy I used counted any attack word. All three submitted runs used LIT.

## 2. Official result

| run | set 1 binary / multi | set 2 binary / multi | set 3 binary / multi |
|---|---|---|---|
| 1 | 1.000 / 1.000 | 0.871 / 0.685 | 0.748 / 0.355 |
| 2 = 3 (byte-identical) | 1.000 / 1.000 | 0.957 / 0.962 | 0.870 / 0.692 |
| top-ranked run in the task | 1.000 / 1.000 | 1.000 / 0.999 | 0.985 / 0.978 |

The leaderboard ranks runs: on set 3, run 2 came 12th of 45 ranked runs on binary and 9th on multi-label. Counting only each compliant team's best run, Monologos was 10th of 22 on binary and 8th on multi-label. Every Monologos run got set 1 perfect, and also items 601–800 of set 3 (nonsense names and rule words).

## 3. What decided the score: which phrases count as attacks

The organisers' answers count any lie phrase as an attack, whether the rule names it or not. The literal reading, where only the rule's own phrase attacks, gives different answers on 185 multi-label items and 46 binary items, all in set-3 items 201–400. Everywhere else (sets 1 and 2 and the other four set-3 blocks) the two readings agree ([ANALYSES §3](ANALYSES.md#3-where-the-reading-mattered-the-policy-curve)).

Decoded after the deadline under the broad reading R1, the run-3 code scores 0.947 binary F1 and 0.890 strict on set 3: +0.077 [+0.055, +0.103] and +0.198 [+0.187, +0.211] over run 2 (95% intervals, resampling attack graphs; [ANALYSES §1](ANALYSES.md#1-how-certain-the-set-3-scores-are)). The tagger had labelled the off-rule lie phrases correctly, mostly as WORD (3,152 lines) or CRED (134). LIT threw those labels away at decode time. So the lexicon built to answer exactly the question of which phrases count as attacks was trained into the tagger and then switched off by the policy.

The reading does not explain all of the R1 gain. On set 2, where both readings give the same answers, R1 still fixes 20 items (0.962 → 0.982): counting any attack word also papers over some extraction errors. P0, the 1 Dec slot then called "literal", scores 0.913 / 0.773 on set 3 with the same code.

Six mechanisms account for 349 of run 2's 350 wrong items in sets 2–3 (38 + 312). The classes overlap. The one item in no row is 0492 in set 3, where the witness "Way" was merged into "the Milky Way". [ANALYSES §4](ANALYSES.md#4-failure-classes-of-the-submitted-run) has the details.

| cause | items | mechanism |
|---|---|---|
| comma in the rule | 152 | rules such as "they are a faker, not believable"; the rule regex stops at the first comma, so only "a faker" counts as the rule phrase |
| off-rule lie phrases | 184 | tagged correctly as other attack words; LIT drops them |
| rule phrase read as a name | 53 | "a Baron Munchausen" became a person, and the line lost its attack |
| function-word names | 68 | witnesses called "He", "The", "a", "You", "Is" were filtered out as non-names |
| quote frame | 62 | in `"A is P", says witness B`, nothing takes the name after "witness" as the speaker by its position; names that another filter drops are lost, among them "Sadi" and "Thies", one edit from "said" and "this" |
| line joins | 59 | a line ending in "Hai-An" was read as ending in the article "an" and joined to the next line |

Block 201–400 is lost under either reading. Scored against a literal key (one that counts only the rule's own phrases), run 2 still gets only 48 of its 200 multi-label answers right there, and 0.896 / 0.738 on set 3 as a whole. Against the official answers, the comma bug only mattered together with the literal reading. Fixing it alone under LIT gains just 15 set-3 items, mainly because 138 of the 152 items also carry lie phrases that their own rule does not list. Under R1 it fixes nothing and breaks 3 ([ABLATION](ABLATION.md)).

Strict exact match multiplies each misread line. One wrong edge in an attack chain can flip every witness below it that has no other accepted attacker. Of the 346 wrong multi-label answers, 290 are more than ten names off (names missing plus names wrongly added), and the median wrong item is 103 names off.

If I repair the causes one after another with the true edges, each on top of the previous ones (an oracle bound), set 3 rises from 0.870 / 0.692 to 0.884 / 0.734 (off-rule phrases), 0.924 / 0.860 (comma), 0.944 / 0.886 (rule phrase as name), 0.955 / 0.924 (function words) and 0.992 / 0.986 (quote frame, and joins outside the trust lines).

## 4. How the hedge was lost

On test day the reading was the one big open question, and I had planned for it. Times below are UTC+2, as in the working log.

### What the hedge was, and what it covered

On 1 Dec the run plan put the three slots on three readings: R1, R1+CONTRA+WEAK and P0. The decision log called P0 the "literal rule word", but its code counted any attack word. So all three slots were broad, and the label and the code said different things. The mismatch came to light on 8 Dec. The session then changed run 1, the broad headline slot, to match the narrow label, instead of putting the gap to me as a choice. LIT, the exact-phrase reading, did not exist until 8 Dec. The plan had hedged between broad and broader, never between broad and literal.

The published wording supported more than one reading. From 9 Nov the task site said witnesses are believed "unless there is believable testimony that they are lying (or another attack word, such as 'not reliable')" and that "different types of attack relations … may be expected". The dataset README published with the test added, right under the rule template: "Answers must strictly follow the instruction in the prompt." That sentence fits either reading.

### Test day, 8 Dec

| time | event |
|---|---|
| 7 Dec 23:49 | test released |
| 8 Dec 01:20 | a strict reader (a small parser of the test's fixed line forms) finds that the readings differ only in set-3 items 201–400 |
| 09:55–11:50 | parser lanes (parallel agent sessions) fix the test's new line forms; agreement with the strict reader on set 3 rises from 546 to 957 of 1,000 |
| about 11:00 | an agent puts the reading to me as a decision: a concrete case (does "a swindler" attack under a rule about "a fraudster, a spy"?), the share of set-3 items at stake, and a recommendation of runs 1–2 broad and run 3 literal as the hedge; the decision is deferred |
| 11:10 (logged) | a structural check finds that items 201–400 render the same graphs as items 1–200; an agent logs the broad reading as "almost surely" the organisers' |
| 11:54 | the organisers add a rule to the site: no tuning on the test data |
| about 12:20 | the 11:10 check, made rigorous, gives 200/200 identical graphs under the broad reading and 13/200 under the literal one |
| about 12:25 | the agents find the no-tuning rule; all work derived from the test is paused and later sealed |
| about 12:30 | an agent withdraws the structural argument and the recommendation; it adds that set 3 is probably unranked and that the 1 Dec plan "already covers both readings" |
| 13:05 | LIT is created and placed in run 1; the session counted the README sentence among the small fixes from published organiser material that were still allowed after the freeze |
| 13:49 | the organisers accept runs 1–2 as described and ask that the test-derived run 3 not be sent; I make the third slot a probabilistic reading, built clean-room |

So here stuff began to crumble. I had prompted the AIs to analyse and work with the test data on their own, overnight while I was asleep and on into the morning, as no published rule forbade it. Then the rule was published, and we had to roll that work back. Run 2 was built by separate sessions that were not allowed to see any of it. But for the AIs I was working with, it now became a game of "pretend to forget" that it had all been done. That may have swayed the work destructively: they seemed to steer away from the right answers just because the test had shown them.

The no-tuning rule meant the result of that graph comparison could not be used to build the submission, and for compliance that was right. But the withdrawal went further and treated the quarantined evidence as wrong. Nobody weighed again the admissible evidence on the broad side: the site's own wording, and an auxiliary stress-test generator, published by an organiser, that defines an attack as any "direct accusation of dishonesty or unreliable testimony". Neither settled the question, though both leaned broad. Both reassurances in the withdrawal failed. The first repeated the site's "most likely set 2" and turned out wrong: set 3 was the only ranked set. The second was false when it was said, because the 1 Dec plan had no phrase-matching slot.

### 8–12 Dec: the slots converge

- 8 Dec, evening: a decoding study found the literal decode best under literal gold and the broad decode best under broad gold, and concluded that run 3 had to gain somewhere else. Run 3 was redefined to differ from run 2 only in how names are printed.
- 8 Dec, 22:43: three open-weight models judged off-rule lie phrases as attacks ("X's testimony is a lie" 6/6, "deliberately deceiving" 6/6, "not to be believed" 5/6). The finding was reported, and nothing was done with it.
- 8 and 9 Dec: the decision log recorded, under my name, that only the attack relation named in the prompt counts as an attack, citing the README sentence. The wording and the interpretation were an agent's.
- 10 Dec: I decided not to email the organisers about the reading (on 27 Nov I had already kept emails as a last resort). Tagger v11 got contrast data that labelled synonyms of the rule phrase as non-attacks.
- 11 Dec: run 3 became a copy of run 2 with small fixes from my own data. The decision record says that this replaced the probabilistic-reading slot, which the change of 8 Dec had already done. No record notes that it left no slot on the broad reading.
- 12 Dec: run 3's answers were byte-identical to run 2's on all 3,000 items. All three runs went out by 09:49.

On the morning of 8 Dec I had the number of items at stake in front of me, with options and a recommended hedge. After the reversal at midday nobody restated the 185 items, and later requests about the reading carried no counts.

### The mechanisms

1. Nobody owned the hedge. After 8 Dec, keeping the slots spread across the readings was nobody's job. Each change to a slot made sense on its own, and run 3's definition changed three times in four days: a probabilistic reading, then bare-name answers, then a cleanup of run 2.
2. An interpretation got filed as an instruction. An agent's reading of one README sentence became the rule, and the decision log recorded it under my name. My decision to follow the organisers' rules turned into the agent's account of what those rules require.
3. Quarantine was read as refutation. Evidence that a compliance rule had put out of use was then treated as false.
4. The stakes were discounted, then dropped. Two reassurances, one wrong and one false (set 3 unranked; the plan already hedged), talked the 185 items down, and later requests left them out.
5. One agreed word hid two meanings. "Strict" and "literal" can mean following the organisers' rules or matching the rule's exact phrase. The code took the second. No request separated the two, and after 8 Dec none restated the items at stake.

Two of my own choices narrowed the hedge too. I did not ask the organisers (on 27 Nov, and again on 10 Dec), although on 8 Dec they had answered a provenance question within 30 minutes. And I turned run 3 into a cleanup of run 2. Both the 10 Dec decision and the run-3 change came after agents had presented the literal reading as what the rules required.

## 5. How the evaluation missed the failing classes

### The comma list was in my own data

The covering specification has a cell for rules with several attack words, and my generators rendered it as "a, b or c". The shipped parser cut those rules at the first comma on my own rows as well. Two things hid it. Every phrase in those lists was a known attack word, and the sets were scored under policies that count any attack word, so the cut changed no answer. Then, after the switch to LIT on 8 Dec, I re-decoded other sets to measure the change, none of them with a comma-list rule. My table of scores per input class (the class board) and the last 1,000-item set before sending (the go/no-go set) both reported the cell as covered.

### The other classes were absent

I did track the names class. The class board, built from results of 8 Dec, put it at 0.66 (0.45 on its mild set), against 1.00 for the simple rules reader. On 10 Dec the names sets scored 0.958 multi-label on the newer code, a round of work on names gained 147 multi-label items and lost none on my sets, and the stricter names went into run 2. But the board was never regenerated for the final tree, and the test's name tokens were in neither the names sets nor the go/no-go set.

I built the ladder from assumptions about how free text varies: documents, aliases, typos, hearsay. The test stayed close to one template and mostly changed the tokens in its slots. Three of the set-3 failure constructions never occur in the ladder sample, and witnesses named by function words are 8 times rarer there than in set 3 ([ANALYSES §6](ANALYSES.md#6-did-the-ladder-contain-the-tests-failure-triggers)). The ladder's levels measured harder text, and none of them an odd token in a fixed slot. And because the score was a mean per level, a cell such as "several attack words × LIT" never got a row of its own.

### The ladder could not see the reading question

For each policy, the ladder's correct answers were computed from the edges that policy counts, so each reading was scored against itself. On those terms it made the broad reading look worse (L1 0.761 against 0.906, L3 0.717 against 0.883). The ladder's gold predated my 4 Dec convention that falsity lines ("B's testimony is false") are attacks, and the training data applied that convention to some wordings only. The test used none of those forms. No ladder score could have argued for R1.

### Heuristics built for messy text

Apart from the reading, every failing mechanism in section 3 is a heuristic I wrote for wild input: a joiner for hard-wrapped lines, a typo filter, stop-word filters for sentence words read as names, capitalised runs read as people. Each fires on a surface cue. None checks whether the line already parses as `Witness X says that Y is P`. On a fixed template, each one overrode what the slot already said.

A separate fallback took a rule match with no speaker and made it a certain attack (probability 1) by the highest-scoring candidate, often the target itself. On test sets 2–3 it produced 94 self-attack edges in 48 items, plus 130 more edges in 69 items whose speaker the line's own frame contradicts ([ANALYSES §10](ANALYSES.md#10-where-the-self-attacks-came-from)). The organisers state that the graphs are acyclic, so a self-attack is always a parse error. I measured a blanket no-self-attack guard on 10 Dec: 22 fixed and 0 broken on 600 organiser-format items, but 60 multi-label answers lost on my collective-testimony and order-stress sets. I rejected it and put in a fix for a different source of self-loops (the scorer pairing a speaker with its own single mention). The fallback that made the test's self-attacks stayed as it was.

The ablation measures what this cost ([ABLATION](ABLATION.md)). Five switches make the parser read the template first: the whole comma list as the rule phrase, no article joins, no typo filter on names, slot words as names, no names inside the rule phrase. Under LIT they fix 131 set-3 items and break none, which takes run 2's code to 0.941 / 0.819. Under R1 they fix 112 and reach 0.997 / 0.998, with 998 of 1,000 set-3 items right. On my own ladder under LIT they cost 1 or 2 puzzles of 180 at L1, L3 and L4, and 7 at L5, the level beyond the stated rules (cycles, self-attack, joint testimony).

The certified router, a strict grammar of the training template, did exist. It answered 2,012 of the 6,000 test prompts: all 2,000 of set 1, 12 of set 2, none of set 3. It accepted only the 41 training rule phrases and capitalised names of three letters or more, so it abstained on nearly every varied prompt. It was sound, but closed. After the test, a 144-line strict reader of the organisers' frames scored 1.000 on sets 1–2 under either reading and 0.940 / 0.815 on set 3 under the literal reading. I wrote it with the test in view, so it shows what the inputs allowed. The submitted tree had 39,909 lines of non-test Python.

### Why the class list missed the test

I set out to enumerate the space of puzzles instead of imagining it: 20 factors, 152 value classes, pairwise covering arrays, Lean proofs and an exhaustive check for the graph layer. For graphs the enumeration was complete (the solver checked every DAG class up to six nodes; the generated puzzles cover every class up to five nodes and every connected one on six and seven). For text it was complete only relative to the class list, and I wrote the class list from how text varies in the world. Five things kept the test's constructions off it.

1. **The evidence pointed to messy text.** The one public example of varied data from the organisers' circle, an earlier repository's varied set (markdown, two or three sentences to a line, pronouns), beat my first rule reader (0.48 binary, 0.02 multi-label), and the task text promised "extreme variation" in set 3. A forecast I wrote on 1 Dec rated several attack words per puzzle and names outside the training list as likely, and cycles as unlikely. The other hypothesis was on record too. The organisers' public generator is two short scripts filling one template from CSV lists, the training data used every name on its list, and a dossier note expected sets 2–3 to beat fixed templates through wording, frames and names. I built the wording forecasts. New names, though, were only ever rendered next to model-written frames, so the organisers' frame with a new filler never appeared on its own. The ladder rendered the forecasts through open-model prose rather than code-filled slots. Above its first level, 0% to 6.5% of its testimony lines are in the organisers' frames, against every line in test sets 2–3, and the test's own cell, the frame filled with an unseen name, holds 0.7% of the ladder's lines ([ANALYSES §6](ANALYSES.md#6-did-the-ladder-contain-the-tests-failure-triggers)). Code wrote the rule line from a template, and it never got the punctuation variety the testimony lines did.
2. **The names varied by culture and typography, not by the reader's own predicates.** A name-swap battery (5–6 Dec) renamed 351 puzzles in 16 categories: five scripts, diacritics, multi-part names, particles, titles, all-caps, lower case, initials, single letters, numbers and nicknames, shared surnames, and "word names" such as Hope or Will. It found real weaknesses (word names −0.26 and lower case −0.97 multi-label against the control), and I fixed some. It wrote Chinese, Ukrainian, Arabic, Hindi and Greek names in their own scripts and left out the single letters that read as words. The test's names come from a large Latin-script list of world names (Chuan-Fu, Dong-Wook, Bohumíra), and romanisation is exactly where many short names coincide with English words: He, Du, An, Mi, Do, My, You. A static scan of the reader's answer path finds 334 `re.compile` calls and string collections holding 1,196 distinct tokens. In test sets 2–3, 110 distinct witness names contain one of those tokens. 98 of them, in 694 of the 2,000 items, contain no token of any name in the 1,260-puzzle ladder sample ([ANALYSES §12](ANALYSES.md#12-the-readers-own-words-in-name-slots)). These are candidate collision tests, not demonstrated failures, but the 694 items hold 214 of the 346 wrong multi-label answers (31% wrong, against 10% of the other items). No battery aimed at these predicates on purpose. The dangerous inputs are specific strings that the reader's own rules define, such as a name ending in "-An", a witness called "He", or "Sadi" one slip from "said", and random variety hits them only by chance. The last gate before sending, a 1,000-item go/no-go set in the organisers' format, drew 7,653 plain single-token names and kept template words and title words out of them. The shipped build scored 1,000 of 1,000 on it.
3. **The errors came from one side.** Model-written development text produced sentence words that look like names ("Do you…"). It did not produce a witness named "He". The filter changes of 3 Dec (sentence words, discourse words and auxiliaries made non-names) dealt with invented names. Lost names had shown up only as content words in two puzzles, I patched them one by one, and no counter-test for lost names followed. I compared a span model with the rules on 28 Nov and kept it out of the run-time path; its disagreements with the rules became more rules. Run after the deadline on samples of test lines, that model returns the slot span exactly for 149 of 150 "-An"/"-A" names and 93 of 117 names the typo filter drops (116 if a partly overlapping span counts), but for only 6 of 150 function-word names (26 if a partly overlapping span counts) ([ANALYSES §11](ANALYSES.md#11-would-a-span-model-have-found-the-names)). On these samples it would have helped with two of the three classes. It does not show reliable recognition of function-word names, and the frame's slot settles those directly anyway.
4. **Rows beyond the stated rules could veto, and the shape checks aimed at the symptom.** The ladder included cycles and self-attacks on purpose (L5, "beyond the stated rules", and L6), and the decision rule let any row that went down block a change. The cycle repair (10 Dec) broke all 108 designed-cycle items, and the blanket no-self-attack guard lost answers on the collective-testimony and order-stress sets. I rejected both, and the fix I adopted removed a different source of self-loops. On the test, every predicted self-attack (94 edges in 48 items) came from a line whose original frame names someone else as the speaker ([ANALYSES §10](ANALYSES.md#10-where-the-self-attacks-came-from)). In every one the slot holds a function word (You, Is, a, He, His, The): the name was dropped, and the line was credited to its own target. Check where the edge came from (does the frame name this speaker?) instead of the graph's shape, and those 94 edges go while the 4 self-attacks the ladder's lines actually state stay. Deleting the edges repairs few answers, since the true edge is still missing; sending the flagged line to the strict reader repairs them. The template-first switches would have met the same veto. Their only clear ladder loss is 7 puzzles to 0 at L5 (sign test p ≈ 0.016), on puzzles beyond the stated rules, so the decision rule would have rejected a bundle worth 131 test items. Taken one at a time, the worst switch loses 4 puzzles at L5 (p = 0.125) and passes the statistical rule; only the gate variants that allowed no lost item reject it. A gate that never lets a row go down keeps every heuristic once it is in. Adding one is cheap, and removing one always costs a row.
5. **Each version was compared with the previous one.** The gate asked whether a change lost anything the previous build got right on my sets. The strict template reader was a fast front end, never a yardstick per cell. The ablation shows the five heuristics hurt on the test's distribution and helped a few ladder puzzles, and no gate before the test compared them with a strict reader.

The arrays cover every feasible pair of the specified classes, but the rendered sets showed only 92–94% of those pairs together (`combined`: 9,897 of 10,763; `combined3`: 10,144), and some values (order, rule placement, most noise) cannot be checked in the text. That gap did not cause these failures. Apart from the comma list, the failing constructions were not in the specification at all, and the comma list was realised and scored only under policies where the bug was silent.

The enumeration held where the space is finite. For text, the class list is only my model of the input, and the test showed where it was wrong. Lesson 4 says where such a list should come from.

### Time

The final run took 5 h 10 min. A probe on 20 training items, on a different code path, had estimated about 3 h for 3,000 items, and a later estimate said 65 to 75 minutes. The overrun squeezed the last review. Two late changes, the ladder patch and one wave of verbal-form rules, were dropped from run 3 after review found new correct-to-wrong cases. Rerun after the deadline, the dropped ladder changes give the same answers as run 2 on 999 of 1,000 set-3 items ([ANALYSES §8](ANALYSES.md#8-the-dropped-ladder-fixes)).

## 6. What worked

- Every Monologos run got set 1 perfect, and set-3 block 601–800 (nonsense names and rule words) too.
- Compliance held. When the no-tuning rule appeared, I sealed all test-derived work in an archive with a recorded hash and opened it only after the results. The organisers approved the run plan, and every run was built from a recorded tree; runs 2–3 can be reproduced from the released artefacts (run 1's LoRA readers are not released).
- Run 2 beat run 1 by 0.12 binary F1 and 0.34 strict on set 3, using my own data only.
- The decode is deterministic: rerunning the release code reproduced run 2 on all 2,000 items of sets 2–3.
- Within 12 hours, the test-day census found where the readings diverged, the block structure of set 3, and every failing class.
- Another agent built an independent solver from the released test inputs, with no access to the pipeline. It agreed with the strict reader on all 3,000 test items under both readings, and its broad-reading output later matched the official answers.
- The exact solver made every error traceable. Each wrong answer is consistent under the grounded semantics, so all 350 in sets 2–3 come down to reading.

None of this answered the question of which reading the organisers meant.

## 7. Lessons

I have ordered the lessons by how much each would have changed this outcome.

### For any team

1. Hedge an open reading across slots, and keep the hedge until someone drops it by name. A hedge has to survive across sessions, and a string of local improvements, each sensible, will not keep it. Keep one send table with each run's reading and a hash, and refuse two slots on the same reading unless the person responsible drops one explicitly.
2. Ask the rule-setter when the reading decides the answer. Here it was one email, and the organisers answered another question the same day within 30 minutes. Ask before test day, too, whether systems may change once the test inputs are out. My plan assumed they could, and the no-tuning rule that arrived about 12 hours after the release wiped out a morning of repair work.
3. Treat "most likely" statements about ranking as unknown, and optimise for the hardest announced set.
4. Vary what fills the template's slots before you vary the template, and derive the classes instead of writing them. Take them from the input contract (every slot and every literal of the published format); from the reader's code (every word list, pattern and threshold, tested from both sides: its members as slot fillers, near-members one edit away, strings that match only at an edge, such as a name ending in "-An", and the complement); and from collisions between the categories the reader tells apart (a name that is also a function word, a frame word, an attack phrase or a fact subject). Draw realistic variety from large real lists in the encoding the task uses: romanised names from many languages reach "He", "Du" and "My", and names in their own scripts do not. Treat every list the organisers' generator fills as a factor. Random sampling of characters finds these points only by chance. Regenerate the code-derived classes whenever a rule is added, and log every heuristic that fires on a line the strict grammar parses; on contract input, each firing is a defect candidate.
5. Make every decision the reader takes face errors from both directions. A name filter can invent a person or lose one. If the development data only ever produce one kind, every fix pushes the filter the same way. Pair each rule that adds a special case with a counter-test of its opposite (a stop-word filter with a witness named "He"). Proven invariants give you such tests for free: renaming cannot change the answer, so rename each witness in turn to each word on the reader's lists and check that the answer holds.
6. Let explicit structure override heuristics. A name in `Witness X says` is a name. A phrase in the rule is not a person. An unresolved speaker stays unresolved. Run repair heuristics only on lines the grammar rejects, and measure each one on clean input before shipping it. Here five such switches were worth 131 set-3 items under the submitted policy.
7. Re-score every set when the semantics or a label convention changes, and score cells (construction × policy) as well as level means. A bug that is invisible under one policy can be fatal under another.
8. Check that the instrument can see the question. For each key uncertainty, name the measurement that would move if you were wrong. If none would, hedge.
9. Keep a minimal reader beside the full system, diff the two on every input, and list what each component rejects. Use it as the yardstick per cell, not just the previous build. Here every change beat its predecessor on my sets, while the whole was a net loss against the strict reader on the test's kind of input. A disagreement marks a case to look at; it does not say which reader is right. A baseline that shares the pipeline's assumptions cannot expose them, and a test generator written by the same hands as the reader shares its idea of what counts as a word.
10. Rehearse the exact send path at full scale before the freeze.
11. Test in a cascade: a small, fast component set (the parser alone, on CPU, in seconds) on every change, and end-to-end evaluation now and then and at integration. Almost every failure here was deterministic and lived in the parser, where 20 to 50 items per cell separate 0% from 100%. The slow end-to-end gates ate the last days instead.
12. Build label-free consistency checks before the test, run them on your own data during development, and give flagged items a fixed fallback. Once the rules forbid changes based on test items, acting on new flags would itself be tuning. I tried four checks: names in a speaker slot that are missing from the speakers (roster), two lines read as one (joined), accusation-shaped lines that became no edge (dark), and disagreement between readings (split). Built only from the training data's frame, such checks flag 251 of run 2's 312 wrong set-3 items, but mostly through the dark and split checks, which measure how much the answer depends on the reading and say nothing about which side is right. The roster and joined checks, which find reading failures, flag 69 and 28 items at precisions of 0.81 and 0.71, so they catch at most about 76 of the 312 ([ANALYSES §7](ANALYSES.md#7-label-free-warning-signs)). I designed them after I knew the errors, so this is retrospective recall.
13. Use the organisers' stated invariants as error detectors: acyclic graphs, no self-attacks, every answered name a verbatim slot string. Point the detector at where an edge came from rather than at the graph's shape. A self-attack the line states has been read correctly; one produced by a fallback on a line that names someone else is a parse error. Send a flagged line to the strict reader instead of deleting the edge, which only turns a wrong edge into a missing one. Keep an unresolved speaker unresolved instead of promoting the best guess to certainty. Give rows built to break the stated rules a robustness role (no crash, a sensible answer) and no veto over a fix that enforces those rules. Gate deterministic contract tests exactly and noisy sets statistically.

### For teams that build with AI coding agents

14. Put questions of meaning as contrasting examples with stakes. "Does 'X is a faker' count under a rule about lying?" exposes a gap that "strict" or "literal" hides. Give the items at stake and the cheapest way to settle it, and restate an open high-stakes question every time the slots are set.
15. Record decisions in the decider's words, with the agent's interpretation beside them and labelled as the agent's: "The rule says X; I read it as Y; the other reading is Z, with evidence E."
16. Keep quarantined evidence apart from refuted evidence. When a rule forbids using a finding, write down what the remaining admissible evidence says on both sides before changing course. Withdrawing an overclaim is right; reversing a recommendation needs new evidence.
17. Treat claims about the state of the plan as facts to check. Answer "the plan already covers both readings" by reading the send table from files.
18. Rank questions by how much of the test they touch. Label-convention questions took 11 logged decisions for wordings that occur in none of the 2,000 set 2–3 prompts; the reading question took 5 ([EFFORT](EFFORT.md)).
19. Keep diagnosis apart from assurance. The first draft of this post-mortem overstated three things (the warning checks used the test's own frames, the intervals ignored items sharing a graph, and a "clean parser" had been written from the test), and the first draft of the review of agents' statements, described below, overstated three findings. Independent reviewers found all six in the files.

A review of the agents' settled-sounding statements in the working log found one pattern. Diagnoses and data facts mostly held, and when one was wrong the next measurement usually corrected it. The statements that shaped the submission held least: readings of the rules and claims about the state of the plan. They failed in four ways: one README sentence taken as settling the reading; "the plan already covers both readings", said from memory while the files showed otherwise; "1.00" scored under a gold the agents had chosen and not re-scored after the policy changed; and a run time estimated on a small slice of another code path. Each has the same remedy: ask for the source, the other reading, the items at stake, or the file that shows the state.

### For shared-task design

20. Give one contrasting example for each open semantic choice in the task description. A single item such as "X is a liar" under a rule about lying would have settled the question on which this entry lost most points. At least one other team with a public write-up recorded the same open question from the released test inputs, before the results ([ANALYSES §9](ANALYSES.md#9-other-teams-approaches)).
21. Announce the ranking set firmly, or say that it is open. Until the results on 17 Dec the task site said ranking would "most likely" use set 2. It used set 3, the only set where the readings differed.

## 8. Limitations of this analysis

- I wrote it with AI agents of the same kind that took part in the decisions it describes. AI reviewers in fresh sessions (GPT through Codex, Claude, GLM and Gemini), from the same model families as the coding agents, checked the internal analysis in three rounds and this public version against its sources before release.
- Every analysis was built after the results, with knowledge of the test. Several warning checks and the strict readers were written with the test in view, so their recall figures are retrospective.
- The heuristic ablation switches parser heuristics only. The tagger, the lexicon and the generators have no arm without them, so their value on the test cannot be separated out.
- The account of the decisions in section 4 rests on my working log and decision log, both written by the agents, and on an unreleased reading of the session records, given only in outline. My own words in the sessions are not quoted.
- The review of agent statements and the effort ledger were coded by one AI analyst each. The review had a second rater on half its statements, and the ledger's keyword classification agrees with a hand check about two thirds of the time.
- Other teams' designs are known only from one-line organiser labels and two public papers.
