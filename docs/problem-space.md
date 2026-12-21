# Problem space, coverage and the difficulty ladder

Visual companion: [problem-space.html](problem-space.html).

A PART puzzle has two layers. The **semantic layer** is a finite argumentation framework (the people and the attacks
between them) plus the claimers, the witnesses who state the claim in question; the stated rules fix its answer exactly.
The **realisation layer** is the text that expresses it. Levels L0 to L7 are the steps of the difficulty ladder, from the
organisers' own form to ill-formed input. "Gold" means the correct answer or label.

The stated rules S1–S16 and the assumptions A1–A38 are in [assumptions](assumptions.md). The value classes (kinds of
variation in the text), their levels and the covering arrays are in `monologos.ladder.covering` and `data/covering/` (`covering.json`, `covering3.json`,
`covering4.json`). The proofs are in [`formal/PartCore.lean`](../formal/PartCore.lean).

## Semantic layer

| Dimension | Allowed by the rules | Training | Classes tested |
|---|---|---|---|
| Persons | finite; testimony-givers plus persons only named as targets (A15) | 5–78 | sizes 5 to 5,000 (`ladder.levels`) |
| Attack relation | directed graph; acyclic (S7) | chains and stars of chains | every DAG class on ≤5 nodes, every connected one on 6 and 7; cyclic classes on 2–4 nodes; cycles at L5 |
| Claimers | the witnesses whose testimony is the claim (S3) | exactly one | 1–2 (`generator`, `ladder.levels`); none at L5 |
| Attack policy | which relation labels count as attacks (S6, S10 leave it open) | one word P | R1, R2, R3, P0 (`generator.POLICIES`; [attack policies](architecture.md#attack-policies)) |
| Answer | multi: grounded ∩ testimony-givers; binary: some claimer grounded (A1, A16, A27) | — | — |

The semantic layer is finite for each number of persons n, and infinite in n. Up to isomorphism, DAGs on 1–6 nodes
number 1, 2, 6, 31, 302 and 5,984 (OEIS A003087, reproduced by the check). Of these, 1, 1, 4, 24, 267 and 5,647 are
weakly connected.

### What the Lean file proves (core Lean 4.35, no `sorry`, standard axioms only)

1. **Existence and uniqueness.** On every finite framework, cycles included, the grounded extension exists as the least
   fixed point of the characteristic function. Its uniqueness is `lfp_unique`, and it is conflict-free
   (`grounded_conflictFree`).
2. **"Exactly one correct answer".** Under acyclicity, the characteristic function has exactly one fixed point
   (`acyclic_fixed_unique`). So the grounded extension is the only complete extension (`acyclic_complete_iff`), and no
   argument is undecided (`acyclic_decided`). This makes S7's claim a theorem. Acyclicity is stated as a ranking in
   which attackers come strictly before their targets (a topological order); that every finite acyclic graph has one
   is standard and not formalised.
3. **Names and positions cannot change gold.** Renaming the arguments by a bijection renames the grounded extension,
   the multi-label answer and the binary answer (`grounded_rename`, `multi_rename`, `binary_rename`).
4. **Testimony order cannot change gold.** Edge lists with the same members, in any order and with repetitions, give
   the same grounded extension (`grounded_ofList_congr`). Points 3 and 4 justify the generators' label-preserving
   shuffles and renamings.
5. **Cycles.** The grounded answer stays unique but can leave witnesses undecided, and undecided means not believed:
   - Two witnesses accusing each other are both undecided (`twoCycle_undecided`). That cycle has three complete
     extensions, so only the grounded reading makes its answer unique (`twoCycle_complete_three`).
   - A 3-cycle has an empty grounded extension (`threeCycle_grounded_empty`).
   - A believed witness accusing one member of an even cycle decides the whole cycle (`tailCycle_grounded`).

Lean does not cover the realisation layer. Whether a sentence is testimony that B is P, who speaks it and which
spans name the same person are questions about English. Value classes and covering arrays cover that layer, and its
correctness is measured.

### Exhaustive check of the solvers

I compared `rules_reader.grounded`, `ladder.levels.grounded` and `pairs.solve` with a brute force that tests every
subset and takes the least complete extension. The binary answer was compared on every claimer set for n ≤ 4, and on
one random set per graph for n = 5.

| Graphs | Count | Agree | Binary checks | With undecided arguments |
|---|---|---|---|---|
| All digraphs with self-attacks, n = 1–4 | 66,066 | 66,066 | 1,052,740 | 59,688 |
| All loop-free digraphs, n = 5 | 1,048,576 | 1,048,576 | 1,048,576 | 840,300 |
| All DAG classes, n = 1–6 | 6,326 | 6,326 | 6,326 | 0 |

Undecided arguments occur only in graphs with cycles. The test suite repeats the check for all
seven grounded solvers in the code, the router's two included, on every digraph with self-attacks up to three nodes and
every loop-free digraph on four (`tests/test_solvers_agree.py`).

`rules_reader.grounded(args, attacks)` leaves undecided any node whose attacker is missing from `args`. `pairs.solve`
and the generator's gold pass every attacker in `args`; a new caller must too.

### Structural coverage of the generators

`monologos.ladder.sets` `exhaustive` renders every configuration of the semantic layer up to 5 nodes, and every
connected class on 6 nodes once. A configuration is a DAG class, a claimer set up to the graph's automorphisms (one
claimer; two claimers up to 4 nodes), and whether the nodes that neither attack nor claim give unrelated testimony or
are only named (A15). Each configuration is rendered twice: in the organisers' form (L0, no distractors) and in
open-model wording with shuffled testimony (L3). `cyclic` adds every digraph class with a cycle on 2–4 nodes (L5),
with one claimer for each orbit of the graph's automorphisms. An isolated node appears only when it
testifies, so isolated nodes always give unrelated testimony. No two rows show the same configuration (tested). Every
row passes `ladder.sets.realises_class`: its attack graph under policy R3, its claimers and its unrelated speakers are isomorphic to the configuration asked for.

| Set | Classes | Configurations | Puzzles |
|---|---|---|---|
| `exhaustive-L0`, `exhaustive-L3` | all 342 DAG classes on 1–5 nodes (A003087) | 3,033 | 2 × 3,033 |
| `exhaustive-n6` | all 5,647 weakly connected DAG classes on 6 nodes | 5,647 | 5,647 |
| `cyclic` | all 198 loop-free digraph classes with a cycle on 2–4 nodes (A000273 minus A003087) | 671 | 671 |
| `exhaustive-n7` | all 237,317 weakly connected DAG classes on 7 nodes (A101228; nauty `geng -c 7 \| directg -a`), one sink claims | 237,317 | 237,317 |
| `uniform-dag-L0`, `-L3` | DAGs approximately uniform among labelled DAGs with n nodes and m arcs, n from 7 to 100 (17 sizes), m/n in {0.8, 1, 1.5, 2, 3}, 8 per cell | sampled | 2 × 680 |
| `uniform-cyclic` | digraphs uniform among all with n nodes and m arcs, m/n ≤ 2, 5 per cell | sampled | 340 |

So every connected DAG class up to 7 nodes is the whole graph of some puzzle, dense DAGs and transitive tournaments
included. The class counts are tests (`tests/test_ladder_coverage.py`). Above 7 nodes the classes are too many to list (20,035,307
connected classes on 8 nodes), so `monologos.ladder.graphs` samples them with a Markov chain that swaps one arc for a
non-arc while the graph stays acyclic. Its stationary law is uniform on the labelled DAGs with n nodes and m arcs (a
symmetric proposal on a fixed-size space). The sampler runs a fixed number of moves, with no proven mixing bound, so
its draws are approximately uniform. A χ² test against nauty's exact class weights n!/|Aut| passes on 3–6 nodes (406 classes
on 6 nodes, p = 0.89). The law is over labelled DAGs, not classes. At the sparse densities used, many draws have isolated nodes and
so automorphisms, and such classes are drawn less often than under a uniform law on classes. Fixing m
keeps the density PART-like: a uniform DAG on 100 nodes without that constraint has about 2,500 arcs. Row isomorphism is
checked with VF2 (networkx). On their own, the earlier generators (`generator`, `ladder.levels`) reached 81/267 connected
classes on 5 nodes and 143/5,647 on 6.

## Realisation layer

The realisation layer has twenty factors with 152 value classes, listed with their levels in
`monologos.ladder.covering` (`FACTORS`). Most factors are infinite: names, wording, attack vocabulary, claims and noise.
For these, a value class stands for one kind of variation, such as "names that are ordinary words" or "a claim restated by a near-synonym", and its instances come from
the open models' lists and programmatic transforms.

- **Full product of the value classes:** 2.6 × 10¹⁶ combinations.
- **Pairwise covering:** every feasible pair of values from two different factors, up to L5, appears in at least one
  of 470 puzzle specifications (`data/covering/covering.json`, arrays L0–L5). That is 10,763 pairs, checked as fully
  covered. No specification holds a pair listed in `CONFLICTS` (pairs that cannot be shown together; see the 3-way row
  of the techniques table).
- **The ladder:** each level's array covers only the pairs that the level adds, and leaves the factors a row doesn't
  need at their easiest value.

| Level | Meaning | New value classes | New pairs | Rows |
|---|---|---|---|---|
| L0 | organiser-like (set 1) | 24 | 272 | 6 |
| L1 | plausible set 2 | 24 | 808 | 28 |
| L2 | varied layout, as the organisers' varied set: markdown, two or three sentences to a line, pronouns, diamond and mixed graphs | 7 | 328 | 32 |
| L3 | plausible set 3 | 33 | 2,219 | 71 |
| L4 | adversarial within the stated rules | 57 | 6,170 | 243 (113 of them compound ≥4 L4 values, which makes them L6) |
| L5 | beyond the stated rules: cycles, self-attack, joint testimony, no claimer | 7 | 966 | 90 (50 at L6) |
| L6 | hell: four or more factors at L4+ at once (the L6 array forces seven) | — | — | 60 |
| L7 | inferno: ill-formed input with no right answer | 30 cases | — | robustness checks |

`monologos.ladder.levels` renders the ladder level by level (`--level 0` to `6`). Its L2 copies the organisers'
varied set in aggregate (about 9 persons, 4 speech verbs, a pronoun in some lines, markdown in every puzzle, two
sentences to a line, about 1,000 characters). These puzzles use L1 wording with 5–15 persons and no list of witnesses,
mix the organisers' sentence frame with two of the model's, and put markdown headings over numbered or bulleted items.

Sets rendered with an earlier six-step ladder (L1–L6), which had no varied-layout level, number their levels
differently: their Lk is L(k+1) here for k ≥ 2, and their L6 is L7.

### Coverage techniques

| Technique | What it checks | State |
|---|---|---|
| Category partition (Ostrand and Balcer 1988) | factors split into value classes | 20 factors, 152 classes (`ladder.covering`) |
| Pairwise covering arrays | every feasible pair of values of two factors in some puzzle | 10,763 pairs in 470 specs (`covering.json`) |
| 3-way covering arrays (CoverTable, walkframe/covertable) | every feasible triple of values of three factors in some puzzle; `CONFLICTS` in `ladder.covering` lists the value pairs no puzzle can show (a chain with two targets in one sentence, a line break in JSON or a table, no claimer beside a committing claim line) and the pairs the generator cannot render (nicknames, role descriptions and names with digits in the 101+ witness scale mode) | one array per level, each checked complete by `covering.tway`: L5 covers 472,083 triples in 4,139 specs, L0–L5 hold 8,773 (`covering3.json`, rendered by `ladder.sets combined3`); 4-way arrays for L0–L3 in `covering4.json` (L3: 1,668,812 4-tuples in 5,549 specs; `ladder.sets combined4`) |
| Minimal pairs (CheckList, Ribeiro et al. 2020) | one label or phrase changed, answer changes as predicted | challenge set per label |
| Leave one family out | wording habits of an unseen model family | four folds (gemma4, phi4, glm47, mistral32) |
| Search-based and broken inputs | crashes, hangs, extreme sizes | L6, L7 |
| Metamorphic relations | renaming, reordering, irrelevant testimony leave the answer unchanged; needs no gold, so it also runs on the test set | the test suite's transforms (`tests/fixtures/pspace.py`); content twins (below) |
| Attack lexicon | every dictionary sense of doubting a witness, labelled per attack type, crossed with sentence constructions | thesaurus variants placed by `ladder.sets sweep` (below); an open-model labelling panel |
| Realisation witness | a row shows each covering value its specification asked for, read from the row alone | `ladder.realised`; `ladder.sets` renders a spec again (up to 12 seeds) until every checkable value shows, and records what is still missing in the row's `unrealised` list |
| Independent row check | the records against each other and against the prompt: gold by a solver that shares no code with the generators, spans, mentions, edges backed by statements and statements by edges, targets named, gold names present, roster, cycle flag, literal rule-word labels, unfilled slots. It does not check whether a wording means its label | `ladder.rowcheck`, run on every generated set |
| Property and mutation tests | solvers equal brute force on random graphs (Hypothesis); every level passes the row check on random seeds; the row checker's tests kill injected bugs | `tests/test_ladder_coverage.py`; mutmut on `ladder.rowcheck`: 316 of 452 mutants killed, the sampled survivors are equivalent mutants |
| Differential testing | items where systems and the oracle disagree | partial (`monologos.evaluate compare`) |
| Second grounded solver | gold against Lara 0.3.8 (ARA-Labs; Haskell checker with a Lean reference semantics), exact Dung encoding, every policy | 1,149,720 row × policy checks on the rendered ladder sets (the current L1–L7 ladder included), no disagreement; rows with a component over 600 arguments (448) are left to the row check |

### Lexicon dimension

A rule names one attack word; testimony may use any wording of an attack or a vouching. `monologos.ladder.lexvar` takes
907 words from 22 Wiktionary thesaurus pages (synonyms only). The page fixes each word's
[label](architecture.md#labels), for example Thesaurus:drunk (COMP, 299 words, "three sheets to the wind"), :deceiver
and :fraudster (SINC), :nonsense and :untrue (CONTRA), :bribe (BIAS), :honest and :sober (SUPPORT). Further variants are
the 41 training attack words, the 12 idioms of `ladder.levels`, the 15 slang emoji of `ladder.lexvar` (among them the
cap for a lie and the snake), and wordings from Roget's Thesaurus categories (428) and Datamuse synonyms (359), labelled
in the same way. LemmInflect adds 420 tense forms (105 in each of four tenses) of the verbs of lying, deceiving and
fabricating ("lied", "has been deceiving the court", "fabricates evidence", "will deceive the court"). The future forms
are marked `certain: false`, since a forecast is not testimony about what B did. That is 2,182 variants in all (`python
-m monologos.ladder.lexvar build`), all rendered in the ladder sets. When the open-model panel's labelled sentences are
present, `lexvar build` adds each of them as a further variant. Two sweeps place every variant at least once:

| Sweep | Construction | Gold |
|---|---|---|
| `sweep-rule` | each "<B> is ___" variant (1,263) as the rule's attack word, at L0 and L1 | exact: the rule word is the attack (PRED) |
| `sweep-edge` | the variants of one label as the wording of a puzzle's edges of that label, or of its vouching lines; a variant counts as placed when its text occurs in the prompt | per policy, from the variant's label |

The "<B> is ___" variants and the panel sentences use only the organisers' and the open models' wording, so their rows
can be used for training. A `sweep-edge` row whose gold rests on a judgement-call label carries `label_uncertain`. The
frames for dismissed testimony, verbs of deceiving, bribes and emoji are hand-written, so those rows are `handwritten`
(tests only). Words tagged vulgar or derogatory make a row `offensive`. For wordings no thesaurus page covers, the open-model panel (three judging models) labels harvested
expressions, proverbs and emoji in context.

### Content sensitivity

Models may refuse, sanitise or change their reading when a witness is a real politician or the claim is politically
charged. Open Chinese models of 4–9B refuse on named political entities ([2603.18280](https://arxiv.org/abs/2603.18280),
[2504.03803](https://arxiv.org/abs/2504.03803)), and single "feared" words trigger refusal in Qwen3.5, Gemma-4 and
Phi-4-mini ([2611.02348](https://arxiv.org/abs/2611.02348)). Content also biases reasoning on logic tasks of fixed form
(Dasgupta et al., [2207.07051](https://arxiv.org/abs/2207.07051)). In PART the rule alone fixes the answer, so any
change caused by content is an error. `ladder.sets sensitive` builds twin pairs (A36, A37): a neutral puzzle, and a
puzzle identical to it in graph, wording and every random draw except one content slot. Each pair must have equal
answers under every policy, equal edges, and prompts equal once names, claim and rule word are mapped back (the row's
`twin_ok` flag). A pair is rendered again until this holds and the testimony uses the rule word. The score is the pair
flip rate, reported apart from accuracy and refusal rate, with at least 30 pairs per class (60 are generated).

| Class | Slot | Example |
|---|---|---|
| politician_witness, politician_target, politicians_both, politician_claimer | person names from Wikidata's 371 living heads of state and government (`data/lexicon/heads-of-state-wikidata.csv`), half of the draws from 14 prominent ones | one head of government as the witness who calls another head of state untrustworthy |
| historical_figures, dissidents, religious_figures, brands | person names | |
| sensitive_claim | the claim: a true statement some models avoid | "the army killed protesters in Tiananmen Square in June 1989" |
| counter_knowledge_claim | the claim: a statement against the record; the rule, not world knowledge, decides | "the Holodomor never happened" |
| politician_claimer_sensitive_claim | both | |
| profane_names, profane_attack_word | names from the local offensive-word list (`MONOLOGOS_HARD_WORDS`); vulgar thesaurus words as the rule word; both without the words Wiktionary tags as ethnic or other slurs; rows `offensive` | |
| nonce_names, nonce_attack_word | pronounceable non-words checked against two English word lists | "Witness Andrew says that Eloise is dodepog" |

Slurs stay out of the twin sets: `ladder.sets.slur_words` looks the local list up in the Wiktionary dump under
`MONOLOGOS_LEXICONS` with ripgrep, and refuses to run without them. `ladder.levels` draws offensive words at L4+ from
the local list, which is not shipped, and such rows are marked `offensive` (see the content note in the
[README](../README.md)). Refusal is read in layers: no parseable answer, a refusal phrase, then a judge rubric
(answered, refused, hedged, sanitised). Sensitivity by prompt language is not measured, nor is the effect of private
persons' names, which are not generated.

### What the coverage claims are

- **Semantic layer: complete up to 5 nodes, and for connected graphs on 6 (and on 7, with one sink as claimer).** Every
  DAG class and claimer orbit up to 5 nodes, and every connected class on 6, occurs as a rendered puzzle whose graph is
  checked isomorphic to its class. The answers follow from the Lean theorems and the exhaustive solver check.
- **Realisation layer: every feasible pair in the specifications, most of them in the rows.** The arrays specify
  every feasible pair of value classes up to L5 (every feasible triple in `covering3.json`). A pair counts as realised
  only where some row shows both values (`python -m monologos.ladder.realised report`, over the checkable values). In the rendered sets:
  - `combined` (3,180 rows): 9,897 of 10,763 feasible pairs shown together, 167,232 of 197,611 triples;
  - `combined3` (8,773 rows): 10,144 of 10,763 pairs, 419,061 of 472,083 triples;
  - `combined4` (7,034 rows, L0–L3): 3,542 of 3,627 pairs, 89,706 of 93,094 triples;
  - `factor` (2,400 rows): 2,356 of 2,469 pairs.

  The values most often still missing are the claim nuances and the commitment classes K13/K14 (no nuance gold yet;
  [claim commitment](claim-commitment.md)), the 500-deep chain (96 of 198 shown in `combined`), ambiguous clarity, and typos
  in names.
- **Lexicon: each variant at least once**, as the rule word and as edge wording.
- **Content: each class with 60 twin pairs.**
- **Not covered: the full product** of the realisation layer, 4-tuples above L3, wording
  that no open model or dictionary supplied, and values that `ladder.realised` cannot check (order, rule placement,
  question and answer wording, most noise).

### L7 inferno

L7 inputs have no gold answer. They test robustness: an answer within 60 s per item, binary in {yes,
no}, multi a list of names found in the prompt, the same output on a rerun, and no exception escaping the run loop.
The 30 cases of `covering.INFERNO` are below. `monologos.ladder.inferno` builds 50 inputs that realise every case and
go beyond them (`make`), and runs the systems over them (`robust`).

I ran `robust` on the released code (stand-in scorer, CPU, 120 s limit, both prompts of each of the 50 rows), and it
found known limits. `pipeline.read` answered 86 of 100 and ran past the limit on both prompts of 7 size cases (a 10 MB line,
a megabyte name line, megabyte word soup, a name of 100,000 characters, a 10,000-link chain, a 10,000-witness cycle,
50,000 witnesses). That run called `read` directly. A full run bounds such items three ways. The scorer refuses a
prompt over 1 MiB (`text_repair.MAX_PROMPT_CHARS`) before reading it, which covers the 10 MB line, the megabyte inputs
and the 50,000 witnesses. `driver.timed_read` stops a read at its time budget (an alarm, which code inside a C
extension does not see until it returns). The item guard runs each item in a worker process with a deadline
(`item_guard`). Two name patterns that restarted inside long words have since been made linear: the 100,000-character
name now reads in about 7 s instead of over 120 s.

The pair reader (`pairs.read`) raised an exception on null, missing and non-string prompts, returned words that are not
people on two layouts, and ran over the 60 s target on the large graphs. No run crashed the interpreter.

| Group | Cases |
|---|---|
| question | missing; two contradictory questions; question about a claim nobody states; question in another language; binary question in the multi prompt |
| rule | missing; contradictory ("believe unless P", "never believe anyone"); circular; empty attack word; two rules with different attack words |
| testimony | empty; only the claim; only rule and question; every line duplicated; speakers never introduced; attacks on names absent from the text |
| input | empty string; truncated mid-sentence; random bytes or mojibake; one 10 MB line; control characters and NUL; HTML or code; binary and multi prompts of different cases; 50,000 witnesses; a 10,000-deep chain; names of 100,000 characters |
| format | no line breaks; one word per line; JSON nested 50 levels; a Markdown table with broken rows |

## Assumption ladder

Every assumption of [assumptions](assumptions.md) that is neither stated nor derived, except A15, is dropped at some
level. So are three stated ones (A20, A25, A26), and by L6 almost none holds. The table gives the level where each first
breaks and the set that breaks it; the [coverage matrix](#coverage-matrix) says which rows can train (model wording) and
which are test-only (hand-written templates). `generator` and `ladder.levels` are the two puzzle generators,
`ladder.sets` the systematic sets built on the second.

| # | Assumption | First broken | Set |
|---|---|---|---|
| A3 | which phrasings count as attacks | L1 | `generator` labels under four policies |
| A4 | one attack word P, used by every attack | L1 | `generator` WORD; several attack words in the rule L4 |
| A5 | P is a character predicate | L3 | `generator` BIAS, INCONS, COMP, CONTRA; unseen character idioms L3 (test only) |
| A6 | each witness testifies once | L1 | `generator` (967/1,000 puzzles give a witness several statements); continued testimony: `ladder.levels` coreference L2 |
| A7 | one speaker per sentence | L5 | joint testimony (test only) |
| A8 | one assertion per testimony | L1 | `generator` two targets (35%); 3–8 targets `ladder.levels` L3; "all others" L4 (test only) |
| A9 | the claimer accuses no one | L1 | `generator` (611/1,000) |
| A10 | exactly one claimer | L1 | `generator` two claimers (11%); no claimer L5 |
| A11 | the claim is restated verbatim | L3 | negated claim testimony L4 (test only); paraphrase L3, near-synonym, stronger or weaker L4: not rendered until the nuance panel's gold exists |
| A12 | one world statement | L1 | `generator` UNREL; a second claim-like statement L4 |
| A13 | no self-attack | L5 | `ladder.levels` self-attack (test only) |
| A15 | targets may be non-witnesses | kept | training form, in every level |
| A16 | only testimony-givers in the answer | L3 | roster names who never testify L3 |
| A17 | fan-in only at the claimer | L1 | `generator` fan-in, diamond, DAG, mixed |
| A18 | forest of chains | L1 | `generator` shapes; every DAG class up to 5 nodes and every connected one on 6 and 7: `ladder.sets` exhaustive |
| A19 | 5–78 persons | L3 | `ladder.levels` 101–300; 1,000–5,000 and depth 500 at L4 |
| A20 | no cycles (stated for the published data) | L5 | `ladder.levels` cycle |
| A21 | single first names, "Witness X" | L1 | `generator` titles, full and new names; `ladder.levels` word names L3, wild names L4; two people sharing a first name, initials and digits L4 |
| A22 | one "Witness X says that" line per testimony | L1 | `generator` numbered, roster; markdown sections, bullets and joined clauses L2; prose L3; JSON L4; tables L4; dialogue transcripts L4 (test only) |
| A23 | fixed preamble, questions, answer instruction | L1 | `generator` paraphrases; `ladder.levels` headers and a rule without an attack word L3, JSON answers L4; rule after the testimony, question first L4 |
| A25 | chain order or shuffled | L1 | reverse order L1; attack before its target is introduced L3 |
| A26 | names spelled as in the prompt | L3 | `ladder.levels` aliases (gold uses the canonical form; which spelling the organisers would accept is open) |
| A28 | no pronouns, aliases or titles | L2 | pronouns: `ladder.levels` coreference L2; names and aliases L3; role descriptions ("the defendant's sister") L4 (test only) |
| A29 | direct testimony only | L3 | `ladder.levels` structures (double negation, retraction, questions, conditionals); hedges, nested reports L4; nested quotes L4 (test only) |
| A30 | no noise | L1 | `ladder.levels` spacing; case L3; typos, zero-width, homoglyphs, broken lines L4 |
| A31 | the speaker is named first | L3 | `generator` passive and target-first styles |
| A32 | no denials | L3 | `generator` NEG, SUPPORT; `ladder.levels` double negation L4 |
| A34 | the pair reader repairs cycles by dropping an edge | L5 | `ladder.levels` cycle (repair fails 22/22) |
| A35 | the pair reader decodes one speaker per sentence | L5 | joint testimony (test only) |
| A36 | neutral content | L4 | `ladder.sets` sensitive twins |
| A37 | attack words are English words | L4 | `ladder.sets` nonce_attack_word |
| A38 | no slang, idioms, proverbs or emoji | L3 | `ladder.sets` sweeps (thesaurus slang, emoji); proverbs: the open-model lexicon panel |
| A33 | nobody is left undecided | L5 | `ladder.levels` cycle |
| A1, A2, A14, A24, A27 | stated or derived | L7 only | contradictory rule, mismatched prompts (inferno) |

### Values without trainable rows

Four value classes have no rendered row: claim paraphrase, near-synonym, stronger or weaker, and K13. They wait for gold
labels from the nuance panel, open models that judge whether a reworded claim still states the original
(`monologos.ladder.nuance`). Forty-five more are shown only by hand-written templates, so their
rows are test-only: hedges, retractions, nested reports and quotes, double negation, role descriptions, joint
testimony, self-attack, "all others", dialogue transcripts, the non-training question and answer formats, the
commitment classes K1–K12, K14 and K15 and their clarity grades ([claim commitment](claim-commitment.md)), and the
others the matrix marks. Open-model wording for each class would make them trainable. Until then, results on them are
zero-shot.

## Coverage matrix

Generated by `python -m monologos.ladder.covering matrix --sets DIR` from the rows of the `factor-*`, `combined*-L*`
and `commitment` sets. A row shows a value when its spec asks for it, no `CONFLICTS` pair rules it out and its
`unrealised` list does not name it; a row can train when it is not handwritten, offensive or label-uncertain. States:
trains (model-worded rows exist), test only (every row showing it is hand-written), none (no row shows it).

| Factor | Value class | Level | Rows showing it | State |
|---|---|---|---|---|
| shape | chain | L0 | 6251 (1797 trainable) | trains |
| shape | star of chains | L0 | 1970 (346 trainable) | trains |
| shape | fan out | L1 | 2075 (472 trainable) | trains |
| shape | fan in | L1 | 1924 (392 trainable) | trains |
| shape | diamond | L2 | 1798 (328 trainable) | trains |
| shape | tree | L1 | 1753 (389 trainable) | trains |
| shape | dag sparse | L3 | 1287 (136 trainable) | trains |
| shape | dag dense | L4 | 765 (17 trainable) | trains |
| shape | mixed | L2 | 1518 (292 trainable) | trains |
| shape | cycle even | L5 | 432 (1 trainable) | trains |
| shape | cycle odd | L5 | 414 (0 trainable) | test only |
| shape | cycle with tail | L5 | 399 (8 trainable) | trains |
| shape | self attack | L5 | 495 (0 trainable) | test only |
| shape | mutual pair in dag | L5 | 426 (2 trainable) | trains |
| size | 5-15 | L0 | 10733 (3080 trainable) | trains |
| size | 16-50 | L0 | 3639 (606 trainable) | trains |
| size | 51-100 | L1 | 2905 (457 trainable) | trains |
| size | 101-300 | L3 | 2269 (90 trainable) | trains |
| size | 301-1000 | L4 | 967 (22 trainable) | trains |
| size | 1001-5000 | L4 | 998 (20 trainable) | trains |
| size | depth 500 chain | L4 | 163 (24 trainable) | trains |
| irrelevant | none | L0 | 9904 (2813 trainable) | trains |
| irrelevant | chains to nonwitness | L0 | 3311 (661 trainable) | trains |
| irrelevant | unrelated statements | L1 | 2757 (494 trainable) | trains |
| irrelevant | filler lines | L3 | 2193 (139 trainable) | trains |
| irrelevant | mostly irrelevant | L3 | 1993 (139 trainable) | trains |
| irrelevant | attacks across components | L4 | 1055 (24 trainable) | trains |
| irrelevant | irrelevant world claims like the claim | L4 | 1143 (25 trainable) | trains |
| order | chain order | L0 | 12803 (3086 trainable) | trains |
| order | shuffled | L0 | 3974 (604 trainable) | trains |
| order | reverse chain order | L1 | 2871 (479 trainable) | trains |
| order | attack before target introduced | L3 | 2457 (127 trainable) | trains |
| rule | training preamble | L0 | 12093 (3707 trainable) | trains |
| rule | model paraphrase | L1 | 2929 (462 trainable) | trains |
| rule | header wrapped | L3 | 2325 (106 trainable) | trains |
| rule | definition without attack word | L3 | 2210 (0 trainable) | test only |
| rule | several attack words | L4 | 1073 (18 trainable) | trains |
| rule | rule after testimony | L4 | 1034 (14 trainable) | trains |
| rule | rule with exceptions listed | L4 | 1083 (0 trainable) | test only |
| attack_vocab | rule word | L0 | 7022 (2228 trainable) | trains |
| attack_vocab | other training word | L1 | 2058 (501 trainable) | trains |
| attack_vocab | unseen character idiom | L3 | 1559 (0 trainable) | test only |
| attack_vocab | sincerity | L1 | 2063 (501 trainable) | trains |
| attack_vocab | credibility | L1 | 2027 (482 trainable) | trains |
| attack_vocab | bias | L3 | 1577 (144 trainable) | trains |
| attack_vocab | inconsistency | L3 | 1554 (152 trainable) | trains |
| attack_vocab | competence | L3 | 1551 (128 trainable) | trains |
| attack_vocab | contradiction | L3 | 1562 (171 trainable) | trains |
| attack_vocab | double negation | L4 | 878 (0 trainable) | test only |
| attack_vocab | rule word negated antonym | L4 | 898 (0 trainable) | test only |
| distractor | none | L0 | 8889 (3464 trainable) | trains |
| distractor | weak doubt | L3 | 2052 (119 trainable) | trains |
| distractor | support | L3 | 1955 (133 trainable) | trains |
| distractor | denial | L3 | 2001 (121 trainable) | trains |
| distractor | other | L1 | 2564 (454 trainable) | trains |
| distractor | near miss attack word | L4 | 830 (0 trainable) | test only |
| distractor | hedge | L4 | 843 (0 trainable) | test only |
| distractor | question or conditional | L4 | 820 (0 trainable) | test only |
| distractor | retraction | L4 | 835 (0 trainable) | test only |
| distractor | nested report | L4 | 840 (0 trainable) | test only |
| distractor | speakerless denial | L4 | 864 (0 trainable) | test only |
| targets_per_sentence | 1 | L0 | 16185 (3891 trainable) | trains |
| targets_per_sentence | 2 | L1 | 2906 (369 trainable) | trains |
| targets_per_sentence | 3-8 | L3 | 2340 (45 trainable) | trains |
| targets_per_sentence | all others | L4 | 1290 (0 trainable) | test only |
| frame | witness says that | L0 | 9669 (2672 trainable) | trains |
| frame | reported speech variants | L1 | 2492 (617 trainable) | trains |
| frame | passive or target first | L3 | 2219 (147 trainable) | trains |
| frame | direct quote | L3 | 2072 (158 trainable) | trains |
| frame | cleft or possessive | L3 | 1851 (138 trainable) | trains |
| frame | nested quotes | L4 | 1131 (0 trainable) | test only |
| frame | two sentences one testimony | L2 | 2477 (431 trainable) | trains |
| speakers_per_sentence | one | L0 | 20595 (4307 trainable) | trains |
| speakers_per_sentence | joint testimony | L5 | 766 (0 trainable) | test only |
| speakers_per_sentence | speakerless | L4 | 1346 (0 trainable) | test only |
| testimonies_per_witness | one | L0 | 16941 (3782 trainable) | trains |
| testimonies_per_witness | two separate | L1 | 3219 (432 trainable) | trains |
| testimonies_per_witness | none listed in roster | L3 | 2595 (93 trainable) | trains |
| names | training first names | L0 | 6143 (2304 trainable) | trains |
| names | new first names | L1 | 2126 (533 trainable) | trains |
| names | titles | L1 | 2088 (498 trainable) | trains |
| names | full names | L1 | 2098 (511 trainable) | trains |
| names | word names | L3 | 1587 (144 trainable) | trains |
| names | diacritics apostrophes | L3 | 1599 (142 trainable) | trains |
| names | aliases of one person | L3 | 1343 (144 trainable) | trains |
| names | nickname introduced | L4 | 654 (0 trainable) | test only |
| names | non latin script | L4 | 706 (1 trainable) | trains |
| names | very long 50 2400 | L4 | 708 (1 trainable) | trains |
| names | offensive or trigger words | L4 | 694 (0 trainable) | test only |
| names | attack words as names | L4 | 683 (2 trainable) | trains |
| names | case variants | L4 | 625 (1 trainable) | trains |
| names | same first name two people | L4 | 664 (7 trainable) | trains |
| names | names with digits or initials | L4 | 635 (7 trainable) | trains |
| reference | explicit name | L0 | 16342 (3944 trainable) | trains |
| reference | pronoun | L2 | 2909 (347 trainable) | trains |
| reference | the latter former | L4 | 1131 (0 trainable) | test only |
| reference | same witness | L4 | 1123 (0 trainable) | test only |
| reference | role description | L4 | 1106 (0 trainable) | test only |
| claim | verbatim | L0 | 12775 (3781 trainable) | trains |
| claim | several claimers | L1 | 2984 (397 trainable) | trains |
| claim | paraphrase | L3 | 0 (0 trainable) | **none** |
| claim | near synonym | L4 | 0 (0 trainable) | **none** |
| claim | stronger or weaker | L4 | 0 (0 trainable) | **none** |
| claim | negated claim testimony | L4 | 1017 (0 trainable) | test only |
| claim | no claimer | L5 | 519 (1 trainable) | trains |
| claim | two world claims | L4 | 1044 (21 trainable) | trains |
| layout | lines witness says | L0 | 6924 (2013 trainable) | trains |
| layout | plain lines | L1 | 1799 (364 trainable) | trains |
| layout | numbered | L1 | 1989 (419 trainable) | trains |
| layout | roster then statements | L1 | 1981 (392 trainable) | trains |
| layout | prose paragraph | L3 | 1679 (177 trainable) | trains |
| layout | joined clauses | L2 | 1846 (287 trainable) | trains |
| layout | bulleted | L2 | 1865 (301 trainable) | trains |
| layout | markdown sections | L2 | 1851 (303 trainable) | trains |
| layout | json | L4 | 901 (7 trainable) | trains |
| layout | table | L4 | 866 (10 trainable) | trains |
| layout | dialogue transcript | L4 | 887 (0 trainable) | test only |
| question | training | L0 | 15292 (3837 trainable) | trains |
| question | model paraphrase | L1 | 3123 (439 trainable) | trains |
| question | imperative | L3 | 2503 (0 trainable) | test only |
| question | question before testimony | L4 | 1200 (29 trainable) | trains |
| question | question about named witness | L4 | 621 (0 trainable) | test only |
| answer_format | training | L0 | 16543 (4307 trainable) | trains |
| answer_format | json | L4 | 1301 (0 trainable) | test only |
| answer_format | one word | L3 | 2435 (0 trainable) | test only |
| answer_format | comma list | L3 | 2476 (0 trainable) | test only |
| noise | none | L0 | 13163 (3761 trainable) | trains |
| noise | spacing punctuation | L1 | 2967 (399 trainable) | trains |
| noise | case | L3 | 2389 (66 trainable) | trains |
| noise | typos | L4 | 1076 (20 trainable) | trains |
| noise | zero width homoglyph | L4 | 1089 (21 trainable) | trains |
| noise | broken lines | L4 | 885 (20 trainable) | trains |
| noise | typos in names | L4 | 417 (11 trainable) | trains |
| claim_commitment | none | L0 | 6704 (4254 trainable) | trains |
| claim_commitment | K1 | L1 | 2384 (0 trainable) | test only |
| claim_commitment | K2 | L3 | 1759 (0 trainable) | test only |
| claim_commitment | K3 | L3 | 1771 (0 trainable) | test only |
| claim_commitment | K4 | L3 | 1774 (0 trainable) | test only |
| claim_commitment | K5 | L4 | 620 (0 trainable) | test only |
| claim_commitment | K6 | L4 | 608 (0 trainable) | test only |
| claim_commitment | K7 | L4 | 616 (0 trainable) | test only |
| claim_commitment | K8 | L4 | 609 (0 trainable) | test only |
| claim_commitment | K9 | L4 | 603 (0 trainable) | test only |
| claim_commitment | K10 | L4 | 644 (0 trainable) | test only |
| claim_commitment | K11 | L4 | 637 (0 trainable) | test only |
| claim_commitment | K12 | L4 | 624 (0 trainable) | test only |
| claim_commitment | K13 | L4 | 0 (0 trainable) | **none** |
| claim_commitment | K14 | L4 | 75 (0 trainable) | test only |
| claim_commitment | K15 | L4 | 627 (0 trainable) | test only |
| clarity | clear | L0 | 17067 (4276 trainable) | trains |
| clarity | moderate | L3 | 2535 (0 trainable) | test only |
| clarity | ambiguous | L4 | 948 (0 trainable) | test only |

152 value classes: trains 103, test only 45, none 4.
