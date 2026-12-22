# Only Reading Is Left: modelling the puzzle space

Monologos at PART 2027, technical report.

Dmytro Shpetnyi, V. N. Karazin Kharkiv National University. December 2026.

This report is the long companion of the Monologos system paper for the PART 2027 shared task (ArgMining 2027, EACL
2027). The paper has four pages; this report has the room to say how the problem was approached, what the final system
does at each step, what was tried and dropped, and how the work was kept clean of the test data. The reference
material it summarises is in the other documents of `docs/`: [architecture](architecture.md),
[assumptions](assumptions.md), [problem space](problem-space.md), [claim commitment](claim-commitment.md),
[constructions](constructions.md) and [data provenance](data-provenance.md).

## Contents

1. [The task, and what it leaves to the reader](#1-the-task-and-what-it-leaves-to-the-reader)
2. [The approach: model the space, not the answer](#2-the-approach-model-the-space-not-the-answer)
3. [The final system](#3-the-final-system)
4. [The three runs](#4-the-three-runs)
5. [Data and training](#5-data-and-training)
6. [How changes were accepted](#6-how-changes-were-accepted)
7. [What did not work](#7-what-did-not-work)
8. [Results](#8-results)
9. [Error analysis](#9-error-analysis)
10. [Integrity: the test data](#10-integrity-the-test-data)
11. [Compliance and the use of AI](#11-compliance-and-the-use-of-ai)
12. [Limitations](#12-limitations)
13. [Reproducing the work](#13-reproducing-the-work)

## 1. The task, and what it leaves to the reader

A PART puzzle (Steging et al., 2025; PART 2027 overview) states a rule, *witnesses should always be believed unless
there is believable testimony that they are P*, where P is an attack property such as "lying" or "not reliable". It
then lists what each witness says and asks one of two questions about the same case: whether a stated claim can be
believed (binary) or which witnesses can be believed (multi-label). Each puzzle is generated from a directed attack
graph: a testimony that B is P is an attack from the speaker to B.

The shortest training puzzle, under the rule "believed unless there is believable testimony that they are a spy":

```text
Witness Aidan says that Sophia is a spy
Witness Aria says that Aidan is a spy
Witness Grayson says that the account was hacked
Witness Brooklyn says that Grayson is a spy
Witness Sophia says that Grayson is a spy
```

Nobody accuses Aria or Brooklyn, so both are believed. Aria defeats Aidan, which leaves Sophia without a believed
accuser, and Brooklyn and Sophia defeat Grayson. The believed witnesses are Aria, Brooklyn and Sophia, and Grayson's
claim that the account was hacked cannot be believed.

**The answer is fixed once the graph is known.** "Believed unless a believed witness accuses you" is the
characteristic function of an abstract argumentation framework (Dung, 1995), and the answer is its grounded extension:
accept the unattacked, reject what the accepted attack, repeat until nothing changes. On the acyclic graphs the
organisers promise, this is the only complete extension, so the task has one correct answer per puzzle, as the
organisers say. I proved this in Lean (§2.3).

**The training data shows almost none of the variation the test promises.** All 3,000 training puzzles use one sentence
template ("Witness X says that …"), one rule, 41 attack words, first names from a list of 474, one claimer, no pronouns,
aliases or titles, and no noise. The organisers announced that test set 2 would be "slightly more difficult" and test
set 3 would feature "extreme variation from the training distribution": graph shapes and sizes, testimony order,
irrelevant testimony, attack wording, statements, names and prompt wording. A rule-based reader written against the
training template answers all 3,000 training puzzles correctly, but that score says nothing about the other forms.

For a system builder, then, the task is to read text that differs from the training data in ways the training data does
not show. Two rules limit the resources: models must have open weights and at most 8B parameters in total, and closed
models are banned at every stage, including data generation.

## 2. The approach: model the space, not the answer

The design followed from one observation. Because the answer can be computed exactly from the graph, every error the
system makes is a reading error, and it can be traced to a line, a speaker, a pair of people, a name, or a decision
about what counts as an attack. The model has no reasoning to do, so I put the engineering effort into mapping the ways
a puzzle can be written. With that map, each kind of reading could be built, trained and measured on its own.

### 2.1 Two layers

A puzzle is a point in two layers ([problem space](problem-space.md)).

- The **semantic layer** is a finite argumentation framework with a set of claimers. The rules fix its answer.
- The **realisation layer** is the text that expresses it: layout, names, wording of attacks and statements, the
  claim, noise, irrelevant material.

The semantic layer is small enough to enumerate. The realisation layer is not. I described it with 20 factors, which
take 152 value classes between them (names that are ordinary words, a claim restated by a near-synonym, a rule placed
after the testimony, and so on). Their full product has 2.6 × 10¹⁶ combinations.

### 2.2 Stated rules and silent assumptions

I wrote down the organisers' stated rules verbatim (S1–S16) and, next to them, the regularities the training data
keeps without stating them (A1–A38): one attack word per puzzle used by every attack, one sentence per witness, the
speaker named first, one claimer, the claim restated verbatim, no pronouns, no denials, no noise, and so on, each with
its count on the 3,000 training items ([assumptions](assumptions.md)). The list did three jobs. It told me which
regularities a test set could break without breaking a stated rule. It gave every generated puzzle a record of which
assumptions it broke. And it separated what the task decides (S6, S7: the grounded reading) from what it leaves open
(A3: which phrasings, beyond the rule's own word, count as attacks).

### 2.3 What is proved and what is tested

The graph layer is proved in Lean 4 (`formal/PartCore.lean`, no `sorry`, standard axioms only):

- the grounded extension exists and is unique on every finite framework, cycles included;
- under acyclicity the characteristic function has exactly one fixed point, so the grounded extension is the only
  complete extension and no argument is undecided;
- renaming arguments renames the answers, and the order or repetition of edges does not change them, which licenses
  the label-preserving shuffles and renamings my generators use;
- with cycles the answer stays unique but members can be undecided (a 2-cycle has three complete extensions; a 3-cycle
  has an empty grounded extension), and undecided means not believed.

The solvers in the code were checked against a brute force on every digraph with self-attacks up to four nodes (66,066),
every loop-free digraph on five (1,048,576) and every DAG class up to six (6,326), with no disagreement. The generators'
answers were checked in the same way against a second, independent grounded solver (Lara 0.3.8, written in Haskell), in
1,149,720 checks of a generated row under an attack policy (§3.6).

The realisation layer cannot be proved: whether a sentence says that B is P is a question about English. I covered it
with techniques from software testing instead. The 20 factors are split into value classes (category partition), and
covering arrays combine them: the pairwise arrays hold every feasible pair of value classes up to ladder level L5
(§2.4), 10,763 pairs in 470 puzzle specifications, and the 3-way arrays hold 472,083 triples in 4,139 specifications.
The other techniques are minimal pairs, metamorphic relations (renaming, reordering and irrelevant testimony must not
change the answer), wording from one model family held out at a time, and ill-formed inputs.

### 2.4 The difficulty ladder

From the assumptions I built a ladder of levels. L1 varies L0 and L3 varies L2; L4 to L6 add adversarial, out-of-rule
and combined factors:

| Level | What changes |
|---|---|
| L0 | the organisers' form |
| L1 | plausible variations of it (other templates, titles and full names, rosters, several statements per witness, two claimers) |
| L2 | varied layout: markdown, several sentences to a line, pronouns |
| L3 | plausible variations of the varied set: prose, aliases, hedges and retractions, 101–300 witnesses |
| L4 | adversarial within the stated rules: noise, homoglyphs, JSON and tables, idioms and emoji, 5,000 witnesses |
| L5 | beyond the stated rules: cycles, self-attack, joint testimony, no claimer |
| L6 | four or more L4+ factors at once |
| L7 | ill-formed input with no right answer, checked for crashes, hangs and malformed output |

Every level is rendered by generators whose correct answers come from the exact solver on the graph they started from,
never from a model. The ladder was the system's specification: a new build could not do
significantly worse than the previous one on any part of it (§6).

### 2.5 Divide the reading

Reading a puzzle into a graph breaks into decisions of different kinds, and each went to the cheapest component that
could make it reliably:

| Decision | Made by | Why |
|---|---|---|
| Surface noise, layout, where the rule, testimony, question and claim are | rules | finite, checkable, and a model's error here is silent |
| Who the people are (titles, initials, aliases, look-alike spellings, pronouns) | rules, with a calibrated identity model | the answer must name people as the prompt spells them |
| Who speaks a line, and what it says about whom | a fine-tuned encoder | open-ended wording; the one decision that needs a learned model |
| Whether a line states the claim in other words | an off-the-shelf NLI model, as a fallback | rare, and verbatim restatement covers the training form |
| Which relations count as attacks | a policy, fixed in code | a normative choice the task leaves open (A3) |
| The answer | the grounded solver | exact |

No generative model answers a question in the submitted runs. Open-weight LLMs appear only in data generation, in
run 1's context reader and reviewer, and as a last-resort fallback reader that never fired in runs 2 and 3; every one
of them hands its reading to the same exact solver.

## 3. The final system

This section describes run 2; run 3 gave identical answers, and run 1 is described in §4. The code is the released code:
`monologos predict` regenerates run 2's 3,000 answers byte for byte on the stated stack (`scripts/reproduce.sh`). Module
names refer to `src/monologos/` ([architecture](architecture.md)).

```text
prompt ─▶ normalise ─▶ parse layout ─▶ certified router ──(certified)──────────────────────────▶ answer
                                          │ (not certified)
                                          ▼
                       people pass ─▶ placeholders ─▶ pair tagger ─▶ decode (policy LIT) ─▶ graph
                                                                    claim match / NLI ─▶ claimers
                                                                                         │
                                                       grounded extension ◀──────────────┘ ─▶ answer
```

### 3.1 Normalisation (`normalize.py`)

Normalisation removes surface noise without changing meaning, and a prompt without noise comes back unchanged
(`fold(p) == p`). It handles line separators, full-width forms and ligatures, invisible format characters, Unicode
spaces, dash and quotation-mark styles, editorial marks, words broken by a hyphen at a line end, statements run together, and lines in abnormal case.

### 3.2 Layout (`rules_reader.py`, `pipeline.py`)

Rules find the rule sentence and its attack property P, the testimony lines, any roster and nickname lines, the
question and, for binary prompts, the claim. They handle markdown headers, numbered and JSON statement lists,
"Statement k:" prefixes, the rule placed before or after the testimony, and lines broken mid-sentence. Roster lines
seed the people and are never testimony; nickname lines declare aliases.

### 3.3 The certified router (`exact_router.py`)

The router is a strict grammar derived from the training template. It certifies a prompt, and answers it, only when
every line parses; a prompt with anything the grammar does not know goes to the full reader. The router's code is loaded
only when every file matches a pinned SHA-256. It certifies all 3,000 training puzzles, and on the test sets it answered
2,012 of the 6,000 prompts. Because the grammar comes from the training file, the training score is a check of the
router, not of the reader; with the router off, the reader alone also answers 3,000 of 3,000 training puzzles.

### 3.4 People (`people.py`, `name_rules.py`, `identity.py`)

The people pass finds every mention of a person and groups the mentions into people. Titles ("Dr.", "Professor"),
initials, particles, suffixes and possessives are stripped to leave a core name. A one-word core joins the single longer
name that contains it, initials join the name they abbreviate, and nicknames declared in the text ("N, known as K") join
their person. References that open a sentence ("He", "This witness", "The latter") are resolved by rules. Each testimony
line is then rewritten with one placeholder name per person, drawn from the training names, so the tagger sees short
names of the kind it was trained on, and the answer is mapped back to the prompt's spelling.

The submitted runs merge names only when it is near-certain they are one person: forms that are Unicode-identical or
differ only in the kind of white space, invisible characters or quotation marks at the edges, and aliases the text
declares. Two forms that each testify are two people; forms a roster lists separately are never one person; names one
letter apart stay apart, since the training data has 636 believed pairs of names one edit apart. Visible look-alikes in
other scripts, accents and case are different people. The rule is "undermerge before overmerge": a wrong merge removes a
witness from the answer, while a wrong split can be harmless when the split-off form never testifies.

Pronouns and role references are resolved by rules. On gender-consistent development puzzles of tier 3 (the tiers number
my early development sets by difficulty), the rules resolved 120 of 124 references and a neural coreference model
(Maverick) resolved 67, so I kept the rules.

### 3.5 The pair tagger (`tagger.py`, `pairs.py`)

The only reading component I trained is a DeBERTa-v3-large sequence classifier (He et al., 2023; 435M parameters),
fine-tuned by me. Its input is the puzzle's attack word and one testimony sentence with a candidate speaker marked (`[S]
… [/S]`) and, optionally, a candidate target (`[T] … [/T]`). Without a target it decides whether the marked person made
the statement (SPK) or not (NONE); with one, it chooses among NONE and twelve relation labels, which follow the
defeaters of witness testimony in the argumentation literature (Prakken, 2004; Walton):

| Label | Example | Kind |
|---|---|---|
| PRED | B is P, with P the rule's own attack phrase | the rule's attack |
| WORD | B is a liar, with another attack word | attack word |
| SINC | B is lying; B fabricated the account | undercutting (veracity) |
| CRED | B's testimony cannot be trusted | undercutting |
| BIAS | B has a motive to lie | undercutting |
| INCONS | B contradicted their own earlier statement | undercutting |
| COMP | B could not have seen it | undercutting (perception) |
| CONTRA | B's statement is false | rebutting |
| WEAK | B's account is not corroborated | no attack |
| SUPPORT | B is telling the truth | vouching |
| NEG | B is not lying | negated attack |
| OTHER | B arrived late | a statement about B |

A sentence with two targets is two pair decisions. The puzzle's instruction wording never enters the input, so the
tagger learns the sentence, not the template. The fine-grained scheme exists because the boundary of "attack" is a
policy decision (§3.6): with the relation labelled finely, the policy can change without retraining.

### 3.6 Decoding under a policy (`pairs.py`, `generator.py`)

Each line's speaker is its most probable SPK candidate. A pair is an attack when the probability mass of the policy's
attack labels exceeds one half. Which labels count is a policy:

| Policy | Attack labels | Reading |
|---|---|---|
| LIT (runs 1–3) | PRED | only the prompt's own attack relation |
| P0 | PRED, WORD | any attack word |
| R1 | PRED, WORD, SINC, CRED, BIAS, INCONS, COMP | source credibility |
| R3 | R1 + CONTRA | rebuttals count |

Before the test release I expected the boundary of "attack" to be the main judgement call and built the R policies for
it, grounded in impeachment doctrine and the testimony literature. Until the test release every policy counted any
attack word. Then the README the organisers published with the test data said "Answers must strictly follow the
instruction in the prompt", directly under the rule template. The sentence fits either reading. I meant to follow the
task's rules, with any accusation of dishonesty counting as an attack. I relied on my AI assistants' reading of the
line, which made "strictly" the rule's exact phrase. On the morning of test day an agent put one concrete case to me
(does "a swindler" attack under a rule about "a fraudster, a spy"?), with the items at stake and a recommendation to
hedge, and I deferred the decision. The question did not come back to me as a concrete case. So all three runs use LIT:
only testimony that the target is P, in the rule's own words or a grammatical variant of them, attacks. A line calling
someone "dishonest" under a rule about "liars" is no attack. The organisers' published answers (§9.1) count every lie
phrase, which made this the most expensive decision of the entry. Two guards apply under LIT: a report the speaker only
relays from an unnamed source ("her roommate told her that C is P") is no attack, and neither is an accusation put as a
question.

On my own sets, the switch to LIT exposed one weakness of a tagger trained mostly on broader policies: of 1,459
literal attacks it missed, 1,458 contained the rule's exact phrase and had been labelled WORD instead of PRED. The last
tagger step (v12) and the literal-form rules (`litforms.py`) were aimed at that boundary.

### 3.7 The claim (`rules_reader.py`, `claim_nli.py`)

A line states the claim when the rules match the claim word for word in an assertive frame; hearsay, questions, denials,
hedges and conditionals of the claim do not commit their speaker ([claim commitment](claim-commitment.md)). When no line
does, an NLI model (`sileod/deberta-v3-large-tasksource-nli`, 435M, off the shelf) checks whether a remaining non-attack
line entails "<speaker> says that <claim>", and the most probable line at 0.8 or above names the claimer. At an earlier
threshold of 0.5 it accepted 88 of 127 paraphrases on a challenge set and rejected 247 of 247 neutral distractors;
across my development sets it fires on 8 of 32,592 puzzles.

### 3.8 Solving and answering

The attacks form a graph over the people; its grounded extension is computed by the least-fixpoint iteration. The
multi-label answer lists the accepted people who made a statement. People named only as targets or in a roster are left
out, as the organisers' README requires: "only people who make a statement count as witnesses". The binary answer is
"yes" exactly when an accepted witness states the claim. Cycles are kept: grounded semantics leaves the members of an
unresolved cycle undecided (a believed attacker from outside can still decide it), and an undecided witness is not
believed. Names are answered in the prompt's spelling of each person.

### 3.9 When reading fails (`driver.py`, `item_guard.py`)

Each item runs in a worker with a time and memory budget. If a read fails, the answer comes from a fixed chain: the
certified router, a retry with twice the budget, run 1's answer to the item, a fallback reader (Qwen3.5-4B through
Ollama, which returns per-line speaker, target and claim readings as schema-checked JSON for the same exact solver),
and only then "[]" or "no". In run 2 the chain was never needed: 0 failed reads, 0 fallback answers and 0 items past
the deadline.

### 3.10 Size and cost

| Component | Parameters | Licence |
|---|---|---|
| Pair tagger, `monologos-part-tagger` (DeBERTa-v3-large, fine-tuned) | 435M | weights CC BY-SA 4.0; base MIT |
| Claim NLI, `sileod/deberta-v3-large-tasksource-nli` | 435M | Apache-2.0 |
| Fallback reader, Qwen3.5-4B (configured, never called in run 2) | 4.2B (language model; 4.66B with the checkpoint's unused vision encoder and multi-token-prediction head) | Apache-2.0 |
| spaCy `en_core_web_sm` 3.8.0 (one noun-phrase check in `speech_patterns.py`) | about 3M (15 MB on disk) | MIT |
| **Total configured** | **5.08B** (5.54B counting the whole Qwen checkpoint) | |

Run 2 ran on one AMD RX 7900 XTX (24 GB, ROCm) beside other jobs on a shared machine and took 5 h 10 min for the 3,000
test items; the reproduction on a free machine takes about three hours (18 minutes for a 300-item slice). A GPU run
needs about 4 GB of GPU memory.

## 4. The three runs

| Run | Code | Tagger | Extra readers | Policy |
|---|---|---|---|---|
| 1 | the build frozen before the test release | r5 | context reader and reviewer: two LoRA adapters on Qwen3-4B-Instruct-2507 | LIT |
| 2 | run 1 improved on my own sets only | v12 | none | LIT |
| 3 | run 2 after code review fixes and two waves of verbal-form rules | v12 | none | LIT |

**Run 1** is the pipeline as it stood before the test data appeared, with one change: its policy slot was switched to
LIT after my AI assistants read the README line on strict rule-following as a demand for the rule's exact phrase. It
adds two readers on one shared Qwen3-4B base. The context reader rereads lines whose sense depends on the rest of the
puzzle ("B gave a false statement": a lie or a mistake; hedged, reported or retracted claims); the reviewer rereads at
most two doubtful pairs per puzzle (attack probability between 0.1 and 0.9). Their probabilities are pooled with the
tagger's by fitted weights. Total size 4.96B. Their LoRA weights are not released, so run 1 cannot be rerun from the
release.

**Run 2** is the main run: the improved parser, normaliser and people pass, the certified router, the strict name
rules of §3.4, and tagger v12, with the context reader and reviewer off. Every change was chosen on my own sets
(§6, §10).

**Run 3** carries code-review fixes and two waves of rules for verbal forms of the attack phrase. They changed answers
on the sets I used to accept changes (11 gained, 0 lost) and on none of the 3,000 test items: run 3's answers are
byte-identical to run 2's. A third wave of verbal forms and a round of ladder-driven parser fixes were left out after
two external code reviews found cases they turned from right to wrong.

Run 2 differs from run 1 in the parser, the people pass, the tagger, the router and the readers at once, so the
difference between their scores (§8) cannot be credited to any one of them.

## 5. Data and training

### 5.1 Generators with exact answers

All training rows come from my generators (`generator.py`, `ladder/`). A generator starts from a graph (chains, stars,
fan-in, diamonds, any DAG class, large and deep graphs, cycles at L5), chooses names, a layout and wording for each edge
and statement, renders the puzzle, and computes the correct answer from the graph with the exact solver. A sentence's
relation label is the one its template was written for, except where panels of open-weight judges read the wording
otherwise. In that case the template carries the judges' label distribution, and the row takes the most probable label.

### 5.2 Wording from open models

Templates for attacks, statements, frames, rules and questions were written by open-weight models and kept or
rejected by panels of open-weight judges; paraphrases of generated sentences were kept only when code and the solver
confirmed that the label survived. Writers included gpt-oss-20b, Gemma-4-26B-A4B, Mistral-Small-3.2-24B, Phi-4,
GLM-4.7-Flash and Qwen3.6-35B-A3B; judges included Qwen3.5-397B-A17B, DeepSeek-V4-Pro, GLM-5.3 and Gemma-4-31B.
Each model's templates form a wording *family*; four families were held out in turn (leave-one-family-out), and the
templates of two further models (DeepSeek-V4.1-Flash, Llama-4-Maverick) are evaluation-only (`data/wording/deepseek*`,
`llama4*`). Llama-4-Maverick also wrote some training paraphrases (v10, v11), so its templates test unseen templates,
not an unseen model. The full list of models and
their roles is in [data provenance](data-provenance.md#models-whose-output-is-in-the-training-data).

The organisers' training data contributed names and layouts. The organisers' sample and test puzzles never entered
training or rules.

### 5.3 The attack lexicon

"Different types of attack relations" (S10) can mean any way English has of calling someone untrustworthy. I harvested
77,458 candidate senses from 47 source tags: open lexical resources (Wiktionary, Moby Thesaurus II, WordNet, FrameNet,
ConceptNet, PPDB, Roget's Thesaurus, HurtLex, MAGPIE, EPIE, PIE and others), US court opinions, the Old Bailey
Proceedings and ICTY trial transcripts, and published dictionaries of idioms, euphemisms and law, and books on testimony
and cross-examination (Walton; Vrij; Pozner and Dodd; Wigmore). An open-model panel screened and labelled the
expressions in context. A hand check of 100 random rows kept by the first strict screen found 66 right; the wrong rows
were mostly bare synonyms of the wrong sense and fragments cut from books, and the ranking and a second screen were
changed accordingly. Separately, 907 words from 22 Wiktionary thesaurus pages, together with Roget categories, Datamuse
synonyms, idioms, slang emoji and 420 inflected forms, give 2,182 lexical variants, each placed at least once in the
ladder as the rule word and as edge wording. Apart from the two `realtext` configs of the lexicon dataset
(`dshpet/argmining-part-attack-lexicon`), which hold whole source sentences, only expressions and short clauses of these
texts reach the released data. Quotations of the Old Bailey are listed and removable (`data/court-quotations.tsv`);
everything quoted from the ICTY transcripts, or written from them, is removed from the released data
([provenance](data-provenance.md)).

### 5.4 The training chain

The released tagger is the end of a chain of continued training from `microsoft/deberta-v3-large`, each step one pass
over rows drawn from its own pool (replay rows are rows from earlier steps):

| Step | Pool rows | Drawn | New data |
|---|---|---|---|
| cand-a | 10,497 puzzles (1,738,580 pairs) | all | puzzles rendered from open-model wording templates |
| r4-full | 150,000 | 150,000 | contrast pairs and replay |
| r5 (run 1) | 299,757 | 299,757 | regenerated ladder sets, construction rows, replay |
| v8 | 385,141 | 385,141 | open-model wording of statements, predicates and near misses |
| v9 | 437,150 | 144,000 | code-generated sentence frames |
| v11 | 671,165 | 144,000 | lexicon variants, paraphrases, noise, possessive and multi-target rows |
| v12 (runs 2–3) | 52,002 | 52,002 | replay and 16,002 code-labelled corrective rows |

Every step used seed 7, batch size 16, a learning rate of 1e-5 for the body and 1e-4 for the head, AdamW (weight decay
0.01), a linear schedule with 8% warm-up, gradient clipping at 1.0 and label smoothing of 0.1. The chain can be
retrained from the released pools (`scripts/train_tagger.sh`). The published pools lack the 1,906 rows that quoted,
echoed or were written from the ICTY transcripts ([provenance](data-provenance.md)), so a retrained chain sees slightly
fewer rows than the table lists.

The corrective rows of v12 follow from a diagnosis of v11's losses: it read future and habitual forms ("will be", "used
to be") as attacks, and also the second clause of lines with several statements.

## 6. How changes were accepted

A change was adopted only if it lost nothing that mattered. During development every candidate (a parser round, a tagger
step, a policy detail) was scored against the current build on the ladder and the held-out sets, group by group, with a
paired bootstrap. The evaluation harness resamples graph clusters (puzzles whose graphs share a Weisfeiler–Lehman hash),
so renderings of one graph do not count as independent evidence; the tagger gates resampled items. A candidate failed
when any group's interval lay wholly below zero with a significant sign test, whatever it gained elsewhere. Tagger v12,
for example, had no significant regression in any group (its largest loss: 2 of 3,000 puzzles of one ladder group, a
place name read as a speaker) and gained with intervals above zero in nine groups, among them unseen chains (+0.196) and
rule-phrase triples (exact, inflected and synonym rule words; +0.103). The test-day switch to LIT was the exception: the
sets with comma-list rules were not scored again under it, which kept the comma cut hidden (§9.4).

A change also had to pass two checks besides the scores. The test suite (about 12,000 tests: parser invariants, name
resolution, router gates, generator properties, end-to-end puzzles) had to pass, with known failures listed and
explained, and every code change to the release was checked against run 2 byte for byte on a 300-item slice; the release
reproduces all 3,000 answers.

The rule kept the system from trading one kind of puzzle for another. It also protected heuristics that hurt on the test
([post-mortem §5](../postmortem/POSTMORTEM.md#5-how-the-evaluation-missed-the-failing-classes)).

## 7. What did not work

The organisers asked for methods that did not work as well as those that did. All numbers in this section are from
development builds before the final system, on my own sets.

**A 4B model answering the puzzle directly.** On 10 training puzzles, Qwen3.5-4B answering by itself, without thinking
mode, reached 0.40 binary accuracy and got no multi-label answer exactly right. When the same model read the whole graph
in one pass and the exact solver answered, the scores were 0.97 and 0.90 on 30 training puzzles, at about six minutes
per puzzle on a CPU. The model can read; it cannot reliably reason over the graph, which is why no model reasons in the
final system.

**A pattern reader built on a 4B LLM (v1, 26 Nov).** My first system replaced names by letters so that thousands of
sentences collapsed into a few dozen patterns, read the familiar ones by rules and each unfamiliar one once with a 4B
model. It was cheap and transparent, but a single misread pattern cost every puzzle that used it, and voting over
three prompts fixed some wordings while breaking others. On the organisers' varied example set it reached 0.90 binary
and 0.58 multi-label exact. A trained pair tagger replaced it.

**An LLM rereading the tagger's doubtful pairs.** Letting the 4B reader rerank the disagreements of the first system
lowered its score on the varied example set from 0.88 binary and 0.48 multi-label exact (the NLI reader alone) to 0.80
and 0.46. A later cascade, in which the 4B reader reread every pair whose attack probability lay between 0.2 and 0.8,
flipped 42–68% of the pairs it was asked about. It lowered multi-label exact accuracy on eight of nine sets (development
0.94 → 0.887, tier 2 0.767 → 0.72, an earlier ladder's L2 0.66 → 0.51; tier 3 rose, 0.607 → 0.620) and binary accuracy
on eight of nine. In this configuration, a small LLM second-guessing a trained encoder on the encoder's own doubtful
cases did worse than the encoder.

**Voting and decoding tricks.** Seed votes and minimum-Bayes-risk decoding over the tagger's uncertain pairs, without a
reviewer, failed the acceptance rule. Isotonic thresholds and multi-speaker decoding helped an older reader but not the
trained one (the threshold: mean +0.007, worst −0.033).

**Larger or other encoders and more data.** A 1B encoder (Ettin) and two tagger candidates trained on larger data
mixes (v5, v6) on rented GPUs each failed the acceptance rule, dropping in 2 to 11 groups while gaining in others; the
v12 chain stayed on DeBERTa-v3-large.

**Context reader and reviewer.** Run 1's two LoRA readers passed the acceptance rule on my sets before the test
release, and a smaller 1.7B context reader was worse than the 4B one on most strata. They were left out of run 2,
whose gains came from reading the people and the rule's own wording more exactly; the release drops them because their
weights are not published.

**The hardest fixes for run 3.** A round of parser fixes driven by the ladder repaired every case it targeted, and
two independent code reviews then found new right-to-wrong cases in it ("Ann at length says" read as a speaker named
"Ann at length"). Its gains were on synthetic ladders only, so run 3 shipped without it.

Moving decisions out of the model did work, early and by large margins. With oracle relation labels, the people pass and
placeholder names raised multi-label exact accuracy on the early names-variation sets from 0.43 to 0.98 (tier 2) and
from 0.20 to 0.65 (tier 3). The move from the first pair reader to the people-aware one raised tier-3 multi-label exact
from 0.13–0.22 to 0.43–0.51.

## 8. Results

### 8.1 Official results

Official scores as published by the organisers (17 December 2026). Set 3, the set with extreme variation, ranks the
runs. Binary: macro-F1; multi-label: strict accuracy (the list must match exactly).

| Run | Binary Set 1 | Binary Set 2 | Binary Set 3 | Multi Set 1 | Multi Set 2 | Multi Set 3 |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 1.000 | 0.871 | 0.748 | 1.000 | 0.685 | 0.355 |
| 2 | 1.000 | 0.957 | 0.870 | 1.000 | 0.962 | 0.692 |
| 3 | 1.000 | 0.957 | 0.870 | 1.000 | 0.962 | 0.692 |

On Set 3, runs 2 and 3 rank 12th of 45 ranked runs in the binary task and 9th in the multi-label task, from 27 teams and
59 runs, 14 of which the organisers did not rank (ten used a model over the size limit, four adjusted a solver on the
test). Set 3 binary accuracy is 0.896 and the mean item F1 of the multi-label answers 0.909, far above the strict
accuracy of 0.692, because the lists are long: a wrong list is typically many names off (§9). All three Monologos runs
are perfect on Set 1. Run 1 falls behind on Set 2, and all three lose points on Set 3.

### 8.2 Place in the ranking

The leaderboard ranks runs; to compare teams, I take each team's best ranked run. Monologos is 10th of 22 ranked teams
in the binary task and 8th in the multi-label task (12th and 9th of 45 ranked runs).

| Column | Monologos | Place of 22 | Top | 11th of 22 |
|---|---:|---:|---:|---:|
| Binary, set 3 macro-F1 (official) | 0.870 | 10 | 0.985 | 0.866 |
| Binary, set 3 accuracy | 0.896 | 11 | 0.989 | 0.896 |
| Binary, set 2 macro-F1 | 0.957 | 15 | 1.000 | 0.989 |
| Multi-label, set 3 strict (official) | 0.692 | 8 | 0.978 | 0.643 |
| Multi-label, set 3 mean item F1 | 0.909 | 9 | 0.995 | 0.807 |
| Multi-label, set 2 strict | 0.962 | 12 | 1.000 | 0.964 |
| Multi-label, all sets strict | 0.885 | 8 | 0.992 | 0.858 |

The two official places mean different things. In the binary task, set-3 scores from 6th to 11th place lie within 0.035
(0.901 to 0.866). The 95% interval of my set-3 binary macro-F1 is wider than that (0.837 to 0.899), so the place within
the middle of the table says little. In the multi-label task the table splits: seven teams score 0.808 or more on set 3,
Monologos 0.692, and every other team 0.661 or less. Monologos leads the second group and trails the first by a clear
margin.

The weakest point against other teams is set 2, the "slightly more difficult" set, not set 3. Five of the seven teams
above Monologos in the multi-label task score 0.999 or 1.000 on set 2, against its 0.962, and on set 2 it is 15th
(binary) and 12th (multi-label) of 22. The leading systems lose almost nothing on moderate variation, and Monologos
does. The two causes of its set-2 losses return in set 3, where other constructions cost more (§9.2).

### 8.3 The difficulty ladder

Run 2's code on the release's ladder sample, 180 puzzles per level (30 from each of six open-model wording families;
these families also wrote training text, so the wording is in-distribution while the graphs and names are new):

| Level | Witness list exactly right | Binary correct |
|---|---:|---:|
| L0 the organisers' form | 100.0% | 100.0% |
| L1 plausible variations | 90.6% | 100.0% |
| L2 varied layout | 99.4% | 99.4% |
| L3 plausible variations of the varied set | 88.3% | 96.1% |
| L4 adversarial within the rules | 73.3% | 97.2% |
| L5 beyond the rules | 68.3% | 98.9% |
| L6 four or more hard factors | 9.4% | 88.9% |

Names are compared ignoring case (an all-caps prompt may write "LEAH" for the gold "Leah").

On the ladder as on the official sets, binary answers hold up far better than witness lists, because one claim survives
many reading errors that each remove or add a witness. The ladder did not foresee the test's failures (§9.4).

## 9. Error analysis

Everything in this section was done after the deadline and the official results.

### 9.1 The answer key

The organisers published the test answers on 17 Dec 2026 (Hugging Face `michiel/argpart`, commit `7bb3138`). Before they
did, I wrote a 55-line reader for the three line forms the test sets use (`Witness X says that …`, `"…", says witness
X`, `Witness X says they trust Y`), counting any lie phrase as an attack, with a grounded solver. Its answers equal the
official ones on all 3,000 items; a key that counts only the rule's own phrase does not. That reader is not in the
release; the independent reader of the post-mortem, `postmortem/code/solve.py --attacks any`, gives the same answers.
Everything below is scored against the official answers.

### 9.2 Where the points went

Run 2's wrong answers on all three sets; set 3 is built in blocks of 200 items with one construction each:

| Block | Binary wrong | Multi-label wrong | Main causes |
|---|---:|---:|---|
| Set 1 | 0 | 0 | every prompt answered by the certified router |
| Set 2 | 21 | 38 | "a Baron Munchausen" (20), function-word names (18) |
| Set 3, 1–200: quote frame | 32 | 66 | quote frame, line joins, function words |
| Set 3, 201–400: phrase lists | 56 | 198 | comma in the rule (152), off-rule phrases (184) |
| Set 3, 401–600: true-fact distractors | 5 | 16 | function words, "Baron" |
| Set 3, 601–800: nonsense names and words | 0 | 0 | |
| Set 3, 801–1000: trust distractors | 11 | 28 | line joins, function words, "Baron" |

Run 2 has 350 wrong items in all. Each traces to a line of code or to the attack policy. The classes overlap, and one
item, set 3's 0492, is in no row (the witness "Way" was merged into "the Milky Way"):

| Cause | Items | Mechanism |
|---|---:|---|
| Comma in the rule | 152 | Rules such as "they are a faker, not believable, …": the rule parser captures up to the first comma, so only the first phrase is P, and the tagger labels the other listed phrases WORD or CRED, which LIT does not count. |
| Off-rule lie phrases | 184 | Lines with a lie phrase the rule does not list: the tagger labelled them correctly (3,152 WORD, 134 CRED), and LIT discarded them. |
| Rule phrase read as a name | 53 | "a Baron Munchausen" becomes a person, the line loses its attack word, and nothing reads it as PRED. 17 of the 21 set-2 binary errors. |
| Function-word names | 68 | Witnesses named "He", "The", "Is", "You", "Even", "Okay" or lower-case "a" are dropped by name filters; the speakerless attack goes to the top-scoring speaker, often the target itself. |
| Quote frame | 62 | The reader does not take the name after `"A is P", says witness` as a speaker by its position, so a name that another filter drops is lost. Names one letter from "said" or "this" ("Sadi", "Thies", "Saida") fail the typo filter. |
| Line joins | 59 | The joiner for hard-wrapped lines reads a line-final "-An" or "-A" ("Hai-An", "Min-A") as the article and glues two testimonies together. |

Claim detection caused none of the 125 binary errors: in every one, the trace's claimers equal the key's. In set 3, 73
of 104 binary errors are "yes" where the answer is "no": missing attacks leave a claimer believed.

### 9.3 The phrase-list block, and what LIT cost

One block, whose rules list several phrases separated by commas, holds 198 of the 308 wrong set-3 witness lists. Two
causes compound there: the parser kept only the first listed phrase, and LIT would in any case have discarded lines
using phrases outside the rule. Scored against a literal key, one that counts only the rule's own phrases, run 2 would
reach 0.896 binary and 0.738 multi-label on set 3, with still only 48 of that block's 200 witness lists right. So under
a literal key the comma bug would have cost points too. Against the official answers the bug mattered only together with
LIT: fixing it alone fixes 15 set-3 items and breaks none under LIT; under R1 it fixes none and breaks 3
([ablation](../postmortem/ABLATION.md)).

Rerun after the deadline with policy R1 (any attack word or attack on the witness's credibility counts), the run-3 code
scores 0.947 binary F1 and 0.890 witness-list accuracy on set 3. Against run 2 it fixes 200 witness lists and breaks 2.
Wrong lists by block under R1, with run 2's in brackets: quote frame 64 (66), phrase lists 8 (198), true facts 14 (16),
trust lines 24 (28). The reading fixes the phrase-list block, and the parser has no part in it: the cut rule still keeps
only the first phrase, but the tagger labels the other listed phrases as other attack words, and R1 counts them. LIT
alone cost 0.08 binary F1 and 0.20 witness-list accuracy. What R1 leaves wrong are the heuristic classes of §9.2, such
as the quote frame and lines joined after a hyphenated name ("Yong-An Witness Shi-Juan").

The pre-release pipeline under policy R1, a compliant file that was never sent, scores 0.764 / 0.417 on set 3, against
run 1's 0.748 / 0.355 under LIT.

### 9.4 Why the ladder did not see it

I was too clever for my own good. Every failing mechanism is a heuristic I wrote for messy text: the line joiner for
hard-wrapped prompts, the typo filter for misspellings, the stop-word filters for sentence words. On a template whose
speaker slot is fixed, each broke what a naive reader would have got right, and none deferred to the slot. The ladder
varied the template: documents and aliases, typos, titles, hearsay, verbal predicates, thousands of witnesses. The test
stayed close to one template (three line forms) and mostly varied what went into its slots. A ladder level meant "harder
text", not "an odd token in a fixed slot", so no level tested whether a heuristic fires on clean input.

Three of the set-3 failure constructions never occur in the ladder sample: the `", says witness X` frame, the "says they
trust" line and the capitalised rule phrase; witnesses named by function words are 8 times rarer there. Rules that list
several phrases did occur, there and in other sets of mine, and the bug fired unseen. The
covering arrays have a cell for a rule with several attack phrases, which the generator renders as "a, b or c", and
the shipped parser cuts those rules at the first comma too ("a fabulist, not to be trusted or not believable" gives
P = "a fabulist"). Two things hid it. Every listed phrase was a known attack word, and those sets were scored under the
policies their rows store (R1 and P0), which count the second phrase anyway, so no answer changed. After the switch to
LIT on 8 December, the only policy under which the cut matters, none of those sets was scored again; the run-2 ladder
joins two phrases with "or" only, which the parser keeps whole. The test used a bare comma list ("a faker, not
believable").

Doing it straight would have worked. The submitted system has about 40,000 lines of Python; the 55-line reader of §9.1
handles the test's template completely. The 144-line strict reader built from the test inputs on 8 December and then
sealed (§10) scores 1.000 on sets 1 and 2 under either reading, and on set 3 0.940 / 0.815 under my literal reading:
even with my own bet, plain reading would have beaten the submitted system by 0.07 binary F1 and 0.12 witness-list
accuracy on set 3.

### 9.5 Amplification

Strict exact match turns one misread line form into a lost item. One wrong edge in an attack chain can flip every
witness below it that has no other accepted attacker. Of 346 wrong witness lists on sets 2–3, 290 are more than ten
names off, counting names missing and names wrongly added, and the median wrong list is 103 names off. Repairing the
edges of each cause in turn, on top of the repairs before it, would raise set-3 multi-label from 0.692 to 0.734
(off-rule phrases), 0.860 (comma), 0.886 (Baron), 0.924 (function words) and 0.986 (quotes, and joins outside trust
lines); binary from 0.870 to 0.992.

### 9.6 Run 1 to run 2

Run 2 fixed 278 set-2 and 344 set-3 witness lists of run 1 and broke 1 and 7. The gain, 0.34 of set-3 multi-label, came
from the true-fact and trust blocks; the phrase-list block did not move (199 to 198 wrong).

### 9.7 Lessons

1. Hedge a reading the task leaves open across the runs, instead of betting all of them on one, and keep the hedge when
   the evidence for one side is a single sentence.
2. Ask the organisers when the reading decides the answer: they answered another question of mine on test day within 30
   minutes.
3. Treat a "most likely" statement about the ranking set as uncertain, and optimise the hardest announced set.
4. Vary what fills the template's slots before varying the template: rule phrase lists, the speaker slot, the quote
   frame, names that are English words, determiners or hyphenated forms.
5. Let the template's slots override heuristics: a name in `Witness X says` is a name, and a phrase in the rule is not
   a person.
6. Keep a small strict reader beside the main pipeline and compare them on every new input; where they disagree the
   parser has a gap, and no answers are needed to find it.

## 10. Integrity: the test data

The organisers released the test inputs on 7 December at 21:49 UTC. Their rule against tuning on the test data ("Test
items may not be used for training, fine-tuning, updating parsers, selecting models, prompts, or hyperparameters")
appeared on the task site the next morning, at 09:54 UTC. In the hours between, automated work streams of my pipeline
("lanes") did what they had been built to do on test day: they ran the frozen system on the test inputs, compared its
answers with a strict reader, counted constructions, and started parser rounds and data recipes from what they found. No
labels were involved, since the test answers were not public then.

When the rule was found, about half an hour after it appeared, the work stopped, and I discarded everything those lanes
had produced: the strict reader, four parser rounds, a data-generation recipe and its data, and the analyses. They were
sealed in an archive and removed from the working tree. I wrote to the organisers, described a plan of runs by
provenance, and followed their answer:

- run 1 is the build frozen before the test release, with only the policy switch to LIT;
- run 2 was built clean-room from run 1, on my own sets only, by lanes forbidden to read the test-derived material;
- a third run built with fixes from the test inputs was not sent; the run 3 I sent is run 2 with review fixes, and
  its answers are identical to run 2's.

This cost points, and after the results it can be measured. The discarded parser fixes covered almost exactly the
failure classes of §9: quote frames, capitalised phrases, header lists, lower-case names, trust lines and merged lines.
With them, agreement with the strict reader on set 3 rose from 546 to 957 of 1,000 (that reader's broad-reading
answers later proved equal to the official ones). None of them was used
in a submitted run, and run 2 had to rediscover these classes from my own data, which it did not. The organisers
ranked all three runs.

## 11. Compliance and the use of AI

- **Models in the runs** are open weights: 4.96B in run 1, 5.08B in runs 2 and 3 (§3.10), under the 8B limit.
- **Training data and labels** come from code and from open-weight models only; larger open models (up to
  Qwen3.5-397B, DeepSeek-V4-Pro, Mistral-Large-3) appear only in these intermediate steps, which the rules allow.
- **No closed model** wrote training text, labels, paraphrases or judge verdicts, touched the weights, or answered a
  puzzle. Closed models were used as coding assistants and code reviewers, and for spot checks that measured the quality
  of open-model output on samples: Claude Opus 5.5, Sonnet 5.5, Haiku 5.5 and Fable 5.2 (Claude Code); GPT-6.1 Sol
  (Codex); Gemini 4 neon-high and argon-medium; GLM-5.4 (OpenCode). Open-weight coding assistants: GLM-5.3, Kimi K3.1
  Pro, Mistral Large 4.
- **Writing.** This report and the system paper were drafted with Claude Opus 5.5 from the author's notes, logs, code
  and decisions, and revised and checked by the author, who is responsible for their content.

## 12. Limitations

- **The reader is tested, not proved.** Property tests still find generated layouts where testimony order, layout or
  an added irrelevant line changes the reading and so the answer (`tests/known-failures.tsv`).
- **Names that differ by one letter are two people**, so a misspelt witness splits in two. This follows the training
  data and was chosen deliberately; a soft typo model exists (`identity.py`) but merges only near-certain cases.
- **The tagger reads one sentence at a time.** Testimony whose meaning depends on distant context is not reread; run
  1's context reader did this, and the release leaves it out.
- **The submitted policy is literal.** A line that calls someone a liar under a rule about "not reliable" witnesses is
  no attack. The organisers' answers (§9.1) do not share this reading; `--policy R1` also counts other attack words and
  attacks on credibility.
- **The heuristics for messy text misfire on clean templates** (§9.4); the release has the same code as run 2.
- **English only.** The graph layer and solver are language-independent; the reader, lexicon and tagger are not.
- **The hard ladder levels are not solved**: 73% of L4, 68% of L5 and 9% of L6 witness lists are exactly right.

## 13. Reproducing the work

- Code (Apache-2.0): this repository. `scripts/reproduce.sh` fetches the test sets and the tagger, pins their
  revisions and checksums, runs `monologos predict` and compares with `results/monologos_2.jsonl` byte for byte.
- Tagger and training pools (CC BY-SA 4.0): Hugging Face `dshpet/monologos-part-tagger`, `dshpet/monologos-part-data`.
- Ladder and data: `python -m monologos.ladder.sets all` ([problem space](problem-space.md)).
- Proofs: `formal/PartCore.lean` (Lean 4).

## References

- Phan Minh Dung. 1995. On the acceptability of arguments and its fundamental role in nonmonotonic reasoning, logic
  programming and n-person games. *Artificial Intelligence*, 77(2):321–357.
- Pengcheng He, Jianfeng Gao and Weizhu Chen. 2023. DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with
  gradient-disentangled embedding sharing. *ICLR 2023*.
- Henry Prakken. 2004. Analysing reasoning about evidence with formal models of argumentation. *Law, Probability and
  Risk*, 3(1):33–50.
- Cor Steging, Silja Renooij and Bart Verheij. 2025. Parameterized argumentation-based reasoning tasks for benchmarking
  generative language models. In *Proceedings of the Twentieth International Conference on Artificial Intelligence and
  Law (ICAIL '25)*, pages 455–459.
- PART 2027: Shared Task on Parameterized Argumentative Reasoning. 2027. Overview paper, ArgMining 2027 (forthcoming).
- Douglas Walton. 2008. *Witness Testimony Evidence: Argumentation, Artificial Intelligence, and Law*. Cambridge
  University Press.
