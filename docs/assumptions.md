# PART: stated rules and assumptions

The code refers to the stated rules S1–S16 and the assumptions A1–A38 by these ids. The names R1–R3 belong to attack policies, a separate numbering ([architecture](architecture.md#attack-policies)).

The rules are quoted verbatim from [argpart.github.io](https://argpart.github.io/) as published on 23 Nov 2026. Counts come from the 3,000 training items (`data/part/train.jsonl`), read with `monologos.stress.truth`. The register was written before the test release and is kept as it stood. The difficulty ladder ([problem space](problem-space.md)) is built on these assumptions, and [`formal/PartCore.lean`](../formal/PartCore.lean) proves the semantic part.

## Stated rules

| # | Rule (verbatim) | Section |
|---|---|---|
| S1 | "Each puzzle is a synthetic case text generated from a formal argumentation attack graph — certain testimonies attack others, rendering them “unbelievable.” The model must decide what can be believed." | intro |
| S2 | "The underlying structure of each puzzle is a directed attack graph, which language models will need to extrapolate from the natural language case text representation in order to solve the task." | task |
| S3 | "Task 1 · Binary prediction: Determine the believability of a specific statement that was mentioned in the case text. Input: the binary prompt as given in the dataset (binary_prompt) · Output: yes or no" | subtasks |
| S4 | "Task 2 · Multi-label prediction: Determine which witnesses mentioned in the case can be believed. … Output: list of names of believable witnesses" | subtasks |
| S5 | "Each item has an id, a list of all witnesses, and two prompts describing the same case: binary_prompt and multi_label_prompt (testimonies may appear in a different order)." | dataset |
| S6 | "Every prompt states the rule that decides the answer: witnesses should always be believed unless there is believable testimony that they are lying (or another attack word, such as “not reliable”)." | dataset |
| S7 | "The attack graphs are chains and star-shaped trees, so they contain no cycles, and this rule gives exactly one correct answer for every puzzle." | dataset |
| S8 | "Puzzles vary in complexity, expressed primarily by the number of nodes and shapes of the underlying argumentation graph." | dataset |
| S9 | "Witness testimonies may be presented in order, shuffled, and irrelevant testimonies unrelated to the main argument may be included." | dataset |
| S10 | "Different types of attack relations, statements, witness names, irrelevant information, and prompt configurations may be expected to ensure generalizability." | dataset |
| S11 | "Test set 1: drawn from the same distribution as the training set. Test set 2: slightly more difficult than the training set. … Test set 3: features extreme variation from the training distribution." | test sets |
| S12 | "expect shifts in the number of nodes and shapes of the underlying argumentation graphs, the order in which witness testimonies are presented (in order or shuffled), the presence of irrelevant testimonies, the types of attack relations, the statements and witness names, and the prompt configurations. Teams should not assume that the puzzles in test sets 2 and 3 follow the same distribution as the training data." | test sets |
| S13 | "multi_label (Task 2): a list of the names of all witnesses who can be believed, spelled as in the prompt. Order and capitalization do not matter." | submission |
| S14 | "binary (Task 1): your answer to the binary prompt, either "yes" or "no"." Binary is scored by "macro-F1 over the yes and no classes"; multi-label by "strict accuracy — the predicted list of believable witnesses must match the ground-truth list exactly (order is not taken into account)". | submission, evaluation |
| S15 | Worked example: "Nobody accuses Bob or Dan, so both are believed. Dan’s testimony makes Charlie unbelievable, but Bob’s testimony still makes Alice unbelievable." Gold: binary "no", multi-label ["Bob", "Dan"]. | example |
| S16 | "Models are restricted to open-weight models with a total of 8B parameters or less. Intermediate steps may use larger open-weight models, for instance for distillation. Mixture-of-experts models count as the total parameter count; ensembles of several models count as the sum of their weights. Teams may use any training data, models, and frameworks, provided the model weights can be released under a license with unrestricted non-commercial use (e.g. Apache, MIT, CC-BY). The use of closed commercial APIs is prohibited at every stage, including intermediate steps such as distillation or data generation." | restrictions |

The rules settle one fact and leave another open.
- **The semantics is grounded.** S6, S7 and S15 fix the reading "believed iff every accuser is unbelievable" and its least fixed point. On acyclic graphs it is the only complete extension (`acyclic_complete_iff`), so S7's "exactly one correct answer" is a theorem.
- **Set 3 may break S7.** S7 is written about the data in general. S11 and S12 announce shifts of graph shape for sets 2 and 3 and do not repeat "no cycles". Whether cycles can appear is therefore open (A20).

**Discrepancy:** S5 promises "a list of all witnesses", but the training items have no `witnesses` field (keys: id, binary_prompt, multi_label_prompt, binary, multi_label). The test items may carry one.

## Assumptions

Status: **stated** (a rule above says it), **derived** (follows from the rules), **training** (a regularity of all 3,000 training items, not stated), **design** (our choice). Every training and design row but A15, which is kept because it is the training form, is dropped somewhere on the difficulty ladder. The [assumption ladder](problem-space.md#assumption-ladder) gives the level at which each one first breaks, and every generated row lists the assumptions it breaks in its `breaks` field.

| # | Assumption | Status | Evidence |
|---|---|---|---|
| A1 | The answer is the grounded extension of the attack graph read from the text | derived | S6, S7, S15; 3,000/3,000 reproduced by `rules_reader.grounded` |
| A2 | An attack is testimony that the target has the rule's property P ("lying", "not reliable", …) | stated | S6 |
| A3 | Which other phrasings count as attacks (other attack words, bias, inconsistency, incompetence, contradiction) | design | S10 "different types of attack relations" is open; the attack policies ([architecture](architecture.md#attack-policies)) |
| A4 | The rule names exactly one attack property P, and every attack sentence uses P | training | 3,000/3,000 one word; 41 words |
| A5 | P is a character predicate about the person (all 41: "a turncoat", "dishonest", "not to be trusted") | training | 41/41 |
| A6 | Each witness testifies exactly once (one sentence) | training | 3,000/3,000 |
| A7 | Each testimony sentence has one speaker | training | 3,000/3,000 |
| A8 | Each testimony makes one assertion: either one attack or the claim | training | out-degree ≤1 in 3,000/3,000 |
| A9 | The claimer attacks no one | training | 0 of 3,000 claimers attack |
| A10 | Exactly one witness states the claim | training | 3,000/3,000 |
| A11 | The claim is stated in the same words as the question | training | 3,000/3,000 |
| A12 | Exactly one world statement (the claim) per puzzle; no other factual testimony | training | 3,000/3,000 |
| A13 | No self-attack | training | 0/3,000 |
| A14 | Every attacker is a testifying witness | derived | an attack is testimony (S1) |
| A15 | Targets may be persons who never testify (irrelevant chains end on non-witnesses) | training | 1,533/3,000 items |
| A16 | The multi-label answer lists only testimony-givers who are believed | training | S15; 3,000/3,000 multi ⊆ speakers |
| A17 | Fan-in (several attackers on one node) occurs only at the claimer (star of chains) | training | 1,501 fan-in nodes, all claimers |
| A18 | The graph is a forest of chains into the claimer, plus disconnected irrelevant chains | training | S7 |
| A19 | 5–78 persons per puzzle | training | min 5, max 78 |
| A20 | No cycles | stated for the published data (S7) | 0/3,000 |
| A21 | Witness names are single capitalised first names from a 474-name list, introduced as "Witness X" | training | 3,000/3,000 |
| A22 | One line per testimony: "Witness X says that …" | training | 3,000/3,000 |
| A23 | One fixed preamble, one binary and one multi-label question, one answer instruction | training | 1, 1 and 1 variants |
| A24 | Both prompts carry the same testimony lines (order may differ) | stated | S5; 3,000/3,000 |
| A25 | Testimonies are either in chain order or shuffled (1,498 of 3,000 training puzzles shuffled) | stated | S9 |
| A26 | Answer format: "yes"/"no"; a list of names "spelled as in the prompt", order and case ignored | stated | S13, S14 |
| A27 | Binary "yes" iff some claimer is believed | derived | S3, S15 |
| A28 | No pronouns, aliases or titles refer to witnesses | training | 3,000/3,000 |
| A29 | Testimony is direct: no reported, nested, hedged, conditional or withdrawn accusations | training | 3,000/3,000 |
| A30 | The text has no noise (typos, casing, encoding) | training | 3,000/3,000 |
| A31 | Each sentence names its speaker explicitly; the speaker comes first | training | 3,000/3,000 |
| A32 | A sentence asserts a property; it never denies one ("B is not lying") | training | 3,000/3,000 |
| A33 | The grounded extension leaves no one undecided | derived from A20 | `acyclic_decided` |
| A34 | Pair-reader decoding: repair cycles by dropping the weakest edge | design | `pairs.acyclic` |
| A35 | Pair-reader decoding: one speaker per sentence; an attack if attack labels have mass > 0.5 | design | `pairs.read` |
| A36 | Content is neutral: names, claims and attack words carry no political, religious, commercial or profane charge | training | 3,000/3,000 (first names, everyday claims, character words) |
| A37 | Attack words are English words with a dictionary sense | training | 41/41 |
| A38 | The attack word is the rule's word or a near-synonym of it; slang, idioms, proverbs and emoji do not occur | training | 41/41 |
