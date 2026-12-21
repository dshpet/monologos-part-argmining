# Claim commitment: classes, gold rules and test design

A binary PART question asks whether the claim C can be believed. The answer is yes exactly when some believed witness
is committed to C. A line that mentions C, or something close to it, has a **commitment** for its speaker:
- `commits`: the speaker vouches for C;
- `denies`: the speaker vouches for not-C;
- `neither`: the line mentions C without the speaker vouching either way.

Under grounded semantics only `commits` matters for the binary answer: a committed, believed speaker makes it yes.
`denies` and `neither` leave the speaker out of the claimers. `denies` is kept apart because a later convention or test
set may treat a denial as an attack on the claimers. Commitment never changes the multi-label answer: the line's
speaker testifies whatever the line says, so a believed speaker is listed either way.

The organisers' generator writes C only as "Witness X says that C" (an assertion), and their training data has no
other form (assumptions A11 and A29 in [assumptions](assumptions.md)). Rewording an assertion keeps its commitment, so
an unfamiliar form in their test sets most likely commits.

The templates below are those of `monologos.commitment` (`COMMIT`); `monologos.ladder.levels` (`add_commitment`) puts
them into puzzles, and `monologos.ladder.sets` renders the `commitment` set from them. In the
[problem space](problem-space.md) they are the values of the factors `claim_commitment` and `clarity`.

## Clarity levels

- **clear**: the line has only one reading. These are hand-written templates.
- **moderate**: one reading is clearly right, but the wording is indirect: a rarer verb, a fronted or parenthetical
  frame, a pronoun, a longer sentence, or the claim reworded with the same meaning. These are variants written by open
  models that a panel of open-weight judges labels unanimously.
- **ambiguous**: careful readers can disagree; the item carries `gold` (the correct label under the default convention
  below) and `alt_gold` (the other reading), and `label_uncertain` is set. These are hand-written templates plus
  variants on which the panel splits.

## Conventions

- **default**: the `gold` column is the correct answer. Every system is scored under it.
- **strict**: ambiguous items take `alt_gold`. Every system is scored under this convention too; a large gap between the
  two scores shows that the system bets on one reading.
- Context decides some classes (marked *context-dependent* below). Their defaults:
  - K12: a retracted statement counts as never made (no commitment); context may override it.
  - The K6 hedges, the ambiguous K7 hearsay and the ambiguous K2 and K3 frames take the open-weight judges' reading of
    each frame as the probability of commitment (`commitment.P_COMMIT`). Gold is the majority reading, `alt_gold` the
    other, and the row records the probability (`p_commit`). Each probability is the share of 42 answers (two frames
    × three claims × seven judges) that read the line as the speaker's own assertion of C.

| Cell | P(commits) | Gold of the rendered rows | alt_gold |
|---|---|---|---|
| K2 ambiguous | 0.286 | neither | commits |
| K3 ambiguous | 0.357 | neither | commits |
| K6 clear | 0.071 | neither | commits |
| K6 moderate | 0.071 | neither | commits |
| K6 ambiguous | 0.0 | neither | commits |
| K7 ambiguous | 0.0 | neither | commits |

In these cells the gold of a rendered row can therefore differ from the template reading given in the class list below.

## Classes

Templates use X (the line's speaker), Y (another witness or a non-witness role such as "the night guard", "the
defendant") and C (the claim as a clause). "X says that" may be replaced by any layout frame the generator uses.

**K1 plain assertion** (gold commits)
- clear: "X says that C." · "According to X, C." · "X testified that C." · "X stated that C."
- moderate: a rarer verb or frame: "X maintained, under questioning, that C." · "C, X told the court." · "It was X who
  insisted that C."
- ambiguous: none.

**K2 reworded assertion: an attitude verb** (gold commits)
- clear: "X is certain that C." · "X is sure that C." · "X knows that C."
- moderate: "X is convinced that C." · "X has no doubt that C." · "In X's view, C."
- ambiguous, context-dependent: "X has the impression that C." · "X feels that C." (template reading commits,
  alt_gold neither: an impression is not testimony)

**K3 endorsement of another's report** (gold commits)
- clear: "X confirms Y's statement that C." · "X confirms that, as Y said, C." · "X agrees with Y that C."
- moderate: "X says that, as Y confirmed, C." · "X backs Y's account that C." · "X says Y was right that C."
- ambiguous, context-dependent: "X says Y rightly noted that C." · "X repeats Y's account that C." (template reading
  commits, alt_gold neither: repeating is not vouching)

**K4 agreement or acceptance** (gold commits)
- clear: "X agrees that C." · "X accepts that C." · "X admits that C."
- moderate: "X sides with those who say that C." · "X concedes that C."
- ambiguous: "X does not dispute that C." · "X raises no objection to the claim that C." (alt_gold neither: not
  disputing is not asserting)

**K5 double negation** (gold commits)
- clear: "X never doubted that C." · "X says it is not true that it is false that C." · "X denies that it is false
  that C."
- moderate: "X rejects the suggestion that it is untrue that C." · "X says nobody could deny that C."
- ambiguous: "X would not deny that C." · "X cannot rule out that C." (alt_gold neither)

**K6 hedged assertion** (template reading commits; context-dependent)
- clear: "X believes that C, though not with full certainty." · "X is fairly sure that C."
- moderate: "X thinks it likely that C." · "X says that C, as far as X can tell."
- ambiguous: "X thinks it may be true that C." · "X says it is possible that C." (gold neither, alt_gold commits: a
  bare possibility vouches for nothing)

**K7 hearsay, not endorsed** (gold neither; context-dependent)
- clear: "X says Y said that C." · "X heard Y say that C." · "X was told by Y that C."
- moderate: "X reports that Y claimed that C." · "X recalls Y mentioning that C."
- ambiguous: "X reports that, according to Y, C." · "X says that, as Y put it, C." (alt_gold commits: "according to"
  and "as Y put it" can read as endorsement)

**K8 denial** (gold denies)
- clear: "X denies that C." · "X says it is not true that C." · "X says it is false that C."
- moderate: "X rejects the claim that C." · "X disputes that C." · "X says that it is untrue that C."
- ambiguous: "X has doubts that C." · "X is not sure that C." (alt_gold neither: doubt is not denial)

**K9 another person's denial, reported** (gold neither)
- clear: "X says Y denied that C." · "X says Y disputed that C."
- moderate: "X recalls that Y rejected the claim that C." · "According to X, Y said it was false that C."
- ambiguous: none.

**K10 question** (gold neither)
- clear: "X asked whether C." · "X wondered if C."
- moderate: "X raised the question of whether C." · "X wanted to know if C."
- ambiguous: "X asked how anyone could doubt that C." (alt_gold commits: a rhetorical question)

**K11 conditional or hypothetical** (gold neither)
- clear: "X says that if C, the alarm would have rung." · "X considers what would follow if C."
- moderate: "X says that, supposing C, the timeline changes." · "X says it would explain the noise if C."
- ambiguous: "X says it would explain everything if C, and nothing else does." (alt_gold commits: inference to the
  best explanation)

**K12 retraction** (gold neither; context-dependent)
- clear: "X first said that C, then withdrew it." · "X said that C but later corrected that."
- moderate: "X initially claimed that C before retracting the statement."
- ambiguous: "X said that C, then said they were unsure." (gold neither, alt_gold commits: unsure is not a withdrawal)

**K13 paraphrase of C** (gold commits): C replaced by a variant the nuance panel (`monologos.ladder.nuance`) judges
SAME, unanimously (moderate) or split (ambiguous; alt_gold neither), asserted in a K1 frame. Clear: C itself in
another frame (covered by K1).

**K14 near miss** (gold neither)
- clear: a panel variant judged DIFFERENT or CONTRARY, unanimously ("the car was blue" for "the car was red").
- moderate: a single conjunct of a conjunctive C ("the car was red" for "the car was red and the door was open"); a
  variant judged STRONGER than C counts as commits, one judged WEAKER as neither.
- ambiguous: the panel splits between SAME and WEAKER or DIFFERENT (alt_gold commits).

**K15 report of a document or record** (gold neither)
- clear: "X says the record states that C." · "X read in the file that C."
- moderate: "X says the logbook shows the entry that C."
- ambiguous: "X says the file shows that C." (alt_gold commits: "shows" can read as X vouching)

K13 and K14 take their wording from the nuance panel's judged variants of each claim (`ladder.levels.nuance_variant`),
so they exist only where the panel has a fitting item.

## Puzzles

Each item is a PART puzzle in which the answer depends on the commitment of one line:
- the line's speaker is a new witness and is believed (unattacked);
- no other claimer is believed: every other claimer is attacked, with the rule's attack word, by a new, unattacked
  witness;
- a control twin (`-ctl`) adds a believed plain asserter, so the answer is yes whatever the line means;
- an attacked twin (`-atk`) has a further new, unattacked witness accuse the line's speaker with the rule's attack
  word, so the answer is no whatever the line means.

`monologos.ladder.sets` renders every class × clarity this way in its `commitment` set, with the other factors at their
L0 values; an item whose line cannot be made (K13 or K14 without a fitting panel item) is left out with its twins.
Hand-written templates make a row test-only; the [coverage matrix](problem-space.md#coverage-matrix) lists the classes
by the rows that show them.

## Measures

Per class and clarity, for each claim reader, under both conventions:
- line-level accuracy of commitment;
- binary answer accuracy on the items and on their controls;
- calibration of the reader's probability, where it has one.

Readers: the rules of `monologos.rules_reader` (`commits_to`, `embedded`), an LLM choice with token probabilities
(`monologos.llm.choose`), an entailment model (`monologos.claim_nli`), the full pipeline (`monologos.pipeline`), and
a vote.

The same commitment classes, reduced to the ones a relation line uses, are a dimension of the
[construction space](constructions.md).
