# Construction space of testimony lines

The puzzle-level space ([problem space](problem-space.md), `monologos.ladder.covering`) gives each puzzle one value per
factor. The construction space is finer: the forms of one testimony line about another witness. The construction generator
(`tests/fixtures/constructions.py`, checked by `tests/test_constructions.py`) holds the dimensions, the gold function
and the rendering.

## Dimensions

In a relation line, speaker A says something about target B (or several targets). Besides the relation itself, the line
has a polarity, a frame (how the speech is reported) and a commitment (whether A asserts the content).

| Dimension | Values |
|---|---|
| relation (what is said of B before polarity) | `rule` (the puzzle's attack word), `attack_word` (another attack-property word), `sincerity`, `credibility`, `bias`, `inconsistency`, `competence`, `contradiction` (B's statement is false), `weak` (uncorroborated), `virtue` (honest, reliable), `neutral` (a fact about B) |
| polarity | `affirmed`, `negated` ("B is not W", "B did not lie"), `double_negated` ("B is not untrustworthy"), `denied` ("A denies that B is W"), `false_that` ("A says it is false that B is W") |
| commitment (the classes of [claim commitment](claim-commitment.md)) | `K1` plain assertion (speech and writing verbs: says, testified, wrote, posted, complained), `K2n` a verb that leaves the content unasserted (dreamed, imagined, pretended, hoped, joked, guessed, heard), `K6` weak hedge (may, might, possibly, plausible), `K7` nested report, `K10` question, `K11` conditional, `K12` retraction |
| frame | `organiser` ("Witness A says that …"), `speech_verb` ("A testified that …"), `passive_agent` ("It was stated by A that …"), `according_to`, `quote_after` ('"…," A said'), `quote_before` ('A said: "…"'), `fronted` ("That B lied was claimed by A"), `label_colon` ("A: …") |
| predicate form | `adjective`, `noun_phrase`, `verb_phrase`, `testimony_noun` ("B's account cannot be trusted"), `idiom`, `reason_clause` |
| targets | `one`, `two` ("B and C are W"), `neither` ("neither B nor C is W"), `all_others` ("everyone else is W"), `pronoun` ("she is W", the target named in the line before), `alias` |
| speaker | `named`, `titled`, `pronoun` ("He says …", the speaker of the line before), `joint` ("A and D say …") |
| noise | `none`, `typo_word`, `typo_name`, `case` |

Lines without a target (the claim, unrelated facts) are outside this space; the puzzle-level factors cover them.

The released generator enumerates its cells over relation, polarity, commitment, frame, targets and speaker. Besides
the frames above it uses `template` (a relation list's own sentence, for affirmed K1 lines of every relation except
`rule`, `attack_word` and `virtue`). Uncommitted, denied and false-that lines take the wrapper of their class.
Of the targets it renders `one`, `two` and `neither`, and of the speakers `named` and `joint`. Predicate form, noise,
the targets `pronoun` and `alias` and the speakers `titled` and `pronoun` belong to the space but are not enumerated
by it.

## Gold

The line is an attack from A (and every co-speaker of a joint testimony) on each target under a run policy exactly
when all three hold:
1. A commits to it: commitment K1. K2n, K6, K7, K10, K11 and K12 never commit. Wordings whose commitment is disputed
   (belief and implicature verbs such as believes, thinks, suspects, implied, hinted; strong hedges such as probably,
   likely, fairly sure; emotive verbs such as was annoyed that) are left out of the generated data, so no hard label
   decides them.
2. The relation is an attack type of the policy (`monologos.generator.RUN_POLICIES`; see
   [attack policies](architecture.md#attack-policies)): `rule` under every policy; `attack_word` under R1–R3,
   R1+CONTRA+WEAK and P0; `sincerity`, `credibility`, `bias`, `inconsistency` under R1–R3 and R1+CONTRA+WEAK;
   `competence` under R1, R3 and R1+CONTRA+WEAK; `contradiction` under R3 and R1+CONTRA+WEAK; `weak` under
   R1+CONTRA+WEAK; `virtue` and `neutral` never.
3. Polarity: for `rule`, `attack_word`, `sincerity`, `credibility` and `virtue` a negation (negated, denied,
   false_that) flips the line: a denied attack word is no attack, and a denied or negated virtue is a credibility attack.
   `double_negated` negates a negative attack word ("B is not untrustworthy" against the word "untrustworthy") and so
   also counts as one flip: no attack. For the reason relations (`bias`, `inconsistency`, `competence`,
   `contradiction`, `weak`) and `neutral`, any negation makes the line no attack ("B has no motive" is not "B has a
   motive").

`neither` negates for every target. A line that literally applies an attack word to its target gets that word's
relation, whatever list the line came from: "B is not to be believed" is `attack_word` when "not to be believed" is an attack
word (`monologos.ladder.levels.literal_relabel`, the same rule for every generator). The tagger's label
([labels](architecture.md#labels)) follows: an uncommitted line is OTHER; an attack takes its relation's label (rule →
PRED, attack_word → WORD, a negated virtue → CRED); a negated or denied attack or reason is NEG; an affirmed virtue is
SUPPORT; `weak`, `contradiction` and `neutral` keep WEAK, CONTRA and OTHER.

Every line speaks about people earlier in the witness order, so each puzzle's graph is acyclic under every policy, as
the organisers' graphs are. `all_others` ("everyone else is W") is declared but not generated: such a line fits an
acyclic graph only when its speaker is unattacked. The reader does expand it into an accusation of every other
testifier (`test_everyone_else_attacks_every_other_testifier`), so only the generator has this gap.

## Sources of wording

Every wording comes from the organisers' training data, the open models' validated and verified lists (`data/wording/`),
or the commitment verb inventory of the open-model panel (not shipped); code only combines them and adds negation,
coordination and the commitment operators. An assertion frame carries no operator outside its clause (no denial,
negation, hedge, belief or implicature verb, question, retraction or hearsay), so a frame mined from a list of denials is
never used as an assertion. A committed line is also read by the rule reader (`monologos.polarity.reading`); a line whose reading
contradicts its gold is not used. A dimension value with no source wording is left as a gap: the generator's `inventory`
command lists it, and no wording is written by hand to fill it.

Held-out construction sets use attack words that never occur in the reference tagger's training data and are removed
from every source of the training set.

## Coverage measures

- Value coverage: lines per value of each dimension.
- Gold core: lines per (relation, polarity, commitment) cell, every cell listed, with its gold under R1.
- Pairwise coverage: the share of feasible value pairs of two dimensions present in a set
  (`monologos.ladder.covering.tway`).
- Gaps: empty and thin cells (fewer than 20 lines), and values without source wording.
- Effect: the tagger's attack-decision accuracy per cell on held-out construction puzzles, beside the cell's training
  count.
- Yardsticks: the same measures on the organisers' training set, the varied set (aggregate counts only) and real court
  and debate text, so a gap is ranked by how often real or organiser text uses it.

Lines of the construction generator carry their cell in the statement's `cx` field; lines of other generators are
tagged by pattern, so their cell is approximate.
