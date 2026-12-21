# Architecture

`monologos predict` runs `driver.py` over the file and `pipeline.py` on each puzzle: read the text, score
speaker–target pairs, build the attack graph, take its grounded extension, answer in the prompt's spelling of each
name.

## Modules

| Stage | Module | Role |
|---|---|---|
| Entry | `cli.py` | commands and the configuration of the submitted runs |
| Driver | `driver.py` | the item loop: time limits, the router, failure answers, format check, output files |
| Read and solve | `pipeline.py` | one puzzle: parse, people, pair scores, decoding, the grounded answer |
| Read | `normalize.py` | removes surface noise (homoglyphs, spacing, wrappers) with the meaning kept |
| | `rules_reader.py` | layout parser: attack word, testimony lines, question, claim; speech frames |
| | `speech_patterns.py`, `report_frames.py` | names, lists and speech verbs in a line; who reports a line whose speaker is not in front |
| | `text_repair.py` | line repairs before reading: references to names, verb and cue typos |
| | `people.py`, `name_rules.py` | person mentions, aliases, titles, initials, references; the surface rules for names |
| | `identity.py` | probability that two look-alike names are one person (calibrated, `assets/calib-m4.json`) |
| | `polarity.py`, `litforms.py` | whether "T is W" is an attack; surface forms of the attack word |
| Score | `tagger.py` | DeBERTa-v3 pair tagger (14 labels, below) |
| | `pairs.py` | pair scores for every line, puzzle-level decoding |
| | `claim_nli.py` | claim-paraphrase NLI for the binary question |
| Route | `exact_router.py` | certified exact answers for prompts its hash-checked gate admits (`assets/routergate`) |
| Optional reader | `reference_reader.py` | a second reading of open pronouns, off in the submitted runs |
| Robustness | `item_guard.py`, `fallback_reader.py` | per-item supervisor; LLM fallback for broken items |
| Data | `ladder/` | the difficulty ladder L0–L7: `levels` (level grammar), `sets`, `covering` (covering arrays), `graphs` (graph classes), `inferno` (L7), `rowcheck`, `realised`, `hygiene`, `quarantine` |
| | `generator.py`, `stress.py`, `labelnorm.py`, `commitment.py`, `llm.py` | earlier labelled sets, stress sets, label normalisation, claim-commitment templates, LLM wording and judges |
| | `paths.py` | where data is found (`data/`, `MONOLOGOS_DATA`) and where output goes (`runs/`, `MONOLOGOS_RUNS`) |
| Training | `train.py` | tagger fine-tuning with resumable checkpoints (no extra needed) |
| Evaluation | `evaluate.py`, `stats.py` | scores by group, edge errors, clustered-bootstrap comparison |
| Research harnesses | `assertion_gate.py`, `ladder/splits.py`, `ladder/lexvar.py`, `ladder/nuance.py` | studies behind design decisions; they read traced sets and lexicons under `runs/` and `MONOLOGOS_LEXICONS` that are not shipped |

Generated rows and the covering tables refer to the generators by the order in which they were written: `gen2` is
`generator`, `gen3` is `ladder.levels` and `gen4` is `ladder.sets` (a row of `ladder.sets` keeps its metadata under
`gen4`).

Further documents: [assumptions](assumptions.md) (the task's stated rules S1–S16 and assumptions A1–A38, which the
ladder breaks one by one), [problem space](problem-space.md) (factor space, coverage and the ladder), [claim
commitment](claim-commitment.md) (classes K1–K15 of lines that mention the claim), [constructions](constructions.md)
(the construction space of testimony lines) and [data provenance](data-provenance.md).

## Labels

The tagger reads one testimony sentence with a candidate speaker marked, and optionally a candidate target. Without a
target it decides SPK (this witness made the statement) or NONE; with one, the relation label below or NONE. The
attack labels follow the defeaters of witness testimony (Prakken 2004 §5.2; Walton): the task's rule is a presumptive
right to believe testimony, and an attack undercuts or rebuts it.

| Label | Example | Kind |
|---|---|---|
| NONE | the marked witness did not speak the line, or says nothing about the target | no relation |
| SPK | the marked witness made the statement (speaker only, no target) | speaker |
| PRED | B is P, with P the rule's own attack phrase | the rule's attack |
| WORD | B is a liar, with another attack word | attack word |
| SINC | B is lying; B fabricated the account | undercutting (veracity) |
| CRED | B's testimony cannot be trusted; B is unreliable | undercutting |
| BIAS | B has a motive to lie; B is the suspect's friend | undercutting |
| INCONS | B contradicted their own earlier statement | undercutting |
| COMP | B could not have seen it; B was not present | undercutting (perception) |
| CONTRA | B's statement is false; the opposite of B's claim | rebutting |
| WEAK | B's account is not corroborated | no attack |
| SUPPORT | B is honest; B is telling the truth | vouching: no attack |
| NEG | B is not lying | negated attack: no attack |
| OTHER | B arrived late | a statement about B |

## Attack policies

Which labels count as attacks is a policy (`generator.RUN_POLICIES`, chosen with `--policy`):

| Policy | Attack labels | Reading |
|---|---|---|
| LIT (`monologos predict`; the submitted runs) | PRED | only the prompt's own attack relation, as its rule states it |
| LITU, LITF | PRED | LITU: LIT plus a line stating "T is P" with the rule's phrase P; LITF: LITU, with PRED only on lines containing P |
| LIV | PRED | LIT with an assertion-scope gate; exists only with `PART_LIV=1`, which also applies the gate to LIT |
| P0 | PRED, WORD | attack words only |
| R1 (`monologos pipeline` default) | PRED, WORD, SINC, CRED, BIAS, INCONS, COMP | source credibility |
| R2 | R1 without COMP | veracity only |
| R3 | R1 with CONTRA | rebuttals count |
| R1+CONTRA+WEAK | R1 with CONTRA and WEAK | rebuttals and weak doubt count |

## The trace

`monologos predict` writes one line per item to `RUN.trace.jsonl`, `{"id", "binary", "multi"}`, which records how each
of the two prompts was read. A reading holds the graph the answer comes from (`speakers`; `attacks`, the
`[attacker, target]` pairs that count under the policy; `claimers`) and the steps behind it:

- `sentences`: each testimony line as written (`line`) and as the tagger saw it, with one placeholder name per person
  (`text`); its `speaker` with `p_speaker`, and in `pairs`, per target, the tagger's `label` and `p_attack`;
- `entities`: the people found, each with its canonical name (`canon`) and the `forms` read as that person;
- where they apply, `identity` (look-alike names merged or kept apart), `ref_readings` (references with more than
  one reading), `claim_fallback` (the line the NLI model took as stating the claim, or its error).

A prompt answered by the router has `"source": "gate"`. When a read fails, `failure` holds the error and `fail_source`
the step that answered (`exact`, `retry`, `prior`, `nfb`, or `default` with the error in `fallback`); `RUN.failed.jsonl`
lists these items. To trace a wrong answer, look in `sentences` first, for a missed speaker or a wrong label, and then
in `entities`, for a name read as two people.

## Switches

Method switches are `PART_*` environment variables. Most are read when their module is imported; the supervision
switches (`item_guard.py`, `fallback_reader.py`) are read when a run starts. `monologos predict` sets the submitted
runs' values (`cli.RUN_DEFAULTS`); a value already in the environment wins. The last column is the value in a
`monologos predict` run.

| Switch | Module | Effect | Value |
|---|---|---|---|
| **Set by `monologos predict`** | | | |
| `PART_ROUTER` | `driver.py` | answer by the exact router when its gate admits the prompt | 1 |
| `PART_ROUTERGATE` | `exact_router.py` | folder of the hash-checked gate | `assets/routergate` |
| `PART_FAIL_ANSWERS` | `driver.py`, `item_guard.py` | an answer for a prompt whose reading fails: the exact router, a retry with twice the budget, an earlier run's answer (`PART_PRIOR_ANSWERS`), the fallback reader (`PART_NFB`), then `[]` / "no" (`driver.fail_answer`) | 1 |
| `PART_ROSTER_APART` | `name_rules.py` | forms a roster lists separately are never one person | 1 |
| `PART_SPEAKERS_APART` | `name_rules.py` | two forms that each testify are two people | 1 |
| `PART_NO_FUZZY` | `people.py` | no one-edit typo merge of names | 1 |
| `PART_ID_STRICT` | `name_rules.py` | identity joins only one name written differently | 1 |
| `PART_ID_STRICT_SURFACE` | `people.py` | one person only for one visible spelling | 1 |
| `PART_IDENTITY_CALIB` | `identity.py` | calibration of look-alike names | `assets/calib-m4.json` |
| `PART_SELFPAIR_SECOND` | `pairs.py` | a self-pair is scored only from a second mention of the speaker | 1 |
| `PART_HEARSAY` | `pipeline.py` | a report the speaker only relays from an unnamed reporter ("her roommate told her that C is P") is no attack under LIT | 1 |
| `PART_NATPARSE` | `pipeline.py` | a report with its frame after the content ("Bo is a liar, Ann said") | 1 |
| `PART_VERB_FORMS` | `litforms.py` | regular verb forms of the rule's attack phrase | 0 |
| **Reading (on unless set to 0)** | | | |
| `PART_CONTENT_JOIN` | `rules_reader.py` | a comma before "and"/"but" plus a speech verb does not split the speaker's content | 1 |
| `PART_LIT_VARIANTS` | `rules_reader.py`, `polarity.py` | surface forms of the rule's attack phrase | 1 |
| `PART_POSTPOSED_ANY` | `pipeline.py` | postposed reports around any predicate ("B lies, A alleged") | 1 |
| `PART_QUESTION_OTHER` | `pipeline.py` | an accusation put as a question ("Can anyone trust what C says?") is no attack | 1 |
| `PART_SPEECH_FRAMES` | `speech_patterns.py` | speech frames such as "was adamant that" | 1 |
| `PART_INVERTED_REPORTS` | `speech_patterns.py`, `pipeline.py` | inverted and dash report frames, closing tags that keep the claim | 1 |
| **Off unless set** | | | |
| `PART_LEXWORDS` | `speech_patterns.py` | speech verbs mined from FrameNet, VerbNet and PPDB | 0 |
| `PART_LIV` | `pipeline.py`, `generator.py` | assertion-scope gate on top of LIT (policy LIV) | 0 |
| `PART_Q_JOIN` | `rules_reader.py` | wrapped-line joining in the rules reader | 0 |
| `PART_FULL_CLAIM` | `rules_reader.py` | a sentence-final "a.m."/"p.m." does not end the claim | 0 |
| `PART_BARE_NAMES` | `item_guard.py`, `people.py` | answers give names without titles (reader and exact-router fallback answers), unless two people share the bare name | 0 |
| `PART_CLAIM_NLI` | `claim_nli.py` | claim NLI model (the default loads the pinned revision the runs used) | `sileod/deberta-v3-large-tasksource-nli` |
| `PART_REFFB_CACHE`, `PART_REFFB_DEVICE` | `reference_reader.py` | cache folder and device of the reference fallback (`--ref-fb`) | |
| `OLLAMA_HOST` | `reference_reader.py` | Ollama endpoint of the reference fallback | `http://127.0.0.1:11434` |
| **LLM fallback reader** | | | |
| `PART_NFB` | `driver.py`, `item_guard.py`, `fallback_reader.py` | LLM fallback reader for items whose reading fails | 0 |
| `PART_NFB_MODEL`, `PART_NFB_URL` | `fallback_reader.py` | its Ollama model and endpoint | `qwen3.5:4b`, local Ollama |
| `PART_NFB_SAMPLES`, `PART_NFB_LINE_SAMPLES` | `fallback_reader.py` | prompt variants that vote; their cap in sampled lines | 3; 240 |
| `PART_NFB_SECONDS`, `PART_NFB_MAX_LINES` | `fallback_reader.py` | wall-clock cap per item; longest item it reads | 150; 400 |
| `PART_NFB_HF_BATCH` | `fallback_reader.py` | batch size with a Hugging Face model instead of Ollama | 8 |
| **Runs and supervision** | | | |
| `PART_BUDGET` | `item_guard.py`, `driver.py` | seconds per item under `item_guard`, of which each prompt gets a quarter; without `item_guard`, seconds per prompt | 300 |
| `PART_DEADLINE` | `item_guard.py`, `fallback_reader.py` | a wall-clock deadline for the run (epoch seconds) | none |
| `PART_CHUNK`, `PART_PREFETCH` | `item_guard.py` | items per worker; prefetch in workers | 1; off |
| `PART_TRACE_EVERY` | `item_guard.py` | seconds between trace rewrites | 300 |
| `PART_PRIOR_ANSWERS` | `driver.py`, `item_guard.py`, `exact_router.py` | answers of an earlier run, used as fallback answers |  |
| `TAGGER_ATTN` | `tagger.py` | the tagger's attention implementation | `eager` |
| **Data and training** | | | |
| `MONOLOGOS_DATA`, `MONOLOGOS_RUNS` | `paths.py` | data folder; output folder of the generators | `data/`; `runs/` |
| `MONOLOGOS_LEXICONS` | `paths.py` | external lexicons (WordNet, ConceptNet, Wiktionary, FrameNet, …) for the ladder tools | `lexicons/` |
| `MONOLOGOS_HARD_WORDS` | `ladder/levels.py` | local list of offensive words for the hard levels | |
| `MONOLOGOS_LLM_BASE_URL`, `MONOLOGOS_LLM_MODEL`, `MONOLOGOS_LLM_API_KEY`, `MONOLOGOS_LLM_CACHE` | `llm.py` | OpenAI-compatible endpoint for wording and judges | local Ollama |
| `PART_LADDER_ARRAYS`, `PART_EXTRA_FAMILIES` | `ladder/sets.py` (both), `ladder/splits.py` (families) | render only some covering arrays; extra wording families | all; none |
| `BABELNET_API_KEY` | `ladder/nuance.py` | BabelNet glosses where WordNet has none | |
| `PART_SOFT` | `ladder/levels.py` | graded labels from the judges' votes | 0 |
| `PART_SOFT_TARGETS` | `tagger.py` | soft targets in tagger training | 0 |
| `PART_VERDICTS` | `ladder/quarantine.py`, `ladder/levels.py` | panel verdicts file for quarantine |  |
