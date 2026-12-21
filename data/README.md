# Data

What each file is and which code reads it. Licences: [THIRD_PARTY.md](../THIRD_PARTY.md); how the text was made and
judged: [docs/data-provenance.md](../docs/data-provenance.md). The code finds this folder through `monologos.paths`
(`MONOLOGOS_DATA` points it elsewhere, e.g. for an installed package).

| Path | What it is | Read by |
|---|---|---|
| `part/train.jsonl` | the organisers' 3,000 training puzzles with gold answers (`id`, `binary_prompt`, `multi_label_prompt`, `binary`, `multi_label`) | the reader (placeholder names), `monologos eval`, tests |
| `part/sample_test.jsonl` | the organisers' 20-puzzle sample, without answers | the quick start |
| `wording/<family>.judged.json` | wording templates written by one open model (the family) and kept by a panel of open judges: rules, questions, testimony frames, unrelated statements, and one list per label (`SINC`, `CRED`, …, `SUPPORT`, `NEG`, `OTHER`; `SINC2`, `CRED2`: a second round). `{A}` is the speaker, `{B}` the target | `generator`, `ladder.levels`, `ladder.sets` |
| `wording/<family>.v.judged.json` | the same lists plus the negated-virtue lists (`SINC~`, `CRED~`, `SUPPORT~`: "B is not sincere") and `_judged`, the lists the panel judged; used in place of the plain file where it exists | the same |
| `wording/<family>.w3.judged.json` | a third wording round (rules, questions, frames), with its writer and judge in `_model` and `_judge` | `ladder.sets --suffix .w3` |
| `wording-lexicon/wording-lex-<key>.json` | sentences by the same writers for lexicon expressions, one list per label (key → family: `ladder.levels.LEX_FAMILY`) | `ladder.levels` and `ladder.sets` (`--lex`), `ladder.rowcheck` |
| `covering/covering.json`, `covering3.json`, `covering4.json` | pairwise, 3-way and 4-way covering arrays over the twenty realisation factors, per ladder level | `ladder.sets` (`combined`, `combined3`, `combined4`); rebuilt by `python -m monologos.ladder.covering build\|build3\|build4` |
| `lexicon/heads-of-state-wikidata.csv` | living heads of state and government (Wikidata) as witness names | `ladder.sets` (the politician factors) |
| `court-quotations.tsv` | the strings of the shipped data that share a 40-character stretch with an Old Bailey record (case and punctuation folded), each with its SHA-256, source, file and place; the list comes from a scan, which near-quotations can escape | `scripts/drop_quotations.py`, `tests/test_court_quotations.py` |

Families: `gemma4`, `phi4`, `glm47`, `mistral32`, `gptoss` and `qwen36` are the ladder's default writers (`ladder.sets`
also takes `ling`, `minimax` and `nemotron` with `PART_EXTRA_FAMILIES=ling,minimax,nemotron`); `deepseek` and `llama4`
are held out (evaluation only). The model behind each name is in
[docs/data-provenance.md](../docs/data-provenance.md#models-whose-output-is-in-the-training-data). A new family is a
new `wording/<name>.judged.json` with the same keys, turned on with `PART_EXTRA_FAMILIES=<name>`.

The submitted answers are in [`../results/monologos_2.jsonl`](../results/) (`scripts/reproduce.sh` compares a new run
with them).
