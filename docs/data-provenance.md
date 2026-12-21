# Tagger training chain and data provenance

The released tagger is the last step of a chain of continued training from `microsoft/deberta-v3-large` (MIT). Each step
after cand-a starts from the previous step's weights and trains one pass over rows drawn from its own data pool
(`--draws`). Weights and pools are identified by SHA-256 (prefixes below; full hashes in the model card).

The row counts are those the steps trained on. The published pools lack 1,906 of these rows (15 in v12, 175 to 350 in
each earlier pool but cand-a): they quoted, echoed or were written from transcripts of the ICTY (the International
Criminal Tribunal for the former Yugoslavia), whose terms do not allow redistribution.

| Step | Starts from | Weights | Pool rows | Rows drawn | Optimiser steps | New data in the pool |
|---|---|---|---|---|---|---|
| cand-a | deberta-v3-large | 612d0bfc | 10,497 puzzles (1,738,580 pairs) | all | 108,662 | puzzles rendered from open-model wording templates (`generator`, `ladder`) |
| r4-full | cand-a | 5b2a4d0d | 150,000 | 150,000 | 9,375 | contrast pairs (30,000) and replay pairs (120,000) |
| r5 cont-s7 | r4-full | 551cd2ef | 299,757 | 299,757 | 18,735 | regenerated sets gen4-r5 (237,486), construction rows (60,000), r4 replay |
| v8 | r5 | e7d968db | 385,141 | 385,141 | 24,072 | open-model wording of statements, predicates and near misses (85,384) |
| v9 | v8 | dedbcb04 | 437,150 | 144,000 | 9,000 | code-generated sentence frames (43,091), r5 frame replay (8,918) |
| v11 | v9 | d7141892 | 671,165 | 144,000 | 9,000 | lexicon variants, open-model paraphrases, noise, possessive and multi-target rows, replay of the v10 branch |
| v12 (released) | v11 | 81b494ec | 52,002 | 52,002 | 3,251 | replay of v11/v9 rows and new code-derived rows |

A side branch v10 (from v9) has no released weights; its pool is published (`pools/pool-v10.jsonl` of the Hugging Face dataset), and v11 replays its rows.

**Settings of every step:** seed 7, batch 16, learning rate 1e-5 for the body and 1e-4 for the head, AdamW (weight decay
0.01), linear schedule with 8% warm-up, gradient clipping 1.0, label smoothing 0.1. The model is
`DebertaV2ForSequenceClassification` with 14 labels (NONE, SPK, PRED, WORD, SINC, CRED, BIAS, INCONS, COMP, CONTRA,
WEAK, SUPPORT, NEG, OTHER). An example is the pair (attack word of the puzzle, sentence with `[S]`/`[T]` markers around
speaker and target), so the puzzles' instruction wording never enters training text.

## Where labels and text come from

**Labels** come from code and from open-weight judges. Puzzles are rendered from known attack graphs, and the gold
answers are the grounded extension of those graphs. A sentence's relation label is the one its template was written for,
except where panels of open-weight judges read a wording otherwise: those templates carry the judges' label distribution
and take its most probable label (`ladder.levels.graded_labels`), and judge votes also decide the gold of
claim-commitment lines. In lines with several statements ("A says that B is false, that C is biased, and ...") only the
target of the first one is labelled, and another person named in a later one gets NONE. No closed model labelled any
row.

**Text** comes from five sources:
1. Wording templates written by open-weight models and accepted or rejected by panels of open-weight judges.
2. Paraphrases of generated sentences by open-weight models, accepted only when code and the solver confirm that the
   label is preserved.
3. Code generators (sentence frames, names, inflections from WordNet and LemmInflect, noise and layout variants).
4. The PART training data of the organisers (CC BY-SA 4.0), for names and puzzle layouts.
5. Real court testimony: utterances with an attack or vouching cue from the Old Bailey Proceedings
   (Old Bailey Online XML v2, CC BY-NC 4.0) and 40 transcripts of the ICTY Tadić trial (1996). They were shown to the
   template writers as examples of real testimony (`generator.exemplars`) and seeded the lexicon expansion, where the
   expanding models often quoted their source. The transcripts themselves are not shipped.

**ICTY text is removed.** The terms of use of the IRMCT, the tribunal's successor, do not allow the ICTY transcripts to
be redistributed. I therefore removed every string that shares a 40-character stretch with them, holds one of the 72
phrases harvested from them alone, names that trial, or uses a sentence a model wrote from one of their excerpts. The
removal covers this repository (the word lists, 72 of the router gate's banned phrases, rows of the test fixtures), the
published training pools and the lexicon dataset. The released tagger was trained before it.

**Old Bailey text is listed.** These shipped strings share a 40-character stretch with an Old Bailey utterance: 2,154
strings of `data/wording-lexicon/`, 302 of the router gate's banned phrases, rows of the test fixtures and under 0.5% of
the rows of each training pool. In `data/wording/` only two distinct strings do, on common legal phrases, at eight
places. Every such string is listed with its source in `data/court-quotations.tsv` (for the pools, in
`court-quotations.tsv` of the Hugging Face dataset), and `scripts/drop_quotations.py` removes them from a copy of the
data. Three of the eight places in `data/wording/` are dictionary keys, which the script reports for removal by hand.

**Lexicon harvest.** The expressions the open-model panel labelled (the lexicon wording of source 1) were harvested from:
- open resources: Wiktionary, Moby Thesaurus II, WordNet, FrameNet 1.7, ConceptNet, PPDB, Roget's Thesaurus, Datamuse,
  HurtLex, Empath, MFD 2.0, MAGPIE, EPIE, PIE, SlangSD and Unicode CLDR;
- US court opinions (Caselaw Access Project) and the court records of source 5;
- the open models' own brainstorms;
- reference works: the Oxford Dictionary of English (2010), the Oxford Dictionary of English Idioms (2010), the Oxford
  American Writer's Thesaurus (2012), the Oxford Dictionary of Law (2022), Collins English Dictionary and Thesaurus
  (2021), the Collins COBUILD Idioms Dictionary (2011), Spears (2005) and Holder's Dictionary of Euphemisms;
- books on testimony and cross-examination: Walton 1998, 2006, 2008; Vrij 2008; Pozner & Dodd 2004; Wigmore 1913.

From the reference works only expressions and short glosses were taken; from the books, a few hundred sentences each
were shown to the models as context. Apart from windows of Wigmore (1913, public domain) in ten rows of the lexicon
dataset, none of this text is shipped. Where a shipped sentence shares 40 characters with one of these works, the
overlap is an idiom or a clause of a few words.

Hand-written templates are marked and kept for testing only. The organisers' sample and test puzzles never entered
training or rules.

## Models whose output is in the training data

All are open-weight; each was checked on Hugging Face (December 2026).

| Role | Models |
|---|---|
| Template writers | gpt-oss-20b, Ling-3.1-flash, Nemotron-3.5-Super, MiniMax-M3.1-Flash, Gemma-4-26B-A4B, Mistral-Small-3.2-24B, Phi-4, GLM-4.7-Flash, Qwen3.6-35B-A3B |
| Template judges | Qwen3.5-397B-A17B, DeepSeek-V4-Pro, MiniMax-M3, GLM-5.3, Gemma-4-31B, Gemma-4-26B-A4B, Mistral-Small-3.2-24B, Qwen3.6-35B-A3B, Phi-4 |
| Statement wording (v8) | DeepSeek-V4-Pro, Mistral-Large-3-675B-Instruct-2512 (Qwen3.5-397B, Kimi-K3.1-Pro and MiniMax-M3 wrote held-out evaluation wording only) |
| Paraphrases (v10, v11) | DeepSeek-V3.2, gpt-oss-120b, Qwen3-235B-A22B-2507, Llama-4-Scout, Llama-4-Maverick, Llama-3.3-70B, Mistral-Small-3.2-24B, GLM-4.7-Flash, Qwen3-Next-80B-A3B, Kimi-K2.5, Phi-4; judge Gemma-4-26B-A4B |
| Lexicon expansion | MiniMax-M3.1-Flash, Ling-3.1-flash, Mistral-Small-3.2-24B, Gemma-4-26B-A4B, gpt-oss-20b, GLM-4.7-Flash, Phi-4 |

Held-out templates, for evaluation only: DeepSeek-V4.1-Flash (`data/wording/deepseek*`), none of whose output is in the
training data, and Llama-4-Maverick (`data/wording/llama4*`), which also wrote training paraphrases, so its templates
test unseen templates rather than an unseen model. The `.w3` files name their writer and judge (`_model`, `_judge`).

Some of these ran locally (Ollama), others through hosted APIs serving the same open-weight checkpoints.
Where a model's terms extend to its output, they still apply; the Llama paraphrases are Built with Llama
([THIRD_PARTY.md](../THIRD_PARTY.md)).

## Closed models

No closed model produced training text, labels, paraphrases or verdicts. I used closed models to write and
review code, for audits, and for spot checks that measured the quality of open-model output on samples.
- Generator code, including short typed word lists in it (names, frames, adverbs), was partly written with coding
  assistants, closed ones among them. These lists are code rather than model output. A sentence built from them is
  rendered by the generator, and its wording templates come from open-weight models.
- The wording lists inside `stress.py` (stress levels 1–3) were written with Claude. They produce evaluation sets only
  and are not in any training pool; results on them are not reported. The rows tagged `src: v10-stress` in pools v10–v12
  (12,002, 12,002 and 513) come from another generator: six code-built stress families (order, wrap, denial, groups,
  names, scale) from the research tree, not released, whose frames are generator code like the word lists above.

## Extending the data

- **Real testimony.** Court testimony shaped the lexicon and the wording (source 5). Its terms do not allow
  redistribution under CC BY-SA. The Old Bailey quotations in the models' text ship under CC BY-NC 4.0, listed and
  removable; the ICTY quotations are removed. The code
  that used the transcripts remains: `generator.exemplars` reads
  `runs/transcripts/<source>.jsonl` (one utterance per line: `src`, `doc`, `speaker`, `phase`, `cues`, `text`), and the
  lexicon panel labels harvested expressions in context. With access to the Old Bailey Proceedings, the ICTY records
  or other trial transcripts, a researcher can rebuild this layer under the sources' own terms: real cross-examination
  as wording examples, attack and vouching expressions harvested from it, and evaluation sets of real sentences.
- **Other jurisdictions and registers**: cross-examination in other legal systems, parliamentary and committee
  hearings, and interviews, whose ways of calling someone a liar the current lexicon covers only through the open
  models' paraphrases.
- **Other languages.** The reader, the lexicon and the tagger are English only; the graph layer and the solver are
  language-independent.

## Known gaps

- The generator code of the v9 frame rows changed after v9 was trained, so those 43,091 rows cannot be re-derived byte
  for byte; the pool file itself is released.
- The cand-a and r4-full rows carry the writer family as a tag, not the individual model; their model list comes from
  the pool manifests.
