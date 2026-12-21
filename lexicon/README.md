# part-lexicon: the pipeline behind the PART attack lexicon

This is the code that harvested, wrote and labelled the 64,979 sentences behind the Hugging Face dataset
`argmining-part-attack-lexicon` (the dataset card lists which of them are released). Each sentence is a short witness statement of the form "{A} says something about
{B}" built around a dictionary expression for doubting or vouching for a witness ("a pack of lies", "had a few too
many", "would not know the truth if it bit him"). A panel of open models labelled each one with the credibility
relations used for the PART 2027 shared task: lying, bias, self-contradiction, vouching and so on (defined on the
dataset card).

The prompts, JSON schemas, seed lists, regular expressions, label scheme, sampling seeds and export logic are those
of the run that built the dataset. The tests check this against a digest of the original code, and against the code itself where it is present (see
[Tests](#tests)). Only the plumbing changed: input files come from a configuration file instead of fixed paths, and model calls go
through a small Ollama/OpenAI-compatible client instead of the research workbench's call layer.

Code licence: Apache-2.0 ([LICENSE](LICENSE)). The dataset has its own licences, given on its card.

## Install

Python 3.11 or later. Run every command below from this folder (`cd lexicon`).

    pip install -e .                 # requests only
    pip install -e '.[wordnet]'      # the WordNet harvesters (the `wn` package)
    pip install -e '.[scope-cues]'   # python -m part_lexicon.scope_cues (pyarrow)

Some harvesters call external programs: `pdftotext` (poppler) for the PDF books and dictionaries, `zcat` for the
gzipped PPDB and ConceptNet files. Model stages need a running [Ollama](https://ollama.com) with the models pulled,
or an OpenAI-compatible server (`--server`).

## Running

    cp sources.example.json sources.json      # fill in the paths of the sources you have
    STAGES="harvest screen expand" bash scripts/run.sh
    # here run the hosted writer and repair calls commented in run.sh at the expand stage;
    # the release judged their sentences through the same hosted provider ("How the release run used them")
    STAGES="judge export" bash scripts/run.sh

`run.sh` runs the local stages in the order and with the settings of the release. The release also used two hosted
writers in the `expand` stage; their commands are commented in `run.sh` at that stage, to run by hand (with a hosted
endpoint) between the two calls above.

One stage at a time:

    python -m part_lexicon harvest --only wordnet,moby,wiktionary --dir lexicon-run
    python -m part_lexicon screen --which strict --model gemma4:26b --workers 4
    python -m part_lexicon stats

Every stage reads and writes JSONL files in `--dir` (default `./lexicon-run`). Model calls are cached on disk under
`<dir>/llm-cache` (or `--cache`), keyed by model name, prompt and schema. A stopped stage resumes where it stopped,
and `--minutes N` stops sending new calls after N minutes. `--workers N` sends N calls in parallel, for a server
with N slots.

### Stages

| Stage | Reads | Writes | Model calls |
|---|---|---|---|
| `harvest --only A,B` | the sources of harvesters A, B | `candidates.jsonl`: expression, gloss, examples, source tags, id | none |
| `extend --only A,B` | `candidates.jsonl`, sources | appends new candidates, keeps existing ids | none |
| `prep` | sources `bench`, `probe` | `brainstorm.<model>.jsonl`, benchmark files | screening and judge benchmarks; brainstorm lists (`--brain`) |
| `screen --which v1` | `candidates.jsonl` | `screened.jsonl` | prompt `SCREEN`: can a witness say this of another, and with which aspect? |
| `screen --which strict` | candidates kept by v1 or added after it | `screened2.jsonl` | prompt `SCREEN2` (stricter) |
| `screen --which second` | rows kept by `strict` | `second.<model>.jsonl` | `SCREEN2` by a second model family |
| `expand` | senses both screens keep | `sentences.<model>.jsonl` | prompt `EXPAND`: eight sentences per sense, following a plan of constructions and boundary cases |
| `judge` | `sentences.*.jsonl` | `votes.<model>.jsonl` | prompt `JUDGE`: label, runner-up, confidence, aspect, negated, hedged, figurative, register |
| `export` | sentences and votes | `lexicon.jsonl`, `wording-lex-<family>.json` | none (corrects labels with the labelnorm phrase table; computes policy probabilities and judge agreement) |
| `stats`, `report`, `bench`, `handcheck` | run files | printed summaries, a hand-check sample | none |

Harvesters (`--only` names): `wordnet`, `moby`, `wiktionary`, `framenet`, `collins`, `idioms`, `ode`, `spears`,
`holder`, `oawt`, `cobuild`, `lawdict`, `prose`, `transcripts`, `cldr`, `proverbs`, `wikt-ext`, `wn-comp`, `ppdb`,
`conceptnet`, `hurtlex`, `empath`, `mfd2`, `slang`, `idioms2`, `verbs`, `verbnet`, `court2`, `lexvar`, `cap`,
`brainstorm`. Their docstrings in `part_lexicon/lexicon.py` say what each keeps.

Helpers that make derived sources:

- `python -m part_lexicon.transcripts --corpus CORPUS [--cap 30000] --out DIR` extracts witness utterances about a
  third person from the Old Bailey XML and the ICTY Tadić transcripts (sources `transcripts` and `transcripts-v2`).
- `python -m part_lexicon.scope_cues --aux AUX --out cues.json` builds the optional hedge and negation cue inventory
  from SFU Review and BioScope (source `scope-cues`). The released sentences were written without it, so leave
  `scope-cues` empty to reproduce them.
- `python -m part_lexicon.precision sample|score --dir lexicon-run` draws the 400-sentence blind-reading sample
  (`precision` config) and scores the readers' replies.

### Order of the released run

Candidate ids are numbered in harvest order, and the screens batch candidates in id order, so the released ids and
batches come from one particular sequence. `scripts/run.sh` follows it:

1. `harvest` over the first fourteen harvesters, then `extend` with `cldr` and `proverbs` (53,962 candidates);
2. `screen --which v1` with gemma4:26b over all of them;
3. `extend` with the corpus and lexicon harvesters (`wikt-ext` to `cap`, without `verbnet`), `prep` (benchmarks and
   brainstorm lists), `extend --only brainstorm` (77,458 candidates in all);
4. `screen --which strict` with gemma4:26b (47,574 senses), `screen --which second` with mistral-small3.2:24b
   (`--limit 14000`);
5. `expand`: the five local writers over the first 10,000 usable senses (`--limit 10000`), each run with
   `--only-model`; the two hosted writers over the first 4,000 (`--models minimax-m3.1-flash,ling-3.1-flash --limit
   4000`), then again with `--repair` for senses that had no valid sentence;
6. `judge` with gemma4:26b, mistral-small3.2:24b and qwen3.6:35b-a3b; `export --keep 0.6 --min-votes 2`.

The `verbnet` config of the dataset is a supplement run in its own folder (`--dir lexicon-additional`):
`harvest --only verbnet`, the strict screen with gemma4:26b, the second screen with mistral-small3.2:24b, expand with
gemma4:26b and mistral-small3.2:24b, the same three judges, export.

Leaving out a source changes the id of every later candidate, so the cached model calls of a run with all sources can
be replayed only with the same set of sources.

## Sources

`sources.json` maps a source key to a file or folder. `sources.example.json` lists every key with a bibliographic
description, the licence, and where to get the open ones. A key without a path is skipped with one notice per key,
for example:

    skip collins: not configured (set it in sources.json or with --source collins=PATH)

`--source KEY=PATH` (repeatable) sets or overrides one key on the command line. Relative paths in `sources.json` are
read from the file's folder.

### Copyrighted sources (not included: supply your own copy)

| Key | Work |
|---|---|
| `collins` | Collins English Dictionary and Thesaurus, Essential Edition (2021), EPUB |
| `oxford-idioms` | J. Ayto (ed.), Oxford Dictionary of English Idioms (OUP 2010), EPUB |
| `ode` | A. Stevenson (ed.), Oxford Dictionary of English (OUP 2010), EPUB |
| `holder` | R. W. Holder, How Not to Say What You Mean: A Dictionary of Euphemisms, 3rd ed. (OUP 2002), PDF |
| `oawt` | C. A. Lindberg, Oxford American Writer's Thesaurus, 3rd ed. (OUP 2012), PDF |
| `cobuild` | Collins COBUILD Idioms Dictionary, 2nd ed. (HarperCollins 2002/2011), PDF |
| `lawdict` | J. Law (ed.), A Dictionary of Law, 10th ed. (OUP 2022), EPUB |
| `spears` | R. A. Spears, McGraw-Hill's Dictionary of American Idioms and Phrasal Verbs (2005), EPUB |
| `walton-wte` | D. Walton, Witness Testimony Evidence (CUP 2008), PDF |
| `walton-character` | D. N. Walton, Character Evidence: An Abductive Theory (Springer 2006), PDF |
| `walton-adhominem` | D. N. Walton, Ad Hominem Arguments (University of Alabama Press, 1998), EPUB |
| `vrij` | A. Vrij, Detecting Lies and Deceit, 2nd ed. (Wiley 2008), PDF |
| `pozner` | L. S. Pozner and R. J. Dodd, Cross-Examination: Science and Techniques, 2nd ed. (LexisNexis), PDF |

`wigmore` (J. H. Wigmore, The Principles of Judicial Proof, 1913) is public domain; the run read a HathiTrust OCR text.

The dictionary glosses and examples, and the book sentences, are only inputs. They go into the screen and expand
prompts and stay in the local run folder (`candidates.jsonl`, `screened*.jsonl`). The published dataset has no gloss
or example field. Before release, every string was checked against the glosses and examples the writer model was
shown and against the full texts of the books and court records, and rows sharing a 40-character stretch with them
were cut or moved (see the dataset card, "What the release removed").

### Open sources

| Key | Resource | Get it |
|---|---|---|
| `wordnet` | Open English WordNet 2025+ (CC BY 4.0) | `pip install wn`, then `WN_DATA_DIR=<folder> python -m wn download oewn:2025+`; the key is that folder |
| `moby` | Moby Thesaurus II, `mthesaur.txt` (public domain) | Project Gutenberg etext |
| `wiktionary` | English Wiktionary extract, `kaikki.org-dictionary-English.jsonl` (CC BY-SA 4.0, GFDL) | kaikki.org (the run used the dump of 30 Oct 2026) |
| `framenet` | FrameNet 1.7 | NLTK data package `framenet_v17` |
| `verbnet` | VerbNet 3.3 | NLTK data package `verbnet3` |
| `cldr` | CLDR emoji annotations `annotations-en.xml` | Unicode CLDR repository, main branch |
| `ppdb` | PPDB 2.0 L, all types, `ppdb-2.0-l-all.gz` | Hugging Face dataset `HMT2000/ppdb2.0all` |
| `conceptnet` | ConceptNet 5.7 assertions, `conceptnet-assertions-5.7.0.csv.gz` | ConceptNet downloads |
| `hurtlex` | HurtLex 1.2, `lexica/EN/1.2/hurtlex_EN.tsv` | https://github.com/valeriobasile/hurtlex |
| `empath` | Empath categories, `empath/data/categories.tsv` | https://github.com/Ejhfast/empath-client |
| `mfd2` | Moral Foundations Dictionary 2.0, `mfd2.0.dic` | OSF project ezn37 |
| `slangsd` | SlangSD, `SlangSD.zip` | liangwu.me/slangsd |
| `urban-dictionary` | Urban Dictionary headword list (the repository folder) | https://github.com/mattbierner/urban-dictionary-word-list |
| `epie` | EPIE corpus (the repository folder) | https://github.com/prateeksaxena2809/EPIE_Corpus |
| `pie` | MWE_PIE `data_cleaned.csv` | https://github.com/zhjjn/MWE_PIE |
| `magpie` | `MAGPIE_unfiltered.jsonl` | https://github.com/hslh/magpie-corpus |
| `megaveridicality` | MegaVeridicality v2.1 zip | megaattitude.io/projects/mega-veridicality/ |
| `dataverse-stance-lists` | Hooper, Karttunen, report-verb and Hyland hedge lists (a folder) | Harvard Dataverse doi:10.7910/DVN/PMY0KF |
| `hedging-lrec` | `hedge_words.txt`, `booster_words.txt` (a folder) | https://github.com/hedging-lrec/resources |
| `downward-entailing` | `cornell09-downward-entailing-operators.txt` (a folder) | cs.cornell.edu/~cristian/Without_a_doubt_-_Data.html |
| `cap` | Caselaw Access Project volumes, `<reporter>/<volume>.zip` (CC0) | https://static.case.law/ |

Derived sources: `transcripts` and `transcripts-v2` (the transcript helper's output over the Old Bailey XML,
https://orda.shef.ac.uk/articles/dataset/Old_Bailey_Online_XML_Data/4775434, CC BY-NC 4.0, and the ICTY Tadić
transcripts listed at https://ucr.irmct.org/api/Summary/ByCaseDocsByLang?CaseNumber=IT-94-1&Lang=ENG); `lexvar`
(Wiktionary Thesaurus, Roget and Datamuse word lists from the PART project's sweep); `scope-cues`; `bench` and
`probe` (the PART project's screening benchmark and hand-labelled probe lines, for `prep` and `bench` only).

## Models

All writers, screens and judges are open-weight models. Model names are Ollama tags. Under `--server`, the cache
still keys each answer by that name, while the server is sent `--server-model`.

| Model (Ollama tag) | Role | Weights as run | Sentences written |
|---|---|---|---|
| gemma4:26b | screen (v1, strict), writer, judge, brainstorm | Q4_K_M | 12,916 |
| mistral-small3.2:24b | second screen, writer, judge, brainstorm | Q4_K_M | 13,750 |
| qwen3.6:35b-a3b | judge | Q4_K_M | |
| glm-4.7-flash | writer, brainstorm | Q4_K_M | 11,375 |
| phi4:14b | writer | Q4_K_M | 4,452 |
| gpt-oss:20b | writer | MXFP4 | 1,404 |
| ling-3.1-flash | writer | hosted, `inclusionai/ling-3.1-flash` | 13,334 |
| minimax-m3.1-flash | writer | hosted, `minimax/minimax-m3.1-flash` | 7,748 |

### Transports and request bodies

The client (`part_lexicon/llm.py`) sends the requests of the original call layer:

- Ollama (default): `POST /api/generate` with `{"model", "prompt", "stream": false, "think": false, "options":
  {"num_ctx": 8192}, "format": <schema>}`. The context grows to 16,384, 32,768 or 65,536 tokens for prompts over
  12,000 characters. No temperature is sent.
- `--server URL`: `POST URL/v1/chat/completions` with one user message and `"response_format": {"type":
  "json_schema", ...}`, plus the fields of `--extra-body`. A key in `PART_LEXICON_API_KEY` goes in the
  Authorization header.

How the release run used them:

- `prep` (benchmarks, brainstorm) called the system Ollama through `/api/generate`.
- The screens, the local expands and the local judges ran as batch jobs against a llama.cpp `llama-server` (HIP build,
  `--reasoning-budget 0`, 8 to 16 parallel slots) loaded with the Ollama model's weights, through
  `/v1/chat/completions`. When that server failed to start, the job fell back to a private Ollama through its
  OpenAI-compatible endpoint. gemma4:26b, gpt-oss:20b and qwen3.6:35b-a3b ran on llama-server; mistral-small3.2:24b
  (second screen, expand, judge), glm-4.7-flash and phi4:14b on the fallback.
- The hosted writers, their `--repair` passes and the judging of their sentences went to a hosted OpenAI-compatible
  provider through a local proxy that added to each request `"temperature": 0, "usage": {"include": true}, "provider": {"data_collection":
  "deny", "quantizations": ["bf16", "fp16", "fp8"], "require_parameters": true}`. It also added `"reasoning":
  {"enabled": false}` for ling-3.1-flash, gemma and qwen, and `"max_tokens": 4096` with `"provider": {..., "sort":
  "latency"}` for mistral. Pass the same fields with `--extra-body` (see `scripts/run.sh`). The provider's model ids
  for the judges: `google/gemma-4-26b-a4b-it`, `mistralai/mistral-small-3.2-24b-instruct`, `qwen/qwen3.6-35b-a3b`.

The prompts are the same byte for byte. The answers are not reproducible call by call: no sampling settings were
sent to the local servers, so their defaults applied, and hosted providers vary. A run replays from its cache.

## How `release_lexicon.py` uses the output

The dataset is built from a finished run folder by `release_lexicon.py`, a script of the development project that is not
included here (it reads that project's folders and the licensed source texts). It reads:

- `lexicon.jsonl`, giving the `main` and `court-oldbailey` configs and, aggregated per sense, `senses`;
- `candidates.jsonl`, only for the glosses and examples the writers saw, to run the quotation check;
- the book texts of the `prose` sources, the Old Bailey XML and the ICTY transcripts with the extracted utterances
  (`transcripts`), also only for the quotation check;
- the supplement's `lexicon.jsonl` (`--dir lexicon-additional`), giving the `verbnet` config;
- the `precision/` folder of `part_lexicon.precision`, giving the `precision` config;
- the PART project's thesaurus variants and real-text files, giving `variants` and `realtext`.

The released rows keep the expression, the sentence, the writer family, the source tags, the three votes and the
derived label distribution, policy probabilities and agreement. They drop the gloss and the examples. Rows that
quote a copyrighted book, the ICTY transcripts, or the dictionary text a writer was shown are cut. Rows quoting the
Old Bailey Proceedings go to the CC BY-NC config `court-oldbailey`.

## Tests

    pip install -e '.[test]'
    pytest -q

- `test_constants.py` checks every prompt, schema, seed list, regular expression and label table, and the string
  literals of every prompt-building and vote-aggregating function, against a digest snapshot of the original
  (`tests/fixtures/original_constants.json`). Where the original PART modules are present (beside this folder, or
  at `LEXICON_ORIGINAL=/path/to/lexicon.py`), it also compares the values themselves and the code of the unchanged
  functions.
- `test_harvesters.py` runs every harvester on small fixtures and the stages with a fake model.
- `test_llm.py` covers request bodies, cache files and retries. With the original call layer importable, it checks
  that both send the same requests and write the same cache files.
- `test_original_sources_match.py` runs every harvester of both versions on the real source files, with subsets of
  the large ones. Without the original files it is skipped.
- `test_clean.py` checks that no file names a personal path and that every Python file carries the licence header.

`python tests/snapshot.py ORIGINAL_FOLDER` rewrites the snapshot from the original modules.
