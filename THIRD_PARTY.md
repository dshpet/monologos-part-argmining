# Third-party data and licences

The code is Apache-2.0 (`LICENSE`). The data below keeps the licence given here.

## Resources from others

| File | Source | Licence |
|---|---|---|
| `data/part/` | PART 2027 shared task data ([argpart.github.io](https://argpart.github.io/), [michiel/argpart](https://huggingface.co/datasets/michiel/argpart)) | CC BY-SA 4.0 |
| `src/monologos/lexicon/en-words.txt` | Lower-case single-word lemmas of Open English WordNet 2025+ | CC BY 4.0 |
| `src/monologos/lexicon/en-common.txt` | English words with Zipf frequency ≥ 3.3 from wordfreq (Robyn Speer) | CC BY-SA 4.0 |
| `src/monologos/lexicon/names/` | Names Corpus 1.3 (Mark Kantrowitz, with additions by Bill Ross), as distributed with NLTK | free to use and redistribute with credit and its README (shipped in the folder) |
| `src/monologos/lexwords.json` | Speech verbs selected from FrameNet 1.7 (CC BY 3.0), VerbNet 3.3 (Palmer et al., VerbNet licence, as distributed with NLTK), PPDB 2.0 (Pavlick et al., CC BY 3.0), the report-verb and Hooper assertive lists of the replication data of Alizadeh et al. (Harvard Dataverse doi:10.7910/DVN/PMY0KF, CC0 1.0) and MegaVeridicality v2.1 (White & Rawlins, CC BY-SA 4.0); verb forms and noun status from the English Wiktionary via kaikki.org (CC BY-SA 4.0) | CC BY-SA 4.0 (this selection) |
| `src/monologos/speech-wordclasses.json` | Word classes of speech words from Open English WordNet 2025+ | CC BY 4.0 |
| `src/monologos/litforms.json` | Verb forms and derivational families from Open English WordNet 2025+ (CC BY 4.0), inflections by LemmInflect (MIT) | CC BY 4.0 |
| `data/lexicon/heads-of-state-wikidata.csv` | Living heads of state and government, from Wikidata | CC0 1.0 |
| `scripts/lexicon/ppdb-seeds.txt` | PPDB 2.0 L rules whose source is one of the readers' speech forms (Pavlick et al. 2015) | CC BY 3.0 |
| `scripts/lexicon/megaver.json` | MegaVeridicality v2.1 (White & Rawlins 2018; White et al. 2018) summarised per verb | CC BY-SA 4.0 |
| expressions and short phrases in `data/wording-lexicon/`, the test fixtures and the training pools | US court opinions of the Caselaw Access Project (Harvard Law School Library), harvested as lexicon expressions ([data provenance](docs/data-provenance.md#where-labels-and-text-come-from)) | CC0 1.0 (court opinions are public domain) |
| lexicon expressions in `data/wording-lexicon/`, the test fixtures and the training pools | Expressions harvested from 47 source tags (dictionaries, thesauri, idiom lists, corpora, court records, books on testimony). Reference works and books contributed only headwords, idioms and short phrases, with no dictionary text. Where an expression was a window of text from a book or court record, its cue word stands in its place. The sources are listed in [lexicon/README.md](lexicon/README.md#sources) and, with their licences, in `ATTRIBUTION.md` of the lexicon dataset on Hugging Face | each source's own licence, given there |
| the strings listed in `data/court-quotations.tsv` (in `data/wording-lexicon/`, `data/wording/`, the router gate's banned phrases and the test fixtures) and in the training pools' own list on Hugging Face | Stretches of the Old Bailey Proceedings (Old Bailey Online XML v2), quoted by the open models that wrote the lexicon wording; `scripts/drop_quotations.py` removes them from a copy of the data. Strings quoting the ICTY Tadić trial transcripts, whose terms of use do not allow redistribution, have already been removed ([data provenance](docs/data-provenance.md#where-labels-and-text-come-from)) | Old Bailey Online: CC BY-NC 4.0 (non-commercial use, with attribution) |
| `tests/fixtures/runs/lexvar/` (in `tests/fixtures-large.tar.gz`) | Thesaurus pages of the English Wiktionary (via kaikki.org) and the attack-word variants built from them | CC BY-SA 4.0 |

## Models downloaded at run time (not shipped)

| Model | Use | Licence |
|---|---|---|
| [microsoft/deberta-v3-large](https://huggingface.co/microsoft/deberta-v3-large) | base model the pair tagger was fine-tuned from | MIT |
| [sileod/deberta-v3-large-tasksource-nli](https://huggingface.co/sileod/deberta-v3-large-tasksource-nli) (revision `212de44`) | claim NLI (`claim_nli.py`) | Apache-2.0 |
| spaCy `en_core_web_sm` 3.8.0 (extra `nlp`) | one noun-phrase check of the reader | MIT |
| [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | optional fallback reader (`PART_NFB=1`), never used in run 2 | Apache-2.0 |

## Data made for this project

| Files | What | Licence |
|---|---|---|
| `data/wording/`, `data/wording-lexicon/` | Wording written by open-weight models and kept by open-weight judges ([data provenance](docs/data-provenance.md)) | CC BY-SA 4.0 |
| `data/covering/` | Covering arrays over the ladder's realisation factors | CC BY-SA 4.0 |
| `results/` | The submitted predictions on the PART test sets | CC BY-SA 4.0 |
| `src/monologos/assets/calib-m4.json` | Identity calibration of look-alike names | CC BY-SA 4.0 |
| `src/monologos/assets/routergate/` | The exact router's gate: code (`*.py`) under Apache-2.0, its template under CC BY-SA 4.0 except the Old Bailey phrases among its banned phrases (row above) | Apache-2.0 / CC BY-SA 4.0 |
| tagger weights and training pools (Hugging Face) | [dshpet/monologos-part-tagger](https://huggingface.co/dshpet/monologos-part-tagger), [dshpet/monologos-part-data](https://huggingface.co/datasets/dshpet/monologos-part-data) | CC BY-SA 4.0 |

Model output keeps the terms of the model that wrote it where those terms reach it. Paraphrases in the training
pools were written in part by Llama 3.3 and Llama 4 models, and the held-out wording `data/wording/llama4*` by
Llama 4 Maverick: Built with Llama. Llama 3.3 is licensed under the Llama 3.3
Community License and Llama 4 under the Llama 4 Community License (Meta Platforms, Inc.). Template wording in the
training pools was written in part by MiniMax M3.1-Flash: Built with MiniMax M3.1-Flash, used under the MiniMax
Community License.
