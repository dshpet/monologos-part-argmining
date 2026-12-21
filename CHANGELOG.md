# Changelog

## 0.1.0 (2026-12-21)

First public release: the system submitted to the PART 2027 shared task (ArgMining 2027) as run 2, with

- `monologos predict|eval|pipeline`, reproducing the submitted answers byte for byte on the stack named in the README
  (`scripts/reproduce.sh`, `results/monologos_2.jsonl`);
- the pair tagger's training code and chain (`monologos.train`, `scripts/train_tagger.sh`; weights and pools on
  Hugging Face);
- the difficulty ladder L0–L7 (`monologos.ladder`), its wording and covering arrays (`data/`);
- the evaluation tools, the test suite, the project site (`docs/`), the Lean proofs of the graph layer and a verified
  executable solver (`formal/`);
- the post-mortem and its analysis code (`postmortem/`; its data on Hugging Face) and the attack-lexicon pipeline
  (`lexicon/`).
