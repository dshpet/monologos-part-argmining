#!/usr/bin/env bash
# Reproduce the submitted run 2: fetch the three PART 2027 test sets, run `monologos predict`, compare byte for byte.
# Usage: scripts/reproduce.sh [TAGGER_DIR]   (default: the released tagger, fetched from Hugging Face; DEVICE=cpu forces
#                                             the CPU; either way its files must match the SHA-256 sums below)
#        QUICK=1 scripts/reproduce.sh     every tenth puzzle (300; about 18 minutes on one GPU): a check that a change
#                                         leaves the answers as they were
set -euo pipefail
TAGGER=${1:+$(realpath "$1")}  # resolved before the cd, so a path relative to the caller works
cd "$(dirname "$0")/.."
command -v monologos >/dev/null || { echo "monologos is not installed: see README, Install" >&2; exit 1; }
if [ -z "$TAGGER" ]; then  # the released tagger at its pinned revision; its four files are checked below
  TAGGER=./out/tagger
  command -v hf >/dev/null || { echo "the hf CLI (huggingface-hub) is missing: see README, Install" >&2; exit 1; }
  hf download dshpet/monologos-part-tagger config.json model.safetensors tokenizer.json tokenizer_config.json \
    --revision d56f5f622ca6efb394e94479f4ddbd6528af9cc9 --local-dir "$TAGGER" >/dev/null
fi
(cd "$TAGGER" && sha256sum -c --quiet) <<'SUMS' || { echo "$TAGGER is not the released tagger (v12)" >&2; exit 1; }
659bc1b40283226cfaea0215fd4d324693d1ab147911bd58ea38e1074feb4496  config.json
81b494ec843b2e1c2051ef18cd1be0a43023752eb139a48d33bd5dcad511ad24  model.safetensors
bd2823f086fc47798ec37b795bea9b9071f8875a76c66af26b49eded0b002200  tokenizer.json
27abd4e11543b09009be91d4bd4ae7e9af9624a05c3d35514b10be10997f4802  tokenizer_config.json
SUMS
for v in $(compgen -e | grep '^PART_' || true); do unset "$v"; done  # the submitted switches only (cli.RUN_DEFAULTS)
unset TAGGER_ATTN MONOLOGOS_DATA  # the tagger's default attention and this checkout's data/
REV=8874f7ef030b061d0ad1241ca602a0a50f948dfa  # the organisers' dataset revision that added the test sets
mkdir -p out
for k in 1 2 3; do
  f=out/part_test_set_${k}_1k.jsonl
  [ -s "$f" ] || curl -sSfL -o "$f" "https://huggingface.co/datasets/michiel/argpart/resolve/$REV/data/part_test_set_${k}_1k.jsonl"
done
sha256sum -c --quiet <<'SUMS'
be9dfb19e00e411dea32054842a25c92dee4dbf7c28fcdc4ec85c0f60ee3d8fc  out/part_test_set_1_1k.jsonl
2aa6ca8402686adc6356d7566221dbd4a4e1b9a382b1ab305d275851b4f75f73  out/part_test_set_2_1k.jsonl
f05262f60c6b599ea44eb2c88c66e18eecc36808ddcef936be8c65d98ec55a00  out/part_test_set_3_1k.jsonl
SUMS
pick() { if [ -n "${QUICK:-}" ]; then awk 'NR % 10 == 3' "$@"; else cat "$@"; fi; }  # QUICK: lines 3, 13, 23, ...
pick out/part_test_set_{1,2,3}_1k.jsonl > out/test.jsonl
pick results/monologos_2.jsonl > out/expected.jsonl
monologos predict out/test.jsonl --tagger "$TAGGER" ${DEVICE:+--device "$DEVICE"} --out out/run2.jsonl
if cmp -s out/run2.jsonl out/expected.jsonl; then
  echo "identical to the submitted run 2 (results/monologos_2.jsonl${QUICK:+, every tenth item})"
else
  echo "differs from results/monologos_2.jsonl${QUICK:+ (every tenth item)}; see python -m monologos.evaluate agree out/run2.jsonl out/expected.jsonl" >&2
  exit 1
fi
