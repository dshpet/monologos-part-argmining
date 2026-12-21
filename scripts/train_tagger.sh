#!/usr/bin/env bash
# Retrain the released tagger chain r5 -> v8 -> v9 -> v11 -> v12 from the r4-full checkpoint.
# Pools come from the Hugging Face dataset dshpet/monologos-part-data (pools/), the start checkpoint from the model
# repo dshpet/monologos-part-tagger (chain/r4-full). Each step: one pass, batch 16, lr 1e-5, seed 7, a fresh
# permutation of the pool, focus weight 1. A step stops after MINUTES (40, at most 45) and resumes when the script
# runs again: run it until it exits 0. The published pools lack the 1,906 rows that quoted, echoed or were written from the ICTY
# transcripts (their terms do not allow redistribution), so the chain trains on 0.03-0.11% fewer rows than the released
# weights saw.
# Needs: the package installed (pip install -e .); the Hugging Face CLI `hf` comes with it (huggingface-hub).
# Usage: scripts/train_tagger.sh WORKDIR   (DEVICE=cuda by default; about 64,000 optimiser steps in all)
set -euo pipefail
[ $# -eq 1 ] || { echo "usage: scripts/train_tagger.sh WORKDIR" >&2; exit 2; }
W=$1; DEVICE=${DEVICE:-cuda}; MINUTES=${MINUTES:-40}  # monologos.train accepts at most 45
command -v hf >/dev/null || { echo "the hf CLI is missing: pip install -e . (it comes with huggingface-hub)" >&2; exit 1; }
mkdir -p "$W"
hf download dshpet/monologos-part-data --repo-type dataset --include "pools/*" --revision a62eb7f7ed3a4576c7c67434ff361974cb34f5db --local-dir "$W"
hf download dshpet/monologos-part-tagger --include "chain/r4-full/*" --revision d56f5f622ca6efb394e94479f4ddbd6528af9cc9 --local-dir "$W"
prev=$W/chain/r4-full
#    step  pool             draws
while read -r step pool draws; do
  python -m monologos.train --base "$prev" --data "$W/pools/$pool" --out "$W/$step" --permute \
    --focus-weight 1 --draws "$draws" --epochs 1 --bs 16 --lr 1e-5 --seed 7 --minutes "$MINUTES" --device "$DEVICE"
  [ -f "$W/$step/COMPLETE.json" ] || { echo "$step not complete: run the script again to resume" >&2; exit 75; }
  prev=$W/$step/final
done <<'STEPS'
r5 pool-r5.jsonl 299424
v8 pool-v8.jsonl 384808
v9 pool-v9.jsonl 144000
v11 pool-v11.jsonl 144000
v12 pool-v12.jsonl 51987
STEPS
echo "tagger: $prev (trained on the published pools; the released weights have sha256 81b494ec843b2e1c2051ef18cd1be0a43023752eb139a48d33bd5dcad511ad24)"
