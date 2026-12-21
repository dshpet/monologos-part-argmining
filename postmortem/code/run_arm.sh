#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Post-deadline ablation, built after the results with knowledge of the test; never a submitted run. Needs a GPU.
# One PART_ABL arm of the release code (commit SHA, exported with git archive, never the live checkout) on one data
# file, with LIT and R1 decoded in one run; tagger scores come from the whole-run disk cache unless the sixth argument
# is "nocache".
# usage: run_arm.sh SYSTEM SHA ARM DATA TAG [nocache]
#   SYSTEM  git checkout of the system repository; SHA a commit of the release code with ablation-switches.patch applied (README.md)
#   ARM     base, rulelist, nojoin, nogarble, slotnames, rulewords, all
#   DATA    input .jsonl (data/ablation/test23.jsonl or data/ablation/ladder.jsonl); TAG: test23 | ladder
# environment: TAGGER (required) the tagger model folder; PYTHON (default python3) a Python with the system's
#   dependencies and a GPU torch; WORK (default ./work) exported trees and the tagger cache; OUTROOT (default
#   data/ablation) outputs go to OUTROOT/TAG/ARM-POLICY.jsonl; DEVICE optional, passed as --device.
set -euo pipefail
SYSTEM=$1 SHA=$2 ARM=$3 DATA=$4 TAG=$5 MODE=${6:-cache}
H=$(cd "$(dirname "$0")" && pwd)
: "${TAGGER:?set TAGGER to the tagger model folder}"
PYTHON=${PYTHON:-python3}
WORK=$(realpath -m "${WORK:-$H/work}")
OUTROOT=$(realpath -m "${OUTROOT:-${PART_PM_DATA:-$H/data}/ablation}")
DATA=$(realpath "$DATA") TAGGER=$(realpath "$TAGGER")
T=$WORK/tree-$SHA
if [ ! -d "$T/src" ]; then mkdir -p "$T"; git -C "$SYSTEM" archive "$SHA" src data | tar -x -C "$T"; fi
NAME=$ARM; [ "$MODE" = nocache ] && NAME=$ARM-nocache
O=$OUTROOT/$TAG; mkdir -p "$O"
ABL=$ARM; [ "$ARM" = base ] && ABL=
CACHE=$WORK/cache; [ "$MODE" = nocache ] && CACHE=
echo "arm=$ARM abl='$ABL' cache='${CACHE:-off}' sha=$SHA data=$DATA start=$(date -Is)"
cd "$T"
PART_ABL=$ABL PART_TAGGER_CACHE=$CACHE HF_HUB_OFFLINE=1 PYTHONPATH=$T/src \
  systemd-run --user --scope --quiet -p MemoryMax=28G -p MemorySwapMax=0 -- \
  "$PYTHON" -m monologos.cli predict "$DATA" \
  --tagger "$TAGGER" --policy LIT,R1 \
  --out "$O/$NAME-LIT.jsonl,$O/$NAME-R1.jsonl" --trace "$O/$NAME-LIT.trace.jsonl,$O/$NAME-R1.trace.jsonl" \
  --allow-fallbacks --allow-unseen-names ${DEVICE:+--device "$DEVICE"}
echo "end=$(date -Is)"
