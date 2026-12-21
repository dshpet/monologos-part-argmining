#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Post-deadline ablation, built after the results with knowledge of the test; never a submitted run. Needs a GPU.
# Runs a list of units (ARM TAG POLICY [nocache]) of the release code, P at a time, one process per unit, all inside one
# memory-capped scope, through memo_cli.py (the release CLI with two pure name helpers cached). The decoder is
# single-threaded, so one process per arm and policy is what makes the queue time short; each unit reads its own copy
# of the shared tagger cache (the cache file is saved whole at the end of a run).
# A unit whose output exists is skipped, so the job can be rerun after a failure.
# usage: units.sh SYSTEM SHA P LIST...   LIST lines: ARM TAG POLICY [nocache]   TAG: test23 | ladder (data = TAG.jsonl)
# environment: as run_units.sh (TAGGER, PYTHON, WORK, OUTROOT, DATAROOT, DEVICE).
set -euo pipefail
SYSTEM=$1 SHA=$2 P=$3; shift 3; LISTS=("$@")
H=$(cd "$(dirname "$0")" && pwd)
: "${TAGGER:?set TAGGER to the tagger model folder}"
TAGGER=$(realpath "$TAGGER")
PYTHON=${PYTHON:-python3}
WORK=$(realpath -m "${WORK:-$H/work}")
DATAROOT=$(realpath "${DATAROOT:-${PART_PM_DATA:-$H/data}/ablation}")
OUTROOT=$(realpath -m "${OUTROOT:-$DATAROOT}")
T=$WORK/tree-$SHA
if [ ! -d "$T/src" ]; then mkdir -p "$T"; git -C "$SYSTEM" archive "$SHA" src data | tar -x -C "$T"; fi
export H T WORK OUTROOT DATAROOT TAGGER PYTHON
unit() {
  local ARM=$1 TAG=$2 POL=$3 MODE=${4:-cache}
  local NAME=$ARM; [ "$MODE" = nocache ] && NAME=$ARM-nocache
  local O=$OUTROOT/$TAG; mkdir -p "$O" "$OUTROOT/logs"
  local OUT=$O/$NAME-$POL.jsonl LOG=$OUTROOT/logs/$TAG-$NAME-$POL.log
  if [ -s "$OUT" ]; then echo "skip $TAG $NAME $POL (exists)"; return 0; fi
  local ABL=$ARM; [ "$ARM" = base ] && ABL=
  local CACHE=
  if [ "$MODE" != nocache ]; then CACHE=$WORK/cache-units/$TAG-$NAME-$POL; rm -rf "$CACHE"; mkdir -p "$WORK/cache-units"
    if [ -d "$WORK/cache" ]; then cp -r "$WORK/cache" "$CACHE" || { echo "end $TAG $NAME $POL rc=cache-copy-failed"; return 1; }
    else mkdir -p "$CACHE"; fi; fi
  echo "start $TAG $NAME $POL $(date -Is)"
  local rc=0
  (cd "$T" && PART_ABL=$ABL PART_TAGGER_CACHE=$CACHE HF_HUB_OFFLINE=1 PYTHONPATH=$T/src \
    "$PYTHON" "$H/memo_cli.py" predict "$DATAROOT/$TAG.jsonl" \
    --tagger "$TAGGER" --policy "$POL" \
    --out "$OUT" --trace "$O/$NAME-$POL.trace.jsonl" \
    --allow-fallbacks --allow-unseen-names ${DEVICE:+--device "$DEVICE"}) >"$LOG" 2>&1 || rc=$?
  if [ -n "$CACHE" ]; then rm -rf "$CACHE"; fi
  echo "end $TAG $NAME $POL rc=$rc $(date -Is) $(tail -n 3 "$LOG" | head -n 1)"
  if [ "$rc" -ne 0 ]; then rm -f "$OUT"; fi  # a failed arm leaves no output, so a rerun redoes it
  return "$rc"
}
export -f unit
echo "units=$(cat "${LISTS[@]}" | grep -cv '^#') parallel=$P sha=$SHA start=$(date -Is)"
cat "${LISTS[@]}" | grep -v '^#' | systemd-run --user --scope --quiet -p MemoryMax=28G -p MemorySwapMax=0 -- \
  xargs -P "$P" -L 1 bash -c 'unit "$@"' _
echo "end=$(date -Is)"
