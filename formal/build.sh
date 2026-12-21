#!/usr/bin/env bash
# Builds and checks the formal PART solver. Run from formal/ with the Lean toolchain of lean-toolchain on PATH (elan).
# Outputs: part-full (native solver: JSON lines in, answers out), proof-checks.txt and v3-proof-checks.txt
# (axioms of every principal theorem: only propext, Classical.choice and Quot.sound are expected).
set -euo pipefail
cd "$(dirname "$0")"
export LEAN_PATH="$PWD"
lean -o PartCore.olean -c PartCore.c PartCore.lean
lean -DautoImplicit=false -DwarningAsError=true -o PartFull.olean -c PartFull.c PartFull.lean
leanc -O3 -o part-full PartCore.c PartFull.c
lean ProofChecks.lean > proof-checks.txt
lean --trust=0 -DwarningAsError=true -o PartV3Bridge.olean PartV3Bridge.lean > v3-proof-checks.txt
if grep -v -E '^(.*depends on axioms: \[(propext|Classical.choice|Quot.sound)(, (propext|Classical.choice|Quot.sound))*\])?$' proof-checks.txt v3-proof-checks.txt; then
  echo "unexpected axioms or output above" >&2; exit 1
fi
echo "formal: all checks passed"
