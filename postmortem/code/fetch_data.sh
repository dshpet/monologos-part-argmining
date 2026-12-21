#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Download the post-mortem's data into ./data (or $PART_PM_DATA): the organisers' official test answers and training
# file (michiel/argpart at commit 7bb3138), and the team's outputs (dshpet/monologos-part-data, folder postmortem/).
# The test inputs are copies of the answer files: the scripts read only id, binary_prompt and multi_label_prompt there.
# usage: ./fetch_data.sh            environment: REV (default a62eb7f7ed3a…, the release) the revision of dshpet/monologos-part-data
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd)
D=${PART_PM_DATA:-$H/data}
ORG=${ORG:-https://huggingface.co/datasets/michiel/argpart/resolve/7bb3138ec839c9cfda7b633b51415380a7994eb6/data}
OURS=${OURS:-https://huggingface.co/datasets/dshpet/monologos-part-data/resolve/${REV:-a62eb7f7ed3a4576c7c67434ff361974cb34f5db}/postmortem}
mkdir -p "$D/gold" "$D/test" "$D/train"
for k in 1 2 3; do
  curl -fsSL -o "$D/gold/part_test_set_${k}_1k.jsonl" "$ORG/part_test_set_${k}_1k.jsonl"
  cp "$D/gold/part_test_set_${k}_1k.jsonl" "$D/test/"
done
curl -fsSL -o "$D/train/train.jsonl" "$ORG/train.jsonl"
curl -fsSL -o "$D/SHA256SUMS" "$OURS/SHA256SUMS"
curl -fsSL -o "$D/leaderboard.json" "$OURS/leaderboard.json"
# SHA256SUMS lists every file of the layout unpacked; the team's files are stored as FILE.xz
awk '{print $2}' "$D/SHA256SUMS" | grep -E '^(runs|reruns|ablation)/' | while read -r f; do
  mkdir -p "$D/$(dirname "$f")"
  curl -fsSL "$OURS/$f.xz" | xz -dc > "$D/$f"
done
(cd "$D" && sha256sum -c --quiet SHA256SUMS) && echo "data ready in $D"
