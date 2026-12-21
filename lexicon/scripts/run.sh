#!/usr/bin/env bash
# Copyright 2026 Dmytro Shpetnyi
# SPDX-License-Identifier: Apache-2.0
#
# The lexicon stages in the order and with the settings that built the released data. Every model call goes to a
# local Ollama (OLLAMA_HOST, default http://127.0.0.1:11434) unless SERVER is set to an OpenAI-compatible server.
# Such a server holds one model, so under SERVER a call that names a second model family stops with an error;
# the stages that use several families (prep, expand, judge) need Ollama or one run per family.
# Each stage resumes from the call cache (<DIR>/llm-cache), so the script can be rerun after a stop.
#
#   DIR=lexicon-run SOURCES=sources.json bash scripts/run.sh            # all stages
#   STAGES="harvest screen" bash scripts/run.sh                         # some stages
#
# The hosted writers (ling-3.1-flash, minimax-m3.1-flash) need a hosted OpenAI-compatible endpoint and its key; see the README.
set -euo pipefail

DIR=${DIR:-lexicon-run}
SOURCES=${SOURCES:-sources.json}
STAGES=${STAGES:-"harvest screen expand judge export"}
WORKERS=${WORKERS:-4}
LOCAL_WRITERS=gemma4:26b,mistral-small3.2:24b,glm-4.7-flash,phi4:14b,gpt-oss:20b
JUDGES=gemma4:26b,mistral-small3.2:24b,qwen3.6:35b-a3b

lex() {
  local args=(--dir "$DIR" --sources "$SOURCES" --workers "$WORKERS")
  if [[ -n ${SERVER:-} ]]; then args+=(--server "$SERVER"); fi
  python -m part_lexicon "$1" "${args[@]}" "${@:2}"
}

for stage in $STAGES; do
  case $stage in
    harvest)
      # Candidate ids follow the order of these calls; the released ids came from exactly this order.
      lex harvest --only wordnet,moby,wiktionary,framenet,collins,idioms,ode,spears,holder,oawt,cobuild,lawdict,prose,transcripts
      lex extend --only cldr,proverbs
      ;;
    screen)
      lex screen --which v1 --model gemma4:26b                 # every candidate so far (screened.jsonl)
      # verbnet is left out here: it was added later and run as a separate supplement (README)
      lex extend --only wikt-ext,wn-comp,ppdb,conceptnet,hurtlex,empath,mfd2,slang,idioms2,verbs,court2,lexvar,cap
      lex prep --models gemma4:26b,mistral-small3.2:24b,glm-4.7-flash,phi4:14b,gpt-oss:20b,qwen3.6:35b-a3b \
        --brain gemma4:26b,mistral-small3.2:24b,glm-4.7-flash,phi4:14b,gpt-oss:20b   # bench + brainstorm lists
      lex extend --only brainstorm
      lex screen --which strict --model gemma4:26b             # screened2.jsonl
      lex screen --which second --model mistral-small3.2:24b --limit 14000   # second.mistral-small3.2_24b.jsonl
      ;;
    expand)
      # Each usable sense goes to one family of --models (round robin, stable by id); one family per run.
      for m in ${LOCAL_WRITERS//,/ }; do
        lex expand --models "$LOCAL_WRITERS" --only-model "$m" --limit 10000
      done
      # The hosted writers split the first 4,000 usable senses between them (hosted endpoint; README, "Transports"):
      #   export PART_LEXICON_API_KEY=<key of the hosted endpoint>
      #   OR='"temperature": 0, "usage": {"include": true}, "provider": {"data_collection": "deny",
      #       "quantizations": ["bf16", "fp16", "fp8"], "require_parameters": true}'
      #   SERVER= lex expand --models minimax-m3.1-flash,ling-3.1-flash --only-model minimax-m3.1-flash --limit 4000 \
      #     --server "$HOSTED_URL" --server-model minimax/minimax-m3.1-flash --extra-body "{$OR}"
      #   SERVER= lex expand --models minimax-m3.1-flash,ling-3.1-flash --only-model ling-3.1-flash --limit 4000 \
      #     --server "$HOSTED_URL" --server-model inclusionai/ling-3.1-flash \
      #     --extra-body "{$OR, \"reasoning\": {\"enabled\": false}}"
      # then both again with --repair, for senses that got no valid sentence.
      ;;
    judge)
      lex judge --models "$JUDGES" --jbatch 10
      ;;
    export)
      lex export --keep 0.6 --min-votes 2
      lex stats
      ;;
    *)
      echo "unknown stage: $stage" >&2
      exit 2
      ;;
  esac
done
