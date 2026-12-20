#!/usr/bin/env bash
# AgentX (InferenceX's agentic benchmark, run by AIPerf) against one engine on this GPU machine.
#   bench/agentx.sh ENGINE "CONCURRENCIES" [DURATION_S]
#   ENGINE: vllm | sglang     e.g. bench/agentx.sh vllm "8 16 32" 900
# MODEL (openai/gpt-oss-120b) picks the model; SERVE, a command that serves it on PORT, replaces
# the engine's own launch (any ENGINE name then labels the outputs).
# Starts the engine on MODEL, runs one AgentX MVP measurement per concurrency (the
# scenario locks the replay rules; 900 s is its shortest allowed duration), writes each to
# ~/results/agentx/ENGINE-cN, and stops the engine. Set up the machine with tools/gpu-setup.sh.
set -euo pipefail
ENGINE=$1 CONCS=$2 DURATION=${3:-900}
MODEL=${MODEL:-openai/gpt-oss-120b}
MODEL_DIR=$HOME/models/${MODEL#*/}
PORT=8000
MAX_CTX=131072          # gpt-oss's native context; AIPerf drops traces that cannot fit
OUT=$HOME/results/agentx
mkdir -p "$OUT"

# Engines compile some kernels at startup with tools from their own environment (ninja).
export PATH="$HOME/venvs/$ENGINE/bin:$PATH"
case ${SERVE:+serve}$ENGINE in
  serve*) $SERVE > "$OUT/$ENGINE.server.log" 2>&1 & ;;
  vllm) "$HOME/venvs/vllm/bin/vllm" serve "$MODEL_DIR" --served-model-name "$MODEL" --port $PORT > "$OUT/$ENGINE.server.log" 2>&1 & ;;
  sglang) "$HOME/venvs/sglang/bin/python" -m sglang.launch_server --model-path "$MODEL_DIR" --served-model-name "$MODEL" --port $PORT > "$OUT/$ENGINE.server.log" 2>&1 & ;;
  *) echo "engine is vllm or sglang"; exit 1 ;;
esac
SERVER=$!
trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 900); do curl -sf "localhost:$PORT/v1/models" >/dev/null && break; sleep 2; done
curl -sf "localhost:$PORT/v1/models" >/dev/null || { echo "$ENGINE did not come up"; tail -30 "$OUT/$ENGINE.server.log"; exit 1; }

for C in $CONCS; do
  "$HOME/venvs/aiperf/bin/aiperf" profile \
    --scenario inferencex-agentx-mvp \
    --url "localhost:$PORT" --model "$MODEL" --tokenizer "$MODEL" \
    --endpoint-type chat --streaming --use-server-token-count \
    --public-dataset semianalysis_cc_traces_weka_062126 \
    --max-context-length $MAX_CTX \
    --concurrency "$C" --benchmark-duration "$DURATION" \
    --random-seed 20260707 --ui simple \
    --output-artifact-dir "$OUT/$ENGINE-c$C" > "$OUT/$ENGINE-c$C.log" 2>&1 || echo "$ENGINE c=$C failed (see $OUT/$ENGINE-c$C.log)"
done
