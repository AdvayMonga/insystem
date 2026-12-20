#!/usr/bin/env bash
# Serving comparison on CPU: insystem, insystem with n-gram speculation and llama.cpp, each alone on this
# machine, through bench/run.py with the CPU-scaled grid (bench/grid-cpu.json). Rows land in OUT_DIR/results.jsonl.
#   bench/compare.sh MODEL_DIR GGUF OUT_DIR [quick|full]
set -euo pipefail
MODEL=$1 GGUF=$2 OUT=$3 TIER=${4:-full}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
LLAMA=${LLAMA:?set LLAMA to the llama-server binary}
INSYSTEM="$(printf %q "$ROOT/target/release/insystem") serve --model $(printf %q "$MODEL") --addr 127.0.0.1:8000 --vllm-metrics --max-num-seqs 32 --max-num-batched-tokens 512 --kv-cache-gb 3 --max-model-len 4096"

run() {   # run LABEL SERVE_CMD
  ${PY:-python3} "$ROOT/bench/run.py" "$1" --serve "$2" --suite shapes --tier "$TIER" \
    --grid "$ROOT/bench/grid-cpu.json" --model model --no-pin --out "$OUT"
}
run insystem "$INSYSTEM"
run insystem+ngram-spec "$INSYSTEM --num-speculative-tokens 2"
run llama.cpp "$(printf %q "$LLAMA") -m $(printf %q "$GGUF") --host 127.0.0.1 --port 8000 -c 65536 -np 32 -t 4 -b 512 -ub 512 -fa on --cache-prompt --metrics"
