#!/usr/bin/env bash
# The CUDA executor's golden tests: `insystem check` against transformers' fp32 outputs, held to
# transformers' own bf16 drift, in every way a step can run; then disaggregated serving with two
# engines on this GPU, the decode engine reading the prefill engine's store in place.
#   tools/gpu-golden.sh [MODEL_DIR] [PYTHON]   (defaults ~/models/gpt-oss-20b, ~/venvs/vllm/bin/python)
# PYTHON needs torch and transformers; it writes the reference once, next to the model.
set -euo pipefail
MODEL=${1:-$HOME/models/gpt-oss-20b}
PY=${2:-$HOME/venvs/vllm/bin/python}
cd "$(dirname "$0")/.."
CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d .)
ARCH=sm_$CAP
case $CAP in 90|100) ARCH=${ARCH}a ;; esac
KERNELS=kernels/build/$ARCH
tools/build-kernels.sh "$ARCH" "$KERNELS"
cargo build -q --release
REF=$MODEL/insystem-reference.json
if [ ! -f "$REF" ]; then
  "$PY" tools/reference.py --model "$MODEL" --out "$REF.tmp" --device cuda
  "$PY" tools/precision_floor.py --model "$MODEL" --reference "$REF.tmp" --device cuda
  mv "$REF.tmp" "$REF"
fi
fail=0
run() {
  echo "== $*"
  target/release/insystem check --model "$MODEL" --reference "$REF" --device cuda --kernels "$KERNELS" --max-num-seqs 16 "$@" || fail=1
}
run --no-cuda-graphs --pipeline-depth 1      # eager, one step at a time
run --pipeline-depth 1                       # decode graphs
run --no-cuda-graphs                         # overlapped steps
run                                          # the defaults: graphs, overlap, KV from free memory
run --kv-cache-gb 2 --max-num-batched-tokens 64 --repeat 2       # small chunks, preemption, prefix hits
run --kv-store-gb 8 --kv-cache-gb 2 --repeat 2                   # prefix hits loaded from the store
run --num-speculative-tokens 4 --max-num-seqs 4                  # n-gram drafts: more sampled rows than sequences
echo "== disaggregated: prefill and decode engines sharing this GPU"
python3 tools/disagg_check.py --bin target/release/insystem --model "$MODEL" -- \
  --device cuda --kernels "$KERNELS" --gpu-memory-utilization 0.4 --kv-store-gb 4 --max-model-len 16384 || fail=1
exit $fail
