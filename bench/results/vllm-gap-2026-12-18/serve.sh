#!/usr/bin/env bash
# Serves gpt-oss-20b on 127.0.0.1:8000 with one engine, in the foreground.  serve.sh insystem|vllm [STEP_LOG]
# Shared: 131,072-token context (AgentX needs it), 1,024 sequences (Whetstone's common max_seqs), 0.90 of HBM,
# prefix caching on; insystem queues up to 8,192 more (vLLM queues without a bound; offline sends ~3.3K at once). vLLM: its Hopper gpt-oss recipe (GPT-OSS_Hopper.yaml) less no-enable-prefix-caching,
# which the recipe keeps for synthetic benchmarks only. insystem: its defaults otherwise.
set -euo pipefail
M=$HOME/models/gpt-oss-20b
case $1 in
  insystem) exec ~/insystem/target/release/insystem serve --model "$M" --device cuda --kernels ~/kernels/sm_90a \
    --addr 127.0.0.1:8000 --served-model-name openai/gpt-oss-20b --vllm-metrics --max-model-len 131072 --max-num-seqs 1024 --max-queued-requests 8192 --gpu-memory-utilization 0.90 \
    ${2:+--step-log "$2"} ${INSYSTEM_EXTRA:-} ;;
  vllm) export PATH="$HOME/venvs/vllm/bin:$PATH"; exec vllm serve "$M" --served-model-name openai/gpt-oss-20b \
    --host 127.0.0.1 --port 8000 --max-model-len 131072 --max-num-seqs 1024 --gpu-memory-utilization 0.90 \
    --max-cudagraph-capture-size 2048 --max-num-batched-tokens 8192 --stream-interval 20 --enable-prompt-tokens-details ${VLLM_EXTRA:-} ;;
esac
