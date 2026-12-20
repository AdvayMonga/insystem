#!/usr/bin/env bash
# One phase on the VM, each with a fresh launch of serve.sh. Outputs in ~/gap/.
#   run.sh agentx ENGINE C                bench/agentx.sh on gpt-oss-20b at concurrency C (900 s)
#   run.sh regimes ENGINE REP             bench/serve_bench.py, the shapes below, one launch
#   run.sh cold ENGINE REP                launch with empty caches to the first correct answer
set -euo pipefail
ulimit -n "$(ulimit -Hn)"   # c=4096 needs more than the default 1,024 sockets, on both sides
HERE=$(cd "$(dirname "$0")" && pwd)
PHASE=$1 ENGINE=$2
B=~/insystem/bench
PY=~/venvs/aiperf/bin/python
up() { for _ in $(seq 900); do curl -sf localhost:8000/v1/models >/dev/null && return 0; kill -0 $SERVER || return 1; sleep 1; done; return 1; }
metrics() { curl -sf localhost:8000/metrics > "$OUT/metrics-$1.txt" || true; }
DIR=~/gap/$PHASE-$ENGINE-${3:-}; [ "$PHASE" = agentx ] && DIR=~/gap/agentx-$ENGINE-c$3
[ -f "$DIR.done" ] && { echo "$DIR already done"; exit 0; }   # a restarted chain skips it
rm -rf "$DIR"; [ "$PHASE" = agentx ] && rm -rf ~/results/agentx/"$ENGINE-c$3"*   # a phase cut short reruns whole
case $PHASE in
agentx)
  OUT=$DIR; mkdir -p "$OUT"
  SERVE="taskset -c 0-7 $HERE/serve.sh $ENGINE $OUT/steps.csv" MODEL=openai/gpt-oss-20b taskset -c 8-15 "$B/agentx.sh" "$ENGINE" "$3" 900
  cp -r ~/results/agentx/"$ENGINE-c$3" ~/results/agentx/"$ENGINE-c$3.log" "$OUT/"
  cp ~/results/agentx/"$ENGINE.server.log" "$OUT/server.log" ;;
regimes)
  OUT=$DIR; mkdir -p "$OUT"
  taskset -c 0-7 "$HERE/serve.sh" "$ENGINE" "$OUT/steps.csv" > "$OUT/server.log" 2>&1 &
  SERVER=$!; trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
  up || { tail -30 "$OUT/server.log"; exit 1; }
  sb() {   # sb NAME ARGS...: one serve_bench run, rows to NAME.jsonl, step-log lines around it
    local n=$1; shift
    [ -f "$OUT/steps.csv" ] && echo "$n $(wc -l < "$OUT/steps.csv")" >> "$OUT/steps-marks.txt"; metrics "$n-before"
    taskset -c 8-15 $PY "$B/serve_bench.py" --model openai/gpt-oss-20b --label "$ENGINE" --seed 0 --out "$OUT/$n.jsonl" "$@" > "$OUT/$n.log" 2>&1 || echo "$n failed"
    metrics "$n-after"
  }
  sb warmup --workload fixed --isl 1024 --osl 64 --concurrency 64 --prompts-per-conc 2
  sb single_stream --workload fixed --isl 1024 --osl 256 --concurrency 1 --prompts-per-conc 32
  sb saturated --workload fixed --isl 1024 --osl 1024 --concurrency 1 4 16 64 256 1024 --prompts-per-conc 4
  sb long_prompt_short_output --workload fixed --isl 8192 --osl 64 --concurrency 1 8 32 --prompts-per-conc 8
  sb short_prompt_long_output --workload fixed --isl 512 --osl 1024 --concurrency 64 256 --prompts-per-conc 4
  sb shared_prefix_multi_turn --workload agentic --prefix 2048 --turns 6 --turn-tokens 256 --osl 128 --concurrency 8 32 128
  sb offline --workload fixed --isl 1024 --osl 512 --concurrency 2048 --prompts-per-conc 1
  sb overload --workload fixed --isl 1024 --osl 256 --concurrency 4096 --prompts-per-conc 1
  [ -f "$OUT/steps.csv" ] && echo "end $(wc -l < "$OUT/steps.csv")" >> "$OUT/steps-marks.txt" ;;
cold)
  OUT=$DIR; mkdir -p "$OUT"
  rm -rf ~/.cache/vllm ~/.cache/torch ~/.triton ~/.cache/flashinfer ~/.nv/ComputeCache
  sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  t0=$(date +%s.%N)
  taskset -c 0-7 "$HERE/serve.sh" "$ENGINE" > "$OUT/server.log" 2>&1 &
  SERVER=$!; trap 'kill $SERVER 2>/dev/null; wait $SERVER 2>/dev/null || true' EXIT
  until curl -sf localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
    -d '{"model":"openai/gpt-oss-20b","messages":[{"role":"user","content":"What is 17 + 25? Reply with the number only."}],"max_tokens":256,"temperature":0}' \
    -o "$OUT/answer.json" 2>/dev/null && grep -q 42 "$OUT/answer.json"; do
    kill -0 $SERVER || { echo exited; exit 1; }; sleep 0.25; done
  echo "first_correct_token_s $(echo "$(date +%s.%N) - $t0" | bc)" | tee "$OUT/cold.txt" ;;
esac
touch "$DIR.done"; echo "$PHASE $ENGINE done"
