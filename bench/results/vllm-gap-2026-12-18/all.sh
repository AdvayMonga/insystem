#!/usr/bin/env bash
# Every phase in priority order, unattended; a rerun skips finished phases:
#   setsid nohup bash all.sh > ~/gap/all.log 2>&1 < /dev/null &
H=$(cd "$(dirname "$0")" && pwd); mkdir -p ~/gap
for c in 8 16 32 64; do "$H/run.sh" agentx insystem $c; "$H/run.sh" agentx vllm $c; done
"$H/run.sh" regimes insystem 0; "$H/run.sh" regimes vllm 0
# One flag at a time, to name causes: no n-gram speculation (random-token prompts make it accept far more than
# real text), then that with vLLM's 8,192-token step budget instead of 512.
INSYSTEM_EXTRA="--adapt-every-s 0" "$H/run.sh" regimes insystem nospec
INSYSTEM_EXTRA="--adapt-every-s 0 --max-num-batched-tokens 8192" "$H/run.sh" regimes insystem nospec8k
# Reps 0 and the two above ran with serve_bench's old 100-connection cap: above c=100 they measure ~100 in flight.
"$H/run.sh" regimes vllm 1; "$H/run.sh" regimes insystem 1
INSYSTEM_EXTRA="--adapt-every-s 0" "$H/run.sh" regimes insystem nospec1
[ -f ~/gap/prof.done ] || { bash "$H/prof.sh" && bash "$H/prof2.sh" && touch ~/gap/prof.done; }
"$H/run.sh" regimes vllm 2; "$H/run.sh" regimes insystem 2
for r in 0 1; do "$H/run.sh" cold insystem $r; "$H/run.sh" cold vllm $r; done
echo all done
