#!/usr/bin/env bash
# On the GPU machine: build a branch, run the equivalence check on gpt-oss-20b, then profile a
# short bench and summarize GPU time per kernel.
#   tools/gpu-perf.sh BRANCH TAG     writes ~/perf-TAG.log and ~/prof-TAG_cuda_gpu_kern_sum.csv
set -x
cd "$(dirname "$0")/.." && git fetch -q origin && git checkout -q "$1" && git reset -q --hard "origin/$1"
. "$HOME/.cargo/env"
tools/build-kernels.sh sm_90a "$HOME/kernels-sm90a"
cargo build --release -q
K="--device cuda --kernels $HOME/kernels-sm90a"
M=$HOME/models/gpt-oss-20b
./target/release/insystem check --model "$M" --reference "$HOME/ref_gpt_oss_20b.json" $K --kv-cache-gb 16 --max-model-len 2048 --max-num-batched-tokens 512 --max-num-seqs 2 --repeat 2
NSYS=/usr/local/cuda/bin/nsys
$NSYS profile -o "$HOME/prof-$2" --force-overwrite true -t cuda ./target/release/insystem bench --model "$M" $K --kv-cache-gb 16 --max-model-len 2048 --max-num-batched-tokens 1024 --max-num-seqs 8 --num-prompts 8 --input-len 512 --output-len 16
$NSYS stats -r cuda_gpu_kern_sum -f csv -o "$HOME/prof-$2" "$HOME/prof-$2.nsys-rep"
echo gpu-perf-finished
