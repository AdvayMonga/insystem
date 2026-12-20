#!/usr/bin/env bash
# Per-op GPU time of insystem's mixed steps at a large batch (no speculation), run by all.sh.
OUT=~/gap/prof; mkdir -p $OUT
for seqs in 48 64 128; do
  ~/insystem/target/release/insystem bench --model ~/models/gpt-oss-20b --device cuda --kernels ~/kernels/sm_90a \
    --max-model-len 8192 --max-num-seqs $seqs --adapt-every-s 0 --profile --num-prompts $((seqs * 2)) --input-len 1024 --output-len 256 \
    --out $OUT/bench.jsonl > $OUT/mixed-seqs$seqs.txt 2>&1 || echo "seqs=$seqs failed"
done
echo prof2 done
