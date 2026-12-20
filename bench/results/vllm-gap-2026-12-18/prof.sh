#!/usr/bin/env bash
# Per-op GPU time of insystem steps by context length (`insystem bench --profile`), run by all.sh.
OUT=~/gap/prof; mkdir -p $OUT
for n in 1 8; do for len in 1024 16384 65536 100000; do
  ~/insystem/target/release/insystem bench --model ~/models/gpt-oss-20b --device cuda --kernels ~/kernels/sm_90a \
    --max-model-len 131072 --max-num-seqs 64 --profile --num-prompts $n --input-len $len --output-len 128 \
    --out $OUT/bench.jsonl > $OUT/n$n-len$len.txt 2>&1 || echo "n=$n len=$len failed"
done; done
echo prof done
