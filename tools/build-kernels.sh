#!/usr/bin/env bash
# Builds the kernel package for one GPU architecture from a model's kernels/*.cu.
#   tools/build-kernels.sh ARCH OUT_DIR [SRC_DIR]     e.g. tools/build-kernels.sh sm_90a kernels/build/sm_90a
# SRC_DIR defaults to models/gpt_oss/kernels.
# Every `extern "C" __global__` function becomes a manifest entry named by its symbol.
set -euo pipefail
ARCH=$1 OUT=$2
NVCC=${NVCC:-$(command -v nvcc || echo /usr/local/cuda/bin/nvcc)}
SRC=$(cd "${3:-$(dirname "$0")/../models/gpt_oss/kernels}" && pwd)
mkdir -p "$OUT"
entries=()
for cu in "$SRC"/*.cu; do
  base=$(basename "$cu" .cu)
  "$NVCC" -cubin -arch="$ARCH" -O3 -std=c++17 -I"$SRC" -o "$OUT/$base.cubin" "$cu"
  for k in $(grep -oE 'extern "C" __global__ void [A-Za-z0-9_]+' "$cu" | awk '{print $NF}'); do
    entries+=("{\"name\": \"$k\", \"file\": \"$base.cubin\"}")
  done
done
printf '{"arch": "%s", "kernels": [%s]}\n' "$ARCH" "$(IFS=,; echo "${entries[*]}")" > "$OUT/manifest.json"
echo "built ${#entries[@]} kernels for $ARCH into $OUT"
