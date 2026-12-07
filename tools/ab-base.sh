#!/usr/bin/env bash
# Builds this checkout with the model of another commit compiled in as the base plan, for
# `insystem bench --ab`.
#   tools/ab-base.sh REF ARCH      e.g. tools/ab-base.sh origin/main sm_90a
# Exports REF's models/gpt_oss to target/ab-base, builds its kernel package beside this
# checkout's, and builds the binary. Prints the bench arguments that select both packages.
set -euo pipefail
REF=$1 ARCH=$2
cd "$(dirname "$0")/.."
BASE=target/ab-base
rm -rf "$BASE" && mkdir -p "$BASE"
git archive "$REF" models/gpt_oss | tar -x -C "$BASE" --strip-components=2
tools/build-kernels.sh "$ARCH" "kernels/build/$ARCH"
tools/build-kernels.sh "$ARCH" "kernels/build/base-$ARCH" "$BASE/kernels"
INSYSTEM_AB_BASE="$PWD/$BASE" cargo build -q --release
echo "--kernels kernels/build/$ARCH --ab --base-kernels kernels/build/base-$ARCH"
