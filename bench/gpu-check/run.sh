#!/usr/bin/env bash
# The engine check on a GPU, run from the engine tree: bench/gpu-check/run.sh A|C1|C2|D. Results in bench/gpu-check/out.
#   A   the engine before the fixes (bench/gpu-check/old, a `git archive` of that commit) against this one,
#       on a cache too small for the batch traffic with three steps in flight, with and without room kept for answers
#   C1, C2  every seed setup scored by the simulator and measured on the engine, on chat and batch traffic
#   D   the engine's own decode sizes against one every 4 rows, on chat and batch traffic with 24 in flight
# DEVICE=cpu MODEL=DIR BLOCK=N runs it without a GPU on a small model.
set -u
export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
ROOT=$(pwd)
HERE=$ROOT/bench/gpu-check
MODEL=${MODEL:-$HOME/models/gpt-oss-20b}
DEVICE=${DEVICE:-cuda}
URL=http://127.0.0.1:8000
cargo build -q --release --locked --bin insystem || exit 1
NEW=$ROOT/target/release/insystem
OLD=$HOME/old-target/release/insystem
if [ "$1" = A ]; then
  (cd "$HERE/old" && CARGO_TARGET_DIR="$HOME/old-target" cargo build -q --release --locked --bin insystem) || exit 1
fi
DEV=(--device "$DEVICE")
if [ "$DEVICE" = cuda ]; then
  CAP=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '. ')
  ARCH=sm_$CAP
  case $CAP in 90|100) ARCH=${ARCH}a ;; esac
  [ -d "kernels/build/$ARCH" ] || tools/build-kernels.sh "$ARCH" "kernels/build/$ARCH" >/dev/null || exit 1
  DEV+=(--kernels "$ROOT/kernels/build/$ARCH")
fi
mkdir -p "$HERE/out" && cd "$HERE/out"
python3 ../gen.py "${BLOCK:-64}" || exit 1
SEEDS=()
for f in seed-*.json; do SEEDS+=(--seed "$f"); done

serve() { # BIN NAME ARGS...
  local bin=$1 name=$2
  shift 2
  "$bin" serve --model "$MODEL" "${DEV[@]}" --addr 127.0.0.1:8000 --record --max-num-seqs 64 "$@" >"serve-$name.txt" 2>&1 &
  PID=$!
  for _ in $(seq 1 360); do
    curl -sf "$URL/ready" >/dev/null && return 0
    kill -0 $PID 2>/dev/null || { echo "serve $name exited"; tail -5 "serve-$name.txt"; return 1; }
    sleep 5
  done
  return 1
}
stop() { kill $PID 2>/dev/null; wait $PID 2>/dev/null; sleep 3; }

search() { # BIN NAME TRACE SEEDS...
  local bin=$1 name=$2 trace=$3
  shift 3
  rm -rf "lib-$name"
  timeout 1500 "$bin" search --agents 0 --rounds 0 --traces "$trace" --concurrency "${CONC:-32}" --target target.toml --library "lib-$name" --gate "$URL" --gate-top 8 "$@" >"out-$name.json" 2>"out-$name.err"
  local rc=$?
  echo "DONE $name rc=$rc $(date +%T)"
  [ $rc = 0 ] || { tail -3 "out-$name.err"; FAILED=1; }
}

FAILED=0
echo "START $1 $(date +%T)"
case $1 in
  A)
    for which in old new; do
      bin=$NEW
      [ $which = old ] && bin=$OLD
      if serve "$bin" "A-$which" --kv-cache-gb "${CACHE_GB:-2}" --pipeline-depth 3; then
        search "$bin" "A-$which" batch.jsonl --seed seed-no-reserve.json
        curl -s "$URL/metrics" | grep -i -E "preempt|stall" >"metrics-A-$which.txt"
        stop
      else
        FAILED=1
      fi
    done
    ;;
  C1 | C2)
    if serve "$NEW" "$1"; then
      for w in chat batch; do
        search "$NEW" "$1-$w" "$w.jsonl" "${SEEDS[@]}"
      done
      stop
    else
      FAILED=1
    fi
    ;;
  D)
    CONC=24
    for which in own fine; do
      SIZES=()
      [ $which = fine ] && SIZES=(--decode-sizes "$(seq -s, 4 4 64 | sed 's/^/1,2,/')")
      if serve "$NEW" "D-$which" "${SIZES[@]}"; then
        for w in chat batch; do
          search "$NEW" "D-$which-$w" "$w.jsonl"
        done
        stop
      else
        FAILED=1
      fi
    done
    ;;
  *) echo "usage: run.sh A|C1|C2|D"; exit 2 ;;
esac
echo "ALL-DONE $1 $(date +%T)"
exit $FAILED
