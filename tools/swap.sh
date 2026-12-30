#!/usr/bin/env bash
# Swaps the engine on one host: tools/swap.sh PORT PORT SERVE-ARGS... starts INSYSTEM_BIN on the port no
# engine is ready on, and when it is ready drains the other, which hands its sessions' KV over.
# A router lists both ports. Pids and logs are kept in the directory it is run from.
set -eu
A=$1 B=$2
shift 2
up() { curl -sf "http://127.0.0.1:$1/ready" >/dev/null; }
if up "$A"; then OLD=$A NEW=$B; else OLD=$B NEW=$A; fi
# The engine drained by the last swap may still hold the port.
while [ -f "engine-$NEW.pid" ] && kill -0 "$(cat "engine-$NEW.pid")" 2>/dev/null; do sleep 1; done
setsid "${INSYSTEM_BIN:-insystem}" serve --addr "127.0.0.1:$NEW" --kv-peer "http://127.0.0.1:$OLD" "$@" >"engine-$NEW.log" 2>&1 </dev/null &
echo $! >"engine-$NEW.pid"
until up "$NEW"; do
  kill -0 "$(cat "engine-$NEW.pid")" 2>/dev/null || { tail -5 "engine-$NEW.log"; exit 1; }
  sleep 1
done
[ -f "engine-$OLD.pid" ] && kill -TERM "$(cat "engine-$OLD.pid")" 2>/dev/null || true
