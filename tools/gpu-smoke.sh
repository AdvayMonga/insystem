#!/usr/bin/env bash
# GPU smoke test of an image, run on a host with docker and one NVIDIA GPU: serves gpt-oss-20b
# through the vllm entrypoint and checks the API. CI has no GPU, so run it before a release.
#   tools/gpu-smoke.sh ghcr.io/advaymonga/insystem:0.1.5-vllm
# Given a URL instead, it checks a server already started with `--api-key smoke` (Modal's smoke).
#   tools/gpu-smoke.sh http://127.0.0.1:8000
set -euo pipefail
MODEL=${MODEL:-openai/gpt-oss-20b}
KEY=smoke
case $1 in
  http*)
    URL=$1
    fail() { echo "FAIL: $*" >&2; exit 1; }
    running() { true; }
    ;;
  *)
    URL=http://127.0.0.1:8000
    trap 'docker rm -f insystem-smoke >/dev/null 2>&1 || true' EXIT
    docker run -d --name insystem-smoke --gpus all --network host -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
      "$1" "$MODEL" --api-key "$KEY" --host 127.0.0.1 >/dev/null
    fail() { echo "FAIL: $*" >&2; docker logs --tail 30 insystem-smoke >&2; exit 1; }
    running() { docker ps -q -f name=insystem-smoke | grep -q .; }
    ;;
esac
for _ in $(seq 1 360); do
  curl -sf "$URL/ready" >/dev/null && break
  running || fail "the server exited before it was ready"
  sleep 5
done
curl -sf "$URL/ready" >/dev/null || fail "not ready after 30 minutes"

# POSTs a chat request with the given extra JSON fields; prints the status code, body in /tmp/smoke.json.
chat() {
  curl -s -o /tmp/smoke.json -w '%{http_code}' "$URL/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
    -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"What is 2+2? Answer with the number.\"}], \"max_tokens\": 512, $1}"
}
field() { python3 -c 'import json,sys; m=json.load(open("/tmp/smoke.json"))["choices"][0]["message"]; print(m.get(sys.argv[1]) or "")' "$1"; }

[ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/v1/models")" = 401 ] || fail "/v1/models answered without the key"
curl -sf "$URL/v1/models" -H "Authorization: Bearer $KEY" | grep -q "$MODEL" || fail "/v1/models does not list $MODEL"
[ "$(chat '"temperature": 0')" = 200 ] || fail "greedy chat: $(cat /tmp/smoke.json)"
field content | grep -q 4 || fail "greedy answer: $(cat /tmp/smoke.json)"
[ -n "$(field reasoning_content)" ] || fail "no reasoning_content"
[ "$(chat '"temperature": 0.8, "seed": 1')" = 200 ] || fail "sampled chat: $(cat /tmp/smoke.json)"
[ "$(chat '"temperature": 0.8, "top_p": 0.9, "top_k": 40, "seed": 1')" = 200 ] || fail "top_p chat: $(cat /tmp/smoke.json)"
[ -n "$(field content)" ] || fail "top_p answer is empty"
[ "$(chat '"temperature": 0, "logprobs": true, "top_logprobs": 3')" = 200 ] || fail "logprobs chat"
curl -sN "$URL/v1/chat/completions" -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d "{\"model\": \"$MODEL\", \"messages\": [{\"role\": \"user\", \"content\": \"Say hi.\"}], \"max_tokens\": 256, \"stream\": true}" | grep -q '\[DONE\]' || fail "stream did not finish"
for _ in $(seq 1 16); do chat '"temperature": 0.7' >/dev/null & done
wait
curl -sf "$URL/metrics" | grep -q '^vllm:generation_tokens_total' || fail "no vllm metrics"
curl -sf "$URL/ready" >/dev/null || fail "not ready after the requests"
echo "ok: $1"
