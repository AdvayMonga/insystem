# Running insystem in place of vLLM

One image, `ghcr.io/advaymonga/insystem:<version>-vllm` (pin a version; `:vllm` moves), takes a
serve command in either form. It needs one NVIDIA GPU and a gpt-oss-style model.

## Your existing vLLM command

Change the image, keep the command. The image's entrypoint is `vllm serve`, as in `vllm/vllm-openai`:

```bash
docker run --gpus all -p 8000:8000 -e HF_TOKEN \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  ghcr.io/advaymonga/insystem:0.1.5-vllm \
  openai/gpt-oss-20b --max-num-seqs 64 --api-key "$KEY"
```

vLLM flags insystem has are mapped; ones it cannot honor (quantization other than MXFP4, more
than one LoRA adapter) stop it with a message; the rest are ignored, each named in one warning at
startup. This form does not take insystem's own flags.

## A tuned insystem command

A command that starts with `insystem serve` uses insystem's own flags. Override the entrypoint and
listen on all interfaces (the native default is `127.0.0.1:8000`):

```bash
docker run --gpus all -p 8000:8000 -e HF_TOKEN -e INSYSTEM_API_KEY="$KEY" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --entrypoint insystem ghcr.io/advaymonga/insystem:0.1.5-vllm \
  serve --model openai/gpt-oss-20b --addr 0.0.0.0:8000 --vllm-metrics \
  --max-num-seqs 128 --max-num-batched-tokens 2048
```

- `--vllm-metrics` repeats `/metrics` under vLLM's names, for dashboards and autoscalers built on them.
- `--served-model-name NAME` answers under the name your clients already send.
- `--config FILE.toml` holds the flags as keys (`max-num-seqs = 128`) instead of the command line.
- `--chat-template FILE`, `--tokenizer DIR_OR_ID` and `--ssl-keyfile`/`--ssl-certfile` (HTTPS) work in both forms.
- A dense (BF16 or FP16) gpt-oss checkpoint, such as a merged fine-tune, has its experts packed
  to MXFP4 as it loads; this rounds them, so outputs differ slightly from the dense model's.
- `--lora ADAPTER` (a PEFT directory or Hugging Face id; `--lora-modules NAME=PATH` in the vLLM form)
  merges one LoRA adapter into the weights at load, so every request gets it. Adapters on the
  MXFP4 expert weights are refused.
- An unknown flag stops the server at startup.

## Checking it

```bash
curl -f localhost:8000/ready
curl localhost:8000/v1/chat/completions -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model": "openai/gpt-oss-20b", "messages": [{"role": "user", "content": "Say hi."}]}'
```

`/health`, `/ready` and `/metrics` need no key. The first start downloads the model to the mounted
cache; later starts load from it.

## Differences from vLLM to know

- The answer is in `message.content` and reasoning in `message.reasoning_content`.
- Sampling defaults are OpenAI's (temperature 1), not the model's `generation_config.json`.

## Platforms

- Modal: `modal/app.py`, built from the checkout's Dockerfile. Put the command in the `subprocess.Popen`
  list; `GPU=B200` picks another GPU (default H100). `modal run deploy/modal/app.py::check` runs
  `tools/gpu_check.py` (startup timing, disk tier, drain handoff) on an H200.
- Baseten: `baseten/config.yaml`. Put the command in `start_command`.
- Kubernetes: `helm/insystem`.

## Autoscaling on Kubernetes

The chart can scale engines with [KEDA](https://keda.sh) (install it separately), off by default:

```bash
helm install my deploy/helm/insystem --set model.pvc=models \
  --set autoscaling.enabled=true \
  --set autoscaling.prometheus.serverAddress=http://prometheus-server.monitoring.svc:80
```

- It scales on `insystem_requests_in_flight` (running or queued) summed over the engines,
  aiming for `autoscaling.targetInFlightPerEngine` per engine (keep it below `max-num-seqs`),
  between `minReplicas` and `maxReplicas`.
- Prometheus must scrape the engines: their pods carry `prometheus.io/*` annotations; Prometheus
  Operator ignores those and needs a PodMonitor. If the series lack `namespace` and `pod`
  labels, set `autoscaling.prometheus.query`.
- Turning autoscaling on for a running release drops the engines to 1 (Helm removes the
  StatefulSet's `replicas`) until KEDA scales them back up.
- The router finds engines from the headless service's DNS, so it follows the replica count;
  the chart refuses autoscaling with `router.enabled=false`.
- A removed engine drains first (D43): it answers `/ready` with 503, leaves the service, and
  finishes what it holds within `engine.terminationGracePeriodSeconds` (120). Requests longer
  than that are cut: raise it, or cap requests with `engine.config.request-timeout-s`.
