# Running insystem in place of vLLM

One image, `ghcr.io/advaymonga/insystem:<version>-vllm` (pin a version; `:vllm` moves), takes a
serve command in either form. It needs one NVIDIA GPU and a gpt-oss-style model.

## Your existing vLLM command

Change the image, keep the command. The image's entrypoint is `vllm serve`, as in `vllm/vllm-openai`:

```bash
docker run --gpus all -p 8000:8000 -e HF_TOKEN \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  ghcr.io/advaymonga/insystem:0.1.1-vllm \
  openai/gpt-oss-20b --max-num-seqs 64 --api-key "$KEY"
```

vLLM flags insystem has are mapped; ones it cannot honor (LoRA, quantization, TLS, another chat
template or tokenizer) stop it with a message; the rest are ignored, each named in one warning at
startup. This form does not take insystem's own flags.

## A tuned insystem command

A command that starts with `insystem serve` uses insystem's own flags. Override the entrypoint and
listen on all interfaces (the native default is `127.0.0.1:8000`):

```bash
docker run --gpus all -p 8000:8000 -e HF_TOKEN -e INSYSTEM_API_KEY="$KEY" \
  -v ~/.cache/huggingface:/root/.cache/huggingface \
  --entrypoint insystem ghcr.io/advaymonga/insystem:0.1.1-vllm \
  serve --model openai/gpt-oss-20b --addr 0.0.0.0:8000 --vllm-metrics \
  --max-num-seqs 128 --max-num-batched-tokens 2048
```

- `--vllm-metrics` repeats `/metrics` under vLLM's names, for dashboards and autoscalers built on them.
- `--served-model-name NAME` answers under the name your clients already send.
- `--config FILE.toml` holds the flags as keys (`max-num-seqs = 128`) instead of the command line.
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
- `top_p` and `top_k` with a temperature above 0 are answered 400 on the GPU; temperature sampling
  and greedy work.
- Sampling defaults are OpenAI's (temperature 1), not the model's `generation_config.json`.

## Platforms

- Modal: `modal/app.py`. Put the command in the `subprocess.Popen` list.
- Baseten: `baseten/config.yaml`. Put the command in `start_command`.
- Kubernetes: `helm/insystem`.
