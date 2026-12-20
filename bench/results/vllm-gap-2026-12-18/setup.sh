#!/usr/bin/env bash
# VM setup for the vLLM gap runs: Rust, insystem + sm_90a kernels, vLLM 0.35.0, AIPerf, Whetstone's client, gpt-oss-20b.
set -euo pipefail
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
sudo apt-get update -qq >/dev/null && sudo apt-get install -y -qq build-essential pkg-config python3-dev git curl rsync >/dev/null
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
. "$HOME/.cargo/env"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:/usr/local/cuda/bin:$PATH"
venv() { local d="$HOME/venvs/$1"; shift; [ -x "$d/bin/python" ] || uv venv -q -p 3.12 "$d"; uv pip install -q --python "$d/bin/python" "$@"; }
venv vllm vllm==0.35.0 &
venv aiperf aiperf huggingface_hub hf_transfer &
venv ws transformers huggingface_hub &
wait
HF_HUB_ENABLE_HF_TRANSFER=1 ~/venvs/aiperf/bin/hf download openai/gpt-oss-20b --local-dir ~/models/gpt-oss-20b \
  --exclude 'original/*' --exclude 'metal/*' >/dev/null &
(cd ~/insystem && cargo build --release -q -p insystem-server && tools/build-kernels.sh sm_90a ~/kernels/sm_90a) &
wait
for v in vllm aiperf; do echo "$v $(~/venvs/$v/bin/python -c "import importlib.metadata as m; print(m.version('$v'))")"; done
echo setup done
