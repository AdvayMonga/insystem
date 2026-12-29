#!/usr/bin/env bash
# One-time setup of a GPU machine for insystem work. Idempotent.
#   tools/gpu-setup.sh [MODEL]     (default openai/gpt-oss-120b)
# Installs Rust, uv, separate venvs for the baselines (vLLM, SGLang) and the AgentX client
# (AIPerf), and downloads the model to ~/models.
set -euo pipefail
MODEL=${1:-openai/gpt-oss-120b}
SUDO=$([ "$(id -u)" = 0 ] && echo "" || echo sudo)

echo "== GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
nvcc --version 2>/dev/null | tail -1 || echo "nvcc not on PATH (looked in /usr/local/cuda/bin: $(ls /usr/local/cuda/bin/nvcc 2>/dev/null || echo none))"

echo "== system packages"
$SUDO apt-get update -qq >/dev/null
$SUDO apt-get install -y -qq build-essential pkg-config python3-dev git curl >/dev/null

echo "== Rust"
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
. "$HOME/.cargo/env"
cargo --version

echo "== uv"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

venv() {   # venv NAME PACKAGES...: one isolated environment per tool, so their pins never collide
  local d="$HOME/venvs/$1"; shift
  [ -x "$d/bin/python" ] || uv venv -q -p 3.12 "$d"
  uv pip install -q --python "$d/bin/python" "$@"
}
echo "== baselines and client"
venv vllm vllm
venv sglang "sglang[all]"
venv aiperf aiperf huggingface_hub "pyarrow<27"   # pyarrow 27 fails to load the AgentX traces
for v in vllm sglang aiperf; do echo "$v: $("$HOME/venvs/$v/bin/python" -c "import importlib.metadata as m; print(m.version('$v'))")"; done

echo "== model $MODEL"
"$HOME/venvs/aiperf/bin/python" - "$MODEL" <<'EOF'
import sys
from huggingface_hub import snapshot_download
p = snapshot_download(sys.argv[1], local_dir=f"{__import__('os').path.expanduser('~')}/models/{sys.argv[1].split('/')[-1]}")
print(p)
EOF
echo "done"
