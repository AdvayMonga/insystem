"""gpt-oss-20b on Modal, served by insystem. It is Modal's vLLM example with one change: the
image is insystem's instead of a pip-installed vLLM; the `vllm serve` command is the same.

    modal deploy deploy/modal/app.py
"""

import subprocess

import modal

MODEL = "openai/gpt-oss-20b"
PORT = 8000

# With vLLM: modal.Image.debian_slim().pip_install("vllm")
image = modal.Image.from_registry("ghcr.io/advaymonga/insystem:vllm", add_python="3.12").entrypoint([])

app = modal.App("insystem-gpt-oss-20b")
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],  # HF_TOKEN
    scaledown_window=15 * 60,
    timeout=10 * 60,
)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=10 * 60)
def serve():
    subprocess.Popen(["vllm", "serve", MODEL, "--host", "0.0.0.0", "--port", str(PORT), "--served-model-name", "gpt-oss-20b"])
