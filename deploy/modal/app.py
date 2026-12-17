"""insystem on Modal, built from this checkout's Dockerfile.

    modal serve deploy/modal/app.py              a temporary endpoint, until Ctrl-C
    modal deploy deploy/modal/app.py             a lasting endpoint, scaled to zero when idle
    modal run deploy/modal/app.py::check         tools/gpu_check.py on one H200

GPU (default H100) picks the GPU, e.g. GPU=B200 modal deploy deploy/modal/app.py. The kernels
need sm_90 or newer.
"""

import os
import pathlib
import subprocess

import modal

MODEL = "openai/gpt-oss-20b"
PORT = 8000
GPU = os.environ.get("GPU", "H100")
# In the container this file is /root/app.py and the image is already built.
REPO = pathlib.Path(__file__).parents[2] if modal.is_local() else pathlib.Path("/")

# The Dockerfile's last stage, the vllm image: `vllm serve` entrypoint, cache at /root/.cache/huggingface.
image = (
    modal.Image.from_dockerfile(REPO / "Dockerfile", context_dir=REPO, add_python="3.12")
    .entrypoint([])
    .add_local_file(REPO / "tools/gpu_check.py", "/opt/insystem/gpu_check.py")
)

app = modal.App("insystem")
hf_cache = modal.Volume.from_name("huggingface-cache", create_if_missing=True)
common = dict(
    image=image,
    volumes={"/root/.cache/huggingface": hf_cache},
    secrets=[modal.Secret.from_name("huggingface-secret")],  # HF_TOKEN
)


@app.function(**common, gpu=GPU, scaledown_window=15 * 60, timeout=10 * 60)
@modal.concurrent(max_inputs=64)
@modal.web_server(port=PORT, startup_timeout=10 * 60)
def serve():
    subprocess.Popen(["vllm", "serve", MODEL, "--host", "0.0.0.0", "--port", str(PORT), "--served-model-name", "gpt-oss-20b"])


# Two engines share the GPU in the handoff check; each takes 38 GiB before its KV cache.
@app.function(**common, gpu="H200", timeout=60 * 60)
def check():
    subprocess.run(["python", "/opt/insystem/gpu_check.py", "--bin", "insystem", "--model", MODEL], check=True)
