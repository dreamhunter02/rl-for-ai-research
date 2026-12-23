"""Qwen3.5-4B on a SINGLE cost-optimized Modal L40S (48GB VRAM, 128K context)."""
import subprocess
import modal

MODEL_NAME = "Qwen/Qwen3.5-4B"
vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:nightly", add_python="3.12")
    .entrypoint([])
)
hf_cache_vol = modal.Volume.from_name("sigir-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("sigir-vllm-cache", create_if_missing=True)

app = modal.App("sigir-v3-qwen35")


@app.function(
    image=vllm_image, gpu="L40S", scaledown_window=180, timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
)
@modal.concurrent(max_inputs=24)
@modal.web_server(port=8000, startup_timeout=600)
def serve_main():
    subprocess.Popen([
        "vllm", "serve", MODEL_NAME,
        "--host", "0.0.0.0", "--port", "8000",
        "--served-model-name", MODEL_NAME,
        "--max-model-len", "131072",
        "--max-num-seqs", "24",
        "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
    ])
