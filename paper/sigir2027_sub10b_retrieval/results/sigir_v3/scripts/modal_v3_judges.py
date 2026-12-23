"""Dual-family LLM Judges on Modal (sigir-v3-judges):
  - Primary judge: Qwen/Qwen2.5-32B-Instruct (H100)
  - Independent cross-family audit judge: mistralai/Mistral-Small-24B-Instruct-2501 (L40S)
"""
import subprocess
import modal

vllm_image = (
    modal.Image.from_registry("vllm/vllm-openai:nightly", add_python="3.12")
    .entrypoint([])
)
hf_cache_vol = modal.Volume.from_name("sigir-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("sigir-vllm-cache", create_if_missing=True)

app = modal.App("sigir-v3-judges")


@app.function(
    image=vllm_image, gpu="H100", scaledown_window=300, timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=600)
def serve_qwen32b():
    subprocess.Popen([
        "vllm", "serve", "Qwen/Qwen2.5-32B-Instruct",
        "--host", "0.0.0.0", "--port", "8000",
        "--served-model-name", "Qwen/Qwen2.5-32B-Instruct",
        "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
    ])


@app.function(
    image=vllm_image, gpu="L40S", scaledown_window=300, timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
)
@modal.concurrent(max_inputs=32)
@modal.web_server(port=8000, startup_timeout=600)
def serve_mistral24b():
    subprocess.Popen([
        "vllm", "serve", "mistralai/Mistral-Small-24B-Instruct-2501",
        "--host", "0.0.0.0", "--port", "8000",
        "--served-model-name", "mistralai/Mistral-Small-24B-Instruct-2501",
        "--max-model-len", "16384", "--gpu-memory-utilization", "0.90",
        "--enable-prefix-caching",
    ])
