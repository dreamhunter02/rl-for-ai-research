"""NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 on cost-optimized Modal L40S (48GB VRAM, run 1 loop setting at a time)."""
import json
import subprocess
import modal

MODEL_NAME = "nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16"

dory2_image = (
    modal.Image.from_registry("vllm/vllm-openai:nightly", add_python="3.12")
    .apt_install("git")
    .run_commands(
        "VLLM_USE_PRECOMPILED=1 "
        "VLLM_PRECOMPILED_WHEEL_COMMIT=0b5a44fe08c86883a71223ec2920865ca5c1a227 "
        "pip install --no-deps --force-reinstall 'git+https://github.com/fladhak/vllm.git@dory2-rebase-20261103' "
        "|| VLLM_USE_PRECOMPILED=1 "
        "VLLM_PRECOMPILED_WHEEL_COMMIT=0b5a44fe08c86883a71223ec2920865ca5c1a227 "
        "pip install 'git+https://github.com/fladhak/vllm.git@dory2-rebase-20261103'"
    )
    .entrypoint([])
)

hf_cache_vol = modal.Volume.from_name("sigir-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("sigir-vllm-cache", create_if_missing=True)

app = modal.App("sigir-v3-dory2")


def _spawn_dory2(loops: int):
    overrides = json.dumps({
        "n_recurrent_loops": loops,
        "recurrent_kv_cache_mode": "last_loop",
    })
    cmd = [
        "vllm", "serve", MODEL_NAME,
        "--host", "0.0.0.0", "--port", "8000",
        "--served-model-name", f"dory2-k{loops}",
        "--dtype", "bfloat16",
        "--max-model-len", "32768",
        "--max-num-seqs", "16",
        "--gpu-memory-utilization", "0.88",
        "--hf-overrides", overrides,
        "--enable-prefix-caching",
        "--attention-config", '{"backend": "FLASH_ATTN"}',
        "--reasoning-parser", "nemotron_v3",
        "--tool-call-parser", "qwen3_coder",
        "--enable-auto-tool-choice",
    ]
    subprocess.Popen(cmd)


@app.function(
    image=dory2_image, gpu="L40S", scaledown_window=180, timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=900)
def serve_k1():
    _spawn_dory2(1)


@app.function(
    image=dory2_image, gpu="L40S", scaledown_window=180, timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=900)
def serve_k2():
    _spawn_dory2(2)


@app.function(
    image=dory2_image, gpu="L40S", scaledown_window=180, timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_cache_vol, "/root/.cache/vllm": vllm_cache_vol},
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=8000, startup_timeout=900)
def serve_k4():
    _spawn_dory2(4)
