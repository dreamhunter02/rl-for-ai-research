#!/usr/bin/env bash
# Runs ON sigir-v3-h100 (x86_64, 2x H100 96GB)
# Sets up Docker vLLM images (standard nightly + Dory-2.0 precompiled wheel) and Python retriever venv.
set -euo pipefail
mkdir -p ~/sigir_work/hf_cache ~/sigir_work/vllm_cache ~/sigir_work/logs

echo "=== 1. Check GPU & Docker ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv
docker --version

echo "=== 2. Pull vllm/vllm-openai:nightly ==="
docker pull vllm/vllm-openai:nightly

echo "=== 3. Build Dory-2.0 Docker image (vllm-dory2:local) ==="
if ! docker image inspect vllm-dory2:local >/dev/null 2>&1; then
  cat > /tmp/Dockerfile.dory2 << 'EOF'
FROM vllm/vllm-openai:nightly
RUN apt-get update && apt-get install -y git && rm -rf /var/lib/apt/lists/*
RUN VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_COMMIT=0b5a44fe08c86883a71223ec2920865ca5c1a227 \
    pip install --no-deps --force-reinstall "git+https://github.com/fladhak/vllm.git@dory2-rebase-20261103" \
 || VLLM_USE_PRECOMPILED=1 \
    VLLM_PRECOMPILED_WHEEL_COMMIT=0b5a44fe08c86883a71223ec2920865ca5c1a227 \
    pip install "git+https://github.com/fladhak/vllm.git@dory2-rebase-20261103"
EOF
  docker build -t vllm-dory2:local -f /tmp/Dockerfile.dory2 /tmp
fi

echo "=== 4. Setup Python venv for local retriever & eval_v3 ==="
if [ ! -d ~/sigir_work/venv ]; then
  python3 -m venv ~/sigir_work/venv
fi
source ~/sigir_work/venv/bin/activate
pip install --upgrade pip -q
pip install -q "torch" "numpy" "fastapi" "uvicorn" "transformers>=4.51.0" "sentence-transformers>=4.0.0" "FlagEmbedding>=1.3.3" "peft"

echo "=== BREV BOOTSTRAP COMPLETE ==="
