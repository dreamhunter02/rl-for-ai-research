#!/usr/bin/env bash
# Fast worker bootstrap for Nodes 1 & 2 (no retriever/torch needed in venv — only numpy + Docker vLLM + Dory-2.0!)
set -euo pipefail
mkdir -p ~/sigir_work/hf_cache ~/sigir_work/vllm_cache ~/sigir_work/logs
nvidia-smi --query-gpu=index,name,memory.total --format=csv
sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-venv
if [ ! -d ~/sigir_work/venv ]; then
  python3 -m venv ~/sigir_work/venv
fi
~/sigir_work/venv/bin/pip install --upgrade pip -q
~/sigir_work/venv/bin/pip install -q numpy

docker pull vllm/vllm-openai:nightly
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
echo "=== WORKER BOOTSTRAP READY ==="
