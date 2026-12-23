#!/usr/bin/env bash
# Node 2 (sigir-v3-h100-max-2): Runs Dory-2.0 K=4 (+ seeds) on GPU 0 || Stage 3 (LFM2.5 -> Dory-1.0) on GPU 1!
set -euo pipefail
WORK="$HOME/sigir_work"
V3="$WORK/sigir_v3"
RUNS="$V3/runs"
LOGS="$WORK/logs"
PY="$WORK/venv/bin/python3"
EV="$V3/eval_v3.py"
mkdir -p "$RUNS" "$LOGS"

wait_http() {
  local url=$1 name=$2
  for i in $(seq 1 240); do
    if curl -sf "$url" >/dev/null 2>&1; then echo "[wait] $name READY (${i}x3s)"; return 0; fi
    sleep 3
  done
  docker logs --tail 40 "$name" 2>/dev/null || true
  return 1
}

start_vllm() {
  local cname=$1 gpu=$2 port=$3 img=$4; shift 4
  docker rm -f "$cname" >/dev/null 2>&1 || true
  docker run -d --name "$cname" --gpus "device=$gpu" --ipc=host --network=host \
    -v "$WORK/hf_cache:/root/.cache/huggingface" -v "$WORK/vllm_cache:/root/.cache/vllm" \
    "$img" "$@" >/dev/null
  wait_http "http://127.0.0.1:${port}/v1/models" "$cname"
}

trap 'docker rm -f vllm_g0 vllm_g1 >/dev/null 2>&1 || true' EXIT

# GPU 0 Worker: Dory-2.0 K=4 full suite + 3 stochastic seeds on QASPER & FRAMES
(
  start_vllm vllm_g0 0 8000 vllm-dory2:local \
    nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --served-model-name dory2-k4 \
    --dtype bfloat16 --host 127.0.0.1 --port 8000 --max-model-len 65536 --max-num-seqs 24 \
    --hf-overrides '{"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "per_loop"}' \
    --gpu-memory-utilization 0.88 --enable-prefix-caching \
    --attention-config '{"backend": "FLASH_ATTN"}' \
    --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice
  U="http://127.0.0.1:8000/v1"; M="dory2-k4"
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 8192 --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k4_gold_single"
  done
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode generic_react --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k4_generic_react"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --no-step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k4_ctx3072_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k4_ctx8192_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k4_ctx3072_stepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k4_ctx8192_stepa"
  done
  for DOM in contractnli qasper; do
    "$PY" "$EV" --domain $DOM --mode active_no_receipts --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k4_diag_configured"
  done
  "$PY" "$EV" --domain frames --mode active_no_python --base-url "$U" --model "$M" \
    --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 20 --skip-judge --out-dir "$RUNS/frames_dory2_k4_diag_configured"
  for SEED in 101 202 303; do
    for DOM in qasper frames; do
      "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
        --max-tokens 3072 --no-step-a --temperature 0.6 --seed $SEED --concurrency 20 --skip-judge \
        --out-dir "$RUNS/${DOM}_dory2_k4_unmod_s${SEED}"
      "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
        --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --concurrency 20 --skip-judge \
        --out-dir "$RUNS/${DOM}_dory2_k4_stepa_s${SEED}"
    done
  done
  echo "=== NODE 2 GPU 0 (DORY-2.0 K=4 + SEEDS) COMPLETE ==="
) > "$LOGS/node2_dory2_k4.log" 2>&1 &
W0=$!

# GPU 1 Worker: Stage 3 (LFM2.5-8B-A1B then Dory-1.0-4B)
(
  start_vllm vllm_g1 1 8001 vllm/vllm-openai:nightly \
    LiquidAI/LFM2.5-8B-A1B --served-model-name LiquidAI/LFM2.5-8B-A1B \
    --host 127.0.0.1 --port 8001 --max-model-len 32768 --max-num-seqs 28 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser lfm2
  U="http://127.0.0.1:8001/v1"; M="LiquidAI/LFM2.5-8B-A1B"
  for DOM in financebench docfinqa contractnli qasper frames; do
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 8192 --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_lfm25_gold_single"
  done
  for DOM in financebench docfinqa; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_lfm25_active_bm25"
  done
  docker rm -f vllm_g1 >/dev/null 2>&1 || true
  sleep 2

  start_vllm vllm_g1 1 8001 vllm/vllm-openai:nightly \
    nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --served-model-name nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
    --host 127.0.0.1 --port 8001 --max-model-len 65536 --max-num-seqs 24 \
    --hf-overrides '{"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "per_loop"}' \
    --gpu-memory-utilization 0.88 --enable-prefix-caching \
    --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3
  U="http://127.0.0.1:8001/v1"; M="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
  for DOM in financebench docfinqa contractnli qasper frames; do
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 8192 --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory1_gold_single"
  done
  for DOM in financebench docfinqa; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory1_active_bm25"
  done
  "$PY" "$EV" --domain financebench --mode active_bm25 --base-url "$U" --model "$M" \
    --max-tokens 3072 --no-step-a --concurrency 20 --skip-judge --out-dir "$RUNS/financebench_dory1_ctx3072_nostepa"
  "$PY" "$EV" --domain financebench --mode active_bm25 --base-url "$U" --model "$M" \
    --max-tokens 8192 --no-step-a --concurrency 20 --skip-judge --out-dir "$RUNS/financebench_dory1_ctx8192_nostepa"
  "$PY" "$EV" --domain financebench --mode active_bm25 --base-url "$U" --model "$M" \
    --max-tokens 3072 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/financebench_dory1_ctx3072_stepa"
  echo "=== NODE 2 GPU 1 (LFM2.5 + DORY-1.0) COMPLETE ==="
) > "$LOGS/node2_stage3.log" 2>&1 &
W1=$!

wait $W0 $W1
echo "=== NODE 2 (DORY-2.0 K=4 + STAGE 3) ALL DONE ==="
