#!/usr/bin/env bash
# Node 0 (sigir-v3-h100): Stage 2 ONLY (Qwen3-4B on GPU 0 || Gemma-4-E4B @ 0.45 VRAM + Retriever on GPU 1)
# Stops cleanly after Stage 2 so we can sync Nodes 1 & 2 and run Stage 5 Dual-Family Judging!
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

# Ensure retriever on GPU 1 is healthy
if ! curl -sf "http://127.0.0.1:8100/health" >/dev/null 2>&1; then
  pkill -f brev_local_retriever.py >/dev/null 2>&1 || true
  sleep 2
  CUDA_VISIBLE_DEVICES=1 HF_HOME="$WORK/hf_cache" "$PY" "$V3/brev_local_retriever.py" > "$LOGS/retriever.log" 2>&1 &
  wait_http "http://127.0.0.1:8100/health" "retriever"
fi

docker rm -f vllm_g0 vllm_g1 >/dev/null 2>&1 || true
sleep 2

start_vllm vllm_g0 0 8000 vllm/vllm-openai:nightly \
  Qwen/Qwen3-4B --served-model-name Qwen/Qwen3-4B \
  --host 127.0.0.1 --port 8000 --max-model-len 32768 --max-num-seqs 28 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 &
S0=$!
# 0.45 util on 96GB H100 = 43GB (fits cleanly alongside 35GB retriever on GPU 1!)
start_vllm vllm_g1 1 8001 vllm/vllm-openai:nightly \
  google/gemma-4-E4B-it --served-model-name google/gemma-4-E4B-it \
  --host 127.0.0.1 --port 8001 --max-model-len 32768 --max-num-seqs 24 \
  --gpu-memory-utilization 0.45 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 &
S1=$!
wait $S0 $S1

QE="http://127.0.0.1:8100/embed_qwen3"
RR="http://127.0.0.1:8100/rerank"

(
  U="http://127.0.0.1:8000/v1"; M="Qwen/Qwen3-4B"
  for DOM in financebench docfinqa contractnli qasper frames; do
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 8192 --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_gold_single"
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 4096 --disable-thinking --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_gold_single_nothink"
  done
  for DOM in financebench docfinqa; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_active_bm25"
  done
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode generic_react --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_generic_react"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --no-step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx3072_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx8192_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx3072_stepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx8192_stepa"
  done
  for DOM in contractnli qasper; do
    "$PY" "$EV" --domain $DOM --mode active_no_receipts --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_diag_configured"
  done
  "$PY" "$EV" --domain frames --mode active_no_python --base-url "$U" --model "$M" \
    --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 24 --skip-judge --out-dir "$RUNS/frames_qwen3_4b_diag_configured"
  echo "=== NODE 0 GPU 0 (QWEN3-4B) COMPLETE ==="
) > "$LOGS/stage2_qwen3.log" 2>&1 &
W0=$!

(
  U="http://127.0.0.1:8001/v1"; M="google/gemma-4-E4B-it"
  for DOM in financebench docfinqa; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_gemma4_active_bm25"
  done
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode generic_react --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_gemma4_generic_react"
  done
  for DOM in financebench frames; do
    "$PY" "$EV" --domain $DOM --mode active_bm25_rerank --base-url "$U" --model "$M" \
      --rerank-url "$RR" --max-tokens 8192 --step-a --concurrency 16 --skip-judge \
      --out-dir "$RUNS/${DOM}_gemma4_active_bm25_rerank"
    "$PY" "$EV" --domain $DOM --mode active_qwen3_rerank --base-url "$U" --model "$M" \
      --qwen3-embed-url "$QE" --rerank-url "$RR" --max-tokens 8192 --step-a --concurrency 16 --skip-judge \
      --out-dir "$RUNS/${DOM}_gemma4_active_qwen3_rerank"
  done
  echo "=== NODE 0 GPU 1 (GEMMA-4-E4B 2ND READER) COMPLETE ==="
) > "$LOGS/stage2_gemma4.log" 2>&1 &
W1=$!

wait $W0 $W1
docker rm -f vllm_g0 vllm_g1 >/dev/null 2>&1 || true
pkill -f brev_local_retriever.py >/dev/null 2>&1 || true
echo "=== NODE 0 STAGE 2 COMPLETE (READY FOR STAGE 5 JUDGING!) ==="
