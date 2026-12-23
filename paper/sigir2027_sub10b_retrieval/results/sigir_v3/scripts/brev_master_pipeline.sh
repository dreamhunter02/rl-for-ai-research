#!/usr/bin/env bash
# Master end-to-end SIGIR/EMNLP/COLM 2027 experiment orchestrator on Brev 2x H100 96GB (localhost).
set -euo pipefail

WORK="$HOME/sigir_work"
V3="$WORK/sigir_v3"
RUNS="$V3/runs"
LOGS="$WORK/logs"
PY="$WORK/venv/bin/python3"
EV="$V3/eval_v3.py"
BJ="$V3/batch_judge_v3.py"
mkdir -p "$RUNS" "$LOGS"

wait_http() {
  local url=$1
  local name=$2
  echo "[wait] Waiting for $name ($url)..."
  for i in $(seq 1 240); do
    if curl -sf "$url" >/dev/null 2>&1; then
      echo "[wait] $name READY after $((i*3))s!"
      return 0
    fi
    sleep 3
  done
  echo "[ERROR] Timeout waiting for $name ($url)!"
  docker logs --tail 40 "$name" 2>/dev/null || true
  return 1
}

stop_vllm() {
  for c in vllm_g0 vllm_g1; do
    docker rm -f "$c" >/dev/null 2>&1 || true
  done
  sleep 2
}

start_vllm() {
  local cname=$1
  local gpu=$2
  local port=$3
  local img=$4
  shift 4
  docker rm -f "$cname" >/dev/null 2>&1 || true
  docker run -d --name "$cname" --gpus "device=$gpu" --ipc=host --network=host \
    -v "$WORK/hf_cache:/root/.cache/huggingface" \
    -v "$WORK/vllm_cache:/root/.cache/vllm" \
    "$img" "$@" >/dev/null
  wait_http "http://127.0.0.1:${port}/v1/models" "$cname"
}

stop_retriever() {
  pkill -f brev_local_retriever.py >/dev/null 2>&1 || true
  sleep 2
}

start_retriever() {
  stop_retriever
  CUDA_VISIBLE_DEVICES=1 HF_HOME="$WORK/hf_cache" "$PY" "$V3/brev_local_retriever.py" > "$LOGS/retriever.log" 2>&1 &
  wait_http "http://127.0.0.1:8100/health" "retriever"
}

trap 'stop_vllm; stop_retriever' EXIT

# ============================================================================
# STAGE 1: Qwen3.5-4B (GPU 0, 128K) + ModernRetriever (GPU 1, :8100)
# ============================================================================
echo "================ STAGE 1: Qwen3.5-4B + ModernRetriever ================"
stop_vllm
start_retriever &
RET_PID=$!
start_vllm vllm_g0 0 8000 vllm/vllm-openai:nightly \
  Qwen/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B \
  --host 127.0.0.1 --port 8000 --max-model-len 131072 --max-num-seqs 32 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3
wait $RET_PID

# Finish FinanceBench-150 + DocFinQA-100 embedding caches on GPU 1 while GPU 0 runs Qwen3.5 controls
"$PY" "$V3/precompute_modern_embeddings.py" > "$LOGS/precompute_emb.log" 2>&1 &
EMB_PID=$!

U0="http://127.0.0.1:8000/v1"
M0="Qwen/Qwen3.5-4B"

# 1A. Loop Tax (thinking ON + thinking OFF)
for DOM in financebench docfinqa contractnli qasper frames; do
  "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --concurrency 28 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_gold_single"
  "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U0" --model "$M0" \
    --max-tokens 4096 --disable-thinking --concurrency 32 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_gold_single_nothink"
done

# 1B. Closed-Book & 128K Full-Context
for DOM in financebench docfinqa qasper frames; do
  "$PY" "$EV" --domain $DOM --mode closed_book --base-url "$U0" --model "$M0" \
    --max-tokens 2048 --disable-thinking --concurrency 32 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_closed_book"
done
for DOM in contractnli qasper financebench docfinqa; do
  "$PY" "$EV" --domain $DOM --mode full_context --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --full-context-max-chars 380000 --concurrency 12 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_full_context"
done

# 1C. Generic ReAct & Active BM25 (all 5 collections) + QASPER Step A control
for DOM in contractnli qasper frames financebench docfinqa; do
  "$PY" "$EV" --domain $DOM --mode generic_react --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_generic_react"
  "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_active_bm25"
done
"$PY" "$EV" --domain qasper --mode active_bm25 --base-url "$U0" --model "$M0" \
  --max-tokens 3072 --no-step-a --concurrency 24 --skip-judge --out-dir "$RUNS/qasper_qwen35_ctx3072_nostepa"

# 1D. Primitive Proofs: run_python on Expanded Finance (250) + ReceiptLedger 3-Seed Sweeps (FB-150 & FRAMES 0%/70%)
for DOM in financebench docfinqa; do
  "$PY" "$EV" --domain $DOM --mode active_no_python --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_no_python"
done
for SEED in 101 202 303; do
  "$PY" "$EV" --domain financebench --mode active_bm25 --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --concurrency 24 --skip-judge \
    --out-dir "$RUNS/financebench_qwen35_full_s${SEED}"
  "$PY" "$EV" --domain financebench --mode active_no_receipts --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 3 --compact-max-chars 26000 \
    --concurrency 24 --skip-judge --out-dir "$RUNS/financebench_qwen35_norec_s${SEED}"
  "$PY" "$EV" --domain frames --mode active_bm25 --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 24 --skip-judge --out-dir "$RUNS/frames_qwen35_comp0_full_s${SEED}"
  "$PY" "$EV" --domain frames --mode active_no_receipts --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 24 --skip-judge --out-dir "$RUNS/frames_qwen35_comp0_norec_s${SEED}"
  "$PY" "$EV" --domain frames --mode active_bm25 --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 4 --compact-max-chars 0 \
    --concurrency 24 --skip-judge --out-dir "$RUNS/frames_qwen35_comp70_full_s${SEED}"
  "$PY" "$EV" --domain frames --mode active_no_receipts --base-url "$U0" --model "$M0" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 4 --compact-max-chars 0 \
    --concurrency 24 --skip-judge --out-dir "$RUNS/frames_qwen35_comp70_norec_s${SEED}"
done

# 1E. Fair Modern Neural-IR Showdown + Thinking-Off & Token-Matched Passive RAG (wait for embeddings)
wait $EMB_PID
echo "=== STAGE 1E: Modern Reranked Retrieval Matrix (N=550) ==="
QE="http://127.0.0.1:8100/embed_qwen3"
BE="http://127.0.0.1:8100/embed_bgem3"
RR="http://127.0.0.1:8100/rerank"
for DOM in contractnli qasper frames financebench docfinqa; do
  # Fair Passive RAG: Thinking-Off (4096) & Token-Matched (16384)
  "$PY" "$EV" --domain $DOM --mode passive_rag_cite --base-url "$U0" --model "$M0" \
    --qwen3-embed-url "$QE" --rerank-url "$RR" --max-tokens 4096 --disable-thinking \
    --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_passive_nothink"
  "$PY" "$EV" --domain $DOM --mode passive_rag_cite --base-url "$U0" --model "$M0" \
    --qwen3-embed-url "$QE" --rerank-url "$RR" --max-tokens 16384 \
    --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_passive_tokmatched"
  # Active Modern Retrieval Arms (constant top-5 & snippet budget)
  "$PY" "$EV" --domain $DOM --mode active_bm25_rerank --base-url "$U0" --model "$M0" \
    --rerank-url "$RR" --max-tokens 8192 --step-a \
    --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_active_bm25_rerank"
  "$PY" "$EV" --domain $DOM --mode active_qwen3_rerank --base-url "$U0" --model "$M0" \
    --qwen3-embed-url "$QE" --rerank-url "$RR" --max-tokens 8192 --step-a \
    --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_active_qwen3_rerank"
  "$PY" "$EV" --domain $DOM --mode active_bgem3_hybrid_rerank --base-url "$U0" --model "$M0" \
    --bgem3-embed-url "$BE" --rerank-url "$RR" --max-tokens 8192 --step-a \
    --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_active_bgem3_hybrid_rerank"
done

# ============================================================================
# STAGE 2: Qwen3-4B Thinking (GPU 0) + Gemma-4-E4B 2nd Reader (GPU 1 + Retriever)
# ============================================================================
echo "================ STAGE 2: Qwen3-4B (GPU 0) + Gemma-4-E4B (GPU 1) ================"
stop_vllm
start_vllm vllm_g0 0 8000 vllm/vllm-openai:nightly \
  Qwen/Qwen3-4B --served-model-name Qwen/Qwen3-4B \
  --host 127.0.0.1 --port 8000 --max-model-len 32768 --max-num-seqs 28 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser hermes --reasoning-parser qwen3 &
S0=$!
start_vllm vllm_g1 1 8001 vllm/vllm-openai:nightly \
  google/gemma-4-E4B-it --served-model-name google/gemma-4-E4B-it \
  --host 127.0.0.1 --port 8001 --max-model-len 65536 --max-num-seqs 24 \
  --gpu-memory-utilization 0.65 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser gemma4 --reasoning-parser gemma4 &
S1=$!
wait $S0 $S1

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
      --max-tokens 8192 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_active_bm25"
  done
  # Full 2x2 Step A + Generic ReAct + Diagnosis-Configured on Qwen3-4B Thinking
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode generic_react --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_generic_react"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --no-step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx3072_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx8192_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx3072_stepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_ctx8192_stepa"
  done
  # Diagnosis-Configured IRHarness on Qwen3-4B (uncompacted plain history on short Legal/Science; no-python on FRAMES; full on long 10-Ks)
  for DOM in contractnli qasper; do
    "$PY" "$EV" --domain $DOM --mode active_no_receipts --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen3_4b_diag_configured"
  done
  "$PY" "$EV" --domain frames --mode active_no_python --base-url "$U" --model "$M" \
    --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 20 --skip-judge --out-dir "$RUNS/frames_qwen3_4b_diag_configured"
) > "$LOGS/stage2_qwen3.log" 2>&1 &
W0=$!

(
  U="http://127.0.0.1:8001/v1"; M="google/gemma-4-E4B-it"
  for DOM in financebench docfinqa; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_gemma4_active_bm25"
  done
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode generic_react --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_gemma4_generic_react"
  done
  # 2nd-Reader Retrieval Validation on FinanceBench-150 & FRAMES-100
  for DOM in financebench frames; do
    "$PY" "$EV" --domain $DOM --mode active_bm25_rerank --base-url "$U" --model "$M" \
      --rerank-url "$RR" --max-tokens 8192 --step-a --concurrency 16 --skip-judge \
      --out-dir "$RUNS/${DOM}_gemma4_active_bm25_rerank"
    "$PY" "$EV" --domain $DOM --mode active_qwen3_rerank --base-url "$U" --model "$M" \
      --qwen3-embed-url "$QE" --rerank-url "$RR" --max-tokens 8192 --step-a --concurrency 16 --skip-judge \
      --out-dir "$RUNS/${DOM}_gemma4_active_qwen3_rerank"
  done
) > "$LOGS/stage2_gemma4.log" 2>&1 &
W1=$!
wait $W0 $W1

# ============================================================================
# STAGE 3: LFM2.5-8B-A1B (GPU 0) + Dory-1.0-4B (GPU 1)
# ============================================================================
echo "================ STAGE 3: LFM2.5 (GPU 0) + Dory-1.0 (GPU 1) ================"
stop_vllm
stop_retriever
start_vllm vllm_g0 0 8000 vllm/vllm-openai:nightly \
  LiquidAI/LFM2.5-8B-A1B --served-model-name LiquidAI/LFM2.5-8B-A1B \
  --host 127.0.0.1 --port 8000 --max-model-len 32768 --max-num-seqs 28 \
  --gpu-memory-utilization 0.90 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser lfm2 &
S0=$!
start_vllm vllm_g1 1 8001 vllm/vllm-openai:nightly \
  nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 --served-model-name nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16 \
  --host 127.0.0.1 --port 8001 --max-model-len 65536 --max-num-seqs 24 \
  --hf-overrides '{"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "per_loop"}' \
  --gpu-memory-utilization 0.88 --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser nemotron_v3 &
S1=$!
wait $S0 $S1

(
  U="http://127.0.0.1:8000/v1"; M="LiquidAI/LFM2.5-8B-A1B"
  for DOM in financebench docfinqa contractnli qasper frames; do
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 8192 --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_lfm25_gold_single"
  done
  for DOM in financebench docfinqa; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_lfm25_active_bm25"
  done
) > "$LOGS/stage3_lfm25.log" 2>&1 &
W0=$!

(
  U="http://127.0.0.1:8001/v1"; M="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16"
  for DOM in financebench docfinqa contractnli qasper frames; do
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 8192 --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory1_gold_single"
  done
  for DOM in financebench docfinqa; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_dory1_active_bm25"
  done
  # Dory-1.0 2x2 Step A on expanded FinanceBench-150
  "$PY" "$EV" --domain financebench --mode active_bm25 --base-url "$U" --model "$M" \
    --max-tokens 3072 --no-step-a --concurrency 16 --skip-judge --out-dir "$RUNS/financebench_dory1_ctx3072_nostepa"
  "$PY" "$EV" --domain financebench --mode active_bm25 --base-url "$U" --model "$M" \
    --max-tokens 8192 --no-step-a --concurrency 16 --skip-judge --out-dir "$RUNS/financebench_dory1_ctx8192_nostepa"
  "$PY" "$EV" --domain financebench --mode active_bm25 --base-url "$U" --model "$M" \
    --max-tokens 3072 --step-a --concurrency 16 --skip-judge --out-dir "$RUNS/financebench_dory1_ctx3072_stepa"
) > "$LOGS/stage3_dory1.log" 2>&1 &
W1=$!
wait $W0 $W1

# ============================================================================
# STAGE 4: Dory-2.0-4B-BF16 Fixed-Weight Elastic Recurrence K in {1, 2, 4}
# ============================================================================
echo "================ STAGE 4: Dory-2.0-4B K=1, K=2, K=4 ================"
run_dory2_suite() {
  local K=$1
  local PORT=$2
  local U="http://127.0.0.1:${PORT}/v1"
  local M="dory2-k${K}"
  # Loop Tax (gold_single_turn)
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode gold_single_turn --base-url "$U" --model "$M" \
      --max-tokens 8192 --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k${K}_gold_single"
  done
  # Full 2x2 Step A + Generic ReAct across all 4 domains
  for DOM in contractnli qasper frames financebench; do
    "$PY" "$EV" --domain $DOM --mode generic_react --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k${K}_generic_react"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --no-step-a --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx3072_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --no-step-a --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx8192_nostepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 3072 --step-a --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx3072_stepa"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx8192_stepa"
  done
  # Diagnosis-Configured IRHarness on held-out Dory-2.0 (plain history + Step A on short Legal/Science; no-python + Step A on FRAMES)
  for DOM in contractnli qasper; do
    "$PY" "$EV" --domain $DOM --mode active_no_receipts --base-url "$U" --model "$M" \
      --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_dory2_k${K}_diag_configured"
  done
  "$PY" "$EV" --domain frames --mode active_no_python --base-url "$U" --model "$M" \
    --max-tokens 8192 --step-a --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 16 --skip-judge --out-dir "$RUNS/frames_dory2_k${K}_diag_configured"
}

stop_vllm
start_vllm vllm_g0 0 8000 vllm-dory2:local \
  nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --served-model-name dory2-k1 \
  --dtype bfloat16 --host 127.0.0.1 --port 8000 --max-model-len 65536 --max-num-seqs 24 \
  --hf-overrides '{"n_recurrent_loops": 1, "recurrent_kv_cache_mode": "per_loop"}' \
  --gpu-memory-utilization 0.88 --enable-prefix-caching \
  --attention-config '{"backend": "FLASH_ATTN"}' \
  --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice &
S0=$!
start_vllm vllm_g1 1 8001 vllm-dory2:local \
  nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --served-model-name dory2-k2 \
  --dtype bfloat16 --host 127.0.0.1 --port 8001 --max-model-len 65536 --max-num-seqs 24 \
  --hf-overrides '{"n_recurrent_loops": 2, "recurrent_kv_cache_mode": "per_loop"}' \
  --gpu-memory-utilization 0.88 --enable-prefix-caching \
  --attention-config '{"backend": "FLASH_ATTN"}' \
  --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice &
S1=$!
wait $S0 $S1
run_dory2_suite 1 8000 > "$LOGS/stage4_dory2_k1.log" 2>&1 &
W0=$!
run_dory2_suite 2 8001 > "$LOGS/stage4_dory2_k2.log" 2>&1 &
W1=$!
wait $W0 $W1

stop_vllm
start_vllm vllm_g0 0 8000 vllm-dory2:local \
  nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16 --served-model-name dory2-k4 \
  --dtype bfloat16 --host 127.0.0.1 --port 8000 --max-model-len 65536 --max-num-seqs 24 \
  --hf-overrides '{"n_recurrent_loops": 4, "recurrent_kv_cache_mode": "per_loop"}' \
  --gpu-memory-utilization 0.88 --enable-prefix-caching \
  --attention-config '{"backend": "FLASH_ATTN"}' \
  --reasoning-parser nemotron_v3 --tool-call-parser qwen3_coder --enable-auto-tool-choice
run_dory2_suite 4 8000 > "$LOGS/stage4_dory2_k4.log" 2>&1

# Add 3 stochastic seeds (T=0.6) on QASPER & FRAMES for Dory-2.0 K=4 (Step A robustness)
for SEED in 101 202 303; do
  for DOM in qasper frames; do
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "http://127.0.0.1:8000/v1" --model "dory2-k4" \
      --max-tokens 3072 --no-step-a --temperature 0.6 --seed $SEED --concurrency 16 --skip-judge \
      --out-dir "$RUNS/${DOM}_dory2_k4_unmod_s${SEED}"
    "$PY" "$EV" --domain $DOM --mode active_bm25 --base-url "http://127.0.0.1:8000/v1" --model "dory2-k4" \
      --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --concurrency 16 --skip-judge \
      --out-dir "$RUNS/${DOM}_dory2_k4_stepa_s${SEED}"
  done
done

# ============================================================================
# STAGE 5: Dual-Family Batch Judging (auto TP=2 on 48GB L40Sx2, or single-GPU on 80GB+)
# ============================================================================
echo "================ STAGE 5: Dual-Family Batch Judging ================"
stop_vllm
VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1 | tr -d ' ')
if [ "$VRAM_MB" -lt 70000 ]; then
  echo "[stage5] Detected ${VRAM_MB}MB/GPU -> running TP=2 sequential judges across 2x48GB"
  docker run -d --name vllm_g0 --gpus all --ipc=host --network=host \
    -v "$WORK/hf_cache:/root/.cache/huggingface" -v "$WORK/vllm_cache:/root/.cache/vllm" \
    vllm/vllm-openai:nightly \
    --model Qwen/Qwen2.5-32B-Instruct --served-model-name Qwen/Qwen2.5-32B-Instruct \
    --tensor-parallel-size 2 --host 127.0.0.1 --port 8000 --max-model-len 16384 --max-num-seqs 64 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching >/dev/null
  wait_http "http://127.0.0.1:8000/v1/models" "vllm_g0"
  "$PY" "$BJ" --runs-dir "$RUNS" --judge-url "http://127.0.0.1:8000/v1" \
    --judge-model "Qwen/Qwen2.5-32B-Instruct" --concurrency 64 > "$LOGS/stage5_judge_qwen32b.log" 2>&1
  stop_vllm

  docker run -d --name vllm_g0 --gpus all --ipc=host --network=host \
    -v "$WORK/hf_cache:/root/.cache/huggingface" -v "$WORK/vllm_cache:/root/.cache/vllm" \
    vllm/vllm-openai:nightly \
    --model mistralai/Mistral-Small-24B-Instruct-2501 --served-model-name mistralai/Mistral-Small-24B-Instruct-2501 \
    --tensor-parallel-size 2 --host 127.0.0.1 --port 8000 --max-model-len 16384 --max-num-seqs 64 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching >/dev/null
  wait_http "http://127.0.0.1:8000/v1/models" "vllm_g0"
  "$PY" "$BJ" --runs-dir "$RUNS" --judge-url "http://127.0.0.1:8000/v1" \
    --judge-model "mistralai/Mistral-Small-24B-Instruct-2501" --concurrency 64 --audit-mode > "$LOGS/stage5_audit_mistral24b.log" 2>&1
else
  start_vllm vllm_g0 0 8000 vllm/vllm-openai:nightly \
    Qwen/Qwen2.5-32B-Instruct --served-model-name Qwen/Qwen2.5-32B-Instruct \
    --host 127.0.0.1 --port 8000 --max-model-len 16384 --max-num-seqs 64 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching &
  S0=$!
  start_vllm vllm_g1 1 8001 vllm/vllm-openai:nightly \
    mistralai/Mistral-Small-24B-Instruct-2501 --served-model-name mistralai/Mistral-Small-24B-Instruct-2501 \
    --host 127.0.0.1 --port 8001 --max-model-len 16384 --max-num-seqs 64 \
    --gpu-memory-utilization 0.90 --enable-prefix-caching &
  S1=$!
  wait $S0 $S1
  "$PY" "$BJ" --runs-dir "$RUNS" --judge-url "http://127.0.0.1:8000/v1" \
    --judge-model "Qwen/Qwen2.5-32B-Instruct" --concurrency 64 > "$LOGS/stage5_judge_qwen32b.log" 2>&1
  "$PY" "$BJ" --runs-dir "$RUNS" --judge-url "http://127.0.0.1:8001/v1" \
    --judge-model "mistralai/Mistral-Small-24B-Instruct-2501" --concurrency 64 --audit-mode > "$LOGS/stage5_audit_mistral24b.log" 2>&1
fi

stop_vllm
echo "================ ALL BREV STAGES 1-5 COMPLETE! ================"
