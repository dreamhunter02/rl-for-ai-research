#!/usr/bin/env bash
set -euo pipefail
PY=/usr/bin/python3
EV=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/eval_v3.py
RUNS=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/runs

run_model_looptax() {
  local TAG=$1
  local URL=$2
  local MODEL=$3
  local CONC=$4
  echo "=== LOOP TAX [$TAG]: gold_single_turn across all 5 collections ==="
  for DOM in financebench docfinqa contractnli qasper frames; do
    $PY $EV --domain $DOM --mode gold_single_turn --base-url "$URL" --model "$MODEL" \
      --max-tokens 8192 --concurrency "$CONC" --out-dir "$RUNS/${DOM}_${TAG}_gold_single"
  done
  echo "=== LOOP [$TAG]: active_bm25 on FinanceBench-150 & DocFinQA-100 ==="
  for DOM in financebench docfinqa; do
    $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
      --max-tokens 8192 --step-a --concurrency "$CONC" --out-dir "$RUNS/${DOM}_${TAG}_active_bm25"
  done
}

run_model_looptax "qwen3_4b" "https://kssaivineeth--sigir-crossarch-vllm-serve-qwen3-4b.us-east.modal.run/v1" "Qwen/Qwen3-4B" 16 &
P1=$!
run_model_looptax "gemma4" "https://kssaivineeth--sigir-crossarch-vllm-serve-gemma4.us-east.modal.run/v1" "google/gemma-4-E4B-it" 16 &
P2=$!
run_model_looptax "lfm25" "https://kssaivineeth--sigir-crossarch-vllm-serve-lfm25.us-east.modal.run/v1" "LiquidAI/LFM2.5-8B-A1B" 16 &
P3=$!
run_model_looptax "dory1" "https://kssaivineeth--sigir-dory-4b-vllm-serve.us-east.modal.run/v1" "nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16" 14 &
P4=$!

wait $P1 $P2 $P3 $P4
echo "=== STREAM 3 (ALL 4 CROSS-ARCH CHECKPOINTS) COMPLETE ==="
