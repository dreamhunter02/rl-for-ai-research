#!/usr/bin/env bash
set -euo pipefail
PY=/usr/bin/python3
EV=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/eval_v3.py
RUNS=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/runs

run_dory2_k() {
  local K=$1
  local URL="https://kssaivineeth--sigir-v3-dory2-serve-k${K}.us-east.modal.run/v1"
  local MODEL="dory2-k${K}"
  echo "=== DORY-2.0 K=${K}: Loop Tax (gold_single_turn) across 4 domains ==="
  for DOM in contractnli qasper frames financebench; do
    $PY $EV --domain $DOM --mode gold_single_turn --base-url "$URL" --model "$MODEL" \
      --max-tokens 8192 --concurrency 16 --out-dir "$RUNS/${DOM}_dory2_k${K}_gold_single"
  done

  echo "=== DORY-2.0 K=${K}: Full 2x2 Step A Disentanglement across 4 domains ==="
  for DOM in contractnli qasper frames financebench; do
    # 1. Unmod 3072 (No Step A)
    $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
      --max-tokens 3072 --no-step-a --concurrency 14 --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx3072_nostepa"
    # 2. Ctx-Only 8192 (No Step A)
    $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
      --max-tokens 8192 --no-step-a --concurrency 14 --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx8192_nostepa"
    # 3. Finish-Only 3072 (Step A)
    $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
      --max-tokens 3072 --step-a --concurrency 14 --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx3072_stepa"
    # 4. Full Step A 8192
    $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
      --max-tokens 8192 --step-a --concurrency 14 --out-dir "$RUNS/${DOM}_dory2_k${K}_ctx8192_stepa"
  done

  echo "=== DORY-2.0 K=${K}: Generic ReAct baseline (for Diagnosis-Configured comparison) ==="
  for DOM in contractnli qasper frames financebench; do
    $PY $EV --domain $DOM --mode generic_react --base-url "$URL" --model "$MODEL" \
      --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
      --concurrency 14 --out-dir "$RUNS/${DOM}_dory2_k${K}_generic_react"
  done
  echo "=== DORY-2.0 K=${K} COMPLETE ==="
}

run_dory2_k 1 &
P1=$!
run_dory2_k 2 &
P2=$!
run_dory2_k 4 &
P3=$!

wait $P1 $P2 $P3
echo "=== ALL DORY-2.0 (K=1,2,4) COMPLETE ==="
