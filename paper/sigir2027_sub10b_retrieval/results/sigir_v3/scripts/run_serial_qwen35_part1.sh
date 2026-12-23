#!/usr/bin/env bash
set -euo pipefail
PY=/usr/bin/python3
EV=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/eval_v3.py
RUNS=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/runs
URL="https://kssaivineeth--sigir-v3-qwen35-serve-main.us-east.modal.run/v1"
MODEL="Qwen/Qwen3.5-4B"

echo "=== 1. Qwen3.5-4B LOOP TAX (gold_single_turn, thinking ON + thinking OFF on Finance) ==="
for DOM in financebench docfinqa contractnli qasper frames; do
  $PY $EV --domain $DOM --mode gold_single_turn --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --concurrency 20 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_gold_single"
done
for DOM in financebench docfinqa contractnli qasper frames; do
  $PY $EV --domain $DOM --mode gold_single_turn --base-url "$URL" --model "$MODEL" \
    --max-tokens 4096 --disable-thinking --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_gold_single_nothink"
done

echo "=== 2. Qwen3.5-4B CLOSED-BOOK + 128K FULL-CONTEXT ==="
for DOM in financebench docfinqa qasper frames; do
  $PY $EV --domain $DOM --mode closed_book --base-url "$URL" --model "$MODEL" \
    --max-tokens 2048 --disable-thinking --concurrency 24 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_closed_book"
done
for DOM in contractnli qasper financebench docfinqa; do
  $PY $EV --domain $DOM --mode full_context --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --full-context-max-chars 380000 --concurrency 8 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_full_context"
done

echo "=== 3. Qwen3.5-4B GENERIC REACT (complete remaining domains) ==="
for DOM in contractnli qasper frames financebench docfinqa; do
  $PY $EV --domain $DOM --mode generic_react --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_generic_react"
done

echo "=== 4. Qwen3.5-4B ACTIVE BM25 (Expanded Finance 250 + Cross-Domain turn_logs + QASPER Step A control) ==="
for DOM in financebench docfinqa contractnli qasper frames; do
  $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_active_bm25"
done
$PY $EV --domain qasper --mode active_bm25 --base-url "$URL" --model "$MODEL" \
  --max-tokens 3072 --no-step-a --concurrency 16 --skip-judge --out-dir "$RUNS/qasper_qwen35_ctx3072_nostepa"

echo "=== 5. Qwen3.5-4B PRIMITIVE PROOFS: run_python on Expanded Finance (250) + ReceiptLedger 3-Seed Sweeps ==="
for DOM in financebench docfinqa; do
  $PY $EV --domain $DOM --mode active_no_python --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --concurrency 16 --skip-judge --out-dir "$RUNS/${DOM}_qwen35_no_python"
done

# 3-seed ReceiptLedger on/off on FinanceBench-150 (long 10-Ks, T=0.6)
for SEED in 101 202 303; do
  $PY $EV --domain financebench --mode active_bm25 --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --concurrency 16 --skip-judge \
    --out-dir "$RUNS/financebench_qwen35_full_s${SEED}"
  $PY $EV --domain financebench --mode active_no_receipts --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 3 --compact-max-chars 26000 \
    --concurrency 16 --skip-judge --out-dir "$RUNS/financebench_qwen35_norec_s${SEED}"
done

# Symmetric 3-seed FRAMES compaction sweep at 0% (none) and 70% (4-turn) matching our v2 3-seed 100% point
for SEED in 101 202 303; do
  $PY $EV --domain frames --mode active_bm25 --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 16 --skip-judge --out-dir "$RUNS/frames_qwen35_comp0_full_s${SEED}"
  $PY $EV --domain frames --mode active_no_receipts --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 16 --skip-judge --out-dir "$RUNS/frames_qwen35_comp0_norec_s${SEED}"
  $PY $EV --domain frames --mode active_bm25 --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 4 --compact-max-chars 0 \
    --concurrency 16 --skip-judge --out-dir "$RUNS/frames_qwen35_comp70_full_s${SEED}"
  $PY $EV --domain frames --mode active_no_receipts --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --temperature 0.6 --seed $SEED --compact-recent-turns 4 --compact-max-chars 0 \
    --concurrency 16 --skip-judge --out-dir "$RUNS/frames_qwen35_comp70_norec_s${SEED}"
done

echo "=== QWEN3.5 PART 1 COMPLETE ==="
