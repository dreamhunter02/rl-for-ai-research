#!/usr/bin/env bash
set -euo pipefail
PY=/usr/bin/python3
EV=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/eval_v3.py
RUNS=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/runs
URL="https://kssaivineeth--sigir-v3-qwen35-serve-main.us-east.modal.run/v1"
MODEL="Qwen/Qwen3.5-4B"

echo "=== STREAM 1A: Qwen3.5-4B LOOP TAX (gold_single_turn) across all 5 collections ==="
for DOM in financebench docfinqa contractnli qasper frames; do
  $PY $EV --domain $DOM --mode gold_single_turn --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --concurrency 24 --out-dir "$RUNS/${DOM}_qwen35_gold_single"
done

echo "=== STREAM 1B: Qwen3.5-4B CLOSED-BOOK across 4 QA collections ==="
for DOM in financebench docfinqa qasper frames; do
  $PY $EV --domain $DOM --mode closed_book --base-url "$URL" --model "$MODEL" \
    --max-tokens 4096 --concurrency 24 --out-dir "$RUNS/${DOM}_qwen35_closed_book"
done

echo "=== STREAM 1C: Qwen3.5-4B FULL-CONTEXT (128K) across ContractNLI, QASPER, FinanceBench, DocFinQA ==="
for DOM in contractnli qasper financebench docfinqa; do
  $PY $EV --domain $DOM --mode full_context --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --full-context-max-chars 380000 --concurrency 12 --out-dir "$RUNS/${DOM}_qwen35_full_context"
done
echo "=== STREAM 1 COMPLETE ==="
