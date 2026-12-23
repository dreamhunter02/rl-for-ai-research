#!/usr/bin/env bash
set -euo pipefail
PY=/usr/bin/python3
EV=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/eval_v3.py
RUNS=/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3/runs
URL="https://kssaivineeth--sigir-v3-qwen35-serve-aux.us-east.modal.run/v1"
MODEL="Qwen/Qwen3.5-4B"

echo "=== STREAM 2A: Qwen3.5-4B GENERIC REACT BASELINE across all 5 collections ==="
for DOM in contractnli qasper frames financebench docfinqa; do
  $PY $EV --domain $DOM --mode generic_react --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --no-step-a --compact-recent-turns 0 --compact-max-chars 0 \
    --concurrency 20 --out-dir "$RUNS/${DOM}_qwen35_generic_react"
done

echo "=== STREAM 2B: Qwen3.5-4B Active BM25 (IRHarness) on EXPANDED Finance (FB-150 + DocFinQA-100) + QASPER Step A control ==="
for DOM in financebench docfinqa; do
  $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --concurrency 20 --out-dir "$RUNS/${DOM}_qwen35_active_bm25"
done

# Missing 4th-domain Qwen3.5-4B Step A matched control on QASPER (3072 NoStepA vs 8192 StepA)
$PY $EV --domain qasper --mode active_bm25 --base-url "$URL" --model "$MODEL" \
  --max-tokens 3072 --no-step-a --concurrency 20 --out-dir "$RUNS/qasper_qwen35_ctx3072_nostepa"
$PY $EV --domain qasper --mode active_bm25 --base-url "$URL" --model "$MODEL" \
  --max-tokens 8192 --step-a --concurrency 20 --out-dir "$RUNS/qasper_qwen35_ctx8192_stepa"

echo "=== STREAM 2C: Qwen3.5-4B Active BM25 on ContractNLI/QASPER/FRAMES with v3 turn_log instrumentation ==="
for DOM in contractnli frames; do
  $PY $EV --domain $DOM --mode active_bm25 --base-url "$URL" --model "$MODEL" \
    --max-tokens 8192 --step-a --concurrency 20 --out-dir "$RUNS/${DOM}_qwen35_active_bm25"
done
echo "=== STREAM 2 COMPLETE ==="
