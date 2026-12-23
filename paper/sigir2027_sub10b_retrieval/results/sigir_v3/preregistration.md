# Pre-Registration Manifest (Timestamped Locally Prior to v3 GPU Execution)
Date: 2026-12-22

## 1. Disclosure of Previously Observed Data (v2)
Prior to this pre-registration, we have already observed v2 evaluation outcomes on:
- Finance N=232 (FB=42, FAB=40, FR=100, FSC=50) and OOD N=200 (DocFinQA=100, FinDER=100) for Qwen3.5-4B, Dory-1.0-4B, Gemma-4-E4B-it, LFM2.5-8B-A1B, Qwen3.5-9B, Muse-Glimmer-30B, GLM-5.3-Flash, Claude Sonnet 5.5.
- Cross-domain N=100 slices (ContractNLI, QASPER, FRAMES) for Qwen3.5-4B, Qwen3-4B (default), Gemma-4-E4B-it, LFM2.5-8B-A1B, Dory-1.0-4B (2x2 Step A), and FRAMES 3-point compaction (1 run at 0%/70%, 3 seeds at 100%).
All new experiments below are strictly distinguished from previously seen data.

## 2. Core Pre-Registered Hypotheses & Decision Rules
- **H1 (The Loop Tax):** Handing sub-10B checkpoints gold evidence in a single turn yields substantially higher accuracy than full-loop search on identical queries across Finance (FinanceBench-150 + DocFinQA-100), Legal (ContractNLI-100), Science (QASPER-100), and Multi-Hop QA (FRAMES-100). If the gap is small (<5 pp across checkpoints), we revise the introduction thesis before proceeding.
- **H2 (Full-Context Document-Length Crossover):** On short single documents (ContractNLI 12.7k chars, QASPER 24.5k chars) and shorter 10-Ks fitting cleanly in context, Full-Context may match or exceed iterative retrieval; above long-document thresholds (100k–550k char SEC 10-Ks and multi-article FRAMES), iterative IRHarness outperforms Full-Context. We report exact Accuracy vs. Document Length curves honestly regardless of crossover point.
- **H3 (Fair Modern Neural-IR Showdown):** Inside identical multi-turn loops (constant returned tokens, local FAISS/BM25 indexes) across expanded Finance 10-Ks (N=250) + Legal (100) + Science (100) + FRAMES (100) [pooled N=550, or N=650 with FinDER]:
  - Compare Active BM25 (CPU), Active BM25 + bge-reranker-v2-m3, Active Qwen3-Embedding-4B + bge-reranker-v2-m3, and Active bge-m3 Hybrid + bge-reranker-v2-m3.
  - Decision Rule: Uniform +/-5.0 pp TOST equivalence tested ONLY on pooled N>=550 (80%+ power). If reranked neural or BM25+rerank wins by >5 pp (95% CI excluding 0), we frame CPU-only BM25 honestly as a zero-GPU cost/VRAM tier and recommend BM25+rerank (or neural) as the accuracy tier.
- **H4 (Primitive Spillovers & Controlled Proofs):**
  - ReceiptLedger: 3 stochastic seeds (T=0.6, item-clustered permutation test) at ALL three FRAMES compaction levels (0%, 70%, 100%) AND on/off across long SEC 10-Ks (3 seeds).
  - run_python: on/off across expanded Finance (N=250), with `is_numeric == True` pre-specified as the primary numeric subset.
  - Step A & Dory-2.0 Elastic Recurrence (K in {1, 2, 4}): Committed directional hypothesis — given Dory-2.0's reported 34%–44% output token reduction from K=1 to K=4, baseline E1F0 truncation falls from K=1 to K=4, and Step A rescue scales with baseline E1F0 (scoped strictly to Dory-2.0 fixed weights). Full 2x2 DiD interaction tests reported on BOTH F and Acc at every K.
- **H5 (Diagnosis-Configured Harness):** Freezing simple diagnostic selection rules on prior models (Qwen3.5-4B, Dory-1.0, Gemma, LFM2.5), Diagnosis-Configured IRHarness outperforms both Generic ReAct and naive Always-On IRHarness (or matches Always-On at lower compute/no compaction harm) on held-out Dory-2.0 (K=1/2/4) and Qwen3-4B (Thinking).

## 3. Pre-Defined BH-FDR Families
- Family F1: Retrieval matrix comparisons (Active BM25 vs. Generic ReAct, Passive Thinking-Off/Matched, BM25+Rerank, Qwen3-Embedding+Rerank, bge-m3 Hybrid+Rerank).
- Family F2: Step A 2x2 DiD interaction tests (F and Acc across Dory-1.0, Dory-2.0 K=1/2/4, Qwen3-4B Thinking, Qwen3.5-4B controls).
- Family F3: Component ablations (ReceiptLedger 3-seed FRAMES sweep + 10-K 3-seed test; run_python expanded Finance + numeric subset; Diagnosis-Configured vs. ReAct/Always-On).
