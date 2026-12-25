# Supplementary Material — `IRHarness` (SIGIR 2027)

## S1. Frozen Pre-Registered Held-Out Protocol Manifest
- **Manifest SHA-256 (hashed after off-eval smoke test, prior to touching locked held-out eval splits):**
  `86de946956974f7d4f9f99f62dd06c81916c38ceefa83afd4de1e70605ed10cf`
- **32K Fixed Serving Window Accounting (`SciFact-188` & `FanOutQA-150`):**
  - `max_model_len = 32,768`, strict `prompt_budget_tokens = 23,552` (conservative `2.8` chars/token estimator across system prompt, tool schemas, and retained reasoning), regular turn completion cap `7,680` tokens, with `512` tokens reserved for `Forced Finish` *inside* the `8,192` completion budget.
  - Fair stub-preserving FIFO on overflow retains tool calls plus `{pageid, title}` metadata stubs while dropping observation bodies.
  - Window-driven `Regime` triggers compaction + `ReceiptLedger` at the exact same `23,552`-token ceiling (`0` premature triggers).
  - `FanOutQA` official programmatic loose accuracy (`answer_in_text`) scored on a length-capped `1,200`-character final answer.
  - `SciFact` includes all `N=188` evidence-bearing dev claims (`124 SUPPORT`, `64 CONTRADICT`, majority baseline `66.0%`; `NOT_ENOUGH_INFO` claims without gold rationales are explicitly excluded).

## S2. Complete Dual-Family Judge Audit (`N = 26,470` Audited Trajectories) & Public FinanceBench Human-Label Calibration (`N = 2,400`)

### S2.1 Dual-Family Cross-Audit (`Qwen2.5-32B-Instruct` vs. `Mistral-Small-24B-Instruct-2501`)
| Suite / Collection | $N$ Audited | Qwen-32B | Mistral-24B | Agreement | Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Core Sweep (`234` runs) — DocFinQA-100** | 1,723 | 32.2% | 30.6% | 94.9% | 0.8815 |
| **Core Sweep — FinanceBench-150** | 5,038 | 48.1% | 48.1% | 91.0% | 0.8203 |
| **Core Sweep — FRAMES-100** | 4,062 | 50.0% | 53.7% | 94.2% | 0.8833 |
| **Core Sweep — QASPER-100** | 3,382 | 48.1% | 46.4% | 85.8% | 0.7160 |
| **Core Sweep Pooled** | **14,205** | **46.7%** | **47.2%** | **91.2%** | **0.8225** |
| **Held-Out & Control Sweep (`235` runs) — DocFinQA-100** | 2,321 | 37.8% | 35.6% | 94.1% | 0.8731 |
| **Held-Out & Control Sweep — FinanceBench-150** | 4,058 | 50.4% | 51.3% | 90.6% | 0.8127 |
| **Held-Out & Control Sweep — FRAMES-100** | 2,569 | 48.3% | 52.2% | 94.6% | 0.8912 |
| **Held-Out & Control Sweep — QASPER-100** | 3,317 | 46.0% | 48.3% | 86.3% | 0.7261 |
| **Held-Out & Control Sweep Pooled** | **12,265** | **46.4%** | **47.7%** | **91.0%** | **0.8184** |
| **Combined Total (`469` runs)** | **26,470** | **46.6%** | **47.4%** | **91.1%** | **0.8206** |

*Note:* `ContractNLI` (3-way NLI), `SciFact` (2-way NLI), and `FanOutQA` (official programmatic string matching) are 100% deterministic / programmatic and require no LLM judge.

### S2.2 Public FinanceBench Human-Label Judge Calibration (`N = 2,400`, 16 Public Models)
Human label distribution across all 2,400 published `patronus-ai/financebench` annotations: `1,135` Correct Answer (`47.29%`), `737` Refusal (`30.71%`), `528` Incorrect Answer (`22.00%`).

| Judge / Consensus | Slice ($N$) | Human Pos | Judge Pos | Bias (pp) | Agree | $\kappa$ | Prec. | Recall | FPR | FNR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-32B-Instruct` | All (2,400) | 47.29% | 40.12% | -7.17 | 89.08% | 0.7793 | 95.33% | 80.88% | 3.56% | 19.12% |
| `Qwen2.5-32B-Instruct` | Non-Refusal (1,663) | 68.25% | 56.46% | -11.79 | 85.69% | 0.6996 | 97.76% | 80.88% | 3.98% | 19.12% |
| `Mistral-Small-24B` | All (2,400) | 47.29% | 36.67% | -10.62 | 85.29% | 0.7015 | 94.43% | 73.22% | 3.87% | 26.78% |
| `Mistral-Small-24B` | Non-Refusal (1,663) | 68.25% | 51.35% | -16.90 | 80.34% | 0.6028 | 97.31% | 73.22% | 4.36% | 26.78% |
| `Both-Pass` (Conservative) | All (2,400) | 47.29% | 34.71% | -12.58 | 84.58% | 0.6865 | 95.92% | 70.40% | 2.69% | 29.60% |
| `Either-Pass` (Liberal) | All (2,400) | 47.29% | 42.08% | -5.21 | 89.79% | 0.7941 | 94.06% | 83.70% | 4.74% | 16.30% |
| `Qwen-32B` vs. `Mistral-24B` | All (2,400) | 40.12% | 36.67% | -3.46 | 92.62% | 0.8443 | — | — | — | — |

## S3. Real Paired Qualitative Trajectories (Moved from Main Body Table 9)
| Query (Gold Answer) | System / Regime | Termination Reason | $E$ | $F$ | $A$ | $\gacc$ | Calls | Wall (s) |
| :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :-: |
| `fb_id_01487` (47.1k ch., 10-Q): JnJ Q2 FY23 net earnings % of sales vs. Q2 FY22? (*Yes, increased*) | `Qwen3.5` 128K Full-Context (NoForce) | `generation_token_limit` | 1 | 0 | 0 | 0 | 0 | 117.5 |
| | `Qwen3.5` `IRHarness` (BM25) | `finish` | 1 | 1 | **1** | **1** | 3 | **15.0** |
| | `Dory-2.0 K=4` (3072, NoForce) | `generation_token_limit` | 1 | 0 | 0 | 0 | 2 | 57.1 |
| | `Dory-2.0 K=4` (8192 + Force) | `finish_step_a_prose` | 1 | 1 | **1** | **1** | 3 | 112.3 |
| `cnli_1_nda-5`: Receiving Party may share with employees? (*Entailment*) | `Qwen3-4B` Generic ReAct | `assistant_without_finish` | 1 | 0 | 0 | 0 | 2 | 7.1 |
| | `Qwen3-4B` Always-On `IRHarness` | `finish` (premature) | 0 | 1 | 1 | 0 | 1 | 6.7 |
| | `Qwen3-4B` Strict Regime | `finish_step_a_prose` | 1 | 1 | **1** | **1** | 2 | 12.0 |
| `frames_421`: Birthplace of director of 2016 Stone/Gosling film? (*Providence, RI*) | `Qwen3.5` Passive 16K (NoForce) | `generation_token_limit` | 1 | 0 | 0 | 0 | 0 | 147.3 |
| | `Qwen3.5` `IRHarness` (BM25) | `finish` | 1 | 1 | **1** | **1** | 2 | **5.9** |
| | `Gemma-4-E4B` Generic ReAct | `assistant_without_finish` | 1 | 0 | 0 | 0 | 6 | 4.8 |
| | `Gemma-4-E4B` `IRHarness` (Qwen3+RR) | `finish` | 1 | 1 | **1** | **1** | 4 | 13.2 |

## S4. Per-Domain Breakdown of Zero-Exception Strict Regime (`N = 450`, `T = 0.0`)
| Reader | ContractNLI (Acc/$\gacc$) | QASPER (Acc/$\gacc$) | FRAMES (Acc/$\gacc$) | FinanceBench (Acc/$\gacc$) | Pooled 4-Dom (Acc/$\gacc$) | Both-Pass / Either-Pass Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dory-2.0 K=1` | 37.0 / 29.0 | 42.0 / 30.0 | 39.0 / 20.0 | 36.7 / 28.0 | **38.44 / 26.89** | 36.44 / 40.00 |
| `Dory-2.0 K=2` | 59.0 / 44.0 | 52.0 / 29.0 | 47.0 / 38.0 | 44.0 / 34.7 | **49.78 / 36.22** | 46.67 / 53.11 |
| `Dory-2.0 K=4` | 68.0 / 55.0 | 50.0 / 38.0 | 52.0 / 43.0 | 48.7 / 41.3 | **54.00 / 44.00** | 51.33 / 58.44 |
| `Qwen3-4B` | 75.0 / 59.0 | 32.0 / 25.0 | 30.0 / 26.0 | 33.3 / 20.7 | **41.56 / 31.33** | 40.00 / 44.44 |


---

## S5. Zero-Leakage VeriHarness v5 Split Manifest & Contamination Audit (`76` Runs, `13,242` Trajectories)
- **DocFinQA Company-Disjoint Regrouping:** Auditing official `kensho/DocFinQA` revealed that **105 of 107 companies** in official `test.json` also appear in official `train.json`. All 352 unique SEC filings were regrouped by registrant, CIK, and EIN clusters into strictly company-disjoint splits (`train=1,478` across `46` clusters, `val=200` across `23` clusters, `test=149` across `37` clusters) while excluding all `15` FinanceBench-overlapping clusters (`32` companies) and `42` prior development clusters (`0` overlap on cluster, document, or question axes).
- **ContractNLI Contract-Disjoint + Held-Out Hypotheses:** `train=1,147` (`688` Entailment / `459` Contradiction, `0` held-out hypotheses), `val=200` (`60` unseen hypotheses), `test=150` (`75` Entailment / `75` Contradiction, `68` unseen hypotheses from `{nda-1, nda-17, nda-20}`, `0` overlap with prior `N=100` dev contracts).
- **MuSiQue 100-Passage Multi-Hop Suite:** `train=1,500` (`600` 2-hop, `550` 3-hop, `350` 4-hop), `val=200`, `test=150`; each question packs 20 official paragraphs plus 80 split-internal non-gold distractors shuffled cleanly, with `3,260` gold Wikipedia titles blocked so `0` train/test gold titles overlap all 824 `FRAMES` or 150 `FanOutQA` queries.
- **Unseen Untouched Benchmarks:** `QASPER-Untouched` (`150` distinct unseen NLP papers, `0` paper overlap with prior `N=100`) and `FRAMES-Untouched` (`200` unseen queries over `1,247` full Wikipedia articles, `0` ID/question overlap with prior `N=100`).
- **Frozen Split SHA-256 Hashes (archived in `results/veriharness_v5/frozen_v5_splits.json`):**
  - `docfinqa_test150.jsonl`: `c9a73ff6e85f12a8cd67dbd54ee28dd879e7c61e2c13dec03cff0d43b17db15b`
  - `contractnli_test150.jsonl`: `c5a7f2ff36e8aa0b0a492e95540cd542459c9a483a3c2236e39a5a189f57502d`
  - `musique_test150.jsonl`: `274bc9ffd5c353cac04274f7a034b0813e599e6811690033f712a9b6be1342b6`
  - `qasper_untouched150.jsonl`: `379616e2ab96763b7abae2220739935a0ffeb9776d7dd347f03e169b68c38437`
  - `frames_untouched200.jsonl`: `67dcc287e99fe1a82bcf36661389691f81761cf8f6d6d233b8c1aeb63e849e17`

## S6. Zero-Leakage v5 Dual-Family Judge Cross-Audit (`N = 2,595` Audited Trajectories)
| Collection (`17` Non-Deterministic Runs) | $N$ Audited | Qwen-32B | Mistral-24B | Agreement | Cohen's $\kappa$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `FRAMES-Untouched` (200 queries/run) | 1,197 | 41.77% | 46.28% | 95.32% | 0.9053 |
| `FinanceBench` (150 queries/run, dev-exposed) | 704 | 42.19% | 43.47% | 90.77% | 0.8115 |
| `QASPER-Untouched` (150 queries/run) | 694 | 33.86% | 32.71% | 89.91% | 0.7729 |
| **v5 Pooled Total** | **2,595** | **39.77%** | **41.89%** | **92.64%** | **0.8477** |
| **Combined v4 + v5 Total (`545` runs)** | **29,065** | — | — | **91.2%** | **0.823** |

## S7. Harness-Native SFT Training & Verified Round-1 Per-Turn Dr.GRPO Infrastructure
- **Rejection-Sampling SFT (`results/veriharness_v5/sft_metrics.json`):** Harvested `2,304` rollouts from `Base Qwen3.5-4B + VeriHarness` across `288` zero-leakage prompts, filtering strictly for verified grounded passes (highest citation F1, up to 2 trajectories/prompt) to obtain `383` trajectories (`205` unique prompts, `2,208` assistant turns). Two-epoch LoRA (`r=32, alpha=64`, `lr=1.5e-5`, assistant-only masking) achieved mean NLL `0.20621` at `20.06 GB` peak VRAM in `2,043.3 s`.
- **Verified Round-1 Per-Turn Exact-Prompt Dr.GRPO (`results/veriharness_v5/training_metrics.jsonl`):** `19/24` active non-zero-variance groups, `152` active episodes, `1,474` turns (`372,848` assistant tokens), `1,468/1,474` (`99.6%`) exact per-turn logprob parity matches (`mean_|dlp| = 0.0124`), `mean_kl = 0.001431`, `mean_ratio = 0.99794`, rollout truncation `2.08%`, peak VRAM `20.52 GB`.
