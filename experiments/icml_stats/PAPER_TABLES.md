# Financeharness v3.5 — Consolidated ICML Paper Tables (Locked Zero-Leakage N=232 + OOD N=200)

All numbers are programmatically generated from `@verifier`-audited JSON artifacts (`run/icml_stats/icml_stats.json`, `run/icml_stats/second_judge_results.json`, `run/*/overall_summary.json`, `run/*/summary_seeds.json`, and `run/ood_qwen35_4b_*_N200/overall_summary.json`).

## Table 1: Main Locked N=232 Scoreboard (`Financeharness v3.5`, `T=0.0`)

*Manifest: `data/multibench/icml_eval_manifest.json` (`42` FinanceBench, `40` FinAgentBench, `100` FinRetrieval, `50` FinSearchComp; `N=182` for Passive RAG).*

| Model / Regime | FB Acc | FB G-Acc | FB E | FAB Acc | FR Acc | FSC Acc | **Macro Acc** | Micro Acc [95% CI] | Macro F | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B Passive Dense RAG + Reranker (N=182) | 52.4% | 0.0% | 76.2% | 72.5% | 56.0% | — | **60.3%** | 58.8% [51.6, 65.9] | 100.0% | 0.00 |
| Qwen3.5-4B Base (v3.5) | 73.2% | 73.2% | 85.4% | 70.0% | 66.0% | 40.0% | **61.9%** | 62.1% [55.6, 68.1] | 84.0% | 5.81 |
| Qwen3.5-4B SFT (566 R=1.0 Teacher Traces) | 68.3% | 63.4% | 86.6% | 62.5% | 77.0% | 44.0% | **62.5%** | 65.5% [59.1, 71.5] | 79.9% | 8.66 |
| Qwen3.5-4B SFT → On-Policy RL (GRPO) | 61.9% | 52.4% | 86.9% | 75.0% | 77.0% | 42.0% | **64.0%** | 66.4% [59.9, 72.4] | 85.4% | 9.50 |
| **Qwen3.5-4B RL-Only (Shaped GRPO)** | 73.8% | 66.7% | 84.5% | 75.0% | 73.0% | 50.0% | **68.0%** | 68.5% [62.5, 74.6] | 91.2% | 6.47 |
| Qwen3.5-9B Base (v3.5, 2.25× In-Family) | 83.3% | 78.6% | 94.0% | 75.0% | 71.0% | 40.0% | **67.3%** | 67.2% [61.2, 73.3] | 87.2% | 6.10 |
| Muse-Glimmer-30B GRPO (Best Teacher) | 80.5% | 78.0% | 97.6% | 67.5% | 80.0% | 54.0% | **70.0%** | 72.0% [66.0, 77.6] | 82.9% | 11.23 |
| Muse-Glimmer-30B Base (v3.5) | 85.4% | 70.7% | 96.3% | 77.5% | 83.0% | 56.0% | **75.0%** | 76.3% [70.7, 81.5] | 94.7% | 10.20 |
| Claude Sonnet 5.5* (Frontier) | 71.4% | 59.5% | 95.2% | 90.0% | 90.0% | 66.0% | **79.4%** | 81.5% [76.3, 86.2] | 94.2% | 4.43 |
| GLM-5.3-Flash (Frontier) | 88.1% | 81.0% | 97.6% | 90.0% | 87.0% | 64.0% | **82.3%** | 82.8% [78.0, 87.5] | 97.2% | 5.36 |

*Note: `Claude Sonnet 5.5` omits `temperature` per Azure/Anthropic API deprecation (`temperature_omitted_by_provider=true`). Per-benchmark FB Acc shows `accuracy_A1` from `overall_summary.json`; Macro/Micro Acc in `icml_stats.json` uses the uniform `N=42` FB denominator for exact paired testing across all 17 runs.*

### Table 1b: Headline Paired Significance Tests (Exact Two-Sided McNemar & 10,000-Sample Paired Bootstrap 95% CI)

| Comparison (A → B) | N | Micro Δ (B−A) [95% CI] | Macro Δ (B−A) [95% CI] | Discordant (A1B0 / A0B1) | McNemar Exact p |
|---|---:|---:|---:|---:|---:|
| Base 4B vs Passive RAG (N=182) | 182 | -9.3pp [-17.0, -2.2] | -8.8pp [-17.6, -0.2] | 34 / 17 | 0.0241 * |
| Base 4B vs Minimal Harness | 232 | +0.0pp [-3.9, +3.9] | -0.0pp [-4.8, +4.6] | 11 / 11 | 1.0000 |
| Base 4B vs -PythonExec | 232 | -3.9pp [-8.2, +0.0] | -4.9pp [-9.7, -0.3] | 16 / 7 | 0.0931 |
| Base 4B vs -ReceiptLedger | 232 | -0.4pp [-4.7, +3.9] | +1.4pp [-3.1, +6.1] | 14 / 13 | 1.0000 |
| Base 4B vs RL-Only 4B | 232 | +6.5pp [+2.2, +10.8] | +6.1pp [+0.9, +11.5] | 7 / 22 | 0.0081 ** |
| Base 4B vs Base 9B | 232 | +5.2pp [+0.4, +9.5] | +5.5pp [+0.4, +10.7] | 9 / 21 | 0.0428 * |
| RL-Only 4B vs Base 9B | 232 | -1.3pp [-6.5, +3.9] | -0.6pp [-6.6, +5.3] | 19 / 16 | 0.7359 |
| Dory 3072 vs Dory 8192 | 232 | +6.9pp [+0.9, +13.4] | +8.0pp [+1.3, +14.7] | 20 / 36 | 0.0440 * |
| Muse 30B Base vs Muse 30B GRPO | 232 | -4.3pp [-8.6, +0.0] | -4.9pp [-10.7, +0.7] | 19 / 9 | 0.0872 |
| Base 4B vs GLM-5.3-Flash | 232 | +20.7pp [+15.1, +26.3] | +20.4pp [+14.6, +26.5] | 2 / 50 | 6.12e-13 *** |
| Base 4B vs SFT 4B | 232 | +3.5pp [-2.6, +9.5] | +0.7pp [-5.6, +7.1] | 21 / 29 | 0.3222 |
| Base 4B vs SFT+RL 4B | 232 | +4.3pp [-1.7, +10.3] | +2.1pp [-4.6, +9.2] | 21 / 31 | 0.2116 |
| SFT 4B vs SFT+RL 4B | 232 | +0.9pp [-4.3, +6.0] | +1.4pp [-4.5, +7.6] | 17 / 19 | 0.8679 |
| SFT+RL 4B vs RL-Only 4B | 232 | +2.2pp [-3.5, +7.8] | +4.0pp [-2.9, +10.8] | 20 / 25 | 0.5515 |

## Table 2: Harness Drop-One Ablation, Post-Training Multi-Seed Variance & Second-Judge Audit

### Table 2a: Harness Component Ablation (`Qwen/Qwen3.5-4B`, `T=0.0`)

| Harness Configuration | FB Acc | FB G-Acc | FB E | FAB Acc | FR Acc | FSC Acc | **Macro Acc** | Micro Acc [95% CI] | Macro F | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Passive Dense RAG + Reranker (N=182) | 52.4% | 0.0% | 76.2% | 72.5% | 56.0% | — | **60.3%** | 58.8% [51.6, 65.9] | 100.0% | 0.00 |
| v3.5 − PythonExec (`run_python` removed) | 71.4% | 66.7% | 91.7% | 57.5% | 65.0% | 34.0% | **57.0%** | 58.2% [51.7, 64.7] | 75.5% | 5.19 |
| v3.5 − ReceiptLedger (`UniformResearchMemory` off) | 66.7% | 59.5% | 89.3% | 82.5% | 60.0% | 44.0% | **63.3%** | 61.6% [55.6, 68.1] | 83.6% | 5.80 |
| Minimal Active Harness | 75.6% | 70.7% | 92.7% | 67.5% | 66.0% | 40.0% | **61.8%** | 62.1% [55.6, 68.1] | 81.1% | 5.61 |
| Full Financeharness v3.5 | 73.2% | 73.2% | 85.4% | 70.0% | 66.0% | 40.0% | **61.9%** | 62.1% [55.6, 68.1] | 84.0% | 5.81 |

### Table 2b: Post-Training Ladder (`T=0.0` Greedy + `T=0.6` 3-Seed `mean ± std`)

| Model | Greedy `T=0.0` Macro Acc | 3-Seed `T=0.6` Macro Acc | FB (`T=0.6`) | FAB (`T=0.6`) | FR (`T=0.6`) | FSC (`T=0.6`) | Calls (`T=0.0`) | Wall s (`T=0.0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B Base (v3.5) | 61.9% | 63.3 ± 2.2% | 79.2 ± 1.6% | 71.7 ± 1.4% | 66.3 ± 2.3% | 36.0 ± 5.3% | 5.81 | 120.2s |
| Qwen3.5-4B SFT | 62.5% | — | — | — | — | — | 8.66 | 316.5s |
| Qwen3.5-4B SFT → RL | 64.0% | — | — | — | — | — | 9.50 | 364.9s |
| **Qwen3.5-4B RL-Only (GRPO)** | 68.0% | 65.0 ± 2.5% | 73.4 ± 6.0% | 69.2 ± 1.4% | 74.7 ± 4.2% | 42.7 ± 4.6% | 6.47 | 146.3s |

### Table 2c: Independent Second-Judge Audit (`DeepSeek-V4.1-Flash` vs `azure/openai/gpt-5-mini`, 4 Runs, N=928)


#### 1. Inter-Judge Agreement per Benchmark (Pooled across 4 Runs, N=928)

| Benchmark | N | Primary Acc | 2nd-Judge Acc | Raw Agreement | Cohen's κ | Numeric Sub (n) | Primary vs Det-Num Agr (κ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| financebench | 168 | 73.8% | 72.6% | 97.6% | 0.939 | 64 | 100.0% (1.000) |
| finagentbench | 160 | 77.5% | 73.8% | 95.0% | 0.865 | 47 | 91.5% (0.669) |
| finretrieval | 400 | 75.8% | 75.2% | 99.0% | 0.973 | 0 | — |
| finsearchcomp | 200 | 49.0% | 54.5% | 94.5% | 0.890 | 100 | 88.0% (0.735) |
| **Pooled (All)** | **928** | **69.9%** | **70.0%** | **97.1%** | **0.931** | **211** | **92.4% (0.774)** |
| **Pooled (Submitted F=1)** | **833** | **77.9%** | **78.0%** | **96.8%** | **0.906** | **211** | — |

#### 2. Model Rank-Order Invariance Across Judges (Macro-4 Acc)

| Run | Primary Macro Acc | 2nd-Judge Macro Acc | Raw Agreement | Cohen's κ |
|---|---:|---:|---:|---:|
| qwen35_4b_base_v35_4bench | 61.9% | 62.2% | 97.0% | 0.936 |
| qwen35_4b_sft_rl_v1_N232 | 64.0% | 64.6% | 97.8% | 0.952 |
| qwen35_4b_rl_only_v1_N232 | 68.0% | 67.0% | 96.1% | 0.910 |
| glm53_flash_v35_N232 | 82.3% | 82.3% | 97.4% | 0.909 |

## Table 3: Sub-10B Cross-Architecture Diagnostic & Zero-Shot OOD Generalization

### Table 3a: Sub-10B Cross-Architecture Diagnostic (`Financeharness v3.5`, `N=232`, `T=0.0`)

| Model | Max Tok | FB Acc | FAB Acc | FR Acc | FSC Acc | **Macro Acc** | Macro F | Acc\|F | GenTokLim | NoFinish | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B Base | 3072 | 73.2% | 70.0% | 66.0% | 40.0% | **61.9%** | 84.0% | 73.4% | 23 | 0 | 5.81 |
| Gemma-4-E4B-it | 3072 | 50.0% | 55.0% | 68.0% | 40.0% | **53.2%** | 92.5% | 57.8% | 0 | 15 | 4.47 |
| Dory-1.0-4B (3072 tok) | 3072 | 7.1% | 30.0% | 49.0% | 44.0% | **32.5%** | 40.3% | 85.0% | 86 | 43 | 4.68 |
| Dory-1.0-4B (8192 tok) | 8192 | 24.4% | 37.5% | 53.0% | 48.0% | **40.6%** | 50.1% | 84.9% | 1 | 74 | 5.27 |
| LFM2.5-8B-A1B | 3072 | 9.8% | 20.0% | 49.0% | 16.0% | **23.6%** | 53.4% | 47.3% | 0 | 79 | 8.53 |

### Table 3b: Zero-Shot Out-of-Distribution (OOD) Finance Retrieval (`DocFinQA` N=100 + `FinDER` N=100, `T=0.0`, `max_tokens=3072`)

*Manifest: `data/ood/ood_manifest.json` (`0%` overlap with all 740 train / 232 locked eval questions).*

| Model (`Qwen/Qwen3.5-4B`) | DocFinQA Acc (Det-Num) | DocFinQA E | DocFinQA F | FinDER Acc | FinDER E | FinDER F | **OOD Macro Acc** | OOD Macro E | OOD Macro F |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Passive Dense RAG + Reranker* | 21.0% (19.0%) | 91.2% | 29.0% | 3.0% | 50.0% | 6.0% | **12.0%** | 70.6% | 17.5% |
| Base (Financeharness v3.5) | 38.0% (38.0%) | 88.3% | 71.0% | 11.0% | 56.5% | 66.0% | **24.5%** | 72.4% | 68.5% |
| RL-Only (Shaped GRPO, v3.5) | 39.0% (38.0%) | 89.2% | 69.0% | 14.0% | 60.5% | 55.0% | **26.5%** | 74.8% | 62.0% |
| **SFT → On-Policy RL (v3.5)** | 47.0% (46.0%) | 89.0% | 85.0% | 12.0% | 55.5% | 74.0% | **29.5%** | 72.2% | 79.5% |

*Note: Passive Dense RAG on `DocFinQA` had 25 `TimeoutError`s and 46 `generation_token_limit`s; even excluding all 25 timeouts, Passive RAG DocFinQA is `21/75 = 28.0%` vs `47.0%` (`46.0%` deterministic numeric, `0` truncations) for `SFT → On-Policy RL`.*
