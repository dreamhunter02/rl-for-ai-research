# Independent Second-Judge Reliability Audit (`DeepSeek-V4.1-Flash` vs `azure/openai/gpt-5-mini`)

## 1. Inter-Judge Agreement per Benchmark (Pooled across 4 Runs, N=928)

| Benchmark | N | Primary Acc | 2nd-Judge Acc | Raw Agreement | Cohen's κ | Numeric Sub (n) | Primary vs Det-Num Agr (κ) |
|---|---:|---:|---:|---:|---:|---:|---:|
| financebench | 168 | 73.8% | 72.6% | 97.6% | 0.939 | 64 | 100.0% (1.000) |
| finagentbench | 160 | 77.5% | 73.8% | 95.0% | 0.865 | 47 | 91.5% (0.669) |
| finretrieval | 400 | 75.8% | 75.2% | 99.0% | 0.973 | 0 | — |
| finsearchcomp | 200 | 49.0% | 54.5% | 94.5% | 0.890 | 100 | 88.0% (0.735) |
| **Pooled (All)** | **928** | **69.9%** | **70.0%** | **97.1%** | **0.931** | **211** | **92.4% (0.774)** |
| **Pooled (Submitted F=1)** | **833** | **77.9%** | **78.0%** | **96.8%** | **0.906** | **211** | — |

## 2. Model Rank-Order Invariance Across Judges (Macro-4 Acc)

| Run | Primary Macro Acc | 2nd-Judge Macro Acc | Raw Agreement | Cohen's κ |
|---|---:|---:|---:|---:|
| qwen35_4b_base_v35_4bench | 61.9% | 62.2% | 97.0% | 0.936 |
| qwen35_4b_sft_rl_v1_N232 | 64.0% | 64.6% | 97.8% | 0.952 |
| qwen35_4b_rl_only_v1_N232 | 68.0% | 67.0% | 96.1% | 0.910 |
| glm53_flash_v35_N232 | 82.3% | 82.3% | 97.4% | 0.909 |
