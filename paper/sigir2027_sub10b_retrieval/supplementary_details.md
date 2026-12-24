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
