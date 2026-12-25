# SAC audit of VeriHarness v5

**Verdict: do not lock yet.** The tables match the JSON almost perfectly. The prose does not: it has four false statements, and it leaves out several null or contrary results that are in your own stats file.

I recomputed the macros, deltas and counts by hand from the pasted excerpt. The prior 469-run numbers, split construction and GRPO diagnostics are not in the JSON, so I could only check those for internal consistency.

## 1. Numerical and statistical reconciliation

### What reconciles
- **Totals:** 469 + 76 = 545 runs, 56,518 + 13,242 = 69,760 trajectories, and 26,470 + 2,595 = 29,065 audits.
- **Query counts:** 799, 488 and 1,287 are correct.
- **Statistics:** all Untouched-5, All-8 and validation macros match, as do all CIs and p-values in Table `app_stats` and all v5 judge kappas.
- **DiD table:** every row recomputes within rounding, including the third-order contrasts.

### False statements
1. **"Half the token cost" (Conclusion).** This is true only for completion tokens (2,072 vs 4,322).
   - Prompt tokens are about 35,425 vs 1,514 per query, or 23× more for \harness{}.
   - Total tokens are about 6.4× higher.
2. **"14% to 16% across every tested collection" (Conclusion).** The per-collection range is 0.7% to 29.7%. The 14.6% and 15.9% figures are macros.
3. **"A uniform 13.7 percent reduction across every domain" (Sec. 5.1).** The actual reductions are DocFinQA 12.9%, ContractNLI 16.5% and MuSiQue 12.4%.
4. **"Leaves non-overflowing sets unaffected" (stub ablation).** This was never tested. Only FanOutQA and FRAMES have no-stub runs.

### Small numeric errors

| Location | Paper | Should be |
|---|---|---|
| SFT without termination control, Det-3 $F$ | 65.2% | 65.3% |
| QASPER token change (table and figure) | −24.8% | −24.9% |
| ContractNLI no-term token change | −21.0% | −21.1% |
| Gold QASPER range, four named models | 46–59% | 46–55% (59 is Dory-1.0, not named) |
| QASPER ReAct drop | 30–49 pts | 30–53 pts (Dory-2.0 $K{=}2$: 55→2) |
| Fig. 2 "termination exceeds 99%" | every split implied | Qwen3.5 DocFinQA is 98.8% |

### Mislabeling
- **"ContractNLI-Val (60 Unseen Hyps)":** this is 60 queries over 3 hypotheses.
- **"ContractNLI-Test (Seen / Unseen G-Acc)":** the row actually shows overall numbers.
- **Validation caption, "600 Untouched Queries":** "untouched" is your reserved label for the test collections. Use "held-out validation."
- **"Without Termination Control":** this disables only Forced Finish. The 8,192-token headroom, half of your defined primitive, stays on.
- **Legacy RL results:** they sit under the "SFT Qwen3.5-4B" column header.
- **FanOutQA:**
  - The "Str." column shows ungrounded exact match (12.0→17.3). True $\gstrict$ is 0.67 in both arms.
  - The figure plots binary $\gacc$ (+5.3), while the table row shows grounded loose (+0.7).
- **"Six architectures":** Sec. 3.3 says six checkpoints across four families.
- **FRAMES leakage:** the text claims zero *document* overlap, but the appendix audits only question ID and text.
- **Fig. 2:** the caption says two bottlenecks and the text says three.
- **Table 2 bolding is wrong in several cells:**
  - Tokens: 2,072 is bold, but no-term is 1,849.
  - ContractNLI $E_{\text{full}}$: 50.0 is bold, but no-term is 52.7.
  - MuSiQue $E_{\text{full}}$: 30.7 is bold, but no-term is 34.7.
  - $F$: MuSiQue and the macro are bold despite higher values elsewhere.

### In the JSON but missing from the paper
Table `app_stats` is titled "Complete," but it omits:
- **All-8 SFT $E_{\text{full}}$:** +1.92, CI [−0.21, 4.08], p=0.087. Not significant.
- **All-8 SFT $\gacc$ and $\gstrict$:** p=0.43 and p=0.56.
- **Full-read ablation on $\gacc$:** +0.34, p=0.81. A clear null.
- **Untouched-5 SFT accuracy:** +1.67, p=0.25.
- **Validation ungrounded-correct:** +0.94, CI [0.06, 1.89], p=0.057.
- **Unreported runs:** Qwen3-4B on DocFinQA-test (announced in Sec. 3.3) and no-term SciFact.

## 2. Scientific rigor and claim discipline

### Your three questions
- **Single-seed vs three-seed: not clear enough.** Table 2 states seed 101. The abstract, Sec. 5.2, Fig. 3, Table 4 and the conclusion do not say single-seed. Only Limitations does.
- **SFT dissociation: numbers right, framing selective.** Details are below.
- **Untouched-5 vs Exposed-3: tables respect it, prose does not.**
  - The abstract's 7.1-point full-read gain sits under "five untouched collections," but that set includes SciFact and omits QASPER.
  - The four untouched sets alone give +8.2.
  - The main stub evidence is FanOutQA, which is development-exposed.

### Major problems, Acts 1 and 2
1. **The passive baseline is unmatched.**
   - It lacks Forced Finish, and the abstract does not say so.
   - Your own matched control shows near parity: 50.4% passive vs 51.6% active. That passive arm uses a neural retriever.
   - FRAMES contributes 8.4 of the 20.9 points, because passive cites gold on only 4% of queries despite a 94.5% hit rate. Rule out a citation-format bug.
   - On DocFinQA, passive wins on both $\gacc$ (40.3 vs 39.6) and accuracy (43.6 vs 41.6). The text mentions only the strict metric, where it loses.
2. **The multi-hop cliff is MuSiQue-specific.**
   - On FRAMES-Untouched, partial vs full gold is 44.7% vs 48.6%, a 3.9-point gap. This is not reported.
   - You cite the larger MuSiQue test cliff (54.9) but omit the smaller DocFinQA test error (31.3%, vs 39.4% on validation).
   - The slices are observational, so hop count and difficulty confound them.
   - Qwen3-4B makes only about 2 tool calls per MuSiQue query. That looks like under-searching, not a capability limit.
3. **Not every primitive "earns its place."**
   - Full-read has no $\gacc$ effect, and its strict gain is not significant (p=0.067).
   - Its $E_{\text{full}}$ gain is partly mechanical, since the metric counts reads.
   - Without stubs, FanOutQA loose accuracy and $E_{\text{full}}$ are both *higher* (63.4 vs 61.9 and 28.0 vs 22.7). The only benefit is citation F1, with no CI.
4. **The six-model claim is overstated.** Minimal \harness{} was tested on two Qwen models. The six-model evidence comes from earlier harness variants.
5. **The Loop Tax is not universal.** Your primary model *gains* from ReAct on FinanceBench (36→44) and DocFinQA (25→31). LFM2.5 has no ReAct results at all.

### Major problems, Act 3
6. **About 45% of the validation accuracy gain is ungrounded.**
   - +2.11 accuracy = +1.17 grounded + 0.94 ungrounded.
   - For a paper on verifiability, this must be in the text. It also undercuts "tighter citations" (citation F1 p=0.083).
7. **Significance is overstated.**
   - Only accuracy (p=0.040, uncorrected) and tokens/calls are significant on validation.
   - Strict +1.78 (p=0.061) appears in the abstract as a plain gain and is bolded.
   - The +2.50 conditional gain has no CI and compares different episode subsets.
8. **Test $E_{\text{full}}$ is not "statistically decisive."**
   - It is single-seed, p=0.030, with a CI lower bound of 0.19.
   - Without MuSiQue the mean gain is +0.9.
   - MuSiQue shows +12.0 on one test seed but 0.00 over three validation seeds. The paper never reconciles these.
9. **"Ruling out hypothesis memorization" is unsupported.**
   - The unseen-hypothesis test gain is one query (50→51 of 68), and accuracy there falls.
   - On three-seed validation, unseen $\gacc$ *drops* (63.9→62.8) while seen rises (76.4→77.6).
   - The test drop on seen hypotheses (80.5→73.2) is never quantified.
10. **The 2×2 interaction is never tested, and it points toward partial substitution.**
    - Removing Forced Finish costs Base 7.8 $\gacc$ points and SFT 4.9.
    - SFT's Det-3 gain is +3.1 without Forced Finish but only +0.2 with it.
    - On DocFinQA, SFT *without* it is better: 43.6 vs 40.3 $\gacc$. The text never says so.
11. **The generalization paragraph omits losses:**
    - ContractNLI: $E_{\text{full}}$ −4.0 and strict −3.3.
    - QASPER: strict −0.7.
    - SciFact: $\gacc$ −2.1.
    - FinanceBench: $\gacc$ −0.7.
    - It also never says that overall Untouched-5 $\gacc$ is not significant (p=0.51).
12. **The legacy RL conclusion is too strong.** The DocFinQA gap to Base is three queries. The checkpoint also trails Base on $\gacc$ in its own training domain, so this is not evidence of transfer failure.

### Smaller overclaims
- **"Completely unseen domain":** FRAMES shares multi-hop Wikipedia with MuSiQue training, and earlier FRAMES and QASPER slices informed harness design. Say "benchmark not used in SFT."
- **"Imitation wall" mechanism:** this is untested. SFT data was filtered on any-gold passes, which could equally explain flat $E_{\text{full}}$.
- **Closed-book $\gacc$ of 0%:** this is true by construction, so +46.65 is not a finding.
- **Judge independence:** the primary judge (Qwen) shares a family with the evaluated model. Disclose it.
- **"Confirms every advantage":** this holds directionally for Acc and $\gacc$. No strict-metric consensus data is in the excerpt.
- **GRPO "exact" alignment:** 6 of 1,474 turns miss, and no tolerance is given. A parity check is not a headline contribution.

## 3. Readability and polish
- **Abstract:** far too dense, with several sentences around 50 words or more. Cut it to about 200 words and 5 or 6 numbers.
- **Paragraphs to split:**
  - "Matched Controls and Heavy-Scaffold Limits"
  - "Strict Multi-Domain Isolation"
  - "Generalization to Untouched and Unseen Collections"
  - The GRPO limitation (move the diagnostics to the appendix)
- **Table 4:** it does four jobs. Move legacy RL to the appendix and make the 2×2 its own small table with an interaction column.
- **Table 2:** slash-packed cells at `\scriptsize` are hard to read. Show macros in the main text and per-dataset results in the appendix.
- **Fig. 3:** it mixes percentage points and percent on one axis. Split it into two panels and add CIs.
- **Tone:** cut "strictly," "crisp," "clear," "decisive," "directly validates" and "confirms why."

## 4. Score and must-fix list

| Version | Score |
|---|---|
| v4 (your earlier score) | 7/10 |
| **v5 as written** | **6/10, borderline** |
| v5 after the text fixes below | 7/10, weak accept |
| v5 with the new runs, if results hold | 7.5–8/10 |

The v5 design is strong: clean splits, paired tests and an honest three-seed gate. The score drops because a reviewer with your appendix could show that the headlines outrun the evidence.

### Must fix before sync (text only)
1. Correct the four false statements and the small numeric errors.
2. Label passive BM25 "without Forced Finish" in the abstract and conclusion, and cite the matched near-parity result beside the 20.9.
3. Report prompt and total tokens next to completion tokens.
4. State the 1.17 grounded / 0.94 ungrounded split.
5. Mark strict +1.78 and test $\gacc$ as not significant, and unbold them.
6. Replace "statistically decisive" with "nominally significant at one seed," and reconcile MuSiQue +12.0 with 0.00.
7. Delete "ruling out hypothesis memorization" and report the validation unseen drop.
8. Report the FRAMES 3.9-point gap and limit the cliff claim to MuSiQue.
9. Disclose the DocFinQA reversal, and compute the 2×2 interaction with a CI or drop "causal interaction."
10. Add the omitted contrasts, or remove "Complete" and "in full."
11. Add "single seed" to the abstract, Fig. 3, Table 4 and Sec. 5.2.
12. Fix the labels, bolding and 7.1-point set description.
13. Soften the stub, full-read, legacy RL and six-model claims.

### Highest-value new runs
1. **Passive BM25 + Forced Finish on the Untouched-5.** This is the likeliest rejection reason if missing.
2. **Two more test seeds for Base and SFT.** These would settle the $E_{\text{full}}$ claim.
3. **No-full-read on QASPER.** This completes the Untouched-5 ablation.

### Suggested abstract replacement for the SFT result
> On a three-seed validation gate, SFT raises accuracy by 2.1 points (p=0.04) and cuts completion tokens by 13.7%. Grounded accuracy (+1.2) and strict grounded accuracy (+1.8) do not change significantly, and full-gold recall is flat. In single-seed tests on five untouched collections, full-gold recall rises 3.1 points, driven mainly by MuSiQue, with no significant change in grounded accuracy.