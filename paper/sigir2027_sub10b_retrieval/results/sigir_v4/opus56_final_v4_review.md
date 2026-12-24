# SIGIR 2027 re-review of IRHarness

**How I checked:**
- My verification script was blocked by permissions, so I recomputed the tables by hand.
- "Verify" marks items I can't settle from the manuscript alone.
- I'm taking the prior 7/10 from your message.

## 1. Score and verdict

- **As written: 7.5/10, between Weak Accept and Accept.**
- **After the Priority A fixes: 8/10, Accept.** These are text-only.
- **Not 8.5 to 9.**

**Why it went up**
- The forced-finish confound is largely closed, and Passive 16K+FF is now a strong baseline.
- Held-out data with a frozen rule and a reported failed prediction is rare and credible.
- The judge now has real human-label calibration.
- The arithmetic is very clean: the pooled accuracies, DiDs, Figure 2 partitions and Table 9 deltas I recomputed all reconcile.

**Why it stops at 8**
- Several headline claims go further than your own tables, and a careful reviewer will find this.
- Both held-out pooled effects are dominated by one reader each.
- The best system is ReAct + Forced Finish + stub FIFO. That is useful, but modest as a system contribution.

## 2. Audit of the four upgrades

| Block | Verdict | Main reason |
|---|---|---|
| T1.1 Judge and deterministic checks | **Pass, caveat** | Numbers reconcile, but recall is omitted and "every ranking" is false |
| T1.2 Held-out | **Pass on honesty, major caveat on attribution** | One reader drives each leg; the ledger is not isolated where it fails |
| T1.3 Table 9 and ReAct+FF | **Pass, caveat** | Arithmetic is exact; "four readers" is two checkpoints |
| T1.4 Matched controls | **Pass, caveat** | The +21.1 pp rescue is not temperature-matched |

**T1.1**
- 95.3% precision, 3.6% FPR and κ=0.779 are mutually consistent.
- They imply recall of about **81%** for Qwen and **73%** for Mistral. Report both.
- Calibration covers FinanceBench only, not QASPER, FRAMES or DocFinQA.

**T1.2**
- Leg 1 deltas by reader are about +0.2, **+39.2** and +5.5 pp.
- Leg 2 deltas by reader are −1.8, +7.3 and **−31.0** pp.

**T1.3**
- +3.11 pp (56/1800) and +9.78 pp (176/1800) reproduce exactly.

**T1.4**
- The Think-Off +15.0 pp result is solid.
- The Think-On +3.15 pp result (p=0.068) is suggestive only.

## 3. Priority A: fix before submission

**A1. The +21.1 pp rescue mixes temperatures** (Abstract, §1, §4, Table 4, §9)
- 29.3% is single-seed T=0.0 (Table 5). 50.4% is 3-seed T=0.6 (Table 4).
- §4 introduces this comparison under "strict temperature parity".
- Fix: "from 29.3% (T=0.0, single seed, no FF) to 50.4% (T=0.6, 3 seeds, FF); this contrast is not temperature-matched."
- Change "proving" to "indicating".

**A2. The conclusion credits the wrong arm** (§9)
- It says FF + Stub FIFO beats Always-On "on every reader". The contrast you tested was *Regime* vs. Always-On.
- For ReAct+FF on Qwen3-4B, Loose is only 39.4 vs. 38.2, and G-Loose **loses**, 18.6 vs. 23.9.
- Fix: "window-driven compaction beats premature Always-On compaction on every reader".

**A3. ReceiptLedger is not isolated as the cause** (Abstract, §1, §7, Table 10)
- Regime vs. ReAct+FF changes the prompt, compaction and ledger together.
- The only clean ledger test is on Qwen3.5-4B: −2.4 pp, **p=0.13**.
- It was not run on Dory-2.0, where the collapse happens.
- Replace "proving", "pinpoint the exact mechanism" and "strictly cleaner and stronger".
- Suggested text:
```latex
The pre-registered prediction that the ledger-bearing Regime would beat
\texttt{ReAct+FF} is refuted ($-8.51$~pp pooled), driven by
\texttt{Dory-2.0 K=4} ($-31.0$~pp); \texttt{Qwen3-4B} reverses ($+7.3$~pp).
The direct ledger isolation on \texttt{Qwen3.5-4B} is directional only
($-2.4$~pp, $p{=}0.13$).
```

**A4. The SciFact +15.0 pp needs its breakdown up front** (Abstract, §1, §7, §9)
- Qwen3-4B contributes about 87% of the pooled gain. The other two readers average about +2.9 pp.
- Always-On compaction fired on **0.0%** of Qwen3-4B's SciFact runs, so compaction cannot explain its +39.2 pp.
- You say the prompts are the same, so ledger or `run_python` exposure is what remains. Say this is not separated.

**A5. The prompt is an undisclosed fifth factor** (§3, §7, §8, §9)
- On SciFact, Qwen3-4B scores 3.7% G-Acc with ReAct+FF and 70.2% with the structured-read Regime.
- Your recommended "minimalist default" therefore fails badly on one of three held-out readers.
- Limit the recommendation to stronger instruction followers, and advise an explicit `read_unit` instruction for weaker ones.

**A6. "Reproduces every headline ranking" is false** (§5, and "confirms every primary contrast" in §8)
- Pooled Acc has BM25 above BGE-M3 (50.0 vs. 49.8). Det-326 reverses it (50.9 vs. 51.2).
- Strict Think-On beats Passive 16K on Acc (51.6 vs. 50.4), but not on Det-326 (52.6 vs. 52.7).
- ReAct+FF beats Think-Off on Acc (53.5 vs. 52.4), but not on Det-326 (53.8 vs. 54.0).
- The ReAct+FF lead over Passive 16K shrinks from 3.15 to 1.1 pp.
- Fix: "reproduces all large contrasts; differences of about 3 pp or less shrink or change sign."

**A7. The "+6.8–50.1 pp" universal range mixes units** (Table 2, §9)
- 6.8 is a pooled G-Acc delta. 50.1 is a single-reader Loose Acc delta.
- Per-reader SciFact G-Acc gains are +2.6, **+0.5** and +17.2 pp.
- Fix: "+6.8 pp pooled G-Acc (SciFact) and +29.8 pp pooled Loose (FanOutQA)".
- Change "universal" to "most consistent".

**A8. The efficiency and accuracy ranges use different arms** (Abstract, §1, §4, Table 4, §9)
- 4.0–6.1× tokens and 2.7–3.3× latency cover ReAct+FF and Think-Off only.
- Strict Think-On is **3.3×** tokens and **2.3×** latency.
- The domain ranges cover Strict Think-On and ReAct+FF instead. Think-Off is +10.0 on FinanceBench and +9.0 on FRAMES.
- For the 53.5 vs. 50.4 comparison, state **4.0× and 2.7×** only.

**A9. "Matches" breaks your own equivalence rule** (Abstract, §1, §4, §9)
- §4 requires ±5 pp TOST for equivalence, but Full-Context (p=1.00) and Think-Off vs. Think-On (p=0.54) report only null tests.
- Fix: "not significantly different from", or add the TOST CIs from existing data.

**A10. "Four readers" is two checkpoints** (Abstract, §1, §7, Table 9)
- They are Qwen3-4B plus one Dory-2.0 checkpoint at three depths.
- Fix: "four reader configurations (two checkpoints)".
- Add "retrospective" to the abstract claim, and note that DocFinQA is not included.

## 4. Priority B: factual and consistency fixes

1. **§4, F=27.6%:** the text ties it to the 180–380k bin, but Table 5 lists it as the pooled Full-Context F.
2. **§4, "265 out-of-window documents":** these are queries, made up of 165 over-length filings and 100 FRAMES queries with no full-context arm.
3. **§4, "all six architectures":** LFM2.5 has no ReAct run, so say five.
4. **§1, 76–94% gold and −35 to −66 pp:** this omits LFM2.5 (0%) and Dory-1.0 (−78 pp). Name the models covered.
5. **Figure 1 and §1:** on FinanceBench, ReAct *beats* Gold for Qwen3.5 (44.0 vs. 36.0) and Gemma-4 (32.7 vs. 31.3). State that the Loop Tax is absent there.
6. **§5, Gold "ceiling":** active arms beat Gold on FinanceBench by 7.3–8.2 pp. Call it a "reference".
7. **§6, "Forced Finish alone capturing nearly all gains":** on FRAMES, Qwen3-4B goes 14→21 with FF and 30 with both, so FF gives 7 of 16 pp.
8. **§6, "strong two-stage synergy":** only 5 of 16 looped Acc DiDs survive FDR, and none at K=1 or on QASPER or FRAMES. Say "on ContractNLI and FinanceBench at K≥2".
9. **Table 8 footnote, "+9.1 pp" for K=1:** this is an Acc value placed beside the F result. The F equivalent is about +13.3 pp. K=1 also explains over half of the +16.7, so credit the checkpoint, not recurrence alone.
10. **§6, E of 65→74→79%:** Figure 2 gives about 68→77→81% for IRHarness. Label which arm this is (it looks like 3072/NoForce).
11. **§2 and Table 1, re-searching as the stall mechanism:** Qwen3.5 on FRAMES has *more* duplicates and re-reads (1.20/1.17) but only 6.7% non-termination. Say "accompanied by".
12. **§6 and Table 7, "non-evicting":** those rows include 49% and 70% compaction. Use "regimes that retain gold spans".
13. **"Deterministic Forced Finish":** F is still 64.0% for Dory K=1 (Table 9) and 33.6% for Dory K=4 (Table 10). Explain how a forced call fails.
14. **"Under 80% overflow":** Qwen3-4B overflows on only 5–17% outside Always-On. Name the two readers it applies to.
15. **§7, 3-seed Strict vs. Always-On:** "similarly improves" needs "(n.s., p=0.081)", and Table 5 should say which metric that p belongs to.
16. **G-Loose p=0.0077:** the text says Holm and Table 10 does not. If it is outside the two primaries, label it secondary.
17. **Gemma interaction:** the CI [+0.40, +16.40] excludes 0 but p=0.056. Add that the bootstrap and permutation tests differ.
18. **p=5×10⁻⁵:** this is the floor for 20,000 draws. Write p≤5×10⁻⁵.
19. **§8, LFM2.5 "0%→72%":** the 0% is Gold-Single-Turn, not a loop baseline.
20. **Domain-level p-values in §4:** state whether they are corrected.

## 5. Priority C: definitions and items to verify

- **Generic ReAct token budget:** it is never stated. "Forced Finish *alone*" holds only if both arms share the same M. **Verify.**
- **ReAct vs. Table 8's U arm:** Qwen3-4B on ContractNLI is 24.0 vs. 31.0. Explain the difference.
- **"Passive 16K":** define whether this is context, output or thinking budget.
- **FanOutQA projection:** 60.4k implies about 4.2k tokens per read, but a 30.8k-char median article is roughly 7–8k. State the read cap. **Verify.**
- **Prompt budget:** 23,552 + 8,192 = 31,744. Mention the 1,024-token margin if 32K means 32,768.
- **Table 6, Gemma BM25 E=100.0 on FRAMES:** this looks odd beside 64.0 for ReAct. **Verify.**
- **"Pre-registered":** a private hash is weaker than a registry. Use "hash-frozen" unless it was externally timestamped, and put the full hash in the supplement.
- **"CPU vs. GPU":** the reader uses a GPU in both arms. Say "CPU-indexed" and "GPU-indexed".
- **Wall time:** state the batch size and concurrency.
- **Table 10 bolding:** ReAct+FF ties for best Qwen3.5 G-Loose (57.1) but isn't bold.
- **Table 5 bolding:** ReAct+FF is best in its block on FRAMES (50.7) and DocFinQA (35.7), but neither is bold.
- **CFP:** check the page limit, venue details, and whether suppressing the ACM reference block is allowed.

## 6. Tone and abstract

- **Cut:** "crushes", "massive compute win", "Remarkably", "decisive", "exceptionally sharp, honest", "wins big", "dominates", "seamlessly".
- **§8:** change "To eliminate reliance on" to "To reduce reliance on".
- **Abstract:** it is far too dense. Aim for about 200–250 words and these four results:
  - ReAct+FF: +11.3 pp.
  - Matched Think-Off: +15.0 pp.
  - SciFact: +15.0 pp, with its reader concentration.
  - FanOutQA: the refuted prediction.

## 7. Fix order

- **First:** A1, A2, A3 and A6. These are the ones a hostile reviewer could call misreporting.
- **Second:** A4, A5 and A7–A10.
- **Then:** Priority B, the abstract, and Priority C.
