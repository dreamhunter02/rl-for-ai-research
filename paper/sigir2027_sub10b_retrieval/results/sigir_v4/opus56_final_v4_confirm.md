**Verdict: 7/10, Weak Accept. Not ready to freeze yet.** The arithmetic is very clean, but there are two undisclosed departures from your own preregistration and three overclaims. All can be fixed in text.

## 1. Priority A1-A10 status
- **I can't give a Pass/Flag per item.** The earlier review isn't in this conversation, and I didn't find it in your Documents folder. Paste the list and I'll map each item.
- **These fixes, which I can see in the text, pass:**
  - The Passive 16K 29.3% to 50.4% contrast is marked as not temperature-matched.
  - The 90% TOST CIs agree with their point estimates.
  - FinanceBench calibration matches the supplement (80.9% / 73.2% recall, 3.6% FPR).
  - `Qwen3-4B` concentration on `SciFact` is disclosed (87% of the gain).
  - The ledger refutation is stated in the abstract, body and conclusion.
  - The `Gemma-4` interaction is marked not significant, and the K-slope exploratory.
- **Numbers recomputed:** pooled means, the Acc DiDs, 3rd-order contrasts, Figure 2 partitions, held-out deltas, token/latency ratios and trajectory counts all reconcile within rounding.
- **Not checked:** page count, compilation, the manifest hash and raw run logs.

## 2. Remaining catches

**Must fix**
1. **A preregistered hypothesis appears refuted but is not reported.**
   - `preregistration.md` H4 commits to baseline $E{=}1,F{=}0$ *falling* from K=1 to K=4.
   - Your unmodified-arm data imply it *rises*, from about 58-60% to 68%.
   - The paper only calls the K-slope "exploratory". Add a sentence reporting the failed prediction.
2. **The in-window TOST departs from the preregistration.**
   - H3 allows ±5 pp TOST "ONLY on pooled N>=550", but the full-context equivalence claim uses $N{=}285$.
   - Label it post hoc wherever it appears, including the contributions and conclusion.
3. **The "stronger instruction followers" claim is too broad.**
   - The ledger-bearing Regime loses by 31.0 pp on `Dory-2.0`, but only 1.8 pp on `Qwen3.5-4B`, with no per-reader test reported.
   - The strong/weak split is also post hoc.
   - Suggested text: "driven by `Dory-2.0 K=4`; `Qwen3.5-4B` differs by only 1.8 pp and `Qwen3-4B` reverses."
4. **The "premature compaction" effect is confounded.**
   - Always-On also exposes `run_python`, while Regime turns it off on `FanOutQA`.
   - The +7.0 pp is therefore a bundle effect, not compaction timing alone. You disclose this for `SciFact` but not here.
5. **"Differences ≤3 pp shrink or change sign" is false.**
   - BM25 vs. BM25+rerank *grows* from +2.4 to +3.3 on `Det-326`.
   - Strict vs. Always-On *grows* from +1.8 to +2.2.
   - One of your own examples (+3.15) also exceeds 3 pp.
   - Use "small gaps (≲3 pp) are unstable" in both §5 and §8.

**Should fix**

6. **`DocFinQA` exclusion:** no reason is given, which undercuts "zero exceptions".
7. **Step A budget:** Table 2 says $M{=}8192$ *includes* the 512-token reserve, but §3 says that holds only at 32K.
8. **Dory synergy:** the text implies both looped models are significant on both domains at $K{\ge}2$, but `Dory-1.0` `ContractNLI` fails FDR ($q{=}.089$).
9. **"Only clean direct ledger isolation":** add "on held-out data", since Table 7 has a 3-seed ledger isolation on `FRAMES`.
10. **`FinanceBench` grounding:** Always-On raises `Qwen3.5-4B` Acc by 4.7 pp, but $\gacc$ *falls* from 35.3% to 34.0%. Say so.
11. **Omitted model:** the preregistration lists earlier `Qwen3.5-9B` results. It is sub-10B, so explain its absence.

**Minor**

12. Remove internal labels: "12,265 sprint", "`ctx8192_stepa`", and "Core v3 / Sprint v4" in the supplement.
13. `Qwen3.5-4B`, your main reader, has no citation of its own.
14. "Drops accuracy by −35 to −66 pp" is a double negative.
15. The abstract is still far too dense. Cut it by about half, to one number per finding.

## 3. Score and verdict
- **As written: 7/10, Weak Accept.**
- **With 1-11 fixed: 7.5/10, Accept-leaning.**
- **Why not the earlier 8:**
  - The preregistration gaps only surfaced when I read that file.
  - Most control evidence rests on one reader, `Qwen3.5-4B`.
  - The central ledger refutation has no isolation run on `Dory-2.0`, the model driving it.
  - Density will cost you with real reviewers.
- **Best route to 8:** run `Compaction-Without-Ledger` on `Dory-2.0 K=4` with `FanOutQA` (3 seeds, 450 trajectories). It would test whether the ledger causes the drop in $F$ from 82.4% to 33.6%.

## 4. Summary
The paper's strengths are its matched Forced-Finish controls, a simple primitive that transfers to two held-out collections, human-calibrated judging, and a prominently reported refutation of its own prediction. It isn't ready to submit until catches 1-5 are fixed. The first two matter most because the paper sells itself on rigor, and a reviewer who sees the preregistration could turn that against it. After those edits and a shorter abstract, I would submit it. Check the page limit and format rules against the official SIGIR 2027 call first, as I haven't verified them.
