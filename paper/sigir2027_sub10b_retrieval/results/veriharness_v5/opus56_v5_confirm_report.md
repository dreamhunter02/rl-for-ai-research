# SAC confirmation check

## 1. Are all 13 resolved cleanly?

**No: 10 are clean, and #10, #12 and #13 are partial.** The four false statements are gone. The macros, deltas and DiD point estimates recompute, with one rounding miss. I had no JSON this round, so the new CIs and p-values are checked only for internal consistency.

**Errors to fix**
1. **Abstract, 33.4-point drop:** the sentence attributes it to "five untouched collections." It comes from the three deterministic sets only ($N=449$). The conclusion also gives no scope.
2. **Table 3 label (#12):** "ContractNLI-Val (60 Queries, 3 Unseen Hyps)" is still wrong. The row covers 200 queries (600 episodes per arm), of which 60 use unseen hypotheses.
3. **Table 5, SFT NoFF Det-3 $\gacc$:** 46.7 should be **46.8** (65/149, 92/150 and 53/150 average 46.76).
4. **Appendix stats table (#10):** the +15.67 / +11.66 row has no CI or p-value. The +15.7 is an abstract headline, and the caption says every contrast was bootstrapped.
5. **Conclusion (#13):** "Outperforms heavy stateful scaffolding" is backed only by a passive BM25 comparison. \harness{} was never run against the ledger harness on v5, and Qwen3-4B favored the ledger by 7.3 points.
6. **Contribution 3:** "Statistically reliable gains in accuracy" contradicts Sec. 5.1, which says "nominally significant, uncorrected." Reserve "reliable" for tokens.
7. **Table 1 caption:** it claims document and hypothesis isolation across the untouched sets.
   - 82 of 150 ContractNLI test queries use seen hypotheses.
   - FRAMES was audited against the prior slice only on question ID and text.
8. **Abstract and conclusion, "39% to 44%" synthesis error:** this is validation only. Test is 31.3% and 37.0%, so add "validation."

**Not errors, but reviewers will notice**
- **FRAMES citation bug:** you found a scoring bug and left it unfixed. Strip the `| part N` suffix and rescore the saved outputs. Until then, "causing 92 of 100" is too strong, since some of those may be genuine citation misses.
- **Abstract length:** it is still well over the 200-word target.

## 2. Score and verdict

- **Score: 7/10, weak accept** (up from 6).
- **Lock/Sync: NO as pasted.** It becomes **YES** once the eight items are fixed; no new model runs are needed.
- **What caps the score:** there is no passive BM25 + Forced Finish run on the Untouched-5, and the test results are single-seed. Closing both could reach 7.5 to 8 if the results hold.