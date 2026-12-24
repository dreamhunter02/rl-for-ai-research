**The arithmetic is clean, but the answer to question 2 is not "None".** I found 5 claims to fix before submission and 8 small wording issues.

- **No earlier audit to compare against:** that audit and its 15 catches aren't in this session. I checked this draft against its own tables, so I can't confirm item by item that all 15 survived. Paste the list and I'll map it.
- **Page count not checked:** I didn't compile the paper.

## 1. Readability and clarity
- **Prose:** it is easy to follow. The bold subheadings, defined equations and Limitations section all work.
- **Still dense:**
  - The FanOutQA refutation paragraph, the "Active Efficiency" paragraph and Section 4.7 are walls of numbers.
  - The wide `\scriptsize` tables inside `\resizebox` may be hard to read in print.
- **Your stated rules aren't fully met:**
  - Symbols such as $K$, $M$ and $T_{\max}$ remain in the prose.
  - The Introduction states the Loop Tax finding before Results.

## 2. Numerical and scientific rigor
I recomputed the pooled accuracies, interaction contrasts, failure partitions, trajectory counts, token and latency ratios, and judge statistics wherever the tables allowed. They all reconcile within rounding.

### Must fix
1. **The loop-depth "refutation" conflicts with your own tables (Section 4.5).**
   - The 64.7% to 72.4% figures are the share of *all* episodes that found evidence and then stalled.
   - Dividing by evidence retrieval (70.4% and 84.9%), the stall rate given evidence *falls* from about 92% to 85%.
   - Table 3 agrees: 91.4% to 85.0% on FinanceBench, and 100% to 78.9% on FRAMES. Raw termination also rises with depth on all four collections.
   - **Fix:** "Depth modestly improves termination given evidence, but the share of episodes that find evidence and stall rises because retrieval improves faster." Drop "refute".

2. **"Matches" is attached to the wrong arm (abstract).**
   - 53.5% versus 50.4% is ReAct with Forced Finish, at $p=0.068$. No equivalence result is reported for that arm, and it would probably fail ±5 points.
   - The arms that passed are Strict Think-On (51.6%) and Think-Off (52.4%).
   - **Fix:** say "is not significantly different from", or cite a passing arm with its own cost ratios.

3. **The ledger conclusion is too broad (abstract and conclusion).**
   - The 8.5-point loss comes from Dory-2.0. Qwen3.5-4B is not significant ($-1.8$, $p=0.193$), and Qwen3-4B reverses.
   - The ledger was never isolated on Dory-2.0, so "on capable small readers" isn't supported.
   - **Fix:** say "the ledger-bearing configuration" and "driven by Dory-2.0".

4. **The conclusion drops the "post hoc" caveat.**
   - "Paired with explicit full-read prompting" reads as if that combination produced the 8.5-point gain. No such arm is reported.
   - **Fix:** make it a separate sentence, labeled as an untested post-hoc recommendation.

5. **The Full-Context numbers are mislabeled (Section 4.2).**
   - 15.3% can't describe "long filings", since Table 5 shows 8.7% on FinanceBench and 2.0% on DocFinQA.
   - The totals fit 28/70 for short documents and 58/380 for everything else, which would include papers and contracts.
   - The 27.6% termination rate is the pooled figure for all 450 queries.
   - **Fix:** "documents over 20K characters" (confirm in your logs), and call 27.6% pooled.

### Small wording fixes
- **Abstract metrics:** 6.8 is grounded accuracy and 29.8 is loose accuracy. Label both.
- **15-point active win:** also report its cost against passive Think-Off, 1,124 versus 47 tokens and 13.0 versus 2.8 seconds.
- **Spillover:** "lowers conditional rates... 10 to 19 points" fails for the +10 case. Qwen3-4B shows 0.0 change on both rates.
- **Loop Tax coverage:** "all six checkpoints" is wrong because LFM2.5 has no ReAct arm. "Across all architectures" also omits Gemma-4 (+8.7) and Dory-1.0 (+37.1).
- **Ledger p-value:** the text says $p \ge 0.60$, but the table has 0.599.
- **Batching variance:** effects of 7.6 to 8.4 points are not "close to" 2.6 points.
- **Equation 2:** it does not flip from "corpus length alone", because $T_{\max}$ also changes from 8 to 14.
- **SciFact prompt:** "shared by Strict Regime" doesn't say whether Always-On has the full-read instruction. If it doesn't, the 39.2-point explanation is confounded.

## 3. Updated score and verdict
- **Score: 7/10, weak accept.** This is my judgment, not a prediction of the real reviews. Fixing the five main items would make it a firmer 7, perhaps 7.5.
- **What helps:** matched termination controls, locked held-out tests, an openly reported failed prediction, and strong judge validation.
- **What reviewers will probably attack:**
  - ReAct with Forced Finish beats your configuration rule on three-seed core accuracy (53.5% versus 51.6%), so the rule's value over that simple baseline is unclear.
  - 87% of the SciFact gain comes from one reader.
  - The looped versus non-looped claim rests on a single non-looped model.
- **Verdict:** not ready to submit as is, but these are text edits and need no new experiments. Start with item 1, since a careful reviewer can disprove it from your own tables.
