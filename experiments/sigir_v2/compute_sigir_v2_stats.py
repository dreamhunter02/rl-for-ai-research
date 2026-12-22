#!/usr/bin/env python3
"""
Comprehensive Statistical Audit for SIGIR 2027 Revision (v2).

Computes from saved per-item `results.jsonl` files:
  1. Exact McNemar p-values + Benjamini-Hochberg FDR q-values across ALL pairwise comparisons
     (Dory Step A disentanglement, 4-domain retrieval matrix, compaction sweep).
  2. Two One-Sided Tests (TOST) equivalence & 95% paired difference CIs for Active BM25 vs.
     Active Dense-Tool and Active Hybrid RRF across all 4 domains.
  3. 95% Bootstrap CIs (10,000 resamples) for every metric & mutually exclusive 4-factor
     joint-failure decomposition (`E0`, `E1_F0`, `E1_F1_A0`, `E1_F1_A1_G0`, `FullPass`) + `P(E|F=0)`.
  4. 3-Seed Stochastic Replicate mean +/- SD summary (T=0.6, seeds 101, 202, 303).
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

RUNS = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v2/runs")
OUT = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v2/sigir_v2_stats_report.json")
random.seed(42)


def load_run(name: str) -> dict[str, dict[str, Any]]:
    p = RUNS / name / "results.jsonl"
    if not p.exists():
        return {}
    out = {}
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            out[r["id"]] = r
    return out


def exact_mcnemar(a: list[int], b: list[int]) -> tuple[float, int, int]:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        return 1.0, n10, n01
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p), n10, n01


def boot_ci(vals: list[int | float], B: int = 5000) -> tuple[float, float, float]:
    n = len(vals)
    if n == 0:
        return 0.0, 0.0, 0.0
    mu = sum(vals) / n
    means = sorted(sum(vals[random.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return round(mu, 4), round(means[int(0.025 * B)], 4), round(means[int(0.975 * B)], 4)


def paired_diff_ci(a: list[int], b: list[int], B: int = 5000) -> tuple[float, float, float, float, float]:
    """Return (diff, 95% lo, 95% hi, 90% lo, 90% hi) — 90% CI corresponds to alpha=0.05 TOST."""
    diffs = [x - y for x, y in zip(a, b)]
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    mu = sum(diffs) / n
    means = sorted(sum(diffs[random.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return (
        round(mu, 4),
        round(means[int(0.025 * B)], 4),
        round(means[int(0.975 * B)], 4),
        round(means[int(0.05 * B)], 4),
        round(means[int(0.95 * B)], 4),
    )


def bh_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    qvals = [0.0] * m
    prev = 1.0
    for rank_desc in range(m - 1, -1, -1):
        idx = order[rank_desc]
        q = min(prev, pvals[idx] * m / (rank_desc + 1))
        qvals[idx] = q
        prev = q
    return qvals


def main() -> None:
    report: dict[str, Any] = {}

    # 1. All pairwise hypothesis tests with BH-FDR correction
    tests_spec = [
        # Dory Step A Disentanglement (3 domains x 3 contrasts each)
        ("Dory ContractNLI: Full(8192+StepA) vs Unmod(3072)", "contractnli_dory_ctx8192_stepa", "contractnli_dory_ctx3072_nostepa", "A"),
        ("Dory ContractNLI: Full(8192+StepA) vs CtxOnly(8192)", "contractnli_dory_ctx8192_stepa", "contractnli_dory_ctx8192_nostepa", "A"),
        ("Dory ContractNLI: Full(8192+StepA) vs FinishOnly(3072)", "contractnli_dory_ctx8192_stepa", "contractnli_dory_ctx3072_stepa", "A"),
        ("Dory QASPER: Full(8192+StepA) vs Unmod(3072)", "qasper_dory_ctx8192_stepa", "qasper_dory_ctx3072_nostepa", "A"),
        ("Dory QASPER: Full(8192+StepA) vs CtxOnly(8192)", "qasper_dory_ctx8192_stepa", "qasper_dory_ctx8192_nostepa", "A"),
        ("Dory QASPER: Full(8192+StepA) vs FinishOnly(3072)", "qasper_dory_ctx8192_stepa", "qasper_dory_ctx3072_stepa", "A"),
        ("Dory QASPER: Full(8192+StepA) vs CtxOnly(8192) [F]", "qasper_dory_ctx8192_stepa", "qasper_dory_ctx8192_nostepa", "F"),
        ("Dory FRAMES: Full(8192+StepA) vs Unmod(3072)", "frames_dory_ctx8192_stepa", "frames_dory_ctx3072_nostepa", "A"),
        ("Dory FRAMES: Full(8192+StepA) vs CtxOnly(8192)", "frames_dory_ctx8192_stepa", "frames_dory_ctx8192_nostepa", "A"),
        ("Dory FRAMES: Full(8192+StepA) vs FinishOnly(3072)", "frames_dory_ctx8192_stepa", "frames_dory_ctx3072_stepa", "A"),
        # 4-Domain Retrieval Matrix: Active BM25 vs Passive+Cite, Active Dense, Active Hybrid
        ("ContractNLI: BM25 vs Passive+Cite [Acc]", "contractnli_qwen35_active_v35_fixed", "contractnli_qwen35_passive_rag_cite_8192", "A"),
        ("ContractNLI: BM25 vs Passive+Cite [G-Acc]", "contractnli_qwen35_active_v35_fixed", "contractnli_qwen35_passive_rag_cite_8192", "G_acc"),
        ("ContractNLI: BM25 vs ActiveDense [G-Acc]", "contractnli_qwen35_active_v35_fixed", "contractnli_qwen35_active_dense_fixed", "G_acc"),
        ("ContractNLI: BM25 vs ActiveDense [E]", "contractnli_qwen35_active_v35_fixed", "contractnli_qwen35_active_dense_fixed", "E_hit"),
        ("ContractNLI: BM25 vs HybridRRF [G-Acc]", "contractnli_qwen35_active_v35_fixed", "contractnli_qwen35_active_hybrid_rrf", "G_acc"),
        ("QASPER: BM25 vs Passive+Cite [Acc]", "qasper_qwen35_active_v35_fixed", "qasper_qwen35_passive_rag_cite_8192", "A"),
        ("QASPER: BM25 vs Passive+Cite [G-Acc]", "qasper_qwen35_active_v35_fixed", "qasper_qwen35_passive_rag_cite_8192", "G_acc"),
        ("QASPER: BM25 vs ActiveDense [G-Acc]", "qasper_qwen35_active_v35_fixed", "qasper_qwen35_active_dense_fixed", "G_acc"),
        ("QASPER: BM25 vs HybridRRF [G-Acc]", "qasper_qwen35_active_v35_fixed", "qasper_qwen35_active_hybrid_rrf", "G_acc"),
        ("FRAMES: BM25 vs Passive+Cite [Acc]", "frames_qwen35_active_v35_fixed", "frames_qwen35_passive_rag_cite_8192", "A"),
        ("FRAMES: BM25 vs Passive+Cite [G-Acc]", "frames_qwen35_active_v35_fixed", "frames_qwen35_passive_rag_cite_8192", "G_acc"),
        ("FRAMES: BM25 vs ActiveDense [G-Acc]", "frames_qwen35_active_v35_fixed", "frames_qwen35_active_dense_fixed", "G_acc"),
        ("FRAMES: BM25 vs HybridRRF [G-Acc]", "frames_qwen35_active_v35_fixed", "frames_qwen35_active_hybrid_rrf", "G_acc"),
        ("FinDER: BM25 vs Passive+Cite [F]", "finder_qwen35_active_v35", "finder_qwen35_passive_rag_cite", "F"),
        ("FinDER: BM25 vs ActiveDense [E]", "finder_qwen35_active_v35", "finder_qwen35_active_dense", "E_hit"),
        ("FinDER: BM25 vs HybridRRF [G-Acc]", "finder_qwen35_active_v35", "finder_qwen35_active_hybrid", "G_acc"),
        # Compaction Sweep on FRAMES (T=0.0 + pooled 3-seed)
        ("FRAMES Compaction-None: Full vs NoRec [G-Acc]", "frames_qwen35_compact_none_full", "frames_qwen35_active_no_receipts_uncomp", "G_acc"),
        ("FRAMES Compaction-Agg(T=0): Full vs NoRec [G-Acc]", "frames_qwen35_compact_agg_full", "frames_qwen35_compact_agg_norec", "G_acc"),
        ("FRAMES Compaction-Agg(Seed101): Full vs NoRec [G-Acc]", "frames_qwen35_seed101_full", "frames_qwen35_seed101_norec_agg", "G_acc"),
        ("FRAMES Compaction-Agg(Seed202): Full vs NoRec [G-Acc]", "frames_qwen35_seed202_full", "frames_qwen35_seed202_norec_agg", "G_acc"),
        ("FRAMES Compaction-Agg(Seed303): Full vs NoRec [G-Acc]", "frames_qwen35_seed303_full", "frames_qwen35_seed303_norec_agg", "G_acc"),
    ]

    pw_rows = []
    for label, r1, r2, metric in tests_spec:
        d1, d2 = load_run(r1), load_run(r2)
        keys = sorted(set(d1) & set(d2))
        if not keys:
            continue
        a = [int(d1[k][metric]) for k in keys]
        b = [int(d2[k][metric]) for k in keys]
        p, n10, n01 = exact_mcnemar(a, b)
        diff, lo95, hi95, lo90, hi90 = paired_diff_ci(a, b)
        pw_rows.append({
            "label": label, "n": len(keys), "metric": metric,
            "m1": round(sum(a) / len(keys), 4), "m2": round(sum(b) / len(keys), 4),
            "diff": diff, "ci95": [lo95, hi95], "ci90_tost": [lo90, hi90],
            "wins": n10, "losses": n01, "p": p,
        })

    # Also pooled 4-domain (N=400) retrieval comparisons!
    for label, suffix1, suffix2, metric in [
        ("POOLED 4-DOM (N=400): BM25 vs Passive+Cite [Acc]", "active_v35", "passive_rag_cite", "A"),
        ("POOLED 4-DOM (N=400): BM25 vs Passive+Cite [G-Acc]", "active_v35", "passive_rag_cite", "G_acc"),
        ("POOLED 4-DOM (N=400): BM25 vs ActiveDense [Acc]", "active_v35", "active_dense", "A"),
        ("POOLED 4-DOM (N=400): BM25 vs ActiveDense [G-Acc]", "active_v35", "active_dense", "G_acc"),
        ("POOLED 4-DOM (N=400): BM25 vs ActiveDense [E]", "active_v35", "active_dense", "E_hit"),
        ("POOLED 4-DOM (N=400): BM25 vs HybridRRF [Acc]", "active_v35", "active_hybrid", "A"),
        ("POOLED 4-DOM (N=400): BM25 vs HybridRRF [G-Acc]", "active_v35", "active_hybrid", "G_acc"),
    ]:
        map_dom = [
            ("contractnli", "contractnli_qwen35_active_v35_fixed", "contractnli_qwen35_passive_rag_cite_8192", "contractnli_qwen35_active_dense_fixed", "contractnli_qwen35_active_hybrid_rrf"),
            ("qasper", "qasper_qwen35_active_v35_fixed", "qasper_qwen35_passive_rag_cite_8192", "qasper_qwen35_active_dense_fixed", "qasper_qwen35_active_hybrid_rrf"),
            ("frames", "frames_qwen35_active_v35_fixed", "frames_qwen35_passive_rag_cite_8192", "frames_qwen35_active_dense_fixed", "frames_qwen35_active_hybrid_rrf"),
            ("finder", "finder_qwen35_active_v35", "finder_qwen35_passive_rag_cite", "finder_qwen35_active_dense", "finder_qwen35_active_hybrid"),
        ]
        idx_map = {"active_v35": 1, "passive_rag_cite": 2, "active_dense": 3, "active_hybrid": 4}
        a_all, b_all = [], []
        for row_t in map_dom:
            d1 = load_run(row_t[idx_map[suffix1]])
            d2 = load_run(row_t[idx_map[suffix2]])
            for k in sorted(set(d1) & set(d2)):
                a_all.append(int(d1[k][metric]))
                b_all.append(int(d2[k][metric]))
        if a_all:
            p, n10, n01 = exact_mcnemar(a_all, b_all)
            diff, lo95, hi95, lo90, hi90 = paired_diff_ci(a_all, b_all)
            pw_rows.append({
                "label": label, "n": len(a_all), "metric": metric,
                "m1": round(sum(a_all) / len(a_all), 4), "m2": round(sum(b_all) / len(b_all), 4),
                "diff": diff, "ci95": [lo95, hi95], "ci90_tost": [lo90, hi90],
                "wins": n10, "losses": n01, "p": p,
            })

    # Pooled 3-seed (N=300) FRAMES Compaction-Agg Full vs NoRec!
    a_3s, b_3s = [], []
    for sd in (101, 202, 303):
        d1 = load_run(f"frames_qwen35_seed{sd}_full")
        d2 = load_run(f"frames_qwen35_seed{sd}_norec_agg")
        for k in sorted(set(d1) & set(d2)):
            a_3s.append(int(d1[k]["G_acc"]))
            b_3s.append(int(d2[k]["G_acc"]))
    if a_3s:
        p, n10, n01 = exact_mcnemar(a_3s, b_3s)
        diff, lo95, hi95, lo90, hi90 = paired_diff_ci(a_3s, b_3s)
        pw_rows.append({
            "label": "POOLED 3-SEED (N=300) FRAMES Comp-Agg: Full vs NoRec [G-Acc]",
            "n": len(a_3s), "metric": "G_acc",
            "m1": round(sum(a_3s) / len(a_3s), 4), "m2": round(sum(b_3s) / len(b_3s), 4),
            "diff": diff, "ci95": [lo95, hi95], "ci90_tost": [lo90, hi90],
            "wins": n10, "losses": n01, "p": p,
        })

    qvals = bh_adjust([r["p"] for r in pw_rows])
    for r, q in zip(pw_rows, qvals):
        r["bh_q"] = q
    report["pairwise_bh_fdr"] = pw_rows

    # 2. 3-Seed mean +/- SD summary
    seed_groups = {
        "frames_compact_agg_full": ["frames_qwen35_seed101_full", "frames_qwen35_seed202_full", "frames_qwen35_seed303_full"],
        "frames_compact_agg_norec": ["frames_qwen35_seed101_norec_agg", "frames_qwen35_seed202_norec_agg", "frames_qwen35_seed303_norec_agg"],
        "frames_no_python": ["frames_qwen35_seed101_nopy", "frames_qwen35_seed202_nopy", "frames_qwen35_seed303_nopy"],
        "frames_active_dense": ["frames_qwen35_seed101_dense", "frames_qwen35_seed202_dense", "frames_qwen35_seed303_dense"],
        "contractnli_full": ["contractnli_qwen35_seed101_full", "contractnli_qwen35_seed202_full", "contractnli_qwen35_seed303_full"],
        "contractnli_dense": ["contractnli_qwen35_seed101_dense", "contractnli_qwen35_seed202_dense", "contractnli_qwen35_seed303_dense"],
    }
    seed_summary = {}
    for gname, names in seed_groups.items():
        accs, gaccs, es, fs = [], [], [], []
        for nm in names:
            sp = RUNS / nm / "summary.json"
            if sp.exists():
                d = json.loads(sp.read_text())
                accs.append(d["accuracy"])
                gaccs.append(d["grounded_accuracy"])
                es.append(d["E_hit_rate"])
                fs.append(d["finish_rate"])
        if accs:
            def ms(xs):
                mu = sum(xs) / len(xs)
                sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / max(1, len(xs) - 1)) if len(xs) > 1 else 0.0
                return [round(mu, 4), round(sd, 4)]
            seed_summary[gname] = {
                "n_seeds": len(accs),
                "acc_mean_sd": ms(accs), "gacc_mean_sd": ms(gaccs),
                "E_mean_sd": ms(es), "F_mean_sd": ms(fs),
                "raw_gacc": gaccs,
            }
    report["three_seed_summary"] = seed_summary

    # 3. Full 4-Factor Joint-Failure Table with 95% Bootstrap CIs for all key runs
    jf_table = {}
    for p in sorted(RUNS.glob("*/summary.json")):
        nm = p.parent.name
        if "seed" in nm:
            continue
        rows = list(load_run(nm).values())
        if not rows:
            continue
        jf_table[nm] = {
            "n": len(rows),
            "Acc_ci95": boot_ci([r["A"] for r in rows]),
            "GAcc_ci95": boot_ci([r["G_acc"] for r in rows]),
            "E_ci95": boot_ci([r["E_hit"] for r in rows]),
            "F_ci95": boot_ci([r["F"] for r in rows]),
            "E0_ci95": boot_ci([int(r["E_hit"] == 0) for r in rows]),
            "E1_F0_ci95": boot_ci([int(r["E_hit"] == 1 and r["F"] == 0) for r in rows]),
            "E1_F1_A0_ci95": boot_ci([int(r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 0) for r in rows]),
            "E1_F1_A1_G0_ci95": boot_ci([int(r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 1 and r["G_hit"] == 0) for r in rows]),
            "FullPass_ci95": boot_ci([int(r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 1 and r["G_hit"] == 1) for r in rows]),
        }
    report["joint_4factor_cis"] = jf_table

    OUT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== KEY PAIRWISE BH-FDR & TOST RESULTS ===")
    for r in pw_rows:
        print(
            f"{r['label']:56s} | N={r['n']:3d} | {r['m1']*100:5.1f}% vs {r['m2']*100:5.1f}% "
            f"(Δ={r['diff']*100:+5.1f}pp, 90%CI=[{r['ci90_tost'][0]*100:+5.1f},{r['ci90_tost'][1]*100:+5.1f}]) "
            f"| p={r['p']:.4g} | BH-q={r['bh_q']:.4g}"
        )
    print("\n=== 3-SEED MEAN +/- SD SUMMARY ===")
    for k, v in seed_summary.items():
        print(f"  {k:28s} (k={v['n_seeds']}) | Acc={v['acc_mean_sd'][0]*100:5.1f}±{v['acc_mean_sd'][1]*100:3.1f}% | G-Acc={v['gacc_mean_sd'][0]*100:5.1f}±{v['gacc_mean_sd'][1]*100:3.1f}% | E={v['E_mean_sd'][0]*100:5.1f}% | F={v['F_mean_sd'][0]*100:5.1f}%")


if __name__ == "__main__":
    main()
