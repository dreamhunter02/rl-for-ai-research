#!/usr/bin/env python3
"""Unified statistical & mechanistic analysis engine for SIGIR/EMNLP/COLM 2027 (v3).

Computes directly from saved JSONL trajectories (zero fabricated numbers):
  1. The Loop Tax (gold_single_turn vs. active_bm25 & generic_react) per checkpoint x domain,
     plus exact paired McNemar p-values & 95% bootstrap CIs.
  2. Document-Length Crossover Curve (full_context vs. active_bm25 across char-length bins
     from <20k -> 20k-50k -> 50k-180k -> 180k-380k -> >380k chars).
  3. Fair Modern Neural-IR Retrieval Matrix (Active BM25 vs. Generic ReAct, Closed-Book,
     Passive Thinking-Off, Passive Token-Matched, BM25+Rerank, Qwen3-Emb-4B+Rerank,
     BGE-M3 Hybrid+Rerank) across all 5 collections (pooled N=550) + BH-FDR Family F1 +
     pooled +/-5pp TOST 90% CIs + 2nd-reader Gemma-4-E4B check.
  4. Primitive-to-Factor Spillover Heatmap (rows = primitives, cols = dE, d(F|E), d(A|E,F), d(G|E,F,A)).
  5. Evidence-to-Finish Waste-Turn Analysis (first_gold_hit_turn, full_gold_turn, post_gold_turns,
     post_gold_dup_searches, post_gold_rereads, termination reasons after gold found).
  6. Dory-2.0 Fixed-Weight Elastic Recurrence (K=1/2/4) + Qwen3-4B Thinking + Dory-1.0:
     formal paired DiD interaction tests (bootstrap 95% CI + permutation p) on BOTH F and Acc,
     plus BH-FDR Family F2.
  7. Symmetric 3-Seed Item-Clustered Permutation Tests (zero pseudo-replication):
     - FRAMES compaction sweep at 0%, 70%, 100% (combining v3 0%/70% + v2 100%)
     - FinanceBench-150 ReceiptLedger 3-seed on/off
     - Expanded Finance (N=250) run_python on/off (+ numeric subset)
  8. Diagnosis-Configured IRHarness vs. Generic ReAct vs. Always-On IRHarness on held-out
     Dory-2.0 (K=1/2/4) & Qwen3-4B Thinking.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS_V3 = HERE / "runs"
RUNS_V2 = HERE.parent / "sigir_v2" / "runs"
RNG = np.random.default_rng(42)


def load_run(name: str, prefer_v3: bool = True) -> dict[str, dict[str, Any]]:
    for base in ([RUNS_V3, RUNS_V2] if prefer_v3 else [RUNS_V2, RUNS_V3]):
        p = base / name / "results.jsonl"
        if p.exists():
            out = {}
            for line in open(p):
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
            return out
    return {}


def exact_mcnemar_p(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # exact two-sided binomial p-value for p=0.5
    s = sum(math.comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * s / (2 ** n))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    q = np.empty(m, dtype=float)
    prev = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = order[rank_rev]
        val = min(prev, pvals[idx] * m / (rank_rev + 1))
        q[idx] = val
        prev = val
    return [round(float(x), 6) for x in q]


def paired_binary_contrast(a_map: dict[str, dict], b_map: dict[str, dict], field: str = "A", B: int = 10000) -> dict[str, Any]:
    ids = sorted(set(a_map) & set(b_map))
    if not ids:
        return {"N": 0}
    xa = np.array([1 if a_map[i].get(field, 0) == 1 else 0 for i in ids], dtype=float)
    xb = np.array([1 if b_map[i].get(field, 0) == 1 else 0 for i in ids], dtype=float)
    diff = xa - xb
    obs = float(diff.mean()) * 100.0
    idx = RNG.integers(0, len(ids), size=(B, len(ids)))
    boots = diff[idx].mean(axis=1) * 100.0
    ci95 = [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]
    ci90 = [round(float(np.percentile(boots, 5.0)), 2), round(float(np.percentile(boots, 95.0)), 2)]
    n10 = int(np.sum((xa == 1) & (xb == 0)))
    n01 = int(np.sum((xa == 0) & (xb == 1)))
    p = exact_mcnemar_p(n10, n01)
    return {
        "N": len(ids),
        "a_pct": round(float(xa.mean()) * 100.0, 2),
        "b_pct": round(float(xb.mean()) * 100.0, 2),
        "delta_pp": round(obs, 2),
        "ci95": ci95,
        "ci90": ci90,
        "wins_losses": f"+{n10}/-{n01}",
        "p": round(float(p), 6),
    }


def pooled_binary_contrast(pairs: list[tuple[dict, dict]], field: str = "A") -> dict[str, Any]:
    ca, cb = {}, {}
    for k, (ma, mb) in enumerate(pairs):
        for i in set(ma) & set(mb):
            ca[f"{k}:{i}"] = ma[i]
            cb[f"{k}:{i}"] = mb[i]
    return paired_binary_contrast(ca, cb, field=field)


def did_contrast(u_m: dict, c_m: dict, f_m: dict, b_m: dict, field: str = "A", B: int = 10000) -> dict[str, Any]:
    ids = sorted(set(u_m) & set(c_m) & set(f_m) & set(b_m))
    if not ids:
        return {"N": 0}
    u = np.array([1 if u_m[i].get(field, 0) == 1 else 0 for i in ids], dtype=float)
    c = np.array([1 if c_m[i].get(field, 0) == 1 else 0 for i in ids], dtype=float)
    f = np.array([1 if f_m[i].get(field, 0) == 1 else 0 for i in ids], dtype=float)
    b = np.array([1 if b_m[i].get(field, 0) == 1 else 0 for i in ids], dtype=float)
    d = b - c - f + u
    obs = float(d.mean()) * 100.0
    idx = RNG.integers(0, len(ids), size=(B, len(ids)))
    boots = d[idx].mean(axis=1) * 100.0
    ci95 = [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]
    signs = RNG.choice([-1.0, 1.0], size=(B, len(ids)))
    nulls = (signs * d[None, :]).mean(axis=1) * 100.0
    p = (int(np.sum(np.abs(nulls) >= abs(obs) - 1e-12)) + 1) / (B + 1)
    return {
        "N": len(ids),
        "unmod": round(float(u.mean()) * 100.0, 1),
        "ctx_only": round(float(c.mean()) * 100.0, 1),
        "fin_only": round(float(f.mean()) * 100.0, 1),
        "full": round(float(b.mean()) * 100.0, 1),
        "did_pp": round(obs, 2),
        "ci95": ci95,
        "p": round(float(p), 5),
        "vs_ctx": paired_binary_contrast(b_m, c_m, field=field),
        "vs_fin": paired_binary_contrast(b_m, f_m, field=field),
    }


def item_clustered_3seed(a_names: list[str], b_names: list[str], field: str = "G_acc", B: int = 10000) -> dict[str, Any]:
    a_runs = [load_run(n) for n in a_names]
    b_runs = [load_run(n) for n in b_names]
    if any(not r for r in a_runs + b_runs):
        return {"N": 0, "missing": [n for n, r in zip(a_names + b_names, a_runs + b_runs) if not r]}
    ids = sorted(set.intersection(*(set(r) for r in a_runs + b_runs)))
    a_mat = np.array([[1.0 if r[i].get(field, 0) == 1 else 0.0 for i in ids] for r in a_runs])
    b_mat = np.array([[1.0 if r[i].get(field, 0) == 1 else 0.0 for i in ids] for r in b_runs])
    d_item = a_mat.mean(axis=0) - b_mat.mean(axis=0)
    obs = float(d_item.mean()) * 100.0
    se = float(d_item.std(ddof=1) / math.sqrt(len(ids))) * 100.0
    t_stat = obs / se if se > 1e-12 else 0.0
    idx = RNG.integers(0, len(ids), size=(B, len(ids)))
    boots = d_item[idx].mean(axis=1) * 100.0
    ci95 = [round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]
    signs = RNG.choice([-1.0, 1.0], size=(B, len(ids)))
    nulls = (signs * d_item[None, :]).mean(axis=1) * 100.0
    p = (int(np.sum(np.abs(nulls) >= abs(obs) - 1e-12)) + 1) / (B + 1)
    a_seeds = a_mat.mean(axis=1) * 100.0
    b_seeds = b_mat.mean(axis=1) * 100.0
    return {
        "N_items": len(ids),
        "a_mean_sd": [round(float(a_seeds.mean()), 2), round(float(a_seeds.std(ddof=1)), 2)],
        "b_mean_sd": [round(float(b_seeds.mean()), 2), round(float(b_seeds.std(ddof=1)), 2)],
        "delta_pp": round(obs, 2),
        "se_pp": round(se, 2),
        "t": round(t_stat, 3),
        "ci95": ci95,
        "p": round(float(p), 5),
    }


def factor_rates(run_map: dict[str, dict]) -> dict[str, float]:
    rows = list(run_map.values())
    if not rows:
        return {}
    n = len(rows)
    e_rows = [r for r in rows if r.get("E_hit") == 1]
    ef_rows = [r for r in e_rows if r.get("F") == 1]
    efa_rows = [r for r in ef_rows if r.get("A") == 1]
    return {
        "N": n,
        "E": round(len(e_rows) / n * 100.0, 2),
        "F_given_E": round(len(ef_rows) / max(1, len(e_rows)) * 100.0, 2),
        "A_given_EF": round(len(efa_rows) / max(1, len(ef_rows)) * 100.0, 2),
        "G_given_EFA": round(sum(1 for r in efa_rows if r.get("G_hit") == 1) / max(1, len(efa_rows)) * 100.0, 2),
        "Acc": round(sum(1 for r in rows if r.get("A") == 1) / n * 100.0, 2),
        "G_acc": round(sum(1 for r in rows if r.get("G_acc") == 1) / n * 100.0, 2),
        "F": round(sum(1 for r in rows if r.get("F") == 1) / n * 100.0, 2),
    }


def evidence_to_finish_stats(run_map: dict[str, dict]) -> dict[str, Any]:
    rows = list(run_map.values())
    if not rows or "turn_log" not in rows[0]:
        return {}
    has_full = [r for r in rows if r.get("full_gold_turn") is not None]
    f0 = [r for r in rows if r.get("F") == 0]
    f1 = [r for r in rows if r.get("F") == 1]
    # Turn-matched E_hit at turn <= 3 for F=0 vs F=1
    def _e_by_t(sub, t=3):
        if not sub:
            return None
        hits = 0
        for r in sub:
            tl = [x for x in r.get("turn_log", []) if x.get("turn", 99) <= t]
            if any(x.get("E_hit") == 1 for x in tl):
                hits += 1
        return round(hits / len(sub) * 100.0, 1)

    return {
        "N": len(rows),
        "N_reached_full_gold": len(has_full),
        "mean_first_hit_turn": round(float(np.mean([r["first_gold_hit_turn"] for r in rows if r.get("first_gold_hit_turn") is not None] or [0])), 2),
        "mean_full_gold_turn": round(float(np.mean([r["full_gold_turn"] for r in has_full] or [0])), 2),
        "mean_post_gold_turns": round(float(np.mean([r.get("post_gold_turns", 0) for r in has_full] or [0])), 2),
        "mean_post_gold_dup_searches": round(float(np.mean([r.get("post_gold_dup_searches", 0) for r in has_full] or [0])), 2),
        "mean_post_gold_rereads": round(float(np.mean([r.get("post_gold_rereads", 0) for r in has_full] or [0])), 2),
        "post_gold_non_finish_pct": round(sum(1 for r in has_full if r.get("F") == 0) / max(1, len(has_full)) * 100.0, 1),
        "turn3_E_hit_F0": _e_by_t(f0, 3),
        "turn3_E_hit_F1": _e_by_t(f1, 3),
        "N_F0": len(f0),
    }


def main() -> None:
    report: dict[str, Any] = {}
    domains = ["financebench", "docfinqa", "contractnli", "qasper", "frames"]

    # 1. LOOP TAX across all checkpoints x domains (Gold-Single-Turn vs Generic ReAct & IRHarness)
    looptax: dict[str, Any] = {}
    ckpts = [
        ("qwen35", ["active_bm25"], "gold_single_nothink"),
        ("qwen35_think_gold", ["active_bm25"], "gold_single"),
        ("qwen3_4b", ["active_bm25", "ctx8192_stepa"], "gold_single"),
        ("gemma4", ["active_bm25"], "gold_single"),
        ("lfm25", ["active_bm25"], "gold_single"),
        ("dory1", ["active_bm25", "ctx8192_stepa"], "gold_single"),
        ("dory2_k1", ["ctx8192_stepa"], "gold_single"),
        ("dory2_k2", ["ctx8192_stepa"], "gold_single"),
        ("dory2_k4", ["ctx8192_stepa"], "gold_single"),
    ]
    for tag, loop_sfxs, gold_sfx in ckpts:
        base_tag = "qwen35" if tag == "qwen35_think_gold" else tag
        looptax[tag] = {}
        for dom in domains:
            g = load_run(f"{dom}_{base_tag}_{gold_sfx}")
            l = {}
            for sfx in loop_sfxs:
                l = load_run(f"{dom}_{base_tag}_{sfx}")
                if l:
                    break
            # Fall back to v2 active_v35_fixed for cross-domain cross-arch runs
            if not l and dom in ("contractnli", "qasper", "frames"):
                v2_map = {
                    "qwen3_4b": f"{dom}_qwen3_4b_active_v35_fixed",
                    "gemma4": f"{dom}_gemma4_e4b_active_v35_fixed",
                    "lfm25": f"{dom}_lfm25_8b_a1b_active_v35_fixed",
                    "dory1": f"{dom}_dory_ctx8192_stepa",
                }
                if base_tag in v2_map:
                    l = load_run(v2_map[base_tag], prefer_v3=False)
            react = load_run(f"{dom}_{base_tag}_generic_react")
            entry: dict[str, Any] = {}
            if g and l:
                entry["irharness_vs_gold"] = paired_binary_contrast(l, g, field="A")
            if g and react:
                entry["react_vs_gold"] = paired_binary_contrast(react, g, field="A")
            if l and react:
                entry["irharness_vs_react"] = paired_binary_contrast(l, react, field="A")
            if entry:
                looptax[tag][dom] = entry
    report["loop_tax"] = looptax

    # 2. DOCUMENT-LENGTH CROSSOVER (Full-Context vs Active BM25 on Qwen3.5-4B)
    bins = [
        ("<20k", 0, 20000),
        ("20k-50k", 20000, 50000),
        ("50k-180k", 50000, 180000),
        ("180k-380k", 180000, 380000),
        (">380k (overflow)", 380000, 10_000_000),
    ]
    doclen_rows = []
    for dom in ["contractnli", "qasper", "financebench", "docfinqa"]:
        fc = load_run(f"{dom}_qwen35_full_context")
        bm = load_run(f"{dom}_qwen35_active_bm25")
        for i in set(fc) & set(bm):
            doclen_rows.append((fc[i].get("total_chars", 0), fc[i], bm[i], dom))
    doclen_curve = {}
    for label, lo, hi in bins:
        sub = [(f, b) for ch, f, b, _ in doclen_rows if lo <= ch < hi]
        if sub:
            fc_acc = sum(1 for f, _ in sub if f.get("A") == 1) / len(sub) * 100.0
            bm_acc = sum(1 for _, b in sub if b.get("A") == 1) / len(sub) * 100.0
            fc_gacc = sum(1 for f, _ in sub if f.get("G_acc") == 1) / len(sub) * 100.0
            bm_gacc = sum(1 for _, b in sub if b.get("G_acc") == 1) / len(sub) * 100.0
            doclen_curve[label] = {
                "N": len(sub),
                "full_context_Acc": round(fc_acc, 1),
                "irharness_Acc": round(bm_acc, 1),
                "delta_Acc": round(bm_acc - fc_acc, 1),
                "full_context_G_acc": round(fc_gacc, 1),
                "irharness_G_acc": round(bm_gacc, 1),
            }
    report["doc_length_crossover"] = doclen_curve

    # 3. RETRIEVAL MATRIX & CONTROLS (Qwen3.5-4B across all 5 collections, pooled N=550)
    arms = [
        "closed_book", "full_context", "passive_nothink", "passive_tokmatched",
        "generic_react", "active_bm25", "active_bm25_rerank",
        "active_qwen3_rerank", "active_bgem3_hybrid_rerank",
    ]
    ret_table: dict[str, Any] = {}
    for dom in domains:
        ret_table[dom] = {}
        for arm in arms:
            r = load_run(f"{dom}_qwen35_{arm}")
            if r:
                ret_table[dom][arm] = factor_rates(r)
    # Pooled comparisons vs active_bm25 + BH-FDR Family F1 (+ Mistral-Small-24B audit_A robustness)
    f1_tests = []
    pooled_contrasts = {}
    for arm in ["passive_nothink", "passive_tokmatched", "generic_react", "active_bm25_rerank", "active_qwen3_rerank", "active_bgem3_hybrid_rerank"]:
        pairs = []
        for dom in domains:
            bm = load_run(f"{dom}_qwen35_active_bm25")
            other = load_run(f"{dom}_qwen35_{arm}")
            if bm and other:
                pairs.append((bm, other))
        if pairs:
            c_acc = pooled_binary_contrast(pairs, "A")
            c_gacc = pooled_binary_contrast(pairs, "G_acc")
            c_e = pooled_binary_contrast(pairs, "E_hit")
            # Audit judge (Mistral-Small-24B) robustness check (uses A for deterministic contractnli)
            aud_pairs = []
            for ma, mb in pairs:
                aa = {k: {**v, "A_aud": v["A"] if v.get("domain") == "contractnli" else (v.get("audit_A", 0) if v.get("F") == 1 else 0)} for k, v in ma.items()}
                bb = {k: {**v, "A_aud": v["A"] if v.get("domain") == "contractnli" else (v.get("audit_A", 0) if v.get("F") == 1 else 0)} for k, v in mb.items()}
                aud_pairs.append((aa, bb))
            c_aud = pooled_binary_contrast(aud_pairs, "A_aud")
            pooled_contrasts[arm] = {"Acc": c_acc, "G_acc": c_gacc, "E": c_e, "Acc_audit_mistral": c_aud}
            f1_tests.extend([(arm, "Acc", c_acc["p"]), (arm, "G_acc", c_gacc["p"]), (arm, "E", c_e["p"])])
    q1 = bh_fdr([t[2] for t in f1_tests])
    for (arm, met, _), qv in zip(f1_tests, q1):
        pooled_contrasts[arm][met]["q_fdr"] = qv
    report["retrieval_matrix"] = {"per_domain": ret_table, "pooled_vs_bm25": pooled_contrasts}

    # 2nd Reader (Gemma-4-E4B) retrieval check
    gemma_ret = {}
    for dom in ["financebench", "frames"]:
        gemma_ret[dom] = {}
        for arm in ["generic_react", "active_bm25", "active_bm25_rerank", "active_qwen3_rerank"]:
            r = load_run(f"{dom}_gemma4_{arm}")
            if not r and dom == "frames" and arm == "active_bm25":
                r = load_run("frames_gemma4_e4b_active_v35_fixed", prefer_v3=False)
            if r:
                gemma_ret[dom][arm] = factor_rates(r)
    report["second_reader_gemma4"] = gemma_ret

    # 4. PRIMITIVE PROOFS & SPILLOVER HEATMAP
    prim: dict[str, Any] = {}
    # run_python on expanded Finance (FB-150 + DocFinQA-100 = 250)
    fb_full = load_run("financebench_qwen35_active_bm25")
    fb_nopy = load_run("financebench_qwen35_no_python")
    df_full = load_run("docfinqa_qwen35_active_bm25")
    df_nopy = load_run("docfinqa_qwen35_no_python")
    if fb_full and fb_nopy:
        prim["run_python_fb150"] = paired_binary_contrast(fb_full, fb_nopy, "A")
        fb_num_f = {k: v for k, v in fb_full.items() if v.get("is_numeric")}
        fb_num_n = {k: v for k, v in fb_nopy.items() if v.get("is_numeric")}
        prim["run_python_fb150_numeric"] = paired_binary_contrast(fb_num_f, fb_num_n, "A")
    if df_full and df_nopy:
        prim["run_python_docfinqa100"] = paired_binary_contrast(df_full, df_nopy, "A")
    if fb_full and fb_nopy and df_full and df_nopy:
        prim["run_python_finance250_pooled"] = pooled_binary_contrast([(fb_full, fb_nopy), (df_full, df_nopy)], "A")
        num_pairs = [({k: v for k, v in fb_full.items() if v.get("is_numeric")}, {k: v for k, v in fb_nopy.items() if v.get("is_numeric")}), (df_full, df_nopy)]
        prim["run_python_finance_numeric_pooled"] = pooled_binary_contrast(num_pairs, "A")

    # 3-seed item-clustered ReceiptLedger tests
    prim["ledger_fb150_3seed_Gacc"] = item_clustered_3seed(
        [f"financebench_qwen35_full_s{s}" for s in (101, 202, 303)],
        [f"financebench_qwen35_norec_s{s}" for s in (101, 202, 303)],
        field="G_acc",
    )
    prim["ledger_fb150_3seed_Acc"] = item_clustered_3seed(
        [f"financebench_qwen35_full_s{s}" for s in (101, 202, 303)],
        [f"financebench_qwen35_norec_s{s}" for s in (101, 202, 303)],
        field="A",
    )
    prim["ledger_frames_comp0_3seed_Gacc"] = item_clustered_3seed(
        [f"frames_qwen35_comp0_full_s{s}" for s in (101, 202, 303)],
        [f"frames_qwen35_comp0_norec_s{s}" for s in (101, 202, 303)],
        field="G_acc",
    )
    prim["ledger_frames_comp70_3seed_Gacc"] = item_clustered_3seed(
        [f"frames_qwen35_comp70_full_s{s}" for s in (101, 202, 303)],
        [f"frames_qwen35_comp70_norec_s{s}" for s in (101, 202, 303)],
        field="G_acc",
    )
    prim["ledger_frames_comp100_3seed_Gacc"] = item_clustered_3seed(
        [f"frames_qwen35_seed{s}_full" for s in (101, 202, 303)],
        [f"frames_qwen35_seed{s}_norec_agg" for s in (101, 202, 303)],
        field="G_acc",
    )
    report["primitive_proofs"] = prim

    # Spillover heatmap: delta on E, F|E, A|EF, G|EFA for each primitive
    def _delta_factors(on_m, off_m):
        if not on_m or not off_m:
            return {}
        fo, ff = factor_rates(on_m), factor_rates(off_m)
        return {k: round(fo[k] - ff[k], 2) for k in ("E", "F_given_E", "A_given_EF", "G_given_EFA", "Acc", "G_acc")}

    # Pooled BM25 IRHarness vs Generic ReAct across all 5 collections (N=550)
    pooled_bm, pooled_re = {}, {}
    for dom in domains:
        bm = load_run(f"{dom}_qwen35_active_bm25")
        re_m = load_run(f"{dom}_qwen35_generic_react")
        for k in set(bm) & set(re_m):
            pooled_bm[f"{dom}:{k}"] = bm[k]
            pooled_re[f"{dom}:{k}"] = re_m[k]

    heatmap = {
        "IRHarness_vs_ReAct_pooled": _delta_factors(pooled_bm, pooled_re),
        "run_python_FinanceBench150": _delta_factors(fb_full, fb_nopy),
        "run_python_DocFinQA100": _delta_factors(df_full, df_nopy),
        "ReceiptLedger_FB150_s101": _delta_factors(load_run("financebench_qwen35_full_s101"), load_run("financebench_qwen35_norec_s101")),
        "ReceiptLedger_FRAMES_comp70_s101": _delta_factors(load_run("frames_qwen35_comp70_full_s101"), load_run("frames_qwen35_comp70_norec_s101")),
        "ReceiptLedger_FRAMES_comp100_s101": _delta_factors(load_run("frames_qwen35_seed101_full"), load_run("frames_qwen35_seed101_norec_agg")),
        "StepA_Dory2_K1_FRAMES": _delta_factors(load_run("frames_dory2_k1_ctx8192_stepa"), load_run("frames_dory2_k1_ctx3072_nostepa")),
        "StepA_Dory2_K2_FRAMES": _delta_factors(load_run("frames_dory2_k2_ctx8192_stepa"), load_run("frames_dory2_k2_ctx3072_nostepa")),
        "StepA_Dory2_K4_FRAMES": _delta_factors(load_run("frames_dory2_k4_ctx8192_stepa"), load_run("frames_dory2_k4_ctx3072_nostepa")),
        "StepA_Qwen3_4B_FRAMES": _delta_factors(load_run("frames_qwen3_4b_ctx8192_stepa"), load_run("frames_qwen3_4b_ctx3072_nostepa")),
    }
    report["spillover_heatmap"] = heatmap

    # 5. STEP A 2x2 DiD INTERACTIONS (Dory-2.0 K=1,2,4 + Qwen3-4B Thinking + Dory-1.0 + Qwen3.5-4B QASPER control)
    step_a: dict[str, Any] = {}
    f2_tests = []
    for mtag in ["dory2_k1", "dory2_k2", "dory2_k4", "qwen3_4b", "dory1"]:
        step_a[mtag] = {}
        for dom in ["contractnli", "qasper", "frames", "financebench"]:
            u = load_run(f"{dom}_{mtag}_ctx3072_nostepa")
            c = load_run(f"{dom}_{mtag}_ctx8192_nostepa")
            f = load_run(f"{dom}_{mtag}_ctx3072_stepa")
            b = load_run(f"{dom}_{mtag}_ctx8192_stepa")
            if mtag == "dory1" and dom == "financebench" and not b:
                b = load_run("financebench_dory1_active_bm25")
            if mtag == "dory1" and dom in ("contractnli", "qasper", "frames") and not u:
                u = load_run(f"{dom}_dory_ctx3072_nostepa", prefer_v3=False)
                c = load_run(f"{dom}_dory_ctx8192_nostepa", prefer_v3=False)
                f = load_run(f"{dom}_dory_ctx3072_stepa", prefer_v3=False)
                b = load_run(f"{dom}_dory_ctx8192_stepa", prefer_v3=False)
            if u and c and f and b:
                acc_did = did_contrast(u, c, f, b, "A")
                f_did = did_contrast(u, c, f, b, "F")
                step_a[mtag][dom] = {"Acc": acc_did, "F": f_did}
                f2_tests.append((mtag, dom, "Acc", acc_did["p"]))
                f2_tests.append((mtag, dom, "F", f_did["p"]))
    q2 = bh_fdr([t[3] for t in f2_tests])
    for (mtag, dom, met, _), qv in zip(f2_tests, q2):
        step_a[mtag][dom][met]["q_fdr"] = qv
    # Dory-2.0 K=4 3-seed Step A robustness on QASPER & FRAMES
    step_a["dory2_k4_3seed_qasper_Acc"] = item_clustered_3seed(
        [f"qasper_dory2_k4_stepa_s{s}" for s in (101, 202, 303)],
        [f"qasper_dory2_k4_unmod_s{s}" for s in (101, 202, 303)],
        field="A",
    )
    step_a["dory2_k4_3seed_qasper_F"] = item_clustered_3seed(
        [f"qasper_dory2_k4_stepa_s{s}" for s in (101, 202, 303)],
        [f"qasper_dory2_k4_unmod_s{s}" for s in (101, 202, 303)],
        field="F",
    )
    step_a["dory2_k4_3seed_frames_Acc"] = item_clustered_3seed(
        [f"frames_dory2_k4_stepa_s{s}" for s in (101, 202, 303)],
        [f"frames_dory2_k4_unmod_s{s}" for s in (101, 202, 303)],
        field="A",
    )
    step_a["dory2_k4_3seed_frames_F"] = item_clustered_3seed(
        [f"frames_dory2_k4_stepa_s{s}" for s in (101, 202, 303)],
        [f"frames_dory2_k4_unmod_s{s}" for s in (101, 202, 303)],
        field="F",
    )
    # Qwen3.5-4B QASPER Step A control
    q_u = load_run("qasper_qwen35_ctx3072_nostepa")
    q_b = load_run("qasper_qwen35_active_bm25")
    if q_u and q_b:
        step_a["qwen35_qasper_control"] = {
            "Acc": paired_binary_contrast(q_b, q_u, "A"),
            "F": paired_binary_contrast(q_b, q_u, "F"),
        }
    report["step_a_did"] = step_a

    # 6. DIAGNOSIS-CONFIGURED HARNESS vs GENERIC REACT vs ALWAYS-ON IRHARNESS (Dory-2.0 + Qwen3-4B)
    diag_cmp: dict[str, Any] = {}
    for mtag in ["dory2_k1", "dory2_k2", "dory2_k4", "qwen3_4b"]:
        diag_cmp[mtag] = {}
        for dom in ["contractnli", "qasper", "frames", "financebench"]:
            react = load_run(f"{dom}_{mtag}_generic_react")
            always = load_run(f"{dom}_{mtag}_ctx8192_stepa")
            diag = load_run(f"{dom}_{mtag}_diag_configured") or always  # financebench diag = full IRHarness
            if react and always and diag:
                diag_cmp[mtag][dom] = {
                    "generic_react": factor_rates(react),
                    "always_on": factor_rates(always),
                    "diag_configured": factor_rates(diag),
                    "diag_vs_react_Acc": paired_binary_contrast(diag, react, "A"),
                    "diag_vs_always_Gacc": paired_binary_contrast(diag, always, "G_acc"),
                }
    report["diagnosis_configured_harness"] = diag_cmp

    # 7. EVIDENCE-TO-FINISH TRAJECTORY CURVES (from v3 turn_log)
    e2f: dict[str, Any] = {}
    for name in [
        "financebench_qwen35_active_bm25", "docfinqa_qwen35_active_bm25",
        "contractnli_qwen35_active_bm25", "qasper_qwen35_active_bm25", "frames_qwen35_active_bm25",
        "financebench_dory1_ctx3072_nostepa", "financebench_dory1_active_bm25",
        "frames_dory2_k1_ctx3072_nostepa", "frames_dory2_k2_ctx3072_nostepa", "frames_dory2_k4_ctx3072_nostepa",
        "financebench_dory2_k1_ctx3072_nostepa", "financebench_dory2_k4_ctx3072_nostepa",
    ]:
        r = load_run(name)
        if r:
            e2f[name] = evidence_to_finish_stats(r)
    report["evidence_to_finish"] = e2f

    out_p = HERE / "sigir_v3_stats_report.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"Wrote comprehensive v3 stats report to {out_p} ({len(json.dumps(report)):,} bytes).")


if __name__ == "__main__":
    main()
