#!/usr/bin/env python3
import json
import math
from pathlib import Path
import numpy as np

V3 = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/sigir_v3")
RUNS = V3 / "runs"


def s(name):
    p = RUNS / name / "summary.json"
    return json.loads(p.read_text()) if p.exists() else {}


def load_rows(name):
    p = RUNS / name / "results.jsonl"
    if not p.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in open(p) if l.strip())}


def exact_mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n))


print("--- QWEN3.5 RETRIEVAL MATRIX COST/LATENCY (pooled N=550) ---")
arms = [
    "closed_book", "full_context", "passive_nothink", "passive_tokmatched",
    "generic_react", "active_bm25", "active_bm25_rerank",
    "active_qwen3_rerank", "active_bgem3_hybrid_rerank",
]
doms = ["financebench", "docfinqa", "contractnli", "qasper", "frames"]
for arm in arms:
    ns, accs, gaccs, fs, es, pt, ct, tc, ws, ss, gms = [], [], [], [], [], [], [], [], [], [], []
    for d in doms:
        x = s(f"{d}_qwen35_{arm}")
        if not x:
            continue
        n = x["N"]
        ns.append(n)
        accs.append(x["Acc"] * n)
        gaccs.append(x["G_acc"] * n)
        fs.append(x["F"] * n)
        es.append(x["E_hit"] * n)
        pt.append(x.get("mean_prompt_tokens", 0) * n)
        ct.append(x.get("mean_completion_tokens", 0) * n)
        tc.append(x.get("mean_tool_calls", 0) * n)
        ws.append(x.get("mean_wall_s", 0) * n)
        ss.append(x.get("mean_search_s", 0) * n)
        gms.append(x.get("mean_gpu_ms", 0) * n)
    N = sum(ns)
    if N:
        print(
            f"  {arm:27s} N={N:3d} | Acc={sum(accs)/N*100:5.1f}% G-Acc={sum(gaccs)/N*100:5.1f}% "
            f"F={sum(fs)/N*100:5.1f}% E={sum(es)/N*100:5.1f}% | pTok={sum(pt)/N:6.0f} cTok={sum(ct)/N:5.0f} "
            f"calls={sum(tc)/N:4.2f} search_ms={sum(ss)/N*1000:6.1f} gpu_ms={sum(gms)/N:6.1f} wall_s={sum(ws)/N:5.1f}"
        )

print("\n--- 4-FACTOR JOINT BREAKDOWN ON FINANCEBENCH-150 & DOCFINQA-100 ---")
for name in [
    "financebench_qwen35_generic_react", "financebench_qwen35_active_bm25", "financebench_qwen35_no_python",
    "financebench_qwen35_full_s101", "financebench_qwen35_norec_s101",
    "financebench_gemma4_generic_react", "financebench_gemma4_active_bm25",
    "financebench_lfm25_active_bm25", "financebench_qwen3_4b_active_bm25",
    "financebench_dory1_ctx3072_nostepa", "financebench_dory1_active_bm25",
    "financebench_dory2_k1_ctx3072_nostepa", "financebench_dory2_k1_ctx8192_stepa",
    "financebench_dory2_k2_ctx3072_nostepa", "financebench_dory2_k2_ctx8192_stepa",
    "financebench_dory2_k4_ctx3072_nostepa", "financebench_dory2_k4_ctx8192_stepa",
    "docfinqa_qwen35_generic_react", "docfinqa_qwen35_active_bm25", "docfinqa_gemma4_active_bm25",
    "docfinqa_lfm25_active_bm25", "docfinqa_qwen3_4b_active_bm25", "docfinqa_dory1_active_bm25",
]:
    x = s(name)
    if x:
        jf = x.get("joint_4factor", {})
        acc = x["Acc"] * 100
        gacc = x["G_acc"] * 100
        fv = x["F"] * 100
        ev = x["E_hit"] * 100
        py = x.get("mean_python_calls", 0)
        comp = x.get("compaction_rate", 0) * 100
        print(f"  {name:40s} Acc={acc:5.1f}% G={gacc:5.1f}% F={fv:5.1f}% E={ev:5.1f}% | 4F={jf} | py={py:.2f} comp={comp:.0f}%")

print("\n--- POOLED DIAG-CONFIGURED vs ALWAYS-ON vs REACT (3 non-finance domains N=300 each, & 4 domains N=450) ---")
for m in ["dory2_k1", "dory2_k2", "dory2_k4", "qwen3_4b"]:
    for label, dom_list in [("3-dom (N=300)", ["contractnli", "qasper", "frames"]), ("4-dom (N=450)", ["contractnli", "qasper", "frames", "financebench"])]:
        pa, pb, pr = {}, {}, {}
        for d in dom_list:
            nm_d = f"{d}_{m}_ctx8192_stepa" if d == "financebench" else f"{d}_{m}_diag_configured"
            ra = load_rows(nm_d)
            rb = load_rows(f"{d}_{m}_ctx8192_stepa")
            rr = load_rows(f"{d}_{m}_generic_react")
            for k in set(ra) & set(rb) & set(rr):
                pa[f"{d}:{k}"] = ra[k]
                pb[f"{d}:{k}"] = rb[k]
                pr[f"{d}:{k}"] = rr[k]
        N = len(pa)
        acc_d = sum(r["A"] for r in pa.values()) / N * 100
        g_d = sum(r["G_acc"] for r in pa.values()) / N * 100
        acc_a = sum(r["A"] for r in pb.values()) / N * 100
        g_a = sum(r["G_acc"] for r in pb.values()) / N * 100
        acc_r = sum(r["A"] for r in pr.values()) / N * 100
        g_r = sum(r["G_acc"] for r in pr.values()) / N * 100
        n10_g = sum(1 for k in pa if pa[k]["G_acc"] == 1 and pb[k]["G_acc"] == 0)
        n01_g = sum(1 for k in pa if pa[k]["G_acc"] == 0 and pb[k]["G_acc"] == 1)
        n10_a = sum(1 for k in pa if pa[k]["A"] == 1 and pb[k]["A"] == 0)
        n01_a = sum(1 for k in pa if pa[k]["A"] == 0 and pb[k]["A"] == 1)
        n10_r = sum(1 for k in pa if pa[k]["A"] == 1 and pr[k]["A"] == 0)
        n01_r = sum(1 for k in pa if pa[k]["A"] == 0 and pr[k]["A"] == 1)
        print(
            f"  {m:9s} {label}: ReAct={acc_r:5.1f}%/{g_r:5.1f}% | Always={acc_a:5.1f}%/{g_a:5.1f}% | Diag={acc_d:5.1f}%/{g_d:5.1f}% "
            f"| dAcc_vsAlw={acc_d-acc_a:+5.1f}pp(p={exact_mcnemar(n10_a,n01_a):.4g}) "
            f"| dG_vsAlw={g_d-g_a:+5.1f}pp(p={exact_mcnemar(n10_g,n01_g):.4g}) "
            f"| dAcc_vsReAct={acc_d-acc_r:+5.1f}pp(p={exact_mcnemar(n10_r,n01_r):.4g})"
        )

print("\n--- 2ND READER (Gemma-4-E4B) POOLED N=250 (FB-150 + FRAMES-100) PAIRED CONTRASTS ---")
for arm in ["generic_react", "active_bm25_rerank", "active_qwen3_rerank"]:
    pa, pb = {}, {}
    for d in ["financebench", "frames"]:
        ra = load_rows(f"{d}_gemma4_active_bm25")
        if not ra and d == "frames":
            p2 = V3.parent / "sigir_v2/runs/frames_gemma4_e4b_active_v35_fixed/results.jsonl"
            ra = {r["id"]: r for r in (json.loads(l) for l in open(p2) if l.strip())}
        rb = load_rows(f"{d}_gemma4_{arm}")
        for k in set(ra) & set(rb):
            pa[f"{d}:{k}"] = ra[k]
            pb[f"{d}:{k}"] = rb[k]
    N = len(pa)
    acc_a = sum(r["A"] for r in pa.values()) / N * 100
    acc_b = sum(r["A"] for r in pb.values()) / N * 100
    n10 = sum(1 for k in pa if pa[k]["A"] == 1 and pb[k]["A"] == 0)
    n01 = sum(1 for k in pa if pa[k]["A"] == 0 and pb[k]["A"] == 1)
    print(f"  Gemma4 BM25 ({acc_a:.1f}%) vs {arm:20s} ({acc_b:.1f}%): N={N}, delta={acc_a-acc_b:+.1f}pp, p={exact_mcnemar(n10,n01):.4g}")

print("\n--- COMPACTION RATES ON RECEIPTLEDGER SWEEPS ---")
for nm in [
    "financebench_qwen35_full_s101", "financebench_qwen35_norec_s101",
    "frames_qwen35_comp0_full_s101", "frames_qwen35_comp70_full_s101",
    "contractnli_dory2_k4_ctx8192_stepa", "qasper_dory2_k4_ctx8192_stepa",
    "contractnli_qwen3_4b_ctx8192_stepa", "qasper_qwen3_4b_ctx8192_stepa",
]:
    x = s(nm)
    if x:
        print(f"  {nm:38s}: comp={x.get('compaction_rate',0)*100:5.1f}%, calls={x.get('mean_tool_calls',0):.2f}, pTok={x.get('mean_prompt_tokens',0):.0f}")
