#!/usr/bin/env python3
"""
SIGIR 2027 Strong-Accept Sprint (v4) — Master Statistical Analysis & Hard-Freeze Script.
Computes all verified tables, 95% CIs, Holm-Bonferroni corrected item-clustered permutation tests,
exact McNemar tests, deterministic Det-326 (1% / Exact / 5%) rescoring, Dual-Judge Both/Either bounds,
and Public FinanceBench N=2,400 human-judge calibration.
"""
from __future__ import annotations

import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

BASE = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch")
V3_RUNS = BASE / "sigir_v3" / "runs"
V4_RUNS = BASE / "sigir_v4" / "runs"
V4_DATA = BASE / "sigir_v4_data"
sys.path.insert(0, str(V4_DATA))
from run_t11_rescore import numeric_equiv  # type: ignore

SEEDS = [101, 202, 303]
ALL5 = ["contractnli", "qasper", "frames", "financebench", "docfinqa"]
TAB8_DOMS = ["contractnli", "qasper", "frames", "financebench"]


def load_rows(path: Path) -> list[dict[str, Any]]:
    rp = path / "results.jsonl"
    if not rp.exists():
        return []
    return [json.loads(l) for l in open(rp) if l.strip()]


def load_summary(path: Path) -> dict[str, Any]:
    sp = path / "summary.json"
    return json.loads(sp.read_text()) if sp.exists() else {}


def row_det_pass(r: dict[str, Any], rel_tol: float = 0.01, exact_round: bool = False) -> int | None:
    dom = r["domain"]
    if dom == "contractnli":
        return 1 if r.get("A") == 1 else 0
    if dom in ("financebench", "docfinqa"):
        if dom == "financebench" and not r.get("is_numeric"):
            return None
        if r.get("F") != 1 or not r.get("pred_answer"):
            return 0
        return numeric_equiv(r.get("gold_answer", ""), r.get("pred_answer", ""), rel_tol=rel_tol, exact_round=exact_round)
    return None


def row_both_either(r: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return (A_both, A_either, G_both, G_either)."""
    a = int(max(0, r.get("A", 0)))
    if "audit_A" in r:
        b = int(max(0, r["audit_A"]))
    else:
        b = a  # deterministic domain (contractnli) or F=0
    ab = int(a and b)
    ae = int(a or b)
    gh = int(r.get("G_hit", 0))
    f = int(r.get("F", 0))
    return ab, ae, int(f and ab and gh), int(f and ae and gh)


def exact_mcnemar(a: list[int], b: list[int]) -> dict[str, Any]:
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    k = n10 + n01
    if k == 0:
        p = 1.0
    else:
        m = min(n10, n01)
        p = min(1.0, 2.0 * sum(math.comb(k, i) for i in range(m + 1)) * (0.5 ** k))
    diff_pp = 100.0 * (sum(a) - sum(b)) / max(1, len(a))
    return {"diff_pp": round(diff_pp, 2), "n10": n10, "n01": n01, "p": round(p, 6)}


def item_clustered_perm_test(item_diffs: list[float], n_perm: int = 20000, seed: int = 42) -> dict[str, Any]:
    """Two-sided exact sign-flip permutation test over item-level mean differences + bootstrap 95% CI."""
    arr = np.asarray(item_diffs, dtype=np.float64)
    n = len(arr)
    obs = float(arr.mean())
    rng = np.random.default_rng(seed)
    # Chunked sign-flips for speed and low memory
    ge = 0
    chunk = 2000
    done = 0
    while done < n_perm:
        c = min(chunk, n_perm - done)
        signs = rng.choice([-1.0, 1.0], size=(c, n))
        means = (signs * arr[None, :]).mean(axis=1)
        ge += int(np.sum(np.abs(means) >= abs(obs) - 1e-12))
        done += c
    p = (ge + 1) / (n_perm + 1)
    # Bootstrap 95% CI over items
    idx = rng.integers(0, n, size=(4000, n))
    bmeans = arr[idx].mean(axis=1)
    lo, hi = np.percentile(bmeans, [2.5, 97.5])
    return {
        "N_items": n,
        "diff_pp": round(100.0 * obs, 2),
        "ci95_pp": [round(100.0 * float(lo), 2), round(100.0 * float(hi), 2)],
        "p_two_sided": round(float(p), 6),
    }


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m = len(items)
    out: dict[str, float] = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, p * (m - i)))
        out[k] = round(adj, 6)
        prev = adj
    return out


def summarize_seeded_runs(run_paths: list[Path], domain_type: str = "std") -> dict[str, Any]:
    """Aggregate 3-seed runs and return mean, sd across seeds, plus item-level dict."""
    seed_stats = []
    per_item: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rp in run_paths:
        rows = load_rows(rp)
        if not rows:
            continue
        n = len(rows)
        for r in rows:
            per_item[r["id"]].append(r)
        st: dict[str, float] = {
            "N": float(n),
            "F": 100.0 * sum(r["F"] for r in rows) / n,
            "E_hit": 100.0 * sum(r["E_hit"] for r in rows) / n,
            "comp": 100.0 * sum(1 for r in rows if r.get("compaction_triggered")) / n,
            "max_ptoks": float(max((r.get("max_step_prompt_tokens", 0) for r in rows), default=0)),
            "tool_calls": sum(r.get("tool_calls", 0) for r in rows) / n,
        }
        if domain_type == "fanoutqa":
            st["loose"] = 100.0 * sum(r.get("fanout_loose", 0.0) for r in rows) / n
            st["g_loose"] = 100.0 * sum(r.get("fanout_g_loose_any", 0.0) for r in rows) / n
            st["strict"] = 100.0 * sum(r.get("fanout_strict", 0.0) for r in rows) / n
            st["cite_p"] = 100.0 * sum(r.get("cite_prec", 0.0) for r in rows) / n
            st["cite_r"] = 100.0 * sum(r.get("cite_rec", 0.0) for r in rows) / n
            st["cite_f1"] = 100.0 * sum(r.get("cite_f1", 0.0) for r in rows) / n
        else:
            st["Acc"] = 100.0 * sum(max(0, r["A"]) for r in rows) / n
            st["G_acc"] = 100.0 * sum(max(0, r["G_acc"]) for r in rows) / n
            ab_l, ae_l, gb_l, ge_l = zip(*[row_both_either(r) for r in rows])
            st["A_both"] = 100.0 * sum(ab_l) / n
            st["A_either"] = 100.0 * sum(ae_l) / n
            st["G_both"] = 100.0 * sum(gb_l) / n
            st["G_either"] = 100.0 * sum(ge_l) / n
            if domain_type == "scifact":
                f1s = []
                for cls in ("SUPPORT", "CONTRADICT"):
                    tp = sum(1 for r in rows if r["gold_answer"] == cls and r["A"] == 1)
                    fn = sum(1 for r in rows if r["gold_answer"] == cls and r["A"] == 0)
                    fp = sum(1 for r in rows if r["gold_answer"] != cls and r["F"] == 1 and r["A"] == 0)
                    pc = tp / max(1, tp + fp)
                    rc = tp / max(1, tp + fn)
                    f1s.append(2 * pc * rc / max(1e-9, pc + rc))
                st["macro_f1"] = 100.0 * sum(f1s) / 2.0
        seed_stats.append(st)

    if not seed_stats:
        return {"missing": True}
    agg: dict[str, Any] = {"n_seeds": len(seed_stats)}
    for k in seed_stats[0]:
        vals = [s[k] for s in seed_stats]
        agg[k] = round(float(np.mean(vals)), 2)
        if len(vals) > 1:
            agg[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 2)
    agg["_per_item"] = per_item
    return agg


def analyze_block_a() -> dict[str, Any]:
    """Held-out confirmatory opposite-regime analysis (SciFact N=188 + FanOutQA N=150)."""
    out: dict[str, Any] = {"scifact": {}, "fanoutqa": {}, "primary_tests": {}}
    readers = ["qwen35", "qwen3_4b", "dory2_k4"]

    # SciFact
    sf_arms = ["generic_react", "react_ff", "always_on", "strict_regime"]
    sf_item_diffs_reg_vs_alw: dict[str, list[float]] = defaultdict(list)
    sf_item_diffs_rff_vs_alw: dict[str, list[float]] = defaultdict(list)
    sf_item_diffs_ff_vs_react: dict[str, list[float]] = defaultdict(list)
    for rdr in readers:
        out["scifact"][rdr] = {}
        arm_items: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for arm in sf_arms:
            rps = [V4_RUNS / f"scifact_{rdr}_{arm}_s{s}" for s in SEEDS]
            res = summarize_seeded_runs(rps, domain_type="scifact")
            arm_items[arm] = res.pop("_per_item", {})
            out["scifact"][rdr][arm] = res
        # Per-reader contrasts: strict_regime (unconfounded IRHarness prompt) vs always_on, AND react_ff vs always_on
        if arm_items["strict_regime"] and arm_items["always_on"]:
            common = sorted(set(arm_items["strict_regime"]) & set(arm_items["always_on"]))
            diffs = []
            for cid in common:
                g_reg = float(np.mean([x["G_acc"] for x in arm_items["strict_regime"][cid]]))
                g_alw = float(np.mean([x["G_acc"] for x in arm_items["always_on"][cid]]))
                diffs.append(g_reg - g_alw)
                sf_item_diffs_reg_vs_alw[cid].append(g_reg - g_alw)
            out["scifact"][rdr]["contrast_strict_regime_vs_always_on_Gacc"] = item_clustered_perm_test(diffs)
        if arm_items["react_ff"] and arm_items["always_on"]:
            common = sorted(set(arm_items["react_ff"]) & set(arm_items["always_on"]))
            diffs = []
            for cid in common:
                g_rff = float(np.mean([x["G_acc"] for x in arm_items["react_ff"][cid]]))
                g_alw = float(np.mean([x["G_acc"] for x in arm_items["always_on"][cid]]))
                diffs.append(g_rff - g_alw)
                sf_item_diffs_rff_vs_alw[cid].append(g_rff - g_alw)
            out["scifact"][rdr]["contrast_react_ff_vs_always_on_Gacc"] = item_clustered_perm_test(diffs)
        if arm_items["react_ff"] and arm_items["generic_react"]:
            common = sorted(set(arm_items["react_ff"]) & set(arm_items["generic_react"]))
            diffs = []
            for cid in common:
                g_ff = float(np.mean([x["G_acc"] for x in arm_items["react_ff"][cid]]))
                g_re = float(np.mean([x["G_acc"] for x in arm_items["generic_react"][cid]]))
                diffs.append(g_ff - g_re)
                sf_item_diffs_ff_vs_react[cid].append(g_ff - g_re)
            out["scifact"][rdr]["contrast_ff_vs_react_Gacc"] = item_clustered_perm_test(diffs)

    # Pooled SciFact
    if sf_item_diffs_reg_vs_alw:
        pooled_sf = [float(np.mean(v)) for _, v in sorted(sf_item_diffs_reg_vs_alw.items())]
        out["scifact"]["POOLED_strict_regime_vs_always_on_Gacc"] = item_clustered_perm_test(pooled_sf)
    if sf_item_diffs_rff_vs_alw:
        pooled_rff = [float(np.mean(v)) for _, v in sorted(sf_item_diffs_rff_vs_alw.items())]
        out["scifact"]["POOLED_react_ff_vs_always_on_Gacc"] = item_clustered_perm_test(pooled_rff)
    if sf_item_diffs_ff_vs_react:
        pooled_sf_ff = [float(np.mean(v)) for _, v in sorted(sf_item_diffs_ff_vs_react.items())]
        out["scifact"]["POOLED_ff_vs_react_Gacc"] = item_clustered_perm_test(pooled_sf_ff)

    # FanOutQA
    fo_item_diffs_loose: dict[str, list[float]] = defaultdict(list)
    fo_item_diffs_gloose: dict[str, list[float]] = defaultdict(list)
    fo_item_diffs_ff_loose: dict[str, list[float]] = defaultdict(list)
    for rdr in readers:
        arms = ["generic_react", "react_ff", "always_on", "regime"] + (["comp_noleg"] if rdr == "qwen35" else [])
        out["fanoutqa"][rdr] = {}
        arm_items = {}
        for arm in arms:
            rps = [V4_RUNS / f"fanoutqa_{rdr}_{arm}_s{s}" for s in SEEDS]
            res = summarize_seeded_runs(rps, domain_type="fanoutqa")
            arm_items[arm] = res.pop("_per_item", {})
            out["fanoutqa"][rdr][arm] = res
        if arm_items["regime"] and arm_items["react_ff"]:
            common = sorted(set(arm_items["regime"]) & set(arm_items["react_ff"]))
            dl, dg = [], []
            for cid in common:
                l_reg = float(np.mean([x.get("fanout_loose", 0.0) for x in arm_items["regime"][cid]]))
                l_ff = float(np.mean([x.get("fanout_loose", 0.0) for x in arm_items["react_ff"][cid]]))
                g_reg = float(np.mean([x.get("fanout_g_loose_any", 0.0) for x in arm_items["regime"][cid]]))
                g_ff = float(np.mean([x.get("fanout_g_loose_any", 0.0) for x in arm_items["react_ff"][cid]]))
                dl.append(l_reg - l_ff)
                dg.append(g_reg - g_ff)
                fo_item_diffs_loose[cid].append(l_reg - l_ff)
                fo_item_diffs_gloose[cid].append(g_reg - g_ff)
            out["fanoutqa"][rdr]["contrast_regime_vs_react_ff_loose"] = item_clustered_perm_test(dl)
            out["fanoutqa"][rdr]["contrast_regime_vs_react_ff_gloose"] = item_clustered_perm_test(dg)
        if arm_items["react_ff"] and arm_items["generic_react"]:
            common = sorted(set(arm_items["react_ff"]) & set(arm_items["generic_react"]))
            dff = []
            for cid in common:
                l_ff = float(np.mean([x.get("fanout_loose", 0.0) for x in arm_items["react_ff"][cid]]))
                l_re = float(np.mean([x.get("fanout_loose", 0.0) for x in arm_items["generic_react"][cid]]))
                dff.append(l_ff - l_re)
                fo_item_diffs_ff_loose[cid].append(l_ff - l_re)
            out["fanoutqa"][rdr]["contrast_ff_vs_react_loose"] = item_clustered_perm_test(dff)
        if rdr == "qwen35" and arm_items.get("regime") and arm_items.get("comp_noleg"):
            common = sorted(set(arm_items["regime"]) & set(arm_items["comp_noleg"]))
            dl = [
                float(np.mean([x.get("fanout_loose", 0.0) for x in arm_items["regime"][c]]))
                - float(np.mean([x.get("fanout_loose", 0.0) for x in arm_items["comp_noleg"][c]]))
                for c in common
            ]
            dg = [
                float(np.mean([x.get("fanout_g_loose_any", 0.0) for x in arm_items["regime"][c]]))
                - float(np.mean([x.get("fanout_g_loose_any", 0.0) for x in arm_items["comp_noleg"][c]]))
                for c in common
            ]
            out["fanoutqa"][rdr]["isolation_ledger_vs_comp_only_loose"] = item_clustered_perm_test(dl)
            out["fanoutqa"][rdr]["isolation_ledger_vs_comp_only_gloose"] = item_clustered_perm_test(dg)

    if fo_item_diffs_loose:
        out["fanoutqa"]["POOLED_regime_vs_react_ff_loose"] = item_clustered_perm_test(
            [float(np.mean(v)) for _, v in sorted(fo_item_diffs_loose.items())]
        )
        out["fanoutqa"]["POOLED_regime_vs_react_ff_gloose"] = item_clustered_perm_test(
            [float(np.mean(v)) for _, v in sorted(fo_item_diffs_gloose.items())]
        )
    if fo_item_diffs_ff_loose:
        out["fanoutqa"]["POOLED_ff_vs_react_loose"] = item_clustered_perm_test(
            [float(np.mean(v)) for _, v in sorted(fo_item_diffs_ff_loose.items())]
        )

    # Pre-registered Holm-Bonferroni family across the 2 primary confirmatory contrasts
    p_family_loose = {}
    p_family_gloose = {}
    sf_primary_key = "POOLED_strict_regime_vs_always_on_Gacc" if "POOLED_strict_regime_vs_always_on_Gacc" in out["scifact"] else "POOLED_react_ff_vs_always_on_Gacc"
    if sf_primary_key in out["scifact"]:
        p_sf = out["scifact"][sf_primary_key]["p_two_sided"]
        p_family_loose["scifact_regime_vs_always_on_Gacc"] = p_sf
        p_family_gloose["scifact_regime_vs_always_on_Gacc"] = p_sf
    if "POOLED_regime_vs_react_ff_loose" in out["fanoutqa"]:
        p_family_loose["fanoutqa_regime_vs_react_ff_loose"] = out["fanoutqa"]["POOLED_regime_vs_react_ff_loose"]["p_two_sided"]
        p_family_gloose["fanoutqa_regime_vs_react_ff_gloose"] = out["fanoutqa"]["POOLED_regime_vs_react_ff_gloose"]["p_two_sided"]
    out["primary_tests"]["holm_primary_loose"] = holm_adjust(p_family_loose)
    out["primary_tests"]["holm_primary_gloose"] = holm_adjust(p_family_gloose)
    return out


def pool_5collections_3seed(arm_name_fn, domains: list[str] = ALL5, in_window_only: bool = False) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """Pool 3-seed Qwen3.5-4B runs across domains (returns per-seed pooled metrics + item map)."""
    per_seed = []
    item_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_dom: dict[str, list[dict[str, float]]] = defaultdict(list)
    for s in SEEDS:
        s_rows = []
        for dom in domains:
            rp = V4_RUNS / arm_name_fn(dom, s)
            rows = load_rows(rp)
            if in_window_only:
                rows = [r for r in rows if r.get("fits_in_context", True)]
            if not rows:
                continue
            s_rows.extend(rows)
            nd = len(rows)
            by_dom[dom].append({
                "Acc": 100.0 * sum(max(0, r["A"]) for r in rows) / nd,
                "G_acc": 100.0 * sum(max(0, r["G_acc"]) for r in rows) / nd,
                "F": 100.0 * sum(r["F"] for r in rows) / nd,
                "E_hit": 100.0 * sum(r["E_hit"] for r in rows) / nd,
            })
            for r in rows:
                item_map[f"{dom}::{r['id']}"].append(r)
        if not s_rows:
            continue
        n = len(s_rows)
        ab_l, ae_l, gb_l, ge_l = zip(*[row_both_either(r) for r in s_rows])
        det1 = [row_det_pass(r, 0.01, False) for r in s_rows]
        det1 = [x for x in det1 if x is not None]
        detex = [row_det_pass(r, 0.01, True) for r in s_rows]
        detex = [x for x in detex if x is not None]
        det5 = [row_det_pass(r, 0.05, False) for r in s_rows]
        det5 = [x for x in det5 if x is not None]
        per_seed.append({
            "N": float(n),
            "Acc": 100.0 * sum(max(0, r["A"]) for r in s_rows) / n,
            "G_acc": 100.0 * sum(max(0, r["G_acc"]) for r in s_rows) / n,
            "F": 100.0 * sum(r["F"] for r in s_rows) / n,
            "E_hit": 100.0 * sum(r["E_hit"] for r in s_rows) / n,
            "A_both": 100.0 * sum(ab_l) / n,
            "A_either": 100.0 * sum(ae_l) / n,
            "G_both": 100.0 * sum(gb_l) / n,
            "G_either": 100.0 * sum(ge_l) / n,
            "det_N": float(len(det1)),
            "det_1pct": 100.0 * sum(det1) / max(1, len(det1)),
            "det_exact": 100.0 * sum(detex) / max(1, len(detex)),
            "det_5pct": 100.0 * sum(det5) / max(1, len(det5)),
            "comp": 100.0 * sum(1 for r in s_rows if r.get("compaction_triggered")) / n,
        })
    if not per_seed:
        return {"missing": True}, {}
    agg: dict[str, Any] = {"n_seeds": len(per_seed)}
    for k in per_seed[0]:
        vals = [x[k] for x in per_seed]
        agg[k] = round(float(np.mean(vals)), 2)
        if len(vals) > 1:
            agg[f"{k}_sd"] = round(float(np.std(vals, ddof=1)), 2)
    agg["per_domain"] = {
        dom: {k: round(float(np.mean([x[k] for x in lst])), 2) for k in lst[0]}
        for dom, lst in by_dom.items() if lst
    }
    return agg, item_map


def contrast_item_maps(m1: dict[str, list[dict]], m2: dict[str, list[dict]], field: str = "A") -> dict[str, Any]:
    common = sorted(set(m1) & set(m2))
    if not common:
        return {"missing": True}
    diffs = [
        float(np.mean([max(0, x[field]) for x in m1[k]]))
        - float(np.mean([max(0, x[field]) for x in m2[k]]))
        for k in common
    ]
    return item_clustered_perm_test(diffs)


def analyze_block_b1_and_table8() -> dict[str, Any]:
    out: dict[str, Any] = {"qwen35_3seed": {}, "table8_zero_exception": {}}

    arm_fns = {
        "generic_react": lambda d, s: f"{d}_qwen35_generic_react_s{s}",
        "react_ff": lambda d, s: f"{d}_qwen35_react_ff_s{s}",
        "always_on": lambda d, s: f"{d}_qwen35_always_on_s{s}",
        "strict_regime": lambda d, s: f"{d}_qwen35_strict_regime_s{s}",
    }
    imaps = {}
    for name, fn in arm_fns.items():
        agg, imap = pool_5collections_3seed(fn)
        out["qwen35_3seed"][name] = agg
        imaps[name] = imap
    out["qwen35_3seed"]["contrasts"] = {
        "react_ff_vs_generic_react_Acc": contrast_item_maps(imaps["react_ff"], imaps["generic_react"], "A"),
        "react_ff_vs_generic_react_Gacc": contrast_item_maps(imaps["react_ff"], imaps["generic_react"], "G_acc"),
        "strict_regime_vs_always_on_Acc": contrast_item_maps(imaps["strict_regime"], imaps["always_on"], "A"),
        "strict_regime_vs_always_on_Gacc": contrast_item_maps(imaps["strict_regime"], imaps["always_on"], "G_acc"),
        "strict_regime_vs_react_ff_Acc": contrast_item_maps(imaps["strict_regime"], imaps["react_ff"], "A"),
        "strict_regime_vs_react_ff_Gacc": contrast_item_maps(imaps["strict_regime"], imaps["react_ff"], "G_acc"),
    }

    # Zero-Exception Table 8 (N=450 = ContractNLI 100 + QASPER 100 + FRAMES 100 + FinanceBench 150)
    pooled_diffs_g: dict[str, list[float]] = defaultdict(list)
    pooled_diffs_a: dict[str, list[float]] = defaultdict(list)
    for mtag in ["dory2_k1", "dory2_k2", "dory2_k4", "qwen3_4b"]:
        arm_rows: dict[str, list[dict[str, Any]]] = {"generic_react": [], "always_on": [], "old_diag_v3": [], "strict_regime_v4": []}
        for dom in TAB8_DOMS:
            arm_rows["generic_react"].extend(load_rows(V3_RUNS / f"{dom}_{mtag}_generic_react"))
            arm_rows["always_on"].extend(load_rows(V3_RUNS / f"{dom}_{mtag}_ctx8192_stepa"))
            old_p = V3_RUNS / (f"{dom}_{mtag}_ctx8192_stepa" if dom == "financebench" else f"{dom}_{mtag}_diag_configured")
            arm_rows["old_diag_v3"].extend(load_rows(old_p))
            arm_rows["strict_regime_v4"].extend(load_rows(V4_RUNS / f"{dom}_{mtag}_strict_regime"))

        m_out: dict[str, Any] = {}
        for aname, rows in arm_rows.items():
            if not rows:
                m_out[aname] = {"missing": True}
                continue
            n = len(rows)
            ab, ae, gb, ge = zip(*[row_both_either(r) for r in rows])
            m_out[aname] = {
                "N": n,
                "Acc": round(100.0 * sum(max(0, r["A"]) for r in rows) / n, 2),
                "G_acc": round(100.0 * sum(max(0, r["G_acc"]) for r in rows) / n, 2),
                "F": round(100.0 * sum(r["F"] for r in rows) / n, 2),
                "E_hit": round(100.0 * sum(r["E_hit"] for r in rows) / n, 2),
                "A_both": round(100.0 * sum(ab) / n, 2),
                "A_either": round(100.0 * sum(ae) / n, 2),
                "G_both": round(100.0 * sum(gb) / n, 2),
                "G_either": round(100.0 * sum(ge) / n, 2),
                "comp": round(100.0 * sum(1 for r in rows if r.get("compaction_triggered")) / n, 2),
            }
        # Exact McNemar strict_regime_v4 vs always_on & generic_react
        sr = {f"{r['domain']}::{r['id']}": r for r in arm_rows["strict_regime_v4"]}
        al = {f"{r['domain']}::{r['id']}": r for r in arm_rows["always_on"]}
        re = {f"{r['domain']}::{r['id']}": r for r in arm_rows["generic_react"]}
        common_al = sorted(set(sr) & set(al))
        if common_al:
            m_out["mcnemar_strict_vs_always_Acc"] = exact_mcnemar([max(0, sr[k]["A"]) for k in common_al], [max(0, al[k]["A"]) for k in common_al])
            m_out["mcnemar_strict_vs_always_Gacc"] = exact_mcnemar([max(0, sr[k]["G_acc"]) for k in common_al], [max(0, al[k]["G_acc"]) for k in common_al])
            for k in common_al:
                pooled_diffs_a[k].append(max(0, sr[k]["A"]) - max(0, al[k]["A"]))
                pooled_diffs_g[k].append(max(0, sr[k]["G_acc"]) - max(0, al[k]["G_acc"]))
        common_re = sorted(set(sr) & set(re))
        if common_re:
            m_out["mcnemar_strict_vs_react_Gacc"] = exact_mcnemar([max(0, sr[k]["G_acc"]) for k in common_re], [max(0, re[k]["G_acc"]) for k in common_re])
        out["table8_zero_exception"][mtag] = m_out

    if pooled_diffs_g:
        out["table8_zero_exception"]["POOLED_4reader_strict_vs_always_Acc"] = item_clustered_perm_test([float(np.mean(v)) for _, v in sorted(pooled_diffs_a.items())])
        out["table8_zero_exception"]["POOLED_4reader_strict_vs_always_Gacc"] = item_clustered_perm_test([float(np.mean(v)) for _, v in sorted(pooled_diffs_g.items())])
    return out


def analyze_block_b2() -> dict[str, Any]:
    """Lean T1.4 Matched Controls on Qwen3.5-4B (3 seeds, T=0.6)."""
    out: dict[str, Any] = {"all5_2x2": {}, "fullctx_in_window": {}, "gold_single_turn": {}}
    imaps = {}
    for name, fn in [
        ("passive_thinkoff_ff", lambda d, s: f"{d}_qwen35_passive_thinkoff_ff_s{s}"),
        ("passive_16k_ff", lambda d, s: f"{d}_qwen35_passive_16k_ff_s{s}"),
        ("active_regime_thinkoff", lambda d, s: f"{d}_qwen35_active_regime_thinkoff_s{s}"),
        ("active_regime_thinkon", lambda d, s: f"{d}_qwen35_strict_regime_s{s}"),
    ]:
        agg, imap = pool_5collections_3seed(fn)
        out["all5_2x2"][name] = agg
        imaps[name] = imap

    out["all5_2x2"]["contrasts"] = {
        "active_thinkon_vs_passive_16k_ff_Acc": contrast_item_maps(imaps["active_regime_thinkon"], imaps["passive_16k_ff"], "A"),
        "active_thinkon_vs_passive_16k_ff_Gacc": contrast_item_maps(imaps["active_regime_thinkon"], imaps["passive_16k_ff"], "G_acc"),
        "active_thinkoff_vs_passive_thinkoff_ff_Acc": contrast_item_maps(imaps["active_regime_thinkoff"], imaps["passive_thinkoff_ff"], "A"),
        "active_thinkoff_vs_passive_thinkoff_ff_Gacc": contrast_item_maps(imaps["active_regime_thinkoff"], imaps["passive_thinkoff_ff"], "G_acc"),
        "active_thinkon_vs_active_thinkoff_Acc": contrast_item_maps(imaps["active_regime_thinkon"], imaps["active_regime_thinkoff"], "A"),
        "passive_16k_ff_vs_passive_thinkoff_ff_Acc": contrast_item_maps(imaps["passive_16k_ff"], imaps["passive_thinkoff_ff"], "A"),
    }

    # Gold-Single-Turn Think-On + FF (T=0.6, 3 seeds)
    g_agg, g_imap = pool_5collections_3seed(lambda d, s: f"{d}_qwen35_gold_thinkon_ff_s{s}")
    out["gold_single_turn"]["thinkon_ff_t06_3seed"] = g_agg

    # Full-Context in-window (N=285 across 4 single-doc collections)
    sdoc = ["contractnli", "qasper", "financebench", "docfinqa"]
    fc_imaps = {}
    for name, fn in [
        ("fullctx_thinkoff_ff", lambda d, s: f"{d}_qwen35_fullctx_thinkoff_ff_s{s}"),
        ("fullctx_thinkon_ff", lambda d, s: f"{d}_qwen35_fullctx_thinkon_ff_s{s}"),
        ("active_regime_thinkon_matched285", lambda d, s: f"{d}_qwen35_strict_regime_s{s}"),
    ]:
        agg, imap = pool_5collections_3seed(fn, domains=sdoc, in_window_only=True)
        out["fullctx_in_window"][name] = agg
        fc_imaps[name] = imap
    out["fullctx_in_window"]["contrasts"] = {
        "active_vs_fullctx_thinkon_ff_Acc": contrast_item_maps(fc_imaps["active_regime_thinkon_matched285"], fc_imaps["fullctx_thinkon_ff"], "A"),
        "active_vs_fullctx_thinkoff_ff_Acc": contrast_item_maps(fc_imaps["active_regime_thinkon_matched285"], fc_imaps["fullctx_thinkoff_ff"], "A"),
    }
    return out


def main() -> None:
    report: dict[str, Any] = {}
    # T1.1 human calibration + v4 audit
    hcal = V4_RUNS / "t11_fb_human_both.json"
    if hcal.exists():
        report["t11_fb_human_calibration"] = json.loads(hcal.read_text())
    audit_p = V4_RUNS / "sigir_v4_dual_judge_audit.json"
    if audit_p.exists():
        report["v4_dual_judge_audit"] = json.loads(audit_p.read_text())
    report["block_a_held_out"] = analyze_block_a()
    report["block_b1_and_table8"] = analyze_block_b1_and_table8()
    report["block_b2_controls"] = analyze_block_b2()

    out_path = BASE / "sigir_v4" / "sigir_v4_stats_report.json"
    out_path.write_text(json.dumps(report, indent=2))
    print(f"WROTE {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
