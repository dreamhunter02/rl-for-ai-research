#!/usr/bin/env python3
"""
Phase 4 — ICML Statistical Rigor, Paired McNemar Tests, 10,000-Sample Paired Bootstrap 95% CIs,
and Uniform Error Taxonomy & Efficiency Table across all locked N=232 Financeharness runs.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = ("financebench", "finagentbench", "finretrieval", "finsearchcomp")
EXPECTED_COUNTS = {
    "financebench": 42,
    "finagentbench": 40,
    "finretrieval": 100,
    "finsearchcomp": 50,
}

DEFAULT_RUN_ORDER = [
    ("qwen35_4b_base_v35_4bench", "Qwen3.5-4B Base (v3.5)"),
    ("qwen35_4b_passive_rag_N232", "Qwen3.5-4B Passive RAG"),
    ("qwen35_4b_base_minimal_N232", "Qwen3.5-4B Minimal Harness"),
    ("qwen35_4b_no_python_N232", "Qwen3.5-4B -PythonExec"),
    ("qwen35_4b_no_receipts_N232", "Qwen3.5-4B -ReceiptLedger"),
    ("qwen35_4b_sft_v1_N232", "Qwen3.5-4B SFT"),
    ("qwen35_4b_rl_only_v1_N232", "Qwen3.5-4B RL-Only (GRPO)"),
    ("qwen35_4b_sft_rl_v1_N232", "Qwen3.5-4B SFT+RL"),
    ("qwen35_9b_base_v35_N232", "Qwen3.5-9B Base (v3.5)"),
    ("dory10_4b_base_v35_N232", "Dory-1.0-4B (3072 tok)"),
    ("dory10_4b_base_v35_8192_N232", "Dory-1.0-4B (8192 tok)"),
    ("dory10_4b_base_stepA_8192_N232", "Dory-1.0-4B Base (Step A)"),
    ("dory10_4b_rl_only_v1_v35_8192_N232", "Dory-1.0-4B RL-Only (v3.5)"),
    ("dory10_4b_rl_only_v1_stepA_8192_N232", "Dory-1.0-4B RL-Only (Step B+A)"),
    ("gemma4_e4b_base_v35_N232", "Gemma-4-E4B (v3.5)"),
    ("lfm25_8b_a1b_base_v35_N232", "LFM2.5-8B-A1B (v3.5)"),
    ("muse30b_base_v35_N232", "Muse-Glimmer-30B Base"),
    ("muse30b_grpo_v35_N232", "Muse-Glimmer-30B GRPO"),
    ("glm53_flash_v35_N232", "GLM-5.3-Flash (Frontier)"),
    ("claude_sonnet55_v35_N232", "Claude Sonnet 5.5 (Frontier)"),
]

HEADLINE_PAIRS = [
    ("Base 4B vs Passive RAG (N=182)", "qwen35_4b_base_v35_4bench", "qwen35_4b_passive_rag_N232"),
    ("Base 4B vs Minimal Harness", "qwen35_4b_base_v35_4bench", "qwen35_4b_base_minimal_N232"),
    ("Base 4B vs -PythonExec", "qwen35_4b_base_v35_4bench", "qwen35_4b_no_python_N232"),
    ("Base 4B vs -ReceiptLedger", "qwen35_4b_base_v35_4bench", "qwen35_4b_no_receipts_N232"),
    ("Base 4B vs RL-Only 4B", "qwen35_4b_base_v35_4bench", "qwen35_4b_rl_only_v1_N232"),
    ("Base 4B vs Base 9B", "qwen35_4b_base_v35_4bench", "qwen35_9b_base_v35_N232"),
    ("RL-Only 4B vs Base 9B", "qwen35_4b_rl_only_v1_N232", "qwen35_9b_base_v35_N232"),
    ("Dory 3072 vs Dory 8192", "dory10_4b_base_v35_N232", "dory10_4b_base_v35_8192_N232"),
    ("Dory 8192 (v3.5) vs Dory 8192 (Step A)", "dory10_4b_base_v35_8192_N232", "dory10_4b_base_stepA_8192_N232"),
    ("Qwen3.5-4B Base vs Dory 8192 (Step A)", "qwen35_4b_base_v35_4bench", "dory10_4b_base_stepA_8192_N232"),
    ("Qwen3.5-4B RL-Only vs Dory 8192 (Step A)", "qwen35_4b_rl_only_v1_N232", "dory10_4b_base_stepA_8192_N232"),
    ("Dory 8192 (v3.5) vs Dory RL-Only (v3.5)", "dory10_4b_base_v35_8192_N232", "dory10_4b_rl_only_v1_v35_8192_N232"),
    ("Dory 8192 (v3.5) vs Dory RL-Only (Step B+A)", "dory10_4b_base_v35_8192_N232", "dory10_4b_rl_only_v1_stepA_8192_N232"),
    ("Dory Base (Step A) vs Dory RL-Only (Step B+A)", "dory10_4b_base_stepA_8192_N232", "dory10_4b_rl_only_v1_stepA_8192_N232"),
    ("Dory RL-Only (v3.5) vs Dory RL-Only (Step B+A)", "dory10_4b_rl_only_v1_v35_8192_N232", "dory10_4b_rl_only_v1_stepA_8192_N232"),
    ("Qwen3.5-4B Base vs Dory RL-Only (Step B+A)", "qwen35_4b_base_v35_4bench", "dory10_4b_rl_only_v1_stepA_8192_N232"),
    ("Qwen3.5-9B Base vs Dory RL-Only (Step B+A)", "qwen35_9b_base_v35_N232", "dory10_4b_rl_only_v1_stepA_8192_N232"),
    ("Qwen3.5-4B RL-Only vs Dory RL-Only (Step B+A)", "qwen35_4b_rl_only_v1_N232", "dory10_4b_rl_only_v1_stepA_8192_N232"),
    ("Muse 30B GRPO vs Dory RL-Only (Step B+A)", "muse30b_grpo_v35_N232", "dory10_4b_rl_only_v1_stepA_8192_N232"),
    ("Muse 30B Base vs Muse 30B GRPO", "muse30b_base_v35_N232", "muse30b_grpo_v35_N232"),
    ("Base 4B vs GLM-5.3-Flash", "qwen35_4b_base_v35_4bench", "glm53_flash_v35_N232"),
    ("Base 4B vs SFT 4B", "qwen35_4b_base_v35_4bench", "qwen35_4b_sft_v1_N232"),
    ("Base 4B vs SFT+RL 4B", "qwen35_4b_base_v35_4bench", "qwen35_4b_sft_rl_v1_N232"),
    ("SFT 4B vs SFT+RL 4B", "qwen35_4b_sft_v1_N232", "qwen35_4b_sft_rl_v1_N232"),
    ("SFT+RL 4B vs RL-Only 4B", "qwen35_4b_sft_rl_v1_N232", "qwen35_4b_rl_only_v1_N232"),
]


def load_run_records(run_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Return {benchmark: {item_id: normalized_record}}."""
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for bm in BENCHMARKS:
        fp = run_dir / bm / "results.jsonl"
        if not fp.exists():
            continue
        by_id: dict[str, dict[str, Any]] = {}
        for line in fp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            item_id = rec["financebench_id"] if bm == "financebench" else rec["id"]
            sc = rec.get("score") or {}
            if bm == "financebench":
                correct = 1 if float(sc.get("A") or 0.0) >= 1.0 else 0
                g_acc = 1 if int(sc.get("grounded_success") or 0) >= 1 else 0
                ev = sc.get("E")
                unresolved = bool(sc.get("unresolved"))
            else:
                correct = 1 if bool(sc.get("correct")) else 0
                g_acc = None
                ev = None
                unresolved = False
            finished = 1 if rec.get("submission") is not None else 0
            term = str(rec.get("termination_reason") or ("finish" if finished else "unknown"))
            err = rec.get("error")
            if term == "error" and err and "Timeout" in str(err):
                term_bucket = "TimeoutError"
            elif term == "error":
                term_bucket = "other_error"
            else:
                term_bucket = term
            usage = rec.get("usage") or {}
            tot_tok = usage.get("total_tokens")
            by_id[item_id] = {
                "id": item_id,
                "benchmark": bm,
                "correct": correct,
                "g_acc": g_acc,
                "E": float(ev) if ev is not None else None,
                "finished": finished,
                "unresolved": unresolved,
                "term": term_bucket,
                "raw_term": term,
                "error": err,
                "tool_calls": float(rec.get("tool_call_count") or 0),
                "wall_s": float(rec.get("wall_s") or 0.0),
                "total_tokens": float(tot_tok) if tot_tok is not None else None,
            }
        out[bm] = by_id
    return out


def mcnemar_exact_p(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value via binomial(n=b+c, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # P(X <= k) * 2 capped at 1.0
    cdf = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * cdf)


def mcnemar_chi2_cc(b: int, c: int) -> tuple[float, float]:
    """Continuity-corrected McNemar chi2 statistic and asymptotic p-value (df=1)."""
    n = b + c
    if n == 0:
        return 0.0, 1.0
    chi2 = (max(0.0, abs(b - c) - 1.0) ** 2) / n
    # For df=1, survival function of chi2(1) is erfc(sqrt(chi2/2))
    p = math.erfc(math.sqrt(chi2 / 2.0))
    return chi2, p


def paired_bootstrap_ci(
    a_vals: list[int],
    b_vals: list[int],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (delta_B_minus_A, ci_low, ci_high) via paired bootstrap."""
    n = len(a_vals)
    assert n == len(b_vals) and n > 0
    diffs = [b - a for a, b in zip(a_vals, b_vals)]
    obs = sum(diffs) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    return obs, lo, hi


def macro_paired_bootstrap_ci(
    per_bm_pairs: dict[str, tuple[list[int], list[int]]],
    n_boot: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Stratified paired bootstrap for macro-average accuracy delta (B - A)."""
    bms = sorted(per_bm_pairs.keys())
    diffs_by_bm = {bm: [b - a for a, b in zip(*per_bm_pairs[bm])] for bm in bms}
    obs = sum(sum(d) / len(d) for d in diffs_by_bm.values()) / len(bms)
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        macro_d = 0.0
        for bm in bms:
            d = diffs_by_bm[bm]
            m = len(d)
            s = 0
            for _ in range(m):
                s += d[rng.randrange(m)]
            macro_d += s / m
        samples.append(macro_d / len(bms))
    samples.sort()
    return obs, samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]


def single_bootstrap_ci(vals: list[int], n_boot: int = 10000, seed: int = 42) -> tuple[float, float, float]:
    n = len(vals)
    obs = sum(vals) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += vals[rng.randrange(n)]
        samples.append(s / n)
    samples.sort()
    return obs, samples[int(0.025 * n_boot)], samples[int(0.975 * n_boot)]


def summarize_run(run_name: str, label: str, data: dict[str, dict[str, dict[str, Any]]], n_boot: int) -> dict[str, Any]:
    per_bm: dict[str, Any] = {}
    term_totals: Counter[str] = Counter()
    all_correct: list[int] = []
    all_calls: list[float] = []
    all_walls: list[float] = []
    all_tokens: list[float] = []

    for bm in BENCHMARKS:
        if bm not in data:
            continue
        recs = list(data[bm].values())
        n = len(recs)
        corr = [r["correct"] for r in recs]
        fin = [r["finished"] for r in recs]
        fin_corr = [r["correct"] for r in recs if r["finished"]]
        calls = [r["tool_calls"] for r in recs]
        walls = [r["wall_s"] for r in recs]
        toks = [r["total_tokens"] for r in recs if r["total_tokens"] is not None]
        terms = Counter(r["term"] for r in recs)
        term_totals.update(terms)

        all_correct.extend(corr)
        all_calls.extend(calls)
        all_walls.extend(walls)
        all_tokens.extend(toks)

        bm_info: dict[str, Any] = {
            "n": n,
            "acc": round(sum(corr) / n, 4),
            "correct": sum(corr),
            "finish_rate": round(sum(fin) / n, 4),
            "acc_given_finish": round(sum(fin_corr) / len(fin_corr), 4) if fin_corr else 0.0,
            "mean_tool_calls": round(sum(calls) / n, 2),
            "mean_wall_s": round(sum(walls) / n, 2),
            "mean_total_tokens": round(sum(toks) / len(toks), 1) if toks else None,
            "terminations": dict(terms),
        }
        if bm == "financebench":
            g_vals = [r["g_acc"] for r in recs if r["g_acc"] is not None]
            e_vals = [r["E"] for r in recs if r["E"] is not None]
            bm_info["g_acc"] = round(sum(g_vals) / len(g_vals), 4) if g_vals else None
            bm_info["mean_E"] = round(sum(e_vals) / len(e_vals), 4) if e_vals else None
        per_bm[bm] = bm_info

    present_bms = list(per_bm.keys())
    macro_acc = sum(per_bm[bm]["acc"] for bm in present_bms) / len(present_bms)
    macro_f = sum(per_bm[bm]["finish_rate"] for bm in present_bms) / len(present_bms)
    macro_acc_f = sum(per_bm[bm]["acc_given_finish"] for bm in present_bms) / len(present_bms)
    micro_acc, micro_lo, micro_hi = single_bootstrap_ci(all_correct, n_boot=n_boot, seed=42)

    return {
        "run_name": run_name,
        "label": label,
        "total_n": len(all_correct),
        "benchmarks_present": present_bms,
        "macro_acc": round(macro_acc, 4),
        "macro_finish_rate": round(macro_f, 4),
        "macro_acc_given_finish": round(macro_acc_f, 4),
        "micro_acc": round(micro_acc, 4),
        "micro_ci95": [round(micro_lo, 4), round(micro_hi, 4)],
        "mean_tool_calls": round(sum(all_calls) / len(all_calls), 2),
        "mean_wall_s": round(sum(all_walls) / len(all_walls), 2),
        "mean_total_tokens": round(sum(all_tokens) / len(all_tokens), 1) if all_tokens else None,
        "terminations_total": dict(term_totals),
        "per_benchmark": per_bm,
    }


def compare_pair(
    name: str,
    run_a: str,
    run_b: str,
    data_a: dict[str, dict[str, dict[str, Any]]],
    data_b: dict[str, dict[str, dict[str, Any]]],
    n_boot: int,
) -> dict[str, Any]:
    shared_bms = [bm for bm in BENCHMARKS if bm in data_a and bm in data_b]
    per_bm_stats: dict[str, Any] = {}
    per_bm_pairs: dict[str, tuple[list[int], list[int]]] = {}
    pooled_a: list[int] = []
    pooled_b: list[int] = []

    for bm in shared_bms:
        shared_ids = sorted(set(data_a[bm].keys()) & set(data_b[bm].keys()))
        av = [data_a[bm][i]["correct"] for i in shared_ids]
        bv = [data_b[bm][i]["correct"] for i in shared_ids]
        per_bm_pairs[bm] = (av, bv)
        pooled_a.extend(av)
        pooled_b.extend(bv)
        # b_cnt = A right, B wrong; c_cnt = A wrong, B right
        b_cnt = sum(1 for a, b in zip(av, bv) if a == 1 and b == 0)
        c_cnt = sum(1 for a, b in zip(av, bv) if a == 0 and b == 1)
        delta, lo, hi = paired_bootstrap_ci(av, bv, n_boot=n_boot, seed=42)
        chi2, p_chi2 = mcnemar_chi2_cc(b_cnt, c_cnt)
        p_exact = mcnemar_exact_p(b_cnt, c_cnt)
        per_bm_stats[bm] = {
            "n": len(shared_ids),
            "acc_a": round(sum(av) / len(av), 4),
            "acc_b": round(sum(bv) / len(bv), 4),
            "delta_b_minus_a": round(delta, 4),
            "ci95": [round(lo, 4), round(hi, 4)],
            "a1_b0": b_cnt,
            "a0_b1": c_cnt,
            "mcnemar_exact_p": p_exact,
            "mcnemar_chi2_cc": round(chi2, 4),
            "mcnemar_chi2_p": p_chi2,
        }

    b_tot = sum(1 for a, b in zip(pooled_a, pooled_b) if a == 1 and b == 0)
    c_tot = sum(1 for a, b in zip(pooled_a, pooled_b) if a == 0 and b == 1)
    p_delta, p_lo, p_hi = paired_bootstrap_ci(pooled_a, pooled_b, n_boot=n_boot, seed=42)
    m_delta, m_lo, m_hi = macro_paired_bootstrap_ci(per_bm_pairs, n_boot=n_boot, seed=42)
    chi2_t, p_chi2_t = mcnemar_chi2_cc(b_tot, c_tot)
    p_exact_t = mcnemar_exact_p(b_tot, c_tot)

    return {
        "comparison": name,
        "run_a": run_a,
        "run_b": run_b,
        "shared_benchmarks": shared_bms,
        "n_paired": len(pooled_a),
        "micro_acc_a": round(sum(pooled_a) / len(pooled_a), 4),
        "micro_acc_b": round(sum(pooled_b) / len(pooled_b), 4),
        "micro_delta_b_minus_a": round(p_delta, 4),
        "micro_ci95": [round(p_lo, 4), round(p_hi, 4)],
        "macro_delta_b_minus_a": round(m_delta, 4),
        "macro_ci95": [round(m_lo, 4), round(m_hi, 4)],
        "discordant_a1_b0": b_tot,
        "discordant_a0_b1": c_tot,
        "mcnemar_exact_p": p_exact_t,
        "mcnemar_chi2_cc": round(chi2_t, 4),
        "mcnemar_chi2_p": p_chi2_t,
        "per_benchmark": per_bm_stats,
    }


def render_markdown(summaries: list[dict[str, Any]], pairs: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append("# ICML Statistical Rigor & Error Taxonomy Report (Locked N=232)\n")
    lines.append("## 1. Headline Paired Comparisons (McNemar Exact Two-Sided p & 10,000-Sample Paired Bootstrap 95% CI)\n")
    lines.append("| Comparison (A → B) | N | Micro Δ (B−A) [95% CI] | Macro Δ (B−A) [95% CI] | Discordant (A1B0 / A0B1) | McNemar Exact p |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for p in pairs:
        md = p["micro_delta_b_minus_a"] * 100
        mlo, mhi = p["micro_ci95"][0] * 100, p["micro_ci95"][1] * 100
        mad = p["macro_delta_b_minus_a"] * 100
        malo, mahi = p["macro_ci95"][0] * 100, p["macro_ci95"][1] * 100
        pval = p["mcnemar_exact_p"]
        pstr = f"{pval:.2e}" if pval < 0.0001 else f"{pval:.4f}"
        sig = " ***" if pval < 0.001 else (" **" if pval < 0.01 else (" *" if pval < 0.05 else ""))
        lines.append(
            f"| {p['comparison']} | {p['n_paired']} | {md:+.1f}pp [{mlo:+.1f}, {mhi:+.1f}] | "
            f"{mad:+.1f}pp [{malo:+.1f}, {mahi:+.1f}] | {p['discordant_a1_b0']} / {p['discordant_a0_b1']} | {pstr}{sig} |"
        )

    lines.append("\n## 2. Uniform Efficiency & Error Taxonomy Table\n")
    lines.append("| Model / Run | N | Macro Acc | Micro Acc [95% CI] | Macro F | Acc\\|F | Calls | Wall (s) | Tok | Finish | GenTokLim | ToolLim | NoFinish | Timeout | OtherErr |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s in summaries:
        t = s["terminations_total"]
        tok_s = f"{s['mean_total_tokens']:,.0f}" if s["mean_total_tokens"] is not None else "—"
        lo, hi = s["micro_ci95"][0] * 100, s["micro_ci95"][1] * 100
        lines.append(
            f"| {s['label']} | {s['total_n']} | {s['macro_acc']*100:.1f}% | "
            f"{s['micro_acc']*100:.1f}% [{lo:.1f}, {hi:.1f}] | {s['macro_finish_rate']*100:.1f}% | "
            f"{s['macro_acc_given_finish']*100:.1f}% | {s['mean_tool_calls']:.2f} | {s['mean_wall_s']:.1f} | {tok_s} | "
            f"{t.get('finish', 0)} | {t.get('generation_token_limit', 0)} | {t.get('tool_call_limit', 0)} | "
            f"{t.get('assistant_without_finish', 0)} | {t.get('TimeoutError', 0)} | {t.get('other_error', 0)} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=str(ROOT / "run"))
    ap.add_argument("--output-dir", default=str(ROOT / "run/icml_stats"))
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    run_root = Path(args.run_root)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    summaries: list[dict[str, Any]] = []
    for rname, label in DEFAULT_RUN_ORDER:
        rdir = run_root / rname
        if not rdir.exists():
            continue
        data = load_run_records(rdir)
        if not data:
            continue
        loaded[rname] = data
        summaries.append(summarize_run(rname, label, data, n_boot=args.n_boot))

    pairs: list[dict[str, Any]] = []
    for cname, ra, rb in HEADLINE_PAIRS:
        if ra in loaded and rb in loaded:
            pairs.append(compare_pair(cname, ra, rb, loaded[ra], loaded[rb], n_boot=args.n_boot))

    payload = {
        "n_boot": args.n_boot,
        "runs_included": [s["run_name"] for s in summaries],
        "run_summaries": summaries,
        "paired_comparisons": pairs,
    }
    (out_dir / "icml_stats.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = render_markdown(summaries, pairs)
    (out_dir / "icml_stats_report.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
