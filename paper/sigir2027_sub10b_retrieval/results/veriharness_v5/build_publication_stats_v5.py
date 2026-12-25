#!/usr/bin/env python3
"""Frozen Publication Statistics Generator for VeriHarness v5 Manuscript.

Ingests:
  - GH1 runs (31 runs: Qwen3.5-4B Val 3-seed, Test all 8, LOO ablations -TermCtrl/-FullRead/-StubFIFO)
  - GH2 runs (30 runs: Qwen3-4B Val 3-seed + DocFinQA-test, RFT/SFT Val 3-seed, RFT/SFT Test all 8 + 3 -TermCtrl)
  - SparkyOne runs (4 legacy rl_only_v1 runs + closed_book + passive_bm25_no_ff controls)
  - SparkyOne dual-family judged judge_pool (Qwen2.5-32B primary A + Mistral-Small-24B audit_A)

Outputs:
  - Frozen publication JSON with exact numbers, 5,000-draw question-clustered paired bootstrap 95% CIs,
    paired sign-flip permutation p-values, dual-judge Cohen's kappa + strict/liberal bounds,
    Layer-2 E0 / Partial / Full Gold cliffs across Qwen3.5-4B & Qwen3-4B (3,600 Val eps),
    Leave-One-Out VeriHarness ablations, Closed-Book & Passive no-FF controls,
    Act 3 RFT/SFT Val gate + Test + 2x2 -TermCtrl + ContractNLI unseen-hypothesis breakdown.
"""
from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any

V5_ROOT = Path("/Users/vineethkalluru/.gemini/antigravity/brain/48d6493a-4f50-498f-b2d6-3aa8f2e6ba45/scratch/veriharness_v5")
RUNS_FINAL = V5_ROOT / "runs_final"
UNTOUCHED_5 = ("docfinqa_test", "contractnli_test", "musique_test", "qasper_untouched", "frames_untouched")
DEV_EXPOSED_3 = ("financebench", "scifact", "fanoutqa")
VAL_3 = ("docfinqa_val", "contractnli_val", "musique_val")
ALL_8 = UNTOUCHED_5 + DEV_EXPOSED_3


def load_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in open(p) if l.strip()]


def collect_unified_runs(unified_dir: Path) -> dict[str, Path]:
    """Copy all runs from gh1, gh2, sparky_rl_only_v1, sparky_controls into unified_dir,
    then overlay dual-family judged runs from judge_pool_done so every non-det run has A & audit_A."""
    if unified_dir.exists():
        shutil.rmtree(unified_dir)
    unified_dir.mkdir(parents=True)

    sources = [
        RUNS_FINAL / "gh1/runs/stage1_gh1",
        RUNS_FINAL / "gh2/runs/stage1_gh2",
        RUNS_FINAL / "gh2/runs/stage2_val",
        RUNS_FINAL / "gh2/runs/stage3_sft_test",
        RUNS_FINAL / "sparky_rl_only_v1",
        RUNS_FINAL / "sparky_controls",
    ]
    found: dict[str, Path] = {}
    for src in sources:
        if not src.exists():
            continue
        for d in sorted(src.iterdir()):
            if d.is_dir() and (d / "summary.json").exists() and (d / "results.jsonl").exists():
                dst = unified_dir / d.name
                shutil.copytree(d, dst)
                found[d.name] = dst

    # Overlay judged non-deterministic runs from SparkyOne judge_pool_done
    jpool = RUNS_FINAL / "judge_pool_done"
    if jpool.exists():
        for d in sorted(jpool.iterdir()):
            if d.is_dir() and (d / "results.jsonl").exists():
                dst = unified_dir / d.name
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(d, dst)
                found[d.name] = dst

    return found


def calc_stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    graded = [r for r in rows if r.get("A", -1) >= 0]
    ng = max(1, len(graded))
    e0 = [r for r in graded if r["E_hit"] == 0]
    pt = [r for r in graded if r["E_hit"] == 1 and r["E_full"] == 0]
    fl = [r for r in graded if r["E_full"] == 1]

    out: dict[str, Any] = {
        "N": n,
        "N_graded": len(graded),
        "F": round(100 * sum(r["F"] for r in rows) / n, 2),
        "FF": round(100 * sum(1 for r in rows if r.get("is_forced_finish")) / n, 2),
        "E_hit": round(100 * sum(r["E_hit"] for r in rows) / n, 2),
        "E_full": round(100 * sum(r["E_full"] for r in rows) / n, 2),
        "G_hit": round(100 * sum(r["G_hit"] for r in rows) / n, 2),
        "G_full": round(100 * sum(r["G_full"] for r in rows) / n, 2),
        "Acc": round(100 * sum(r["A"] for r in graded) / ng, 2) if graded else -1.0,
        "G_acc": round(100 * sum(r["G_acc"] for r in graded) / ng, 2) if graded else -1.0,
        "G_acc_strict": round(100 * sum(r["G_acc_strict"] for r in graded) / ng, 2) if graded else -1.0,
        "ungrounded": round(100 * sum(r["ungrounded_correct"] for r in graded) / ng, 2) if graded else -1.0,
        "cite_f1": round(100 * sum(r["cite_f1"] for r in rows) / n, 2),
        "mean_calls": round(sum(r.get("tool_calls", 0) for r in rows) / n, 2),
        "mean_ptoks": round(sum(r.get("prompt_tokens", 0) for r in rows) / n, 1),
        "mean_ctoks": round(sum(r.get("completion_tokens", 0) for r in rows) / n, 1),
        "slice_E0": {"pct": round(100 * len(e0) / ng, 2), "Acc": round(100 * sum(r["A"] for r in e0) / max(1, len(e0)), 2)},
        "slice_Part": {"pct": round(100 * len(pt) / ng, 2), "Acc": round(100 * sum(r["A"] for r in pt) / max(1, len(pt)), 2)},
        "slice_Full": {
            "pct": round(100 * len(fl) / ng, 2),
            "Acc": round(100 * sum(r["A"] for r in fl) / max(1, len(fl)), 2),
            "G_acc": round(100 * sum(r["G_acc"] for r in fl) / max(1, len(fl)), 2),
        },
    }
    # Dual-judge strict/liberal bounds if audit_A present
    both_rows = [r for r in graded if "audit_A" in r]
    if both_rows:
        nb = len(both_rows)
        # Note: rows with F==0 have A=0 and no audit_A; treat audit_A=0 when F==0 for run-level consensus
        both_a = sum(1 for r in graded if r["A"] == 1 and r.get("audit_A", 0) == 1)
        eith_a = sum(1 for r in graded if r["A"] == 1 or r.get("audit_A", 0) == 1)
        both_g = sum(1 for r in graded if r["F"] == 1 and r["G_hit"] == 1 and r["A"] == 1 and r.get("audit_A", 0) == 1)
        eith_g = sum(1 for r in graded if r["F"] == 1 and r["G_hit"] == 1 and (r["A"] == 1 or r.get("audit_A", 0) == 1))
        out["both_Acc"] = round(100 * both_a / ng, 2)
        out["either_Acc"] = round(100 * eith_a / ng, 2)
        out["both_G_acc"] = round(100 * both_g / ng, 2)
        out["either_G_acc"] = round(100 * eith_g / ng, 2)
        out["mistral_Acc"] = round(100 * sum(r.get("audit_A", 0) for r in graded) / ng, 2)
        out["mistral_G_acc"] = round(100 * sum(1 for r in graded if r["F"] == 1 and r["G_hit"] == 1 and r.get("audit_A", 0) == 1) / ng, 2)
    if any("fanout_loose" in r for r in rows):
        out["fanout_loose"] = round(100 * sum(r.get("fanout_loose", 0.0) for r in rows) / n, 2)
        out["fanout_g_loose"] = round(100 * sum(r.get("fanout_g_loose_any", 0.0) for r in rows) / n, 2)
    unseen = [r for r in graded if r.get("unseen_hypothesis") is True]
    seen = [r for r in graded if r.get("unseen_hypothesis") is False]
    if unseen:
        out["unseen_hyp_G_acc"] = round(100 * sum(r["G_acc"] for r in unseen) / len(unseen), 2)
        out["unseen_hyp_Acc"] = round(100 * sum(r["A"] for r in unseen) / len(unseen), 2)
        out["seen_hyp_G_acc"] = round(100 * sum(r["G_acc"] for r in seen) / max(1, len(seen)), 2)
        out["seen_hyp_Acc"] = round(100 * sum(r["A"] for r in seen) / max(1, len(seen)), 2)
    return out


def paired_test_runs(
    cand_rows_by_sp: dict[str, list[dict[str, Any]]],
    base_rows_by_sp: dict[str, list[dict[str, Any]]],
    metric: str = "G_acc",
    scale: float = 100.0,
    n_boot: int = 5000,
    n_perm: int = 5000,
    seed: int = 2027,
) -> dict[str, Any]:
    rng = random.Random(seed)
    diffs_by_sp: dict[str, list[float]] = {}
    splits = sorted(set(cand_rows_by_sp) & set(base_rows_by_sp))
    for sp in splits:
        cb: dict[str, list[dict[str, Any]]] = {}
        bb: dict[str, list[dict[str, Any]]] = {}
        for r in cand_rows_by_sp[sp]:
            if r.get("A", -1) >= 0:
                cb.setdefault(r["id"], []).append(r)
        for r in base_rows_by_sp[sp]:
            if r.get("A", -1) >= 0:
                bb.setdefault(r["id"], []).append(r)
        qids = sorted(set(cb) & set(bb))
        arr = [
            sum(r[metric] for r in cb[q]) / len(cb[q]) - sum(r[metric] for r in bb[q]) / len(bb[q])
            for q in qids
        ]
        if arr:
            diffs_by_sp[sp] = arr
    used = sorted(diffs_by_sp)
    if not used:
        return {}
    obs = sum(sum(diffs_by_sp[sp]) / len(diffs_by_sp[sp]) for sp in used) / len(used)
    boots = sorted(
        sum(
            sum(diffs_by_sp[sp][rng.randrange(len(diffs_by_sp[sp]))] for _ in range(len(diffs_by_sp[sp]))) / len(diffs_by_sp[sp])
            for sp in used
        ) / len(used)
        for _ in range(n_boot)
    )
    ge = sum(
        1 for _ in range(n_perm)
        if abs(sum(sum((d if rng.getrandbits(1) else -d) for d in diffs_by_sp[sp]) / len(diffs_by_sp[sp]) for sp in used) / len(used)) >= abs(obs) - 1e-12
    )
    return {
        "splits": used,
        "N_q": sum(len(diffs_by_sp[sp]) for sp in used),
        "diff": round(obs * scale, 2),
        "ci95": [round(boots[int(0.025 * n_boot)] * scale, 2), round(boots[int(0.975 * n_boot)] * scale, 2)],
        "p_perm": round((ge + 1) / (n_perm + 1), 5),
        "per_split": {sp: round(sum(diffs_by_sp[sp]) / len(diffs_by_sp[sp]) * scale, 2) for sp in used},
    }


def main() -> None:
    unified = RUNS_FINAL / "unified_all"
    found = collect_unified_runs(unified)
    print(f"[pub_stats] Unified {len(found)} runs in {unified}")

    all_runs: dict[str, dict[str, Any]] = {}
    by_dom_pairs: dict[str, list[tuple[int, int]]] = {}
    for name, d in sorted(found.items()):
        rows = load_jsonl(d / "results.jsonl")
        all_runs[name] = calc_stats(rows)
        for r in rows:
            if r.get("A", -1) >= 0 and "audit_A" in r:
                by_dom_pairs.setdefault(r["domain"], []).append((int(r["A"]), int(r["audit_A"])))

    # Dual-judge agreement across ALL non-deterministic rows
    dual_judge: dict[str, Any] = {}
    all_pairs: list[tuple[int, int]] = []
    for dom, pairs in sorted(by_dom_pairs.items()):
        all_pairs.extend(pairs)
        n = len(pairs)
        ag = sum(1 for a, b in pairs if a == b) / n
        pa = sum(a for a, _ in pairs) / n
        pb = sum(b for _, b in pairs) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        dual_judge[dom] = {
            "N": n, "qwen_pct": round(100 * pa, 2), "mistral_pct": round(100 * pb, 2),
            "agree_pct": round(100 * ag, 2), "kappa": round((ag - pe) / max(1e-12, 1 - pe), 4),
        }
    if all_pairs:
        n = len(all_pairs)
        ag = sum(1 for a, b in all_pairs if a == b) / n
        pa = sum(a for a, _ in all_pairs) / n
        pb = sum(b for _, b in all_pairs) / n
        pe = pa * pb + (1 - pa) * (1 - pb)
        dual_judge["POOLED"] = {
            "N": n, "qwen_pct": round(100 * pa, 2), "mistral_pct": round(100 * pb, 2),
            "agree_pct": round(100 * ag, 2), "kappa": round((ag - pe) / max(1e-12, 1 - pe), 4),
        }

    # Helper to load multi-seed or single-seed arm splits
    def load_splits(prefix: str, splits: tuple[str, ...], seeds: tuple[int, ...] = (101,)) -> dict[str, list[dict[str, Any]]]:
        out = {}
        for sp in splits:
            rows = []
            for s in seeds:
                nm = f"{prefix}_{sp}_s{s}"
                if nm in found:
                    rows.extend(load_jsonl(found[nm] / "results.jsonl"))
            if rows:
                out[sp] = rows
        return out

    # 1. Val 1800-ep Layer-2 & SFT vs Base paired tests
    q35_val = load_splits("q35_vh", VAL_3, (101, 202, 303))
    q3_val = load_splits("q3_vh", VAL_3, (101, 202, 303))
    sft_val = load_splits("q35_rft_sft_s1", VAL_3, (101, 202, 303))

    val_layer2 = {
        "q35_vh": {sp: calc_stats(rows) for sp, rows in q35_val.items()},
        "q3_vh": {sp: calc_stats(rows) for sp, rows in q3_val.items()},
        "q35_rft_sft_s1": {sp: calc_stats(rows) for sp, rows in sft_val.items()},
    }
    val_paired_sft_vs_base = {
        m: paired_test_runs(sft_val, q35_val, m, scale)
        for m, scale in [("A", 100.0), ("G_acc", 100.0), ("G_acc_strict", 100.0), ("E_hit", 100.0), ("E_full", 100.0), ("cite_f1", 100.0), ("ungrounded_correct", 100.0), ("completion_tokens", 1.0), ("tool_calls", 1.0)]
    }

    # 2. Untouched-5 & All-8 Test paired tests (seed 101)
    q35_u5 = load_splits("q35_vh", UNTOUCHED_5)
    sft_u5 = load_splits("q35_rft_sft_s1_vh", UNTOUCHED_5)
    noterm_u5 = load_splits("q35_noterm", UNTOUCHED_5)
    nofull_4 = load_splits("q35_nofullread", ("docfinqa_test", "contractnli_test", "musique_test", "frames_untouched", "scifact"))
    q35_for_nofull = load_splits("q35_vh", ("docfinqa_test", "contractnli_test", "musique_test", "frames_untouched", "scifact"))
    cb_u5 = load_splits("q35_closedbook", UNTOUCHED_5)
    pas_u5 = load_splits("q35_passive_noff", UNTOUCHED_5)

    q35_all8 = load_splits("q35_vh", ALL_8)
    sft_all8 = load_splits("q35_rft_sft_s1_vh", ALL_8)

    # 2x2 -TermCtrl on the 3 deterministic untouched sets
    det3 = ("docfinqa_test", "contractnli_test", "musique_test")
    sft_noterm_3 = load_splits("q35_rft_sft_s1_noterm", det3)
    base_noterm_3 = load_splits("q35_noterm", det3)
    sft_vh_3 = load_splits("q35_rft_sft_s1_vh", det3)
    base_vh_3 = load_splits("q35_vh", det3)

    contrasts = {
        "u5_sft_vs_base_G_acc": paired_test_runs(sft_u5, q35_u5, "G_acc"),
        "u5_sft_vs_base_G_acc_strict": paired_test_runs(sft_u5, q35_u5, "G_acc_strict"),
        "u5_sft_vs_base_A": paired_test_runs(sft_u5, q35_u5, "A"),
        "u5_sft_vs_base_E_full": paired_test_runs(sft_u5, q35_u5, "E_full"),
        "u5_sft_vs_base_ctoks": paired_test_runs(sft_u5, q35_u5, "completion_tokens", 1.0),
        "all8_sft_vs_base_G_acc": paired_test_runs(sft_all8, q35_all8, "G_acc"),
        "all8_sft_vs_base_G_acc_strict": paired_test_runs(sft_all8, q35_all8, "G_acc_strict"),
        "all8_sft_vs_base_E_full": paired_test_runs(sft_all8, q35_all8, "E_full"),
        "all8_sft_vs_base_ctoks": paired_test_runs(sft_all8, q35_all8, "completion_tokens", 1.0),
        "u5_vh_vs_noterm_G_acc": paired_test_runs(q35_u5, noterm_u5, "G_acc"),
        "u5_vh_vs_noterm_F": paired_test_runs(q35_u5, noterm_u5, "F"),
        "nofull_5set_vh_vs_nofull_E_full": paired_test_runs(q35_for_nofull, nofull_4, "E_full"),
        "nofull_5set_vh_vs_nofull_G_acc": paired_test_runs(q35_for_nofull, nofull_4, "G_acc"),
        "nofull_5set_vh_vs_nofull_G_acc_strict": paired_test_runs(q35_for_nofull, nofull_4, "G_acc_strict"),
        "u5_vh_vs_closedbook_G_acc": paired_test_runs(q35_u5, cb_u5, "G_acc"),
        "u5_vh_vs_closedbook_A": paired_test_runs(q35_u5, cb_u5, "A"),
        "u5_vh_vs_passive_noff_G_acc": paired_test_runs(q35_u5, pas_u5, "G_acc"),
        "u5_vh_vs_passive_noff_A": paired_test_runs(q35_u5, pas_u5, "A"),
        "det3_sft_noterm_vs_base_noterm_G_acc": paired_test_runs(sft_noterm_3, base_noterm_3, "G_acc"),
        "det3_sft_noterm_vs_base_noterm_F": paired_test_runs(sft_noterm_3, base_noterm_3, "F"),
        "det3_sft_vh_vs_sft_noterm_G_acc": paired_test_runs(sft_vh_3, sft_noterm_3, "G_acc"),
        "det3_sft_vh_vs_sft_noterm_F": paired_test_runs(sft_vh_3, sft_noterm_3, "F"),
    }

    report = {
        "n_runs_unified": len(found),
        "dual_judge": dual_judge,
        "val_layer2": val_layer2,
        "val_paired_sft_vs_base": val_paired_sft_vs_base,
        "contrasts": contrasts,
        "runs": all_runs,
    }
    out_p = RUNS_FINAL / "v5_publication_stats.json"
    out_p.write_text(json.dumps(report, indent=2))
    print(f"[pub_stats] Wrote {out_p}")
    print("\n=== DUAL JUDGE ===")
    print(json.dumps(dual_judge, indent=2))
    print("\n=== KEY CONTRASTS ===")
    for k, v in contrasts.items():
        if v:
            print(f"  {k:40s}: diff={v['diff']:+6.2f} CI={v['ci95']} p={v['p_perm']:.5f} | {v['per_split']}")


if __name__ == "__main__":
    main()
