#!/usr/bin/env python3
"""High-throughput offline batch judge & dual-family cross-audit (v3).

Grades ALL pending `A == -1` records across `scratch/sigir_v3/runs/*/results.jsonl`
in a single fast concurrency-48 pass, then rewrites exact `summary.json` files.
Also supports `--audit-mode` (Mistral-Small-24B) writing `audit_A` + `sigir_v3_dual_judge_audit.json`.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from eval_v3 import make_llm_judge


def recompute_summary(run_dir: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    sp = run_dir / "summary.json"
    old = json.loads(sp.read_text()) if sp.exists() else {}
    n = max(1, len(rows))
    fit_rows = [r for r in rows if r.get("fits_in_context", True)]
    num_rows = [r for r in rows if r.get("is_numeric")]
    term_counts: dict[str, int] = {}
    for r in rows:
        tr = r.get("termination_reason", "unknown")
        term_counts[tr] = term_counts.get(tr, 0) + 1
    e0 = sum(1 for r in rows if r["E_hit"] == 0)
    e1f0 = sum(1 for r in rows if r["E_hit"] == 1 and r["F"] == 0)
    e1f1a0 = sum(1 for r in rows if r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 0)
    e1f1a1g0 = sum(1 for r in rows if r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 1 and r["G_acc"] == 0)
    passed = sum(1 for r in rows if r["G_acc"] == 1)

    summary = dict(old)
    summary.update({
        "domain": rows[0]["domain"] if rows else old.get("domain", ""),
        "mode": rows[0]["mode"] if rows else old.get("mode", ""),
        "N": len(rows),
        "N_fits": len(fit_rows),
        "Acc": round(sum(max(0, r["A"]) for r in rows) / n, 4),
        "Acc_on_fits": round(sum(max(0, r["A"]) for r in fit_rows) / max(1, len(fit_rows)), 4),
        "Acc_numeric": round(sum(max(0, r["A"]) for r in num_rows) / max(1, len(num_rows)), 4) if num_rows else None,
        "det_num_acc": round(sum(r.get("det_num_acc", 0) for r in num_rows) / max(1, len(num_rows)), 4) if num_rows else None,
        "G_acc": round(sum(max(0, r["G_acc"]) for r in rows) / n, 4),
        "G_hit": round(sum(r["G_hit"] for r in rows) / n, 4),
        "F": round(sum(r["F"] for r in rows) / n, 4),
        "E_hit": round(sum(r["E_hit"] for r in rows) / n, 4),
        "E_recall": round(sum(r["E_recall"] for r in rows) / n, 4),
        "E_full": round(sum(r["E_full"] for r in rows) / n, 4),
        "joint_4factor": {"E0": e0, "E1F0": e1f0, "E1F1A0": e1f1a0, "E1F1A1G0": e1f1a1g0, "Pass": passed},
        "termination_counts": term_counts,
        "mean_tool_calls": round(sum(r.get("tool_calls", 0) for r in rows) / n, 3),
        "mean_python_calls": round(sum(r.get("python_calls", 0) for r in rows) / n, 3),
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens", 0) for r in rows) / n, 1),
        "mean_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in rows) / n, 1),
        "mean_wall_s": round(sum(r.get("wall_s", 0.0) for r in rows) / n, 2),
        "mean_search_s": round(sum(r.get("search_s", 0.0) for r in rows) / n, 4),
        "mean_gpu_ms": round(sum(r.get("gpu_ms", 0.0) for r in rows) / n, 2),
        "compaction_rate": round(sum(1 for r in rows if r.get("compaction_triggered")) / n, 4),
        "mean_post_gold_turns": round(sum(r.get("post_gold_turns", 0) for r in rows) / n, 3),
    })
    sp.write_text(json.dumps(summary, indent=2))
    return summary


async def run_batch(args: argparse.Namespace) -> None:
    runs_dir = Path(args.runs_dir)
    judge_fn = make_llm_judge(args.judge_url, args.judge_model, "EMPTY")
    audit_fn = make_llm_judge(args.audit_url, args.audit_model, "EMPTY") if args.audit_url else None
    sem_j = asyncio.Semaphore(args.concurrency)
    sem_a = asyncio.Semaphore(args.concurrency)

    run_dirs = sorted(p.parent for p in runs_dir.glob("*/summary.json") if (p.parent / "results.jsonl").exists())
    if args.filter:
        run_dirs = [d for d in run_dirs if args.filter in d.name]

    # Collect all pending work across all runs
    loaded: dict[Path, list[dict[str, Any]]] = {}
    j_tasks: list[tuple[Path, int, dict[str, Any]]] = []
    a_tasks: list[tuple[Path, int, dict[str, Any]]] = []
    for rd in run_dirs:
        rows = [json.loads(l) for l in open(rd / "results.jsonl") if l.strip()]
        loaded[rd] = rows
        for idx, r in enumerate(rows):
            if r["domain"] == "contractnli":
                continue
            if audit_fn is not None:
                if r.get("A") == -1:
                    j_tasks.append((rd, idx, r))
                if r.get("F") == 1 and r.get("pred_answer") and "audit_A" not in r:
                    a_tasks.append((rd, idx, r))
            elif args.audit_mode:
                if r.get("F") == 1 and r.get("pred_answer") and "audit_A" not in r:
                    a_tasks.append((rd, idx, r))
            else:
                if r.get("A") == -1:
                    j_tasks.append((rd, idx, r))

    print(
        f"[batch_judge] simultaneous={audit_fn is not None} audit_mode={args.audit_mode} | "
        f"run_dirs={len(run_dirs)} | primary_pending={len(j_tasks)} | audit_pending={len(a_tasks)}",
        flush=True,
    )

    t0 = time.perf_counter()
    j_done = 0
    a_done = 0

    async def _grade_primary(rd: Path, idx: int, r: dict[str, Any]) -> None:
        nonlocal j_done
        async with sem_j:
            jr = await asyncio.to_thread(judge_fn, r["question"], r["gold_answer"], r["pred_answer"])
        r["A"] = 1 if jr["correct"] else 0
        r["judge_reason"] = jr["reason"]
        r["G_acc"] = 1 if (r["F"] == 1 and r["A"] == 1 and r["G_hit"] == 1) else 0
        j_done += 1
        if j_done % 500 == 0 or j_done == len(j_tasks):
            print(f"  [primary] {j_done}/{len(j_tasks)} graded ({time.perf_counter()-t0:.1f}s)", flush=True)

    async def _grade_audit(rd: Path, idx: int, r: dict[str, Any]) -> None:
        nonlocal a_done
        fn = audit_fn if audit_fn is not None else judge_fn
        async with sem_a:
            jr = await asyncio.to_thread(fn, r["question"], r["gold_answer"], r["pred_answer"])
        r["audit_A"] = 1 if jr["correct"] else 0
        r["audit_reason"] = jr["reason"]
        a_done += 1
        if a_done % 500 == 0 or a_done == len(a_tasks):
            print(f"  [audit]   {a_done}/{len(a_tasks)} graded ({time.perf_counter()-t0:.1f}s)", flush=True)

    coros = [_grade_primary(rd, idx, r) for rd, idx, r in j_tasks] + [_grade_audit(rd, idx, r) for rd, idx, r in a_tasks]
    if coros:
        await asyncio.gather(*coros)

    # Write updated files & summaries
    for rd, rows in loaded.items():
        with open(rd / "results.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        s = recompute_summary(rd, rows)
        if j_tasks or not args.audit_mode:
            print(f"  UPDATED {rd.name:44s} -> Acc={s['Acc']*100:5.1f}% G-Acc={s['G_acc']*100:5.1f}% F={s['F']*100:5.1f}% E={s['E_hit']*100:5.1f}%", flush=True)

    if args.audit_mode or audit_fn is not None:
        # Compute Cohen's kappa per domain and overall
        by_dom: dict[str, list[tuple[int, int]]] = {}
        for rd, rows in loaded.items():
            for r in rows:
                if r["domain"] != "contractnli" and "audit_A" in r and r.get("A", -1) >= 0:
                    by_dom.setdefault(r["domain"], []).append((int(r["A"]), int(r["audit_A"])))
        report = {}
        all_pairs = []
        for dom, pairs in sorted(by_dom.items()):
            all_pairs.extend(pairs)
            report[dom] = _kappa(pairs)
        report["POOLED_ALL_DOMAINS"] = _kappa(all_pairs)
        out_p = HERE / "sigir_v3_dual_judge_audit.json"
        out_p.write_text(json.dumps(report, indent=2))
        print("DUAL-FAMILY AUDIT REPORT:", json.dumps(report, indent=2), flush=True)


def _kappa(pairs: list[tuple[int, int]]) -> dict[str, Any]:
    n = len(pairs)
    if n == 0:
        return {"N": 0}
    po = sum(1 for a, b in pairs if a == b) / n
    p1 = sum(a for a, _ in pairs) / n
    p2 = sum(b for _, b in pairs) / n
    pe = p1 * p2 + (1 - p1) * (1 - p2)
    k = (po - pe) / (1 - pe) if abs(1 - pe) > 1e-12 else 1.0
    return {"N": n, "J1_Acc": round(p1, 4), "J2_Acc": round(p2, 4), "agreement": round(po, 4), "kappa": round(k, 4)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(HERE / "runs"))
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--audit-url", default="")
    ap.add_argument("--audit-model", default="")
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--audit-mode", action="store_true", default=False)
    ap.add_argument("--filter", default="")
    asyncio.run(run_batch(ap.parse_args()))
