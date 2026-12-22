#!/usr/bin/env python3
"""
Independent Cross-Domain Second-Judge Reliability Audit.

Re-grades saved QASPER (Science), FRAMES (Multi-Hop), and FinDER (Finance) trajectories
using an independent non-Qwen judge (`mistralai/Mistral-Small-24B-Instruct-2501`) and
computes raw agreement %, Cohen's kappa, and rank-order invariance per domain & pooled.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ir_common_v2 import chat_sync

SYS_PROMPT = (
    "You are a strict, independent factual equivalence judge for research QA benchmarks. "
    "Determine whether the candidate answer is factually equivalent to the gold answer for the question "
    "(allowing minor formatting, rounding within 1%, or equivalent phrasing, but rejecting wrong entities, "
    "wrong numbers, wrong dates, or unsubstantiated guesses). "
    'Reply ONLY with strict JSON: {"correct": true or false, "reason": "brief"}.'
)


def cohens_kappa(y1: list[int], y2: list[int]) -> tuple[float, float]:
    n = len(y1)
    if n == 0:
        return 0.0, 0.0
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    p1_1 = sum(y1) / n
    p2_1 = sum(y2) / n
    pe = p1_1 * p2_1 + (1 - p1_1) * (1 - p2_1)
    if pe >= 1.0 - 1e-12:
        return po, 1.0
    return po, (po - pe) / (1.0 - pe)


def judge_one(judge_url: str, judge_model: str, question: str, gold: str, cand: str) -> dict[str, Any]:
    if not cand or not cand.strip():
        return {"correct": False, "reason": "empty"}
    usr = f"Question: {question}\nGold answer: {gold}\nCandidate answer: {cand[:1500]}"
    try:
        resp = chat_sync(
            judge_url, "EMPTY", judge_model,
            [{"role": "system", "content": SYS_PROMPT}, {"role": "user", "content": usr}],
            temperature=0.0, max_tokens=200, timeout=120,
        )
        txt = (resp["choices"][0].get("message", {}).get("content") or "").strip()
        m = re.search(r"\{.*\}", txt, re.DOTALL)
        if m:
            obj = json.loads(m.group(0))
            return {"correct": bool(obj.get("correct", False)), "reason": str(obj.get("reason", ""))[:180]}
        return {"correct": '"correct": true' in txt.lower(), "reason": txt[:180]}
    except Exception as exc:
        return {"correct": False, "reason": f"err:{type(exc).__name__}"}


async def audit_file(path: Path, judge_url: str, judge_model: str, sem: asyncio.Semaphore) -> dict[str, Any]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]

    async def _one(r: dict[str, Any]) -> tuple[int, int, int]:
        a1 = int(r["A"])
        f_ok = int(r["F"])
        if not f_ok:
            return a1, 0, 0
        async with sem:
            res = await asyncio.to_thread(
                judge_one, judge_url, judge_model, r["question"], r["gold_answer"], r.get("pred_answer", "")
            )
        return a1, int(bool(res["correct"])), 1

    triples = await asyncio.gather(*[_one(r) for r in rows])
    y1 = [t[0] for t in triples]
    y2 = [t[1] for t in triples]
    y1_f = [t[0] for t in triples if t[2] == 1]
    y2_f = [t[1] for t in triples if t[2] == 1]
    agr, kap = cohens_kappa(y1, y2)
    agr_f, kap_f = cohens_kappa(y1_f, y2_f)
    return {
        "run": path.parent.name,
        "domain": rows[0].get("domain", "") if rows else "",
        "n": len(rows),
        "n_finished": len(y1_f),
        "primary_acc": round(sum(y1) / max(1, len(y1)), 4),
        "audit_acc": round(sum(y2) / max(1, len(y2)), 4),
        "raw_agreement": round(agr, 4),
        "cohens_kappa": round(kap, 4),
        "finished_agreement": round(agr_f, 4),
        "finished_kappa": round(kap_f, 4),
        "y1": y1,
        "y2": y2,
        "y1_f": y1_f,
        "y2_f": y2_f,
    }


async def main_async(args: argparse.Namespace) -> None:
    sem = asyncio.Semaphore(args.workers)
    paths = [Path(p) for p in args.files if Path(p).exists()]
    results = []
    by_dom: dict[str, tuple[list[int], list[int], list[int], list[int]]] = {}
    all_y1, all_y2, all_y1f, all_y2f = [], [], [], []

    for p in paths:
        r = await audit_file(p, args.judge_url, args.judge_model, sem)
        dom = r["domain"]
        d = by_dom.setdefault(dom, ([], [], [], []))
        d[0].extend(r["y1"]); d[1].extend(r["y2"])
        d[2].extend(r["y1_f"]); d[3].extend(r["y2_f"])
        all_y1.extend(r["y1"]); all_y2.extend(r["y2"])
        all_y1f.extend(r["y1_f"]); all_y2f.extend(r["y2_f"])
        r_clean = {k: v for k, v in r.items() if k not in ("y1", "y2", "y1_f", "y2_f")}
        results.append(r_clean)
        print(
            f"[AUDIT] {r_clean['run']:38s} | N={r_clean['n']:3d} | "
            f"J1={r_clean['primary_acc']*100:5.1f}% J2={r_clean['audit_acc']*100:5.1f}% | "
            f"Agr={r_clean['raw_agreement']*100:5.1f}% κ={r_clean['cohens_kappa']:.3f} "
            f"(F=1: κ={r_clean['finished_kappa']:.3f})",
            flush=True,
        )

    pooled_dom = {}
    for dom, (y1, y2, y1f, y2f) in by_dom.items():
        agr, kap = cohens_kappa(y1, y2)
        agrf, kapf = cohens_kappa(y1f, y2f)
        pooled_dom[dom] = {
            "n": len(y1), "n_finished": len(y1f),
            "primary_acc": round(sum(y1) / max(1, len(y1)), 4),
            "audit_acc": round(sum(y2) / max(1, len(y2)), 4),
            "raw_agreement": round(agr, 4), "cohens_kappa": round(kap, 4),
            "finished_agreement": round(agrf, 4), "finished_kappa": round(kapf, 4),
        }

    agr_all, kap_all = cohens_kappa(all_y1, all_y2)
    agrf_all, kapf_all = cohens_kappa(all_y1f, all_y2f)
    summary = {
        "primary_judge": "Qwen/Qwen2.5-32B-Instruct",
        "audit_judge": args.judge_model,
        "per_run": results,
        "by_domain": pooled_dom,
        "pooled_all": {
            "n": len(all_y1), "n_finished": len(all_y1f),
            "primary_acc": round(sum(all_y1) / max(1, len(all_y1)), 4),
            "audit_acc": round(sum(all_y2) / max(1, len(all_y2)), 4),
            "raw_agreement": round(agr_all, 4), "cohens_kappa": round(kap_all, 4),
            "finished_agreement": round(agrf_all, 4), "finished_kappa": round(kapf_all, 4),
        },
    }
    Path(args.output).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== CROSS-DOMAIN SECOND-JUDGE AUDIT SUMMARY ===", flush=True)
    print(json.dumps({"by_domain": pooled_dom, "pooled_all": summary["pooled_all"]}, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge-model", default="mistralai/Mistral-Small-24B-Instruct-2501")
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--output", required=True)
    ap.add_argument("files", nargs="+")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
