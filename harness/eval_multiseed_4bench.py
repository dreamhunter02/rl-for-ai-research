#!/usr/bin/env python3
"""
Phase 4 Multi-Seed Variance Evaluator (k=3 seeds at T=0.6) on locked N=232 ICML holdout.
Clean wrapper around harness/eval_openai_4bench.py (without modifying it) that injects
the requested `seed` into every vLLM /v1/chat/completions payload, runs seeds sequentially
against a single vLLM server, and aggregates per-benchmark + macro mean ± std.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import eval_openai_4bench as e4


def _make_seeded_chat_sync(seed: int):
    def _seeded_openai_chat_sync(
        base_url: str,
        api_key: str,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        temperature: float = 0.6,
        max_tokens: int = 3072,
        timeout: int = 480,
    ) -> dict[str, Any]:
        url = base_url.rstrip("/") + "/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if tools:
            payload["tools"] = [{"type": "function", "function": t} for t in tools]
            payload["tool_choice"] = "auto"
        data = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return _seeded_openai_chat_sync


def _mean_std(vals: list[float]) -> dict[str, float]:
    n = len(vals)
    m = sum(vals) / max(1, n)
    var = sum((x - m) ** 2 for x in vals) / max(1, n - 1) if n > 1 else 0.0
    return {"mean": round(m, 4), "std": round(math.sqrt(var), 4), "values": [round(x, 4) for x in vals]}


def aggregate_seeds(out_root: Path, seeds: list[int], model: str, temperature: float) -> dict[str, Any]:
    per_seed = {}
    bms = ["financebench", "finagentbench", "finretrieval", "finsearchcomp"]
    acc_by_bm: dict[str, list[float]] = {b: [] for b in bms}
    f_by_bm: dict[str, list[float]] = {b: [] for b in bms}
    fb_gacc: list[float] = []
    fb_e: list[float] = []
    macro_accs: list[float] = []
    macro_fs: list[float] = []

    for sd in seeds:
        sp = out_root / f"seed_{sd}" / "overall_summary.json"
        data = json.loads(sp.read_text(encoding="utf-8"))
        bdata = data["benchmarks"]
        seed_accs = []
        seed_fs = []
        for b in bms:
            if b == "financebench":
                a = float(bdata[b]["accuracy_A1"])
                f = float(bdata[b]["finish_rate"])
                fb_gacc.append(float(bdata[b]["grounded_accuracy"]))
                fb_e.append(float(bdata[b]["mean_E"]))
            else:
                a = float(bdata[b]["accuracy"])
                f = float(bdata[b]["finish_rate"])
            acc_by_bm[b].append(a)
            f_by_bm[b].append(f)
            seed_accs.append(a)
            seed_fs.append(f)
        ma = sum(seed_accs) / 4.0
        mf = sum(seed_fs) / 4.0
        macro_accs.append(ma)
        macro_fs.append(mf)
        per_seed[f"seed_{sd}"] = {
            "macro_acc": round(ma, 4),
            "macro_finish_rate": round(mf, 4),
            "benchmarks": bdata,
        }

    summary = {
        "model": model,
        "temperature": temperature,
        "seeds": seeds,
        "macro_acc": _mean_std(macro_accs),
        "macro_finish_rate": _mean_std(macro_fs),
        "per_benchmark_acc": {b: _mean_std(acc_by_bm[b]) for b in bms},
        "per_benchmark_finish_rate": {b: _mean_std(f_by_bm[b]) for b in bms},
        "financebench_grounded_acc": _mean_std(fb_gacc),
        "financebench_mean_E": _mean_std(fb_e),
        "per_seed": per_seed,
    }
    (out_root / "summary_seeds.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--output-root", required=True)
    args = ap.parse_args()

    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for sd in args.seeds:
        sd_dir = out_root / f"seed_{sd}"
        if (sd_dir / "overall_summary.json").exists():
            print(f"[multiseed] seed_{sd} already complete; skipping.", flush=True)
            continue
        print(f"\n================ MULTISEED {args.model} | seed={sd} | T={args.temperature} ================", flush=True)
        e4._openai_chat_sync = _make_seeded_chat_sync(sd)
        sys.argv = [
            "eval_openai_4bench.py",
            "--base-url", args.base_url,
            "--model", args.model,
            "--icml-eval",
            "--temperature", str(args.temperature),
            "--max-tokens", str(args.max_tokens),
            "--workers", str(args.workers),
            "--split-file", args.split_file,
            "--output-dir", str(sd_dir),
        ]
        await e4.main()
        # Stamp seed into overall_summary.json for audit clarity
        sp = sd_dir / "overall_summary.json"
        if sp.exists():
            ov = json.loads(sp.read_text(encoding="utf-8"))
            ov["seed"] = sd
            ov["temperature"] = args.temperature
            ov["max_tokens"] = args.max_tokens
            sp.write_text(json.dumps(ov, indent=2), encoding="utf-8")

    summary = aggregate_seeds(out_root, args.seeds, args.model, args.temperature)
    print("\n=== MULTISEED SUMMARY ===", json.dumps({
        "model": summary["model"],
        "temperature": summary["temperature"],
        "macro_acc": summary["macro_acc"],
        "per_benchmark_acc": summary["per_benchmark_acc"],
        "financebench_grounded_acc": summary["financebench_grounded_acc"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
