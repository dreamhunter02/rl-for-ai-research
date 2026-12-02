#!/usr/bin/env python3
"""
Phase 4 — Independent Second LLM Judge & Deterministic Numeric-Tolerance Audit.
Re-scores full N=232 of selected Financeharness runs with an independent NVIDIA
Inference Hub model (default: azure/openai/gpt-5-mini), runs deterministic
numeric-tolerance verification where gold is numeric, and reports raw agreement %
and Cohen's kappa per benchmark, per run, and pooled.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import os
import random
import re
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
BENCHMARKS = ("financebench", "finagentbench", "finretrieval", "finsearchcomp")
DEFAULT_RUNS = [
    "qwen35_4b_base_v35_4bench",
    "qwen35_4b_sft_rl_v1_N232",
    "qwen35_4b_rl_only_v1_N232",
    "glm53_flash_v35_N232",
]
INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"
INFERENCE_HUB_KEY_FILE = Path.home() / ".config/inference-hub/api_key"

JUDGE_SYSTEM_PROMPT = (
    "You are an independent, strict financial benchmark grader. "
    "Given a financial question, the ground-truth reference answer, and a candidate answer, "
    "determine whether the candidate answer is factually and numerically equivalent to the reference answer. "
    "Allow reasonable rounding (within ~1% relative tolerance for continuous financial metrics), equivalent units "
    "(e.g. $5,409 million == $5.409 billion; 14.2% == 0.142), and equivalent phrasing. "
    "Mark incorrect (0) if the candidate abstains when a concrete answer is required, gives the wrong sign, "
    "gives the wrong entity/period, or differs materially from the reference answer. "
    'Respond with JSON ONLY: {"correct": 0 or 1, "reason": "brief 1-sentence justification"}.'
)

_RATE_LOCK = threading.Lock()
_LAST_REQ_TS = 0.0
_MIN_INTERVAL_S = 0.7


def load_inference_hub_key(key_file: Path = INFERENCE_HUB_KEY_FILE) -> str:
    try:
        st = os.stat(key_file)
    except FileNotFoundError:
        raise SystemExit(f"Inference Hub key file is missing: {key_file}") from None
    if st.st_mode & 0o077:
        raise SystemExit(f"Refusing to use {key_file}: permissions must be 600.")
    val = key_file.read_text(encoding="utf-8").strip()
    if not val:
        raise SystemExit(f"Inference Hub key file is empty: {key_file}")
    return val


def _pace() -> None:
    global _LAST_REQ_TS
    with _RATE_LOCK:
        now = time.monotonic()
        wait = _MIN_INTERVAL_S - (now - _LAST_REQ_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQ_TS = time.monotonic()


def extract_candidate_text(submission: Any) -> str:
    if submission is None:
        return ""
    if isinstance(submission, str):
        return submission.strip()
    if isinstance(submission, dict):
        for k in ("answer", "final_answer", "response", "text"):
            if submission.get(k) is not None:
                return str(submission[k]).strip()
        return json.dumps(submission, ensure_ascii=False)
    return str(submission).strip()


# --- Deterministic Numeric-Tolerance Verifier ---
_NUM_UNIT_RE = re.compile(
    r"(?P<neg>-|\()?\s*\$?\s*(?P<num>\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)\s*(?P<close>\))?\s*(?P<unit>%|percent|bps|trillion|billion|million|thousand|bn|mn|m|b|k)?\b",
    re.IGNORECASE,
)

_UNIT_MULT = {
    "trillion": 1e12,
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "mn": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}


def parse_single_gold_numeric(gold: Any) -> tuple[float, bool] | None:
    """If gold is unambiguously a single numeric value (optionally with $, %, unit), return (value, is_pct)."""
    if gold is None:
        return None
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        return (float(gold), False) if math.isfinite(float(gold)) else None
    s = str(gold).strip()
    if not s or len(s) > 48:
        return None
    # Reject dates, multi-number answers, or mostly-text answers
    if re.search(r"\b(yes|no|and|or|to|from|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b", s, re.I):
        return None
    if re.search(r"\d{4}[-/]\d{1,2}[-/]\d{1,2}", s):
        return None
    matches = list(_NUM_UNIT_RE.finditer(s))
    if len(matches) != 1:
        return None
    m = matches[0]
    raw = m.group("num").replace(",", "")
    try:
        val = float(raw)
    except ValueError:
        return None
    if m.group("neg") == "-" or (m.group("neg") == "(" and m.group("close") == ")"):
        val = -val
    unit = (m.group("unit") or "").lower()
    is_pct = unit in ("%", "percent")
    if unit in _UNIT_MULT:
        val *= _UNIT_MULT[unit]
    return (val, is_pct)


def extract_candidate_numbers(text: str) -> list[tuple[float, bool]]:
    out: list[tuple[float, bool]] = []
    for m in _NUM_UNIT_RE.finditer(text):
        raw = m.group("num").replace(",", "")
        try:
            val = float(raw)
        except ValueError:
            continue
        if not math.isfinite(val):
            continue
        if m.group("neg") == "-" or (m.group("neg") == "(" and m.group("close") == ")"):
            val = -val
        unit = (m.group("unit") or "").lower()
        is_pct = unit in ("%", "percent")
        scaled = val * _UNIT_MULT[unit] if unit in _UNIT_MULT else val
        out.append((val, is_pct))
        if scaled != val:
            out.append((scaled, is_pct))
    return out


def numeric_match(gold_val: float, gold_is_pct: bool, cand_text: str, rel_tol: float = 0.015) -> int:
    if not cand_text:
        return 0
    cands = extract_candidate_numbers(cand_text)
    if not cands:
        return 0
    # Candidate target forms: exact value, plus scale factors (1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9) and pct/decimal (100x / 0.01x)
    scales = [1.0, 1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9]
    if gold_is_pct or (0 < abs(gold_val) <= 1.0):
        scales.extend([100.0, 0.01])
    for cv, _ in cands:
        # Must match sign for nonzero targets
        if gold_val != 0 and cv != 0 and (gold_val > 0) != (cv > 0):
            continue
        for sc in scales:
            target = gold_val * sc
            if target == 0:
                if abs(cv) <= 1e-6:
                    return 1
            else:
                if abs(cv - target) / abs(target) <= rel_tol or abs(cv - target) <= 0.015:
                    return 1
    return 0


def cohen_kappa(y1: list[int], y2: list[int]) -> tuple[float, float]:
    """Return (raw_agreement, cohen_kappa)."""
    n = len(y1)
    if n == 0:
        return 0.0, 0.0
    agree = sum(1 for a, b in zip(y1, y2) if a == b)
    p_o = agree / n
    p1_pos = sum(y1) / n
    p2_pos = sum(y2) / n
    p_e = p1_pos * p2_pos + (1.0 - p1_pos) * (1.0 - p2_pos)
    if abs(1.0 - p_e) < 1e-12:
        kappa = 1.0 if p_o == 1.0 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)
    return p_o, kappa


def call_second_judge_sync(
    *,
    api_key: str,
    model: str,
    cache_dir: Path,
    question: str,
    gold_answer: Any,
    candidate_answer: str,
    max_retries: int = 12,
) -> dict[str, Any]:
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Reference Answer:\n{gold_answer}\n\n"
        f"Candidate Answer:\n{candidate_answer[:3500]}\n\n"
        'Return JSON ONLY: {"correct": 0 or 1, "reason": "..."}'
    )
    digest = hashlib.sha256(
        json.dumps([model, JUDGE_SYSTEM_PROMPT, user_prompt], ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    cpath = cache_dir / f"{digest}.json"
    if cpath.exists():
        return json.loads(cpath.read_text(encoding="utf-8"))

    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": 1024,
    }
    if "gpt-5" not in model.lower() and "claude-sonnet-5-5" not in model.lower():
        payload["temperature"] = 0.0

    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        _pace()
        req = urllib.request.Request(
            f"{INFERENCE_HUB_BASE_URL}/chat/completions",
            data=data,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=90) as resp:
                env = json.loads(resp.read().decode("utf-8"))
            content = str((env["choices"][0]["message"].get("content") or "")).strip()
            parsed = _parse_judge_json(content)
            with tempfile.NamedTemporaryFile(mode="w", dir=cache_dir, delete=False, encoding="utf-8") as tf:
                json.dump(parsed, tf, ensure_ascii=False)
                tmp = tf.name
            os.replace(tmp, cpath)
            return parsed
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code in (400, 401, 403, 404, 422):
                raise RuntimeError(f"HTTP {exc.code}: {body}") from None
            last_exc = RuntimeError(f"HTTP {exc.code}: {body}")
            sleep_s = min(90.0, 8.0 * (1.5 ** min(attempt, 6)) + random.uniform(0.5, 3.0))
            print(f"[RETRY {attempt+1}/{max_retries}] HTTP {exc.code}; sleeping {sleep_s:.1f}s", flush=True)
            time.sleep(sleep_s)
        except Exception as exc:
            last_exc = exc
            sleep_s = min(45.0, (2.0 ** min(attempt, 5)) + random.uniform(0.2, 1.5))
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


def _parse_judge_json(content: str) -> dict[str, Any]:
    # Try direct JSON, then fenced JSON, then regex fallback
    cleaned = content.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.I).strip()
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict) and "correct" in obj:
            return {"correct": 1 if int(bool(obj["correct"])) else 0, "reason": str(obj.get("reason") or "")[:300]}
    except Exception:
        pass
    m = re.search(r"\{[^{}]*\"correct\"\s*:\s*(0|1|true|false)[^{}]*\}", cleaned, re.I | re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            return {"correct": 1 if int(bool(obj["correct"])) else 0, "reason": str(obj.get("reason") or "")[:300]}
        except Exception:
            pass
    m2 = re.search(r"\"correct\"\s*:\s*(0|1|true|false)", cleaned, re.I)
    if m2:
        v = m2.group(1).lower()
        return {"correct": 1 if v in ("1", "true") else 0, "reason": cleaned[:200]}
    return {"correct": 0, "reason": f"parse_fallback: {cleaned[:150]}"}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="azure/openai/gpt-5-mini")
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-interval", type=float, default=0.7)
    ap.add_argument("--output-dir", default=str(ROOT / "run/icml_stats"))
    args = ap.parse_args()

    global _MIN_INTERVAL_S
    _MIN_INTERVAL_S = float(args.min_interval)

    api_key = load_inference_hub_key()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "second_judge_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load all items from target runs
    items: list[dict[str, Any]] = []
    for rname in args.runs:
        rdir = ROOT / "run" / rname
        for bm in BENCHMARKS:
            fp = rdir / bm / "results.jsonl"
            if not fp.exists():
                continue
            for line in fp.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                item_id = rec["financebench_id"] if bm == "financebench" else rec["id"]
                sc = rec.get("score") or {}
                if bm == "financebench":
                    p1 = 1 if float(sc.get("A") or 0.0) >= 1.0 else 0
                    method = "component_judge"
                else:
                    p1 = 1 if bool(sc.get("correct")) else 0
                    method = str(sc.get("method") or "llm_judge")
                cand = extract_candidate_text(rec.get("submission"))
                items.append({
                    "run": rname,
                    "benchmark": bm,
                    "id": item_id,
                    "question": rec.get("question", ""),
                    "gold_answer": rec.get("gold_answer"),
                    "candidate": cand,
                    "finished": 1 if rec.get("submission") is not None else 0,
                    "primary_correct": p1,
                    "primary_method": method,
                })

    print(f"[SecondJudge] Loaded {len(items)} items across {len(args.runs)} runs; judge={args.model}", flush=True)
    sem = asyncio.Semaphore(args.workers)
    done = 0

    async def _eval_item(it: dict[str, Any]) -> None:
        nonlocal done
        # Deterministic numeric check (independent of both LLM judges)
        parsed_gold = parse_single_gold_numeric(it["gold_answer"])
        if parsed_gold is not None:
            it["is_numeric_gold"] = True
            it["det_numeric_correct"] = numeric_match(parsed_gold[0], parsed_gold[1], it["candidate"]) if it["finished"] else 0
        else:
            it["is_numeric_gold"] = False
            it["det_numeric_correct"] = None

        if not it["finished"] or not it["candidate"]:
            it["second_correct"] = 0
            it["second_reason"] = "no_submission"
        else:
            async with sem:
                res = await asyncio.to_thread(
                    call_second_judge_sync,
                    api_key=api_key,
                    model=args.model,
                    cache_dir=cache_dir,
                    question=it["question"],
                    gold_answer=it["gold_answer"],
                    candidate_answer=it["candidate"],
                )
                it["second_correct"] = int(res["correct"])
                it["second_reason"] = res.get("reason", "")
        done += 1
        if done % 50 == 0 or done == len(items):
            print(f"[SecondJudge] Progress {done}/{len(items)}", flush=True)

    await asyncio.gather(*[_eval_item(it) for it in items])

    # Aggregate agreement & kappa
    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        y1 = [x["primary_correct"] for x in sub]
        y2 = [x["second_correct"] for x in sub]
        agr, kap = cohen_kappa(y1, y2)
        num_sub = [x for x in sub if x["is_numeric_gold"] and x["finished"]]
        if num_sub:
            dn_y1 = [x["primary_correct"] for x in num_sub]
            dn_y2 = [x["second_correct"] for x in num_sub]
            dn_yd = [x["det_numeric_correct"] for x in num_sub]
            a_p1_det, k_p1_det = cohen_kappa(dn_y1, dn_yd)
            a_p2_det, k_p2_det = cohen_kappa(dn_y2, dn_yd)
        else:
            a_p1_det = k_p1_det = a_p2_det = k_p2_det = None
        return {
            "n": len(sub),
            "primary_acc": round(sum(y1) / len(y1), 4) if y1 else 0.0,
            "second_acc": round(sum(y2) / len(y2), 4) if y2 else 0.0,
            "raw_agreement": round(agr, 4),
            "cohen_kappa": round(kap, 4),
            "n_numeric_submitted": len(num_sub),
            "primary_vs_det_agreement": round(a_p1_det, 4) if a_p1_det is not None else None,
            "primary_vs_det_kappa": round(k_p1_det, 4) if k_p1_det is not None else None,
            "second_vs_det_agreement": round(a_p2_det, 4) if a_p2_det is not None else None,
            "second_vs_det_kappa": round(k_p2_det, 4) if k_p2_det is not None else None,
        }

    per_bm = {bm: _agg([x for x in items if x["benchmark"] == bm]) for bm in BENCHMARKS}
    per_run = {rn: _agg([x for x in items if x["run"] == rn]) for rn in args.runs}
    pooled_all = _agg(items)
    pooled_submitted = _agg([x for x in items if x["finished"]])

    # Also compute macro-4 accuracy per run under both judges
    run_macro: dict[str, Any] = {}
    for rn in args.runs:
        bm_p1, bm_p2 = [], []
        bm_detail = {}
        for bm in BENCHMARKS:
            sub = [x for x in items if x["run"] == rn and x["benchmark"] == bm]
            if not sub:
                continue
            a1 = sum(x["primary_correct"] for x in sub) / len(sub)
            a2 = sum(x["second_correct"] for x in sub) / len(sub)
            bm_p1.append(a1)
            bm_p2.append(a2)
            bm_detail[bm] = {"primary_acc": round(a1, 4), "second_acc": round(a2, 4)}
        run_macro[rn] = {
            "primary_macro_acc": round(sum(bm_p1) / len(bm_p1), 4),
            "second_macro_acc": round(sum(bm_p2) / len(bm_p2), 4),
            "per_benchmark": bm_detail,
        }

    summary = {
        "primary_judge": "accounts/fireworks/models/deepseek-v4p1-flash",
        "second_judge": args.model,
        "runs": args.runs,
        "total_items": len(items),
        "pooled_all": pooled_all,
        "pooled_submitted_only": pooled_submitted,
        "per_benchmark": per_bm,
        "per_run": per_run,
        "run_macro_comparison": run_macro,
    }
    (out_dir / "second_judge_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Render concise markdown report
    md = [
        f"# Independent Second-Judge Reliability Audit (`DeepSeek-V4.1-Flash` vs `{args.model}`)\n",
        f"## 1. Inter-Judge Agreement per Benchmark (Pooled across {len(args.runs)} Runs, N={len(items)})\n",
        "| Benchmark | N | Primary Acc | 2nd-Judge Acc | Raw Agreement | Cohen's κ | Numeric Sub (n) | Primary vs Det-Num Agr (κ) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bm in BENCHMARKS:
        s = per_bm[bm]
        dn = f"{s['primary_vs_det_agreement']*100:.1f}% ({s['primary_vs_det_kappa']:.3f})" if s["primary_vs_det_agreement"] is not None else "—"
        md.append(
            f"| {bm} | {s['n']} | {s['primary_acc']*100:.1f}% | {s['second_acc']*100:.1f}% | "
            f"{s['raw_agreement']*100:.1f}% | {s['cohen_kappa']:.3f} | {s['n_numeric_submitted']} | {dn} |"
        )
    s = pooled_all
    dn = f"{s['primary_vs_det_agreement']*100:.1f}% ({s['primary_vs_det_kappa']:.3f})" if s["primary_vs_det_agreement"] is not None else "—"
    md.append(
        f"| **Pooled (All)** | **{s['n']}** | **{s['primary_acc']*100:.1f}%** | **{s['second_acc']*100:.1f}%** | "
        f"**{s['raw_agreement']*100:.1f}%** | **{s['cohen_kappa']:.3f}** | **{s['n_numeric_submitted']}** | **{dn}** |"
    )
    ss = pooled_submitted
    md.append(
        f"| **Pooled (Submitted F=1)** | **{ss['n']}** | **{ss['primary_acc']*100:.1f}%** | **{ss['second_acc']*100:.1f}%** | "
        f"**{ss['raw_agreement']*100:.1f}%** | **{ss['cohen_kappa']:.3f}** | **{ss['n_numeric_submitted']}** | — |"
    )

    md.append("\n## 2. Model Rank-Order Invariance Across Judges (Macro-4 Acc)\n")
    md.append("| Run | Primary Macro Acc | 2nd-Judge Macro Acc | Raw Agreement | Cohen's κ |")
    md.append("|---|---:|---:|---:|---:|")
    for rn in args.runs:
        rm = run_macro[rn]
        pr = per_run[rn]
        md.append(
            f"| {rn} | {rm['primary_macro_acc']*100:.1f}% | {rm['second_macro_acc']*100:.1f}% | "
            f"{pr['raw_agreement']*100:.1f}% | {pr['cohen_kappa']:.3f} |"
        )

    report = "\n".join(md) + "\n"
    (out_dir / "second_judge_report.md").write_text(report, encoding="utf-8")
    print("\n" + report, flush=True)


if __name__ == "__main__":
    asyncio.run(main())
