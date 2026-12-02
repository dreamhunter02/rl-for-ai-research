#!/usr/bin/env python3
"""
Uniform 4-Benchmark NVIDIA Inference Hub Evaluator for Financeharness v3.5.
Wraps the exact Financeharness v3.5 harness, tools, UniformResearchMemory,
forced final synthesis turn, and DeepSeek-V4.1-Flash judges from
eval_openai_4bench.py, adding:
  - Secure key loading from ~/.config/inference-hub/api_key (0600, never CLI/logged)
  - Transient 429/5xx retry with exponential backoff (never retrying 401/403)
  - Per-episode token usage & latency tracking
  - Incremental results.jsonl persistence for clean resume
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import financebench_harness as hb
import harness_v2_patches as v2p
from component_reward import ComponentJudge
from financeharness_v3 import UniformResearchMemory
from muse_glimmer_runner import (
    LiveAdditiveJudge,
    TeacherHarnessSession,
    parse_provider_tool_calls,
    parse_tool_arguments,
    selected_rows,
    split_documents,
    summarize_records as summarize_fb_records,
)
from benchmarks.multibench_env import (
    FinRetrievalDB,
    MultiBenchJudge,
    MultiBenchSession,
)
from eval_multibench import summarize_multibench
from eval_openai_4bench import (
    SUBMIT_NUDGE,
    _exec_tool,
    _normalize_packed_messages,
    load_multibench_rows,
)

INFERENCE_HUB_BASE_URL = "https://inference-api.nvidia.com/v1"
INFERENCE_HUB_KEY_FILE = Path.home() / ".config/inference-hub/api_key"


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


_RATE_LOCK = threading.Lock()
_LAST_REQ_TS = 0.0
_MIN_INTERVAL_S = 1.2


def _pace_request() -> None:
    global _LAST_REQ_TS
    with _RATE_LOCK:
        now = time.monotonic()
        wait = _MIN_INTERVAL_S - (now - _LAST_REQ_TS)
        if wait > 0:
            time.sleep(wait)
        _LAST_REQ_TS = time.monotonic()


def _inference_hub_chat_sync(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    temperature: float | None = 0.0,
    max_tokens: int = 4096,
    timeout: int = 240,
    max_retries: int = 16,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
    }
    if temperature is not None:
        payload["temperature"] = temperature
    if tools:
        payload["tools"] = [{"type": "function", "function": t} for t in tools]
        payload["tool_choice"] = "auto"
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {api_key}",
    }

    last_exc: Exception | None = None
    for attempt in range(max_retries):
        _pace_request()
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code in (401, 403, 400, 404, 422):
                raise RuntimeError(f"HTTP {exc.code}: {body}") from None
            retry_after = exc.headers.get("Retry-After") if exc.headers else None
            last_exc = RuntimeError(f"HTTP {exc.code}: {body}")
            if attempt + 1 < max_retries:
                if retry_after and retry_after.isdigit():
                    sleep_s = min(180.0, float(retry_after) + random.uniform(0.5, 2.0))
                elif exc.code == 429:
                    sleep_s = min(120.0, 10.0 * (1.6 ** min(attempt, 7)) + random.uniform(1.0, 5.0))
                else:
                    sleep_s = min(45.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.2))
                print(f"[RETRY {attempt+1}/{max_retries}] {model} HTTP {exc.code}; sleeping {sleep_s:.1f}s...", flush=True)
                time.sleep(sleep_s)
                continue
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < max_retries:
                sleep_s = min(45.0, (2.0 ** attempt) * 1.5 + random.uniform(0.2, 1.2))
                time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


def _accumulate_usage(usage_totals: dict[str, int], resp: dict[str, Any]) -> None:
    u = resp.get("usage") or {}
    if not isinstance(u, dict):
        return
    usage_totals["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
    usage_totals["completion_tokens"] += int(u.get("completion_tokens") or 0)
    usage_totals["total_tokens"] += int(u.get("total_tokens") or 0)
    usage_totals["api_calls"] += 1


async def run_inference_hub_episode(
    *,
    benchmark: str,
    row: dict[str, Any],
    session: Any,
    base_url: str,
    api_key: str,
    model: str,
    max_tool_calls: int,
    max_tokens: int = 4096,
    temperature: float = 0.0,
    submit_reminders: int = 1,
    force_finish: bool = True,
    harness_mode: str = "v35",
) -> dict[str, Any]:
    question = row["question"]
    memory = UniformResearchMemory(question)
    sys_prompt = session.system_prompt() if callable(getattr(session, "system_prompt", None)) else getattr(session, "system_prompt", "")
    if benchmark == "financebench" and harness_mode == "v35":
        sys_prompt = v2p.patch_system_prompt(sys_prompt)
    initial = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question},
    ]
    tool_specs = session.tool_specs() if callable(getattr(session, "tool_specs", None)) else list(session.tools)
    raw_specs = [t["function"] if isinstance(t, dict) and "function" in t else t for t in tool_specs]
    seen_tool_names: set[str] = set()
    norm_specs: list[dict[str, Any]] = []
    for spec in raw_specs:
        tname = spec.get("name")
        if tname and tname in seen_tool_names:
            continue
        if tname:
            seen_tool_names.add(tname)
        norm_specs.append(spec)

    turns: list[list[dict[str, Any]]] = []
    calls: list[dict[str, Any]] = []
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "api_calls": 0}
    reminders_used = 0
    termination = "tool_call_limit"
    error: str | None = None
    started = time.time()

    try:
        while len(calls) < max_tool_calls:
            if hasattr(session, "start_turn"):
                session.start_turn()
            packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
            msgs = _normalize_packed_messages(packed)
            resp = await asyncio.to_thread(
                _inference_hub_chat_sync,
                base_url,
                api_key,
                model,
                msgs,
                norm_specs,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            _accumulate_usage(usage_totals, resp)
            choice = resp["choices"][0]
            msg = choice["message"]
            finish_reason = str(choice.get("finish_reason") or "stop")
            visible_text = (msg.get("content") or "").strip()
            reasoning_text = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            proposed = list(msg.get("tool_calls") or [])
            if not proposed:
                provider_text = "\n".join(p for p in (reasoning_text, visible_text) if p)
                proposed = parse_provider_tool_calls(provider_text, len(calls))

            if not proposed:
                if (
                    reminders_used < submit_reminders
                    and finish_reason != "length"
                    and visible_text
                    and len(calls) < max_tool_calls
                ):
                    reminders_used += 1
                    turns.append([
                        {"role": "assistant", "content": visible_text},
                        {"role": "user", "content": SUBMIT_NUDGE},
                    ])
                    continue
                termination = "generation_token_limit" if finish_reason == "length" else "assistant_without_finish"
                break

            observations, api_calls = [], []
            terminal = False
            for tc in proposed:
                if len(calls) >= max_tool_calls or terminal:
                    break
                fn = tc["function"]
                name = fn["name"]
                raw = fn.get("arguments", "{}")
                cid = tc.get("id") or f"{name}_{len(calls)}"
                args, parse_error = parse_tool_arguments(raw)
                calls.append({"name": name, "arguments": args, "call_id": cid})
                api_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": "{}" if parse_error else (raw if isinstance(raw, str) else json.dumps(raw)),
                    },
                })
                if parse_error:
                    content, stop = json.dumps({"error": parse_error}), False
                else:
                    content, stop = await _exec_tool(session, benchmark, name, args, cid)
                    if harness_mode == "v35":
                        rid = memory.record_tool_result(name, args, content)
                        if rid:
                            content = f"[receipt_id={rid}] " + content
                rem = max_tool_calls - len(calls)
                if not stop and 0 < rem <= 3:
                    content += f"\n[BUDGET: {rem} tool call(s) remaining. Synthesize your best verified answer (or abstain if unanswerable) and call `finish` now.]"
                observations.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
                if stop:
                    terminal = True
                    termination = "finish"

            turn = [{"role": "assistant", "content": visible_text or "", "tool_calls": api_calls}]
            turn.extend(observations)
            turns.append(turn)
            if terminal:
                break

        if force_finish and termination == "tool_call_limit" and session.accepted is None:
            finish_only = [t for t in norm_specs if t.get("name") == "finish"]
            if finish_only:
                turns.append([{
                    "role": "user",
                    "content": (
                        "Tool-call budget reached. Do NOT search further. "
                        "Synthesize your best verified final answer from the evidence and receipts already collected "
                        "and call `finish` right now."
                    ),
                }])
                packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
                msgs = _normalize_packed_messages(packed)
                resp = await asyncio.to_thread(
                    _inference_hub_chat_sync,
                    base_url,
                    api_key,
                    model,
                    msgs,
                    finish_only,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                _accumulate_usage(usage_totals, resp)
                msg = resp["choices"][0]["message"]
                visible_text = (msg.get("content") or "").strip()
                reasoning_text = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                proposed = list(msg.get("tool_calls") or [])
                if not proposed:
                    proposed = parse_provider_tool_calls("\n".join(p for p in (reasoning_text, visible_text) if p), len(calls))
                for tc in proposed:
                    fn = tc["function"]
                    if fn["name"] == "finish":
                        fargs, ferr = parse_tool_arguments(fn.get("arguments", "{}"))
                        if not ferr:
                            cid = tc.get("id") or f"finish_{len(calls)}"
                            _, fstop = await _exec_tool(session, benchmark, "finish", fargs, cid)
                            calls.append({"name": "finish", "arguments": fargs, "call_id": cid})
                            if fstop:
                                termination = "finish"
                                break
                if session.accepted is None and visible_text:
                    fargs = {"answer": visible_text}
                    if benchmark == "financebench":
                        fargs["citations"] = []
                    cid = f"forced_finish_{len(calls)}"
                    _, fstop = await _exec_tool(session, benchmark, "finish", fargs, cid)
                    calls.append({"name": "finish", "arguments": fargs, "call_id": cid})
                    if fstop:
                        termination = "finish"
    except Exception as exc:
        termination = "error"
        error = f"{type(exc).__name__}: {str(exc)[:260]}"

    wall_s = round(time.time() - started, 2)
    if benchmark == "financebench":
        return {
            "financebench_id": row["financebench_id"],
            "question": question,
            "gold_answer": row.get("answer"),
            "gold_doc": row.get("doc_name"),
            "submission": session.accepted,
            "termination_reason": termination,
            "error": error,
            "tool_calls": calls,
            "tool_call_count": len(calls),
            "turn_count": len(turns),
            "wall_s": wall_s,
            "usage": usage_totals,
        }
    return {
        "id": row["id"],
        "benchmark": benchmark,
        "question": question,
        "gold_answer": row.get("gold_answer"),
        "submission": session.accepted,
        "termination_reason": termination,
        "error": error,
        "tool_calls": calls,
        "tool_call_count": len(calls),
        "turn_count": len(turns),
        "wall_s": wall_s,
        "usage": usage_totals,
    }


def _augment_summary(summary: dict[str, Any], records: list[dict[str, Any]], is_fb: bool) -> dict[str, Any]:
    n = len(records)
    if n == 0:
        return summary
    out = dict(summary)
    prompt_toks = [int((r.get("usage") or {}).get("prompt_tokens") or 0) for r in records]
    comp_toks = [int((r.get("usage") or {}).get("completion_tokens") or 0) for r in records]
    tot_toks = [int((r.get("usage") or {}).get("total_tokens") or 0) for r in records]
    walls = [float(r.get("wall_s") or 0.0) for r in records]
    out["mean_prompt_tokens"] = round(sum(prompt_toks) / n, 1)
    out["mean_completion_tokens"] = round(sum(comp_toks) / n, 1)
    out["mean_total_tokens"] = round(sum(tot_toks) / n, 1)
    out["mean_wall_s"] = round(sum(walls) / n, 2)
    finished = [r for r in records if r.get("submission") is not None]
    if is_fb:
        fin_correct = sum(1 for r in finished if float((r.get("score") or {}).get("A") or 0.0) >= 1.0)
    else:
        fin_correct = sum(1 for r in finished if bool((r.get("score") or {}).get("correct")))
    out["acc_given_finish"] = round(fin_correct / len(finished), 4) if finished else 0.0
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=INFERENCE_HUB_BASE_URL)
    ap.add_argument("--key-file", default=str(INFERENCE_HUB_KEY_FILE))
    ap.add_argument("--model", required=True)
    ap.add_argument("--benchmarks", nargs="+", default=["financebench", "finagentbench", "finretrieval", "finsearchcomp"])
    ap.add_argument("--limit-fb", type=int, default=42)
    ap.add_argument("--limit-mb", type=int, default=30)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--min-interval", type=float, default=1.2)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--icml-eval", action="store_true", help="Use locked N=232 ICML holdout (42 FB, 40 FAB, 100 FR, 50 FSC)")
    ap.add_argument("--harness-mode", choices=["v35"], default="v35")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    global _MIN_INTERVAL_S
    _MIN_INTERVAL_S = float(args.min_interval)
    ih_key = load_inference_hub_key(Path(args.key_file))
    fw_key = Path(args.fireworks_key_file).read_text(encoding="utf-8").strip()
    os.environ["FIREWORKS_API_KEY"] = fw_key

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    omit_temp = any(tag in args.model.lower() for tag in ("claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-5-5"))
    effective_temp: float | None = None if omit_temp else args.temperature
    if omit_temp:
        print(f"[INFO] Provider deprecates temperature for {args.model}; omitting temperature param in API payload.", flush=True)
    overall: dict[str, Any] = {
        "model": args.model,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "temperature_omitted_by_provider": omit_temp,
        "max_tokens": args.max_tokens,
        "harness_mode": args.harness_mode,
        "icml_eval": args.icml_eval,
        "benchmarks": {},
    }

    # 1. FinanceBench
    if "financebench" in args.benchmarks:
        fb_dir = out_root / "financebench"
        fb_dir.mkdir(parents=True, exist_ok=True)
        fb_rows = selected_rows(args.split_file, "eval")[: args.limit_fb]
        all_docs = split_documents(args.split_file)
        print(f"[FinanceBench] Building index over {len(all_docs)} filings (n={len(fb_rows)})...", flush=True)
        index = hb.build_index(doc_names=all_docs, use_cache=True)
        comp_judge = ComponentJudge(
            endpoint="https://api.fireworks.ai/inference/v1/chat/completions",
            model="accounts/fireworks/models/deepseek-v4p1-flash",
            key=fw_key,
            cache_dir=str(ROOT / "artifacts/judge_cache"),
        )
        fb_judge = LiveAdditiveJudge(comp_judge)

        sem = asyncio.Semaphore(args.workers)
        write_lock = asyncio.Lock()
        fb_records: list[dict[str, Any]] = []
        fb_done_ids: set[str] = set()
        fb_res_path = fb_dir / "results.jsonl"
        if fb_res_path.exists() and not args.overwrite:
            dropped = 0
            for l in fb_res_path.read_text(encoding="utf-8").splitlines():
                if l.strip():
                    rec0 = json.loads(l)
                    if rec0.get("termination_reason") == "error":
                        dropped += 1
                        continue
                    if rec0["financebench_id"] not in fb_done_ids:
                        fb_records.append(rec0)
                        fb_done_ids.add(rec0["financebench_id"])
            if dropped:
                fb_res_path.write_text("".join(json.dumps(x) + "\n" for x in fb_records), encoding="utf-8")
            print(f"[FinanceBench] Resuming with {len(fb_done_ids)}/{len(fb_rows)} completed (dropped {dropped} prior errors)", flush=True)
        elif args.overwrite and fb_res_path.exists():
            fb_res_path.unlink()
        done = len(fb_done_ids)

        async def _run_fb(r: dict[str, Any]) -> None:
            nonlocal done
            if r["financebench_id"] in fb_done_ids:
                return
            async with sem:
                sess = TeacherHarnessSession(index, max_turns=15, budget_cues=True, require_citations=True)
                rec = await run_inference_hub_episode(
                    benchmark="financebench",
                    row=r,
                    session=sess,
                    base_url=args.base_url,
                    api_key=ih_key,
                    model=args.model,
                    max_tool_calls=15,
                    max_tokens=args.max_tokens,
                    temperature=effective_temp,
                    harness_mode=args.harness_mode,
                )
                receipts = dict(getattr(getattr(sess, "state", None), "receipts", None) or {})
                rec["score"] = await fb_judge.score(r["financebench_id"], r["question"], r.get("answer", ""), rec["submission"], receipts)
                async with write_lock:
                    fb_records.append(rec)
                    with open(fb_res_path, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    done += 1
                    s = rec["score"]
                    u = rec["usage"]
                    print(
                        f"[FB {done}/{len(fb_rows)}] {r['financebench_id']} | term={rec['termination_reason']} "
                        f"| calls={rec['tool_call_count']} | tok={u['total_tokens']} | R={s.get('R')} A={s.get('A')} E={s.get('E')} | {rec['wall_s']}s"
                        + (f" | err={rec['error']}" if rec.get("error") else ""),
                        flush=True,
                    )

        await asyncio.gather(*[_run_fb(r) for r in fb_rows])
        fb_summary = _augment_summary(summarize_fb_records(fb_records), fb_records, is_fb=True)
        (fb_dir / "summary.json").write_text(json.dumps(fb_summary, indent=2), encoding="utf-8")
        overall["benchmarks"]["financebench"] = fb_summary
        print("=== FINANCEBENCH SUMMARY ===", json.dumps(fb_summary, indent=2), flush=True)

    # 2. MultiBench (FinAgentBench, FinRetrieval, FinSearchComp)
    mb_list = [b for b in args.benchmarks if b in ("finagentbench", "finretrieval", "finsearchcomp")]
    if mb_list:
        fr_db = FinRetrievalDB()
        mb_judge = MultiBenchJudge(api_key=fw_key)
        max_calls_map = {"finagentbench": 15, "finretrieval": 15, "finsearchcomp": 24}

        for bm in mb_list:
            bm_dir = out_root / bm
            bm_dir.mkdir(parents=True, exist_ok=True)
            rows = load_multibench_rows([bm], split="eval", limit_per_benchmark=args.limit_mb, icml_eval=args.icml_eval)
            print(f"[{bm}] Starting eval (n={len(rows)}, max_calls={max_calls_map[bm]})...", flush=True)
            sem = asyncio.Semaphore(args.workers)
            write_lock = asyncio.Lock()
            records: list[dict[str, Any]] = []
            mb_done_ids: set[str] = set()
            mb_res_path = bm_dir / "results.jsonl"
            if mb_res_path.exists() and not args.overwrite:
                dropped = 0
                for l in mb_res_path.read_text(encoding="utf-8").splitlines():
                    if l.strip():
                        rec0 = json.loads(l)
                        if rec0.get("termination_reason") == "error":
                            dropped += 1
                            continue
                        if rec0["id"] not in mb_done_ids:
                            records.append(rec0)
                            mb_done_ids.add(rec0["id"])
                if dropped:
                    mb_res_path.write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
                print(f"[{bm}] Resuming with {len(mb_done_ids)}/{len(rows)} completed (dropped {dropped} prior errors)", flush=True)
            elif args.overwrite and mb_res_path.exists():
                mb_res_path.unlink()
            done = len(mb_done_ids)

            async def _run_mb(r: dict[str, Any]) -> None:
                nonlocal done
                if r["id"] in mb_done_ids:
                    return
                async with sem:
                    sess = MultiBenchSession(bm, fr_db=fr_db)
                    rec = await run_inference_hub_episode(
                        benchmark=bm,
                        row=r,
                        session=sess,
                        base_url=args.base_url,
                        api_key=ih_key,
                        model=args.model,
                        max_tool_calls=max_calls_map[bm],
                        max_tokens=args.max_tokens,
                        temperature=effective_temp,
                    )
                    rec["score"] = await mb_judge.score(r, rec["submission"], rec["tool_calls"])
                    async with write_lock:
                        records.append(rec)
                        with open(mb_res_path, "a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")
                        done += 1
                        s = rec["score"]
                        u = rec["usage"]
                        print(
                            f"[{bm.upper()} {done}/{len(rows)}] {r['id']} | term={rec['termination_reason']} "
                            f"| calls={rec['tool_call_count']} | tok={u['total_tokens']} | correct={s['correct']} R={s['reward']} | {rec['wall_s']}s"
                            + (f" | err={rec['error']}" if rec.get("error") else ""),
                            flush=True,
                        )

            await asyncio.gather(*[_run_mb(r) for r in rows])
            bm_summary = summarize_multibench(records)
            bm_summary["per_benchmark"][bm] = _augment_summary(bm_summary["per_benchmark"][bm], records, is_fb=False)
            (bm_dir / "summary.json").write_text(json.dumps(bm_summary, indent=2), encoding="utf-8")
            overall["benchmarks"][bm] = bm_summary["per_benchmark"][bm]
            print(f"=== {bm.upper()} SUMMARY ===", json.dumps(bm_summary["per_benchmark"][bm], indent=2), flush=True)

    (out_root / "overall_summary.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print("\n=== ALL BENCHMARKS COMPLETE ===", flush=True)
    print(json.dumps(overall, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
