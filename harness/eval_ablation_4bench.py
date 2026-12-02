#!/usr/bin/env python3
"""
Phase 3 Tight Harness Drop-One Ablation Evaluator for Financeharness v3.5.
Clean wrapper around eval_openai_4bench.py (without modifying it) supporting:
  - no_receipts (-ReceiptLedger): v3.5 with UniformResearchMemory / Receipt Ledger disabled
  - no_python   (-PythonExec):    v3.5 with run_python tool removed
Evaluates on locked zero-leakage ICML holdout (N=232: 42 FB, 40 FAB, 100 FR, 50 FSC)
using identical DeepSeek-V4.1-Flash judges (LiveAdditiveJudge + MultiBenchJudge).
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
    _openai_chat_sync,
    load_multibench_rows,
)


async def run_ablation_episode(
    *,
    benchmark: str,
    row: dict[str, Any],
    session: Any,
    base_url: str,
    api_key: str,
    model: str,
    max_tool_calls: int,
    max_tokens: int = 3072,
    temperature: float = 0.0,
    submit_reminders: int = 1,
    ablation: str = "no_receipts",
) -> dict[str, Any]:
    question = row["question"]
    use_receipts = ablation != "no_receipts"
    memory = UniformResearchMemory(question) if use_receipts else None

    sys_prompt = session.system_prompt() if callable(getattr(session, "system_prompt", None)) else getattr(session, "system_prompt", "")
    if benchmark == "financebench":
        sys_prompt = v2p.patch_system_prompt(sys_prompt)
    initial = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question},
    ]

    tool_specs = session.tool_specs() if callable(getattr(session, "tool_specs", None)) else list(session.tools)
    norm_specs = [t["function"] if isinstance(t, dict) and "function" in t else t for t in tool_specs]
    if ablation == "no_python":
        norm_specs = [t for t in norm_specs if t.get("name") != "run_python"]

    turns: list[list[dict[str, Any]]] = []
    calls: list[dict[str, Any]] = []
    reminders_used = 0
    termination = "tool_call_limit"
    error: str | None = None
    started = time.time()

    def _pack_msgs() -> list[dict[str, Any]]:
        if memory is not None:
            packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
        else:
            packed = list(initial)
            for t in turns[-6:]:
                packed.extend(t)
        return _normalize_packed_messages(packed)

    try:
        while len(calls) < max_tool_calls:
            if hasattr(session, "start_turn"):
                session.start_turn()
            msgs = _pack_msgs()
            resp = await asyncio.to_thread(
                _openai_chat_sync,
                base_url,
                api_key,
                model,
                msgs,
                norm_specs,
                temperature=temperature,
                max_tokens=max_tokens,
            )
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
                cid = tc.get("id") or f"{name}:{len(calls)}"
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
                elif ablation == "no_python" and name == "run_python":
                    content, stop = json.dumps({"error": "Tool run_python is disabled in this ablation."}), False
                else:
                    content, stop = await _exec_tool(session, benchmark, name, args, cid)
                    if memory is not None:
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

            turn = [{"role": "assistant", "content": visible_text or None, "tool_calls": api_calls}]
            turn.extend(observations)
            turns.append(turn)
            if terminal:
                break

        # Forced final synthesis turn (identical to v3.5)
        if termination == "tool_call_limit" and session.accepted is None:
            finish_only = [t for t in norm_specs if t.get("name") == "finish"]
            if finish_only:
                turns.append([{
                    "role": "user",
                    "content": (
                        "Tool-call budget reached. Do NOT search further. "
                        "Synthesize your best verified final answer from the evidence already collected "
                        "and call `finish` right now."
                    ),
                }])
                msgs = _pack_msgs()
                resp = await asyncio.to_thread(
                    _openai_chat_sync,
                    base_url,
                    api_key,
                    model,
                    msgs,
                    finish_only,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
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
                            _, fstop = await _exec_tool(session, benchmark, "finish", fargs, tc.get("id") or f"finish:{len(calls)}")
                            calls.append({"name": "finish", "arguments": fargs, "call_id": tc.get("id") or f"finish:{len(calls)}"})
                            if fstop:
                                termination = "finish"
                                break
                if session.accepted is None and visible_text:
                    fargs = {"answer": visible_text}
                    if benchmark == "financebench":
                        fargs["citations"] = []
                    _, fstop = await _exec_tool(session, benchmark, "finish", fargs, f"forced_finish:{len(calls)}")
                    calls.append({"name": "finish", "arguments": fargs, "call_id": f"forced_finish:{len(calls)}"})
                    if fstop:
                        termination = "finish"
    except Exception as exc:
        termination = "error"
        error = f"{type(exc).__name__}: {str(exc)[:220]}"

    if benchmark == "financebench":
        return {
            "financebench_id": row["financebench_id"],
            "question": question,
            "gold_answer": row.get("answer"),
            "gold_doc": row.get("doc") or row.get("doc_name"),
            "submission": session.accepted,
            "termination_reason": termination,
            "error": error,
            "tool_calls": calls,
            "tool_call_count": len(calls),
            "turn_count": len(turns),
            "wall_s": round(time.time() - started, 2),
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
        "wall_s": round(time.time() - started, 2),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--ablation", choices=["no_receipts", "no_python"], required=True)
    ap.add_argument("--benchmarks", nargs="+", default=["financebench", "finagentbench", "finretrieval", "finsearchcomp"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    fw_key = Path(args.fireworks_key_file).expanduser().read_text().strip()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    overall: dict[str, Any] = {
        "model": args.model,
        "base_url": args.base_url,
        "ablation": args.ablation,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "benchmarks": {},
    }

    # 1. FinanceBench (42)
    if "financebench" in args.benchmarks:
        fb_dir = out_root / "financebench"
        fb_dir.mkdir(parents=True, exist_ok=True)
        fb_rows = selected_rows(args.split_file, "eval")[:42]
        all_docs = split_documents(args.split_file)
        print(f"[FinanceBench:{args.ablation}] Building index over {len(all_docs)} filings (n={len(fb_rows)})...", flush=True)
        index = hb.build_index(doc_names=all_docs, use_cache=True)
        comp_judge = ComponentJudge(
            endpoint="https://api.fireworks.ai/inference/v1/chat/completions",
            model="accounts/fireworks/models/deepseek-v4p1-flash",
            key=fw_key,
            cache_dir=str(ROOT / "artifacts/judge_cache"),
        )
        fb_judge = LiveAdditiveJudge(comp_judge)
        sem = asyncio.Semaphore(args.workers)
        fb_records: list[dict[str, Any]] = []
        fb_done_ids: set[str] = set()
        fb_res_path = fb_dir / "results.jsonl"
        if fb_res_path.exists() and not args.overwrite:
            for l in fb_res_path.read_text().splitlines():
                if l.strip():
                    rec0 = json.loads(l)
                    fb_records.append(rec0)
                    fb_done_ids.add(rec0["financebench_id"])
            print(f"[FB:{args.ablation}] Resuming with {len(fb_done_ids)}/{len(fb_rows)} completed", flush=True)
        done = len(fb_done_ids)

        async def _run_fb(r: dict[str, Any]) -> None:
            nonlocal done
            if r["financebench_id"] in fb_done_ids:
                return
            async with sem:
                sess = TeacherHarnessSession(index, max_turns=15, budget_cues=True, require_citations=True)
                rec = await run_ablation_episode(
                    benchmark="financebench",
                    row=r,
                    session=sess,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    max_tool_calls=15,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    ablation=args.ablation,
                )
                receipts = dict(getattr(getattr(sess, "state", None), "receipts", None) or {})
                rec["score"] = await fb_judge.score(r["financebench_id"], r["question"], r.get("answer", ""), rec["submission"], receipts)
                fb_records.append(rec)
                done += 1
                s = rec["score"]
                print(
                    f"[FB:{args.ablation} {done}/{len(fb_rows)}] {r['financebench_id']} | term={rec['termination_reason']} "
                    f"| calls={rec['tool_call_count']} | A={s.get('A')} E={s.get('E')} G={s.get('G')} | {rec['wall_s']}s",
                    flush=True,
                )

        await asyncio.gather(*[_run_fb(r) for r in fb_rows])
        fb_res_path.write_text("\n".join(json.dumps(x) for x in fb_records) + "\n")
        fb_summary = summarize_fb_records(fb_records)
        (fb_dir / "summary.json").write_text(json.dumps(fb_summary, indent=2))
        overall["benchmarks"]["financebench"] = fb_summary
        print(f"=== FINANCEBENCH ({args.ablation}) SUMMARY ===", json.dumps(fb_summary, indent=2), flush=True)

    # 2. MultiBench (FAB 40, FR 100, FSC 50)
    mb_list = [b for b in args.benchmarks if b in ("finagentbench", "finretrieval", "finsearchcomp")]
    if mb_list:
        fr_db = FinRetrievalDB()
        mb_judge = MultiBenchJudge(api_key=fw_key)
        max_calls_map = {"finagentbench": 15, "finretrieval": 15, "finsearchcomp": 24}

        for bm in mb_list:
            bm_dir = out_root / bm
            bm_dir.mkdir(parents=True, exist_ok=True)
            rows = load_multibench_rows([bm], split="eval", icml_eval=True)
            print(f"[{bm}:{args.ablation}] Starting eval (n={len(rows)}, max_calls={max_calls_map[bm]})...", flush=True)
            sem = asyncio.Semaphore(args.workers)
            records: list[dict[str, Any]] = []
            mb_done_ids: set[str] = set()
            mb_res_path = bm_dir / "results.jsonl"
            if mb_res_path.exists() and not args.overwrite:
                for l in mb_res_path.read_text().splitlines():
                    if l.strip():
                        rec0 = json.loads(l)
                        records.append(rec0)
                        mb_done_ids.add(rec0["id"])
                print(f"[{bm}:{args.ablation}] Resuming with {len(mb_done_ids)}/{len(rows)} completed", flush=True)
            done = len(mb_done_ids)

            async def _run_mb(r: dict[str, Any], _bm=bm) -> None:
                nonlocal done
                if r["id"] in mb_done_ids:
                    return
                async with sem:
                    sess = MultiBenchSession(_bm, fr_db=fr_db)
                    rec = await run_ablation_episode(
                        benchmark=_bm,
                        row=r,
                        session=sess,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        max_tool_calls=max_calls_map[_bm],
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        ablation=args.ablation,
                    )
                    rec["score"] = await mb_judge.score(r, rec["submission"], rec["tool_calls"])
                    records.append(rec)
                    done += 1
                    s = rec["score"]
                    print(
                        f"[{_bm.upper()}:{args.ablation} {done}/{len(rows)}] {r['id']} | term={rec['termination_reason']} "
                        f"| calls={rec['tool_call_count']} | correct={s['correct']} R={s['reward']} | {rec['wall_s']}s",
                        flush=True,
                    )

            await asyncio.gather(*[_run_mb(r) for r in rows])
            mb_res_path.write_text("\n".join(json.dumps(x) for x in records) + "\n")
            bm_summary = summarize_multibench(records)
            (bm_dir / "summary.json").write_text(json.dumps(bm_summary, indent=2))
            overall["benchmarks"][bm] = bm_summary["per_benchmark"][bm]
            print(f"=== {bm.upper()} ({args.ablation}) SUMMARY ===", json.dumps(bm_summary["per_benchmark"][bm], indent=2), flush=True)

    (out_root / "overall_summary.json").write_text(json.dumps(overall, indent=2))
    print(f"\n=== ABLATION ({args.ablation}) COMPLETE ===", flush=True)
    print(json.dumps(overall, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
