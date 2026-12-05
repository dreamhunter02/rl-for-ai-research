#!/usr/bin/env python3
"""
Step B — On-Policy Multi-Turn Shaped GRPO Rollout Collector for NVIDIA Dory-1.0-4B-BF16.
Reuses train_qwen35_grpo.py's exact 740 zero-leakage train items, stratified round sampling,
and Financeharness v3.5 reward judges, adapted for Dory's 8192-token / higher-timeout serving
endpoint (running on sparkytwo:8000).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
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
from benchmarks.multibench_env import FinRetrievalDB, MultiBenchJudge, MultiBenchSession
from component_reward import ComponentJudge
from eval_openai_4bench import SUBMIT_NUDGE, _exec_tool, _normalize_packed_messages
from financeharness_v3 import UniformResearchMemory
from muse_glimmer_runner import LiveAdditiveJudge, TeacherHarnessSession, parse_provider_tool_calls, parse_tool_arguments, split_documents
from train_qwen35_grpo import load_clean_train_pools
from eval_harness_recovery_4bench import _openai_chat_sync_ext


async def run_dory_grpo_episode(
    *,
    benchmark: str,
    row: dict[str, Any],
    session: Any,
    base_url: str,
    model: str,
    max_tool_calls: int,
    max_tokens: int = 8192,
    temperature: float = 0.7,
    request_timeout: int = 2400,
) -> dict[str, Any]:
    """Run one on-policy Financeharness v3.5 episode for Dory GRPO.
    Uses standard v3.5 termination rules (no forced-finish rescue on assistant_without_finish)
    so the shaped reward strongly reinforces native `finish` tool discipline and concise CoT.
    """
    question = row["question"]
    memory = UniformResearchMemory(question)
    sys_prompt = session.system_prompt() if callable(getattr(session, "system_prompt", None)) else getattr(session, "system_prompt", "")
    if benchmark == "financebench":
        sys_prompt = v2p.patch_system_prompt(sys_prompt)
    initial = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question},
    ]
    tool_specs = session.tool_specs() if callable(getattr(session, "tool_specs", None)) else list(session.tools)
    norm_specs = [t["function"] if isinstance(t, dict) and "function" in t else t for t in tool_specs]
    openai_tools = [{"type": "function", "function": t} for t in norm_specs]

    turns: list[list[dict[str, Any]]] = []
    full_messages: list[dict[str, Any]] = list(initial)
    calls: list[dict[str, Any]] = []
    reminders_used = 0
    termination = "tool_call_limit"
    error: str | None = None
    started = time.time()

    def _format_assistant_for_train(reasoning: str, visible: str, api_calls: list[dict[str, Any]]) -> dict[str, Any]:
        parts = []
        if reasoning:
            parts.append(f"<think>\n{reasoning}\n</think>")
        if visible:
            parts.append(visible)
        msg_obj: dict[str, Any] = {"role": "assistant", "content": "\n".join(parts)}
        if api_calls:
            msg_obj["tool_calls"] = api_calls
        return msg_obj

    try:
        while len(calls) < max_tool_calls:
            if hasattr(session, "start_turn"):
                session.start_turn()
            packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
            msgs = _normalize_packed_messages(packed)
            resp = await asyncio.to_thread(
                _openai_chat_sync_ext,
                base_url,
                "EMPTY",
                model,
                msgs,
                norm_specs,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=request_timeout,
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
                    reminders_used < 1
                    and finish_reason != "length"
                    and visible_text
                    and len(calls) < max_tool_calls
                ):
                    reminders_used += 1
                    turns.append([
                        {"role": "assistant", "content": visible_text},
                        {"role": "user", "content": SUBMIT_NUDGE},
                    ])
                    full_messages.append(_format_assistant_for_train(reasoning_text, visible_text, []))
                    full_messages.append({"role": "user", "content": SUBMIT_NUDGE})
                    continue
                if reasoning_text or visible_text:
                    full_messages.append(_format_assistant_for_train(reasoning_text, visible_text, []))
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
                else:
                    content, stop = await _exec_tool(session, benchmark, name, args, cid)
                    rid = memory.record_tool_result(name, args, content)
                    if rid:
                        content = f"[receipt_id={rid}] " + content
                rem = max_tool_calls - len(calls)
                if not stop and 0 < rem <= 3:
                    content += (
                        f"\n[BUDGET: {rem} tool call(s) remaining. Synthesize your best verified answer "
                        f"(or abstain if unanswerable) and call `finish` now.]"
                    )
                observations.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
                if stop:
                    terminal = True
                    termination = "finish"

            turn = [{"role": "assistant", "content": visible_text or None, "tool_calls": api_calls}]
            turn.extend(observations)
            turns.append(turn)
            full_messages.append(_format_assistant_for_train(reasoning_text, visible_text, api_calls))
            full_messages.extend(observations)
            if terminal:
                break

        if termination == "tool_call_limit" and session.accepted is None:
            finish_only = [t for t in norm_specs if t.get("name") == "finish"]
            if finish_only:
                nudge = (
                    "Tool-call budget reached. Do NOT search further. "
                    "Synthesize your best verified final answer from the evidence and receipts already collected "
                    "and call `finish` right now."
                )
                turns.append([{"role": "user", "content": nudge}])
                full_messages.append({"role": "user", "content": nudge})
                packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
                msgs = _normalize_packed_messages(packed)
                resp = await asyncio.to_thread(
                    _openai_chat_sync_ext,
                    base_url,
                    "EMPTY",
                    model,
                    msgs,
                    finish_only,
                    tool_choice="auto",
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=request_timeout,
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
                            cid = tc.get("id") or f"finish:{len(calls)}"
                            calls.append({"name": "finish", "arguments": fargs, "call_id": cid})
                            full_messages.append(_format_assistant_for_train(
                                reasoning_text,
                                visible_text,
                                [{"id": cid, "type": "function", "function": {"name": "finish", "arguments": json.dumps(fargs)}}],
                            ))
                            if fstop:
                                termination = "finish"
                                break
    except Exception as exc:
        termination = "error"
        error = f"{type(exc).__name__}: {str(exc)[:200]}"

    return {
        "id": row["id"],
        "benchmark": benchmark,
        "question": question,
        "submission": session.accepted,
        "termination_reason": termination,
        "error": error,
        "tool_calls": calls,
        "tool_call_count": len(calls),
        "messages": full_messages,
        "tools": openai_tools,
        "wall_s": round(time.time() - started, 2),
    }


async def main_async(args: argparse.Namespace) -> None:
    fw_key = Path(args.fireworks_key_file).expanduser().read_text().strip()
    os.environ["FIREWORKS_API_KEY"] = fw_key

    pools = load_clean_train_pools(args.split_file, ROOT / "artifacts/teacher_trajectories/harvest_summary.json")
    rng = random.Random(args.seed)
    for bm in pools:
        rng.shuffle(pools[bm])

    per_bm = max(1, args.prompts_per_round // 4)
    offset = (args.round_idx - 1) * per_bm
    batch_rows: list[dict[str, Any]] = []
    for bm in ("financebench", "finagentbench", "finretrieval", "finsearchcomp"):
        pool = pools[bm]
        batch_rows.extend(pool[(offset + k) % len(pool)] for k in range(per_bm))

    all_docs = split_documents(args.split_file)
    fb_index = hb.build_index(doc_names=all_docs, use_cache=True)
    comp_judge = ComponentJudge(
        endpoint="https://api.fireworks.ai/inference/v1/chat/completions",
        model="accounts/fireworks/models/deepseek-v4p1-flash",
        key=fw_key,
        cache_dir=str(ROOT / "artifacts/judge_cache"),
    )
    fb_judge = LiveAdditiveJudge(comp_judge)
    fr_db = FinRetrievalDB()
    mb_judge = MultiBenchJudge(api_key=fw_key)

    max_calls_map = {"financebench": 15, "finagentbench": 15, "finretrieval": 15, "finsearchcomp": 24}
    sem = asyncio.Semaphore(args.workers)
    tasks_spec = [(row, g) for row in batch_rows for g in range(args.group_size)]
    total = len(tasks_spec)
    done = 0
    results: list[dict[str, Any]] = []

    print(f"[round {args.round_idx}] Collecting {total} rollouts from {args.base_url} (model={args.model}, max_tokens={args.max_tokens})...", flush=True)

    async def _one(row: dict[str, Any], g: int) -> None:
        nonlocal done
        bm = row["benchmark"]
        async with sem:
            if bm == "financebench":
                sess = TeacherHarnessSession(fb_index, max_turns=15, budget_cues=True, require_citations=True)
            else:
                sess = MultiBenchSession(bm, fr_db=fr_db)
            rec = await run_dory_grpo_episode(
                benchmark=bm,
                row=row,
                session=sess,
                base_url=args.base_url,
                model=args.model,
                max_tool_calls=max_calls_map[bm],
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                request_timeout=args.request_timeout,
            )
            if bm == "financebench":
                receipts = dict(getattr(getattr(sess, "state", None), "receipts", None) or {})
                sc = await fb_judge.score(row["financebench_id"], row["question"], row.get("answer", ""), rec["submission"], receipts)
                reward = float(sc["reward"]) if sc.get("reward") is not None else 0.0
            else:
                sc = await mb_judge.score(row, rec["submission"], rec["tool_calls"])
                reward = float(sc.get("reward", 0.0))
            rec["group_idx"] = g
            rec["score"] = sc
            rec["reward"] = reward
            results.append(rec)
            done += 1
            if done % 8 == 0 or done == total:
                print(
                    f"[R{args.round_idx} rollout {done}/{total}] {bm}:{row['id']} g={g} | term={rec['termination_reason']} | R={reward:.3f} | {rec['wall_s']}s",
                    flush=True,
                )

    await asyncio.gather(*[_one(r, g) for r, g in tasks_spec])
    out_path = Path(args.out_rollouts)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results) + "\n", encoding="utf-8")

    by_bm: dict[str, list[float]] = {}
    for rec in results:
        by_bm.setdefault(rec["benchmark"], []).append(float(rec.get("reward", 0.0)))
    summary = {
        "round": args.round_idx,
        "total_rollouts": len(results),
        "overall_mean_R": round(sum(float(x.get("reward", 0.0)) for x in results) / max(1, len(results)), 4),
        "finish_rate": round(sum(1 for x in results if x.get("termination_reason") == "finish") / max(1, len(results)), 4),
        "per_benchmark": {
            bm: {"n": len(vals), "mean_R": round(sum(vals) / max(1, len(vals)), 4)}
            for bm, vals in by_bm.items()
        },
    }
    print(f"[round {args.round_idx}] DONE: {json.dumps(summary)}", flush=True)
    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round-idx", type=int, required=True)
    ap.add_argument("--base-url", default="http://100.120.36.51:8000/v1")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--prompts-per-round", type=int, default=24)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=6144)
    ap.add_argument("--request-timeout", type=int, default=2400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-rollouts", required=True)
    ap.add_argument("--summary-out", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
