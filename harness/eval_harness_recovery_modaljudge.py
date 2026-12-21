#!/usr/bin/env python3
"""
Step A — Harness Engineering Evaluator for Looped Transformers (Financeharness v3.5 + Recovery).
Clean wrapper around eval_openai_4bench.py (without modifying it) adding:
  (a) Forced-`finish` recovery turn on `assistant_without_finish` (mirroring the
      existing `tool_call_limit` forced-`finish` recovery, with up to 2 schema-repair
      turns and optional `tool_choice="required"` on `finish_only`), and
  (b) Configurable per-turn HTTP client timeout (`--request-timeout`, default 2400s)
      sized for 8192-token looped-transformer turns.
Also records cumulative per-episode token usage and recovery metadata, and writes
results incrementally so partial runs are safe to inspect and resume.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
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

# Resilient JSON parser patch for open Modal judge responses
import component_reward as _cr
_orig_req = _cr.ComponentJudge._request
def _safe_req(self, prompt, payload):
    try:
        return _orig_req(self, prompt, payload)
    except json.JSONDecodeError:
        import urllib.request as _ur
        key = self.cache_key(prompt, payload)
        body = {
            "model": self.model,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": prompt + "\nReturn ONLY a single valid JSON object with no extra text."},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        }
        req = _ur.Request(self.endpoint, data=json.dumps(body).encode("utf-8"),
                          headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"}, method="POST")
        with _ur.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        txt = (data["choices"][0]["message"].get("content") or "").strip()
        start = txt.find("{")
        if start < 0:
            raise
        obj, _ = json.JSONDecoder().raw_decode(txt[start:])
        self._cache_put(key, obj)
        return obj
_cr.ComponentJudge._request = _safe_req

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


def _openai_chat_sync_ext(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    *,
    tool_choice: Any = "auto",
    temperature: float = 0.0,
    max_tokens: int = 8192,
    timeout: int = 2400,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = [{"type": "function", "function": t} for t in tools]
        payload["tool_choice"] = tool_choice
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 400 and tools and tool_choice != "auto":
            payload["tool_choice"] = "auto"
            req2 = urllib.request.Request(
                url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST"
            )
            with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                return json.loads(resp2.read().decode("utf-8"))
        raise


def _acc_usage(acc: dict[str, int], resp: dict[str, Any]) -> None:
    u = resp.get("usage") or {}
    acc["prompt_tokens"] += int(u.get("prompt_tokens") or 0)
    acc["completion_tokens"] += int(u.get("completion_tokens") or 0)
    acc["total_tokens"] += int(u.get("total_tokens") or 0)
    det = u.get("completion_tokens_details") or {}
    acc["reasoning_tokens"] += int(det.get("reasoning_tokens") or 0)


async def run_recovered_episode(
    *,
    benchmark: str,
    row: dict[str, Any],
    session: Any,
    base_url: str,
    api_key: str,
    model: str,
    max_tool_calls: int,
    max_tokens: int = 8192,
    temperature: float = 0.0,
    request_timeout: int = 2400,
    submit_reminders: int = 1,
    force_finish: bool = True,
    recovery_tool_choice: str = "required",
    max_recovery_attempts: int = 2,
    harness_mode: str = "v35",
) -> dict[str, Any]:
    question = row["question"]
    memory = UniformResearchMemory(question)
    sys_prompt = (
        session.system_prompt()
        if callable(getattr(session, "system_prompt", None))
        else getattr(session, "system_prompt", "")
    )
    if benchmark == "financebench" and harness_mode == "v35":
        sys_prompt = v2p.patch_system_prompt(sys_prompt)
    initial = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": question},
    ]
    tool_specs = session.tool_specs() if callable(getattr(session, "tool_specs", None)) else list(session.tools)
    norm_specs = [t["function"] if isinstance(t, dict) and "function" in t else t for t in tool_specs]
    if harness_mode == "minimal":
        norm_specs = [t for t in norm_specs if t.get("name") not in ("run_python", "fred_search")]
        force_finish = False

    turns: list[list[dict[str, Any]]] = []
    calls: list[dict[str, Any]] = []
    reminders_used = 0
    termination = "tool_call_limit"
    error: str | None = None
    last_visible_text = ""
    recovery_from: str | None = None
    recovery_attempts = 0
    usage_acc = {"prompt_tokens": 0, "completion_tokens": 0, "reasoning_tokens": 0, "total_tokens": 0}
    started = time.time()

    try:
        while len(calls) < max_tool_calls:
            if hasattr(session, "start_turn"):
                session.start_turn()
            if harness_mode == "minimal":
                packed = list(initial)
                for t in turns[-6:]:
                    packed.extend(t)
            else:
                packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
            msgs = _normalize_packed_messages(packed)
            resp = await asyncio.to_thread(
                _openai_chat_sync_ext,
                base_url,
                api_key,
                model,
                msgs,
                norm_specs,
                tool_choice="auto",
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=request_timeout,
            )
            _acc_usage(usage_acc, resp)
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
                last_visible_text = visible_text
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
            if terminal:
                break

        # Step A recovery: forced `finish` turn on BOTH `tool_call_limit` and `assistant_without_finish`.
        if force_finish and termination in ("tool_call_limit", "assistant_without_finish") and session.accepted is None:
            recovery_from = termination
            finish_only = [t for t in norm_specs if t.get("name") == "finish"]
            if finish_only:
                if recovery_from == "assistant_without_finish" and last_visible_text:
                    turns.append([{"role": "assistant", "content": last_visible_text}])
                if recovery_from == "tool_call_limit":
                    nudge = (
                        "Tool-call budget reached. Do NOT search further. "
                        "Synthesize your best verified final answer from the evidence and receipts already collected "
                        "and call `finish` right now."
                    )
                else:
                    nudge = (
                        "You ended your turn without calling the `finish` tool. Do NOT search further. "
                        "Submit your best verified final answer from the evidence, receipts, and analysis already collected "
                        "by calling `finish` right now."
                    )
                turns.append([{"role": "user", "content": nudge}])

                rec_visible = last_visible_text
                for attempt in range(max_recovery_attempts):
                    recovery_attempts = attempt + 1
                    if hasattr(session, "start_turn"):
                        session.start_turn()
                    packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
                    msgs = _normalize_packed_messages(packed)
                    resp = await asyncio.to_thread(
                        _openai_chat_sync_ext,
                        base_url,
                        api_key,
                        model,
                        msgs,
                        finish_only,
                        tool_choice=recovery_tool_choice,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        timeout=request_timeout,
                    )
                    _acc_usage(usage_acc, resp)
                    msg = resp["choices"][0]["message"]
                    visible_text = (msg.get("content") or "").strip()
                    if visible_text:
                        rec_visible = visible_text
                    reasoning_text = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
                    proposed = list(msg.get("tool_calls") or [])
                    if not proposed:
                        proposed = parse_provider_tool_calls(
                            "\n".join(p for p in (reasoning_text, visible_text) if p), len(calls)
                        )

                    turn_obs: list[dict[str, Any]] = []
                    turn_api_calls: list[dict[str, Any]] = []
                    accepted_now = False
                    for tc in proposed:
                        fn = tc["function"]
                        if fn["name"] != "finish":
                            continue
                        raw = fn.get("arguments", "{}")
                        cid = tc.get("id") or f"finish:{len(calls)}"
                        fargs, ferr = parse_tool_arguments(raw)
                        calls.append({"name": "finish", "arguments": fargs, "call_id": cid})
                        turn_api_calls.append({
                            "id": cid,
                            "type": "function",
                            "function": {
                                "name": "finish",
                                "arguments": "{}" if ferr else (raw if isinstance(raw, str) else json.dumps(raw)),
                            },
                        })
                        if ferr:
                            fcontent, fstop = json.dumps({"error": ferr}), False
                        else:
                            fcontent, fstop = await _exec_tool(session, benchmark, "finish", fargs, cid)
                        turn_obs.append({"role": "tool", "tool_call_id": cid, "name": "finish", "content": fcontent})
                        if fstop:
                            termination = "finish"
                            accepted_now = True
                            break
                    if accepted_now:
                        break
                    if turn_api_calls:
                        turns.append([{"role": "assistant", "content": visible_text or None, "tool_calls": turn_api_calls}] + turn_obs)
                        turns.append([{
                            "role": "user",
                            "content": (
                                "Your `finish` submission was rejected by validation. Fix the error above "
                                "(using exact `receipt_id`, `document_id`, and `page` from your Citable Evidence Ledger if required) "
                                "and call `finish` right now."
                            ),
                        }])
                    else:
                        if visible_text:
                            turns.append([{"role": "assistant", "content": visible_text}])
                        turns.append([{
                            "role": "user",
                            "content": "You still have not called `finish`. Invoke the `finish` tool now.",
                        }])

                if session.accepted is None and rec_visible:
                    fargs: dict[str, Any] = {"answer": rec_visible}
                    if benchmark == "financebench":
                        fargs["citations"] = []
                    _, fstop = await _exec_tool(session, benchmark, "finish", fargs, f"forced_finish:{len(calls)}")
                    calls.append({"name": "finish", "arguments": fargs, "call_id": f"forced_finish:{len(calls)}"})
                    if fstop:
                        termination = "finish"
    except Exception as exc:
        termination = "error"
        error = f"{type(exc).__name__}: {str(exc)[:220]}"

    base_rec: dict[str, Any] = {
        "question": question,
        "submission": session.accepted,
        "termination_reason": termination,
        "error": error,
        "tool_calls": calls,
        "tool_call_count": len(calls),
        "usage": usage_acc,
        "recovery_from": recovery_from,
        "recovery_attempts": recovery_attempts,
        "recovery_succeeded": bool(recovery_from is not None and termination == "finish"),
        "wall_s": round(time.time() - started, 2),
    }
    if benchmark == "financebench":
        return {
            "financebench_id": row["financebench_id"],
            "gold_answer": row.get("answer"),
            "gold_doc": row.get("doc_name"),
            "turn_count": len(turns),
            **base_rec,
        }
    return {
        "id": row["id"],
        "benchmark": benchmark,
        "gold_answer": row.get("gold_answer"),
        **base_rec,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://100.120.36.51:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16")
    ap.add_argument("--benchmarks", nargs="+", default=["financebench", "finagentbench", "finretrieval", "finsearchcomp"])
    ap.add_argument("--limit-fb", type=int, default=42)
    ap.add_argument("--limit-mb", type=int, default=30)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--request-timeout", type=int, default=2400)
    ap.add_argument("--recovery-tool-choice", choices=["required", "auto"], default="required")
    ap.add_argument("--max-recovery-attempts", type=int, default=2)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--icml-eval", action="store_true", help="Use locked N=232 ICML holdout (42 FB, 40 FAB, 100 FR, 50 FSC)")
    ap.add_argument("--harness-mode", choices=["v35", "minimal"], default="v35")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    fw_key = Path(args.fireworks_key_file).expanduser().read_text().strip()
    os.environ["FIREWORKS_API_KEY"] = fw_key

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    overall: dict[str, Any] = {
        "model": args.model,
        "base_url": args.base_url,
        "harness_variant": "step_a_forced_finish_recovery",
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "request_timeout": args.request_timeout,
        "recovery_tool_choice": args.recovery_tool_choice,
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
            endpoint="https://kssaivineeth--sigir-judge-32b-vllm-serve.us-east.modal.run/v1/chat/completions",
            model="Qwen/Qwen2.5-32B-Instruct",
            key=fw_key,
            cache_dir=str(ROOT / "artifacts/judge_cache"),
        )
        fb_judge = LiveAdditiveJudge(comp_judge)

        sem = asyncio.Semaphore(args.workers)
        write_lock = asyncio.Lock()
        fb_records_map: dict[str, dict[str, Any]] = {}
        fb_res_path = fb_dir / "results.jsonl"
        if fb_res_path.exists() and not args.overwrite:
            for l in fb_res_path.read_text().splitlines():
                if l.strip():
                    rec0 = json.loads(l)
                    fb_records_map[rec0["financebench_id"]] = rec0
            print(f"[FinanceBench] Resuming with {len(fb_records_map)}/{len(fb_rows)} completed", flush=True)
        elif fb_res_path.exists() and args.overwrite:
            fb_res_path.unlink()
        done = len(fb_records_map)

        async def _run_fb(r: dict[str, Any]) -> None:
            nonlocal done
            fid = r["financebench_id"]
            if fid in fb_records_map:
                return
            async with sem:
                sess = TeacherHarnessSession(index, max_turns=15, budget_cues=True, require_citations=True)
                rec = await run_recovered_episode(
                    benchmark="financebench",
                    row=r,
                    session=sess,
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=args.model,
                    max_tool_calls=15,
                    max_tokens=args.max_tokens,
                    temperature=args.temperature,
                    request_timeout=args.request_timeout,
                    recovery_tool_choice=args.recovery_tool_choice,
                    max_recovery_attempts=args.max_recovery_attempts,
                    harness_mode=args.harness_mode,
                )
                receipts = dict(getattr(getattr(sess, "state", None), "receipts", None) or {})
                rec["score"] = await fb_judge.score(fid, r["question"], r.get("answer", ""), rec["submission"], receipts)
                async with write_lock:
                    fb_records_map[fid] = rec
                    with fb_res_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(rec) + "\n")
                    done += 1
                    s = rec["score"]
                    rec_tag = f" rec={rec['recovery_from']}->{rec['recovery_succeeded']}" if rec["recovery_from"] else ""
                    print(
                        f"[FB {done}/{len(fb_rows)}] {fid} | term={rec['termination_reason']}{rec_tag} "
                        f"| calls={rec['tool_call_count']} | R={s.get('R')} A={s.get('A')} E={s.get('E')} | {rec['wall_s']}s",
                        flush=True,
                    )

        await asyncio.gather(*[_run_fb(r) for r in fb_rows])
        fb_records = [fb_records_map[r["financebench_id"]] for r in fb_rows if r["financebench_id"] in fb_records_map]
        fb_res_path.write_text("\n".join(json.dumps(x) for x in fb_records) + "\n")
        fb_summary = summarize_fb_records(fb_records)
        (fb_dir / "summary.json").write_text(json.dumps(fb_summary, indent=2))
        overall["benchmarks"]["financebench"] = fb_summary
        print("=== FINANCEBENCH SUMMARY ===", json.dumps(fb_summary, indent=2), flush=True)

    # 2. MultiBench (FinAgentBench, FinRetrieval, FinSearchComp)
    mb_list = [b for b in args.benchmarks if b in ("finagentbench", "finretrieval", "finsearchcomp")]
    if mb_list:
        fr_db = FinRetrievalDB()
        mb_judge = MultiBenchJudge(api_key="EMPTY", endpoint="https://kssaivineeth--sigir-judge-32b-vllm-serve.us-east.modal.run/v1/chat/completions", model="Qwen/Qwen2.5-32B-Instruct")
        max_calls_map = {"finagentbench": 15, "finretrieval": 15, "finsearchcomp": 24}

        for bm in mb_list:
            bm_dir = out_root / bm
            bm_dir.mkdir(parents=True, exist_ok=True)
            rows = load_multibench_rows([bm], split="eval", limit_per_benchmark=args.limit_mb, icml_eval=args.icml_eval)
            print(f"[{bm}] Starting eval (n={len(rows)}, max_calls={max_calls_map[bm]})...", flush=True)
            sem = asyncio.Semaphore(args.workers)
            write_lock = asyncio.Lock()
            records_map: dict[str, dict[str, Any]] = {}
            mb_res_path = bm_dir / "results.jsonl"
            if mb_res_path.exists() and not args.overwrite:
                for l in mb_res_path.read_text().splitlines():
                    if l.strip():
                        rec0 = json.loads(l)
                        records_map[rec0["id"]] = rec0
                print(f"[{bm}] Resuming with {len(records_map)}/{len(rows)} completed", flush=True)
            elif mb_res_path.exists() and args.overwrite:
                mb_res_path.unlink()
            done = len(records_map)

            async def _run_mb(r: dict[str, Any]) -> None:
                nonlocal done
                rid = r["id"]
                if rid in records_map:
                    return
                async with sem:
                    sess = MultiBenchSession(bm, fr_db=fr_db)
                    rec = await run_recovered_episode(
                        benchmark=bm,
                        row=r,
                        session=sess,
                        base_url=args.base_url,
                        api_key=args.api_key,
                        model=args.model,
                        max_tool_calls=max_calls_map[bm],
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        request_timeout=args.request_timeout,
                        recovery_tool_choice=args.recovery_tool_choice,
                        max_recovery_attempts=args.max_recovery_attempts,
                        harness_mode=args.harness_mode,
                    )
                    rec["score"] = await mb_judge.score(r, rec["submission"], rec["tool_calls"])
                    async with write_lock:
                        records_map[rid] = rec
                        with mb_res_path.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(rec) + "\n")
                        done += 1
                        s = rec["score"]
                        rec_tag = f" rec={rec['recovery_from']}->{rec['recovery_succeeded']}" if rec["recovery_from"] else ""
                        print(
                            f"[{bm.upper()} {done}/{len(rows)}] {rid} | term={rec['termination_reason']}{rec_tag} "
                            f"| calls={rec['tool_call_count']} | correct={s['correct']} R={s['reward']} | {rec['wall_s']}s",
                            flush=True,
                        )

            await asyncio.gather(*[_run_mb(r) for r in rows])
            records = [records_map[r["id"]] for r in rows if r["id"] in records_map]
            mb_res_path.write_text("\n".join(json.dumps(x) for x in records) + "\n")
            bm_summary = summarize_multibench(records)
            (bm_dir / "summary.json").write_text(json.dumps(bm_summary, indent=2))
            overall["benchmarks"][bm] = bm_summary["per_benchmark"][bm]
            print(f"=== {bm.upper()} SUMMARY ===", json.dumps(bm_summary["per_benchmark"][bm], indent=2), flush=True)

    (out_root / "overall_summary.json").write_text(json.dumps(overall, indent=2))
    print("\n=== ALL BENCHMARKS COMPLETE ===", flush=True)
    print(json.dumps(overall, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
