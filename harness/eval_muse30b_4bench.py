#!/usr/bin/env python3
"""
Uniform 4-Benchmark Muse Glimmer 30B Evaluator for Financeharness v3.5 (Fireworks Serverless).
Evaluates Muse Glimmer 30B Base or promoted/Firetitan GRPO checkpoints across the locked
N=232 ICML holdout (42 FB, 40 FAB, 100 FR, 50 FSC) using FiretitanServiceClient.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT), str(HERE / "benchmarks")):
    if p not in sys.path:
        sys.path.insert(0, p)

import financebench_harness as hb
import harness_v2_patches as v2p
from component_reward import ComponentJudge
from financeharness_v3 import UniformResearchMemory
from muse_glimmer_runner import (
    BASE_MODEL_DEFAULT,
    JUDGE_ENDPOINT_DEFAULT,
    JUDGE_MODEL_DEFAULT,
    RENDERER_DEFAULT,
    SERVERLESS_TRAINING_URL,
    TOKENIZER_DEFAULT,
    LiveAdditiveJudge,
    TeacherHarnessSession,
    _extract_text_and_thinking,
    _to_muse_messages,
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

from fireworks.training.sdk import FiretitanServiceClient, types
from transformers import AutoTokenizer
from training.renderer import get_renderer

SUBMIT_NUDGE = (
    "You have not called `finish` yet. Submit your verified final answer now using the `finish` tool."
)


def load_multibench_rows(bm: str, split: str = "eval", icml_eval: bool = True) -> list[dict[str, Any]]:
    if icml_eval and bm == "finretrieval":
        fp = ROOT / "data/multibench/finretrieval_eval100.jsonl"
    else:
        fp = ROOT / "data/multibench" / f"{bm}_{split}.jsonl"
    return [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]


def _unpack_tc(tc: Any) -> tuple[str, Any, str | None]:
    if isinstance(tc, dict):
        fn = tc.get("function") or {}
        return str(fn.get("name") or ""), fn.get("arguments", "{}"), tc.get("id")
    fn = getattr(tc, "function", None)
    name = str(getattr(fn, "name", "") or "")
    raw = getattr(fn, "arguments", "{}")
    cid = getattr(tc, "id", None)
    return name, raw, cid


async def _exec_tool(session: Any, benchmark: str, name: str, args: dict[str, Any], cid: str) -> tuple[str, bool]:
    if benchmark == "financebench":
        res = await asyncio.to_thread(session.execute, name, args, cid)
        return str(res.content), bool(res.should_stop)
    return await asyncio.to_thread(session.execute, name, args)


async def run_muse_episode(
    *,
    benchmark: str,
    row: dict[str, Any],
    session: Any,
    sampler: Any,
    renderer: Any,
    max_tool_calls: int,
    max_tokens: int = 3072,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_seq_len: int = 24576,
    submit_reminders: int = 1,
    force_finish: bool = True,
    capture_full_messages: bool = False,
) -> dict[str, Any]:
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

    turns: list[list[dict[str, Any]]] = []
    full_messages: list[dict[str, Any]] = list(initial)
    calls: list[dict[str, Any]] = []
    cid_to_name: dict[str, str] = {}
    reminders_used = 0
    termination = "tool_call_limit"
    error: str | None = None
    started = time.time()
    stop_seqs = renderer.get_stop_sequences()

    async def _sample_once(packed_msgs: list[dict[str, Any]], specs: list[dict[str, Any]]) -> tuple[str, str, list[dict[str, Any]], str]:
        muse_msgs = _to_muse_messages(renderer, specs, packed_msgs, cid_to_name)
        prompt = renderer.build_generation_prompt(muse_msgs)
        prompt_tokens = prompt.to_ints()
        remaining_ctx = max_seq_len - len(prompt_tokens)
        if remaining_ctx < 128:
            return "", "", [], "context_limit"
        sp = types.SamplingParams(
            max_tokens=min(max_tokens, remaining_ctx),
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
            stop=stop_seqs,
        )
        if hasattr(sampler, "sample_async"):
            res = await sampler.sample_async(prompt=prompt, num_samples=1, sampling_params=sp)
        else:
            res = await asyncio.to_thread(
                lambda p=prompt, s=sp: sampler.sample(prompt=p, num_samples=1, sampling_params=s).result()
            )
        seq = res.sequences[0]
        comp_tokens = list(seq.tokens)
        finish_reason = str(getattr(seq, "stop_reason", None) or "stop")
        parsed_msg, _ = renderer.parse_response(comp_tokens)
        visible_text, thinking_text = _extract_text_and_thinking(parsed_msg)
        proposed = list(parsed_msg.get("tool_calls") or [])
        if not proposed:
            provider_text = "\n".join(p for p in (thinking_text, visible_text) if p)
            proposed = parse_provider_tool_calls(provider_text, len(calls))
        return visible_text.strip(), thinking_text.strip(), proposed, finish_reason

    try:
        while len(calls) < max_tool_calls:
            if hasattr(session, "start_turn"):
                session.start_turn()
            packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
            visible_text, thinking_text, proposed, finish_reason = await _sample_once(packed, norm_specs)
            if finish_reason == "context_limit":
                termination = "context_limit"
                break

            if not proposed:
                if (
                    reminders_used < submit_reminders
                    and finish_reason != "length"
                    and visible_text
                    and len(calls) < max_tool_calls
                ):
                    reminders_used += 1
                    a_msg: dict[str, Any] = {"role": "assistant", "content": visible_text}
                    if thinking_text:
                        a_msg["reasoning_content"] = thinking_text
                    u_msg = {"role": "user", "content": SUBMIT_NUDGE}
                    turns.append([{"role": "assistant", "content": visible_text}, u_msg])
                    if capture_full_messages:
                        full_messages.extend([a_msg, u_msg])
                    continue
                termination = "generation_token_limit" if finish_reason == "length" else "assistant_without_finish"
                break

            observations, api_calls, qwen_calls = [], [], []
            terminal = False
            for tc in proposed:
                if len(calls) >= max_tool_calls or terminal:
                    break
                name, raw, cid0 = _unpack_tc(tc)
                cid = cid0 or f"{name}:{len(calls)}"
                cid_to_name[cid] = name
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
                qwen_calls.append({
                    "id": cid,
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": {} if parse_error else args,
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
                    content += f"\n[BUDGET: {rem} tool call(s) remaining. Synthesize your best verified answer (or abstain if unanswerable) and call `finish` now.]"
                observations.append({"role": "tool", "tool_call_id": cid, "name": name, "content": content})
                if stop:
                    terminal = True
                    termination = "finish"

            turn = [{"role": "assistant", "content": visible_text or None, "tool_calls": api_calls}]
            turn.extend(observations)
            turns.append(turn)
            if capture_full_messages:
                a_full: dict[str, Any] = {"role": "assistant", "content": visible_text, "tool_calls": qwen_calls}
                if thinking_text:
                    a_full["reasoning_content"] = thinking_text
                full_messages.append(a_full)
                full_messages.extend(observations)
            if terminal:
                break

        if force_finish and termination == "tool_call_limit" and session.accepted is None:
            finish_only = [t for t in norm_specs if t.get("name") == "finish"]
            if finish_only:
                nudge_msg = {
                    "role": "user",
                    "content": (
                        "Tool-call budget reached. Do NOT search further. "
                        "Synthesize your best verified final answer from the evidence and receipts already collected "
                        "and call `finish` right now."
                    ),
                }
                turns.append([nudge_msg])
                if capture_full_messages:
                    full_messages.append(nudge_msg)
                packed = memory.pack(initial, turns, calls_used=len(calls), max_calls=max_tool_calls)
                visible_text, thinking_text, proposed, _ = await _sample_once(packed, finish_only)
                for tc in proposed:
                    name_f, raw_f, cid_f = _unpack_tc(tc)
                    if name_f == "finish":
                        fargs, ferr = parse_tool_arguments(raw_f)
                        if not ferr:
                            cid = cid_f or f"finish:{len(calls)}"
                            fcontent, fstop = await _exec_tool(session, benchmark, "finish", fargs, cid)
                            calls.append({"name": "finish", "arguments": fargs, "call_id": cid})
                            if capture_full_messages:
                                a_full = {
                                    "role": "assistant",
                                    "content": visible_text,
                                    "tool_calls": [{"id": cid, "type": "function", "function": {"name": "finish", "arguments": fargs}}],
                                }
                                if thinking_text:
                                    a_full["reasoning_content"] = thinking_text
                                full_messages.append(a_full)
                                full_messages.append({"role": "tool", "tool_call_id": cid, "name": "finish", "content": fcontent})
                            if fstop:
                                termination = "finish"
                                break
                if session.accepted is None and visible_text:
                    fargs = {"answer": visible_text}
                    if benchmark == "financebench":
                        fargs["citations"] = []
                    cid = f"forced_finish:{len(calls)}"
                    fcontent, fstop = await _exec_tool(session, benchmark, "finish", fargs, cid)
                    calls.append({"name": "finish", "arguments": fargs, "call_id": cid})
                    if capture_full_messages:
                        a_full = {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [{"id": cid, "type": "function", "function": {"name": "finish", "arguments": fargs}}],
                        }
                        if thinking_text:
                            a_full["reasoning_content"] = thinking_text
                        full_messages.append(a_full)
                        full_messages.append({"role": "tool", "tool_call_id": cid, "name": "finish", "content": fcontent})
                    if fstop:
                        termination = "finish"
    except Exception as exc:
        termination = "error"
        error = f"{type(exc).__name__}: {str(exc)[:220]}"

    out: dict[str, Any]
    if benchmark == "financebench":
        out = {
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
            "wall_s": round(time.time() - started, 2),
        }
    else:
        out = {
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
            "wall_s": round(time.time() - started, 2),
        }
    if capture_full_messages:
        out["messages"] = full_messages
        out["tools"] = [{"type": "function", "function": s} for s in norm_specs]
    return out


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default=BASE_MODEL_DEFAULT)
    ap.add_argument("--fb-model-path", default=None)
    ap.add_argument("--fab-model-path", default=None)
    ap.add_argument("--fr-model-path", default=None)
    ap.add_argument("--fsc-model-path", default=None)
    ap.add_argument("--benchmarks", nargs="+", default=["financebench", "finagentbench", "finretrieval", "finsearchcomp"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    fw_key = Path(args.fireworks_key_file).read_text().strip()
    os.environ["FIREWORKS_API_KEY"] = fw_key

    tok = AutoTokenizer.from_pretrained(TOKENIZER_DEFAULT)
    renderer = get_renderer(RENDERER_DEFAULT, tok)
    service = FiretitanServiceClient(api_key=fw_key, base_url=SERVERLESS_TRAINING_URL)

    samplers: dict[str, Any] = {}
    def get_sampler(model_path: str | None) -> Any:
        key = model_path or f"BASE::{args.base_model}"
        if key not in samplers:
            if model_path:
                print(f"[Firetitan] Creating sampler for checkpoint: {model_path}", flush=True)
                samplers[key] = service.create_sampling_client(model_path=model_path, tokenizer=tok)
            else:
                print(f"[Firetitan] Creating sampler for base model: {args.base_model}", flush=True)
                samplers[key] = service.create_sampling_client(base_model=args.base_model, tokenizer=tok)
        return samplers[key]

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    model_map = {
        "financebench": args.fb_model_path or args.base_model,
        "finagentbench": args.fab_model_path or args.base_model,
        "finretrieval": args.fr_model_path or args.base_model,
        "finsearchcomp": args.fsc_model_path or args.base_model,
    }
    overall: dict[str, Any] = {
        "model": args.base_model if all(v == args.base_model for v in model_map.values()) else "muse-glimmer-30b-grpo-best",
        "checkpoint_map": model_map,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "harness_mode": "v35",
        "manifest": "data/multibench/icml_eval_manifest.json",
        "benchmarks": {},
    }

    try:
        # 1. FinanceBench
        if "financebench" in args.benchmarks:
            fb_dir = out_root / "financebench"
            fb_dir.mkdir(parents=True, exist_ok=True)
            fb_rows = selected_rows(args.split_file, "eval")
            fb_res_path = fb_dir / "results.jsonl"
            fb_completed: dict[str, dict[str, Any]] = {}
            if fb_res_path.exists() and not args.overwrite:
                for l in fb_res_path.read_text().splitlines():
                    if l.strip():
                        rec0 = json.loads(l)
                        fb_completed[rec0["financebench_id"]] = rec0
                print(f"[FinanceBench] Loaded {len(fb_completed)}/{len(fb_rows)} completed", flush=True)

            missing_fb = [r for r in fb_rows if r["financebench_id"] not in fb_completed]
            if missing_fb:
                all_docs = split_documents(args.split_file)
                print(f"[FinanceBench] Building index over {len(all_docs)} filings (missing={len(missing_fb)})...", flush=True)
                index = hb.build_index(doc_names=all_docs, use_cache=True)
                comp_judge = ComponentJudge(
                    endpoint=JUDGE_ENDPOINT_DEFAULT,
                    model=JUDGE_MODEL_DEFAULT,
                    key=fw_key,
                    cache_dir=str(ROOT / "artifacts/judge_cache"),
                )
                fb_judge = LiveAdditiveJudge(comp_judge)
                sampler = get_sampler(args.fb_model_path)
                sem = asyncio.Semaphore(args.workers)
                lock = asyncio.Lock()

                async def _run_fb(r: dict[str, Any]) -> None:
                    async with sem:
                        sess = TeacherHarnessSession(index, max_turns=15, budget_cues=True, require_citations=True)
                        rec = await run_muse_episode(
                            benchmark="financebench",
                            row=r,
                            session=sess,
                            sampler=sampler,
                            renderer=renderer,
                            max_tool_calls=15,
                            max_tokens=args.max_tokens,
                            temperature=args.temperature,
                        )
                        receipts = dict(getattr(getattr(sess, "state", None), "receipts", None) or {})
                        rec["score"] = await fb_judge.score(r["financebench_id"], r["question"], r.get("answer", ""), rec["submission"], receipts)
                        async with lock:
                            fb_completed[r["financebench_id"]] = rec
                            with fb_res_path.open("a", encoding="utf-8") as f:
                                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                            s = rec["score"]
                            print(
                                f"[FB {len(fb_completed)}/{len(fb_rows)}] {r['financebench_id']} | term={rec['termination_reason']} "
                                f"| calls={rec['tool_call_count']} | R={s.get('reward')} A={s.get('A')} E={s.get('E')} | {rec['wall_s']}s",
                                flush=True,
                            )

                await asyncio.gather(*[_run_fb(r) for r in missing_fb])

            ordered_fb = [fb_completed[r["financebench_id"]] for r in fb_rows if r["financebench_id"] in fb_completed]
            fb_res_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_fb) + "\n")
            fb_summary = summarize_fb_records(ordered_fb)
            fb_summary["model"] = model_map["financebench"]
            fb_summary["temperature"] = args.temperature
            (fb_dir / "summary.json").write_text(json.dumps(fb_summary, indent=2))
            overall["benchmarks"]["financebench"] = fb_summary
            print("=== FINANCEBENCH SUMMARY ===", json.dumps(fb_summary, indent=2), flush=True)

        # 2. MultiBench
        mb_list = [b for b in args.benchmarks if b in ("finagentbench", "finretrieval", "finsearchcomp")]
        if mb_list:
            fr_db = FinRetrievalDB()
            mb_judge = MultiBenchJudge(api_key=fw_key)
            max_calls_map = {"finagentbench": 15, "finretrieval": 15, "finsearchcomp": 24}
            ckpt_arg_map = {
                "finagentbench": args.fab_model_path,
                "finretrieval": args.fr_model_path,
                "finsearchcomp": args.fsc_model_path,
            }

            for bm in mb_list:
                bm_dir = out_root / bm
                bm_dir.mkdir(parents=True, exist_ok=True)
                rows = load_multibench_rows(bm, split="eval", icml_eval=True)
                mb_res_path = bm_dir / "results.jsonl"
                mb_completed: dict[str, dict[str, Any]] = {}
                if mb_res_path.exists() and not args.overwrite:
                    for l in mb_res_path.read_text().splitlines():
                        if l.strip():
                            rec0 = json.loads(l)
                            mb_completed[rec0["id"]] = rec0
                    print(f"[{bm}] Loaded {len(mb_completed)}/{len(rows)} completed", flush=True)

                missing_mb = [r for r in rows if r["id"] not in mb_completed]
                if missing_mb:
                    print(f"[{bm}] Running {len(missing_mb)}/{len(rows)} items (max_calls={max_calls_map[bm]})...", flush=True)
                    sampler = get_sampler(ckpt_arg_map[bm])
                    sem = asyncio.Semaphore(args.workers)
                    lock = asyncio.Lock()

                    async def _run_mb(r: dict[str, Any]) -> None:
                        async with sem:
                            sess = MultiBenchSession(bm, fr_db=fr_db)
                            rec = await run_muse_episode(
                                benchmark=bm,
                                row=r,
                                session=sess,
                                sampler=sampler,
                                renderer=renderer,
                                max_tool_calls=max_calls_map[bm],
                                max_tokens=args.max_tokens,
                                temperature=args.temperature,
                            )
                            rec["score"] = await mb_judge.score(r, rec["submission"], rec["tool_calls"])
                            async with lock:
                                mb_completed[r["id"]] = rec
                                with mb_res_path.open("a", encoding="utf-8") as f:
                                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                                s = rec["score"]
                                print(
                                    f"[{bm.upper()} {len(mb_completed)}/{len(rows)}] {r['id']} | term={rec['termination_reason']} "
                                    f"| calls={rec['tool_call_count']} | correct={s['correct']} R={s['reward']} | {rec['wall_s']}s",
                                    flush=True,
                                )

                    await asyncio.gather(*[_run_mb(r) for r in missing_mb])

                ordered_mb = [mb_completed[r["id"]] for r in rows if r["id"] in mb_completed]
                mb_res_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered_mb) + "\n")
                bm_summary = summarize_multibench(ordered_mb)
                bm_summary["model"] = model_map[bm]
                bm_summary["temperature"] = args.temperature
                (bm_dir / "summary.json").write_text(json.dumps(bm_summary, indent=2))
                overall["benchmarks"][bm] = bm_summary["per_benchmark"][bm]
                print(f"=== {bm.upper()} SUMMARY ===", json.dumps(bm_summary["per_benchmark"][bm], indent=2), flush=True)
    finally:
        for sc in samplers.values():
            try:
                sc.close()
            except Exception:
                pass

    (out_root / "overall_summary.json").write_text(json.dumps(overall, indent=2))
    print("\n=== ALL 4 BENCHMARKS COMPLETE ===", flush=True)
    print(json.dumps(overall, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
