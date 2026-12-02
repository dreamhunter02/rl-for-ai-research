#!/usr/bin/env python3
"""
Reusable On-Policy Multi-Turn Shaped GRPO Trainer for Qwen3.5-4B on Financeharness v3.5.

Supports both:
  - Phase 2C (RL-Only):          --init-model Qwen/Qwen3.5-4B
  - Phase 2D (SFT -> On-Policy): --init-model checkpoints/qwen35_4b_sft_v1

Architecture (iterative vLLM rollout -> LoRA GRPO update -> merge):
  For each round r = 1..num_rounds:
    1. Start vLLM container serving current checkpoint (port 8010)
    2. Sample `prompts_per_round` stratified train prompts (strictly from the 740
       zero-leakage train items; 0% ID/question overlap with icml_eval_manifest.json)
    3. Generate G=4 on-policy multi-turn rollouts/prompt (T=0.7) via Financeharness v3.5
       and score with exact shaped reward R (LiveAdditiveJudge / MultiBenchJudge)
    4. Stop vLLM container cleanly so GPU is 100% free for training
    5. Run subprocess GRPO update: filter to non-zero-variance groups, compute
       group-relative advantages, strict assistant-token-only clipped GRPO + KL-to-ref
       LoRA update (r=32, alpha=64, bf16, lr=2e-5, kl_coef=0.02), merge & save ckpt
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

DOCKER_IMAGE = "qwen38-flash-dgx:latest"
CONTAINER_NAME = "vllm-qwen35-grpo"
LM_LORA_TARGETS = [
    "down_proj",
    "gate_proj",
    "in_proj_a",
    "in_proj_b",
    "in_proj_qkv",
    "in_proj_z",
    "k_proj",
    "o_proj",
    "out_proj",
    "q_proj",
    "up_proj",
    "v_proj",
]


def _norm_q(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", str(text or "").lower())).strip()


def load_eval_guard(split_file: str) -> tuple[set[str], set[str]]:
    """Load all 232 locked ICML eval IDs and normalized questions for hard zero-leakage assertion."""
    from muse_glimmer_runner import selected_rows
    from eval_openai_4bench import load_multibench_rows

    eval_ids: set[str] = set()
    eval_qs: set[str] = set()

    for r in selected_rows(split_file, "eval")[:42]:
        eval_ids.add(str(r["financebench_id"]))
        eval_qs.add(_norm_q(r["question"]))

    for bm in ("finagentbench", "finretrieval", "finsearchcomp"):
        for r in load_multibench_rows([bm], split="eval", icml_eval=True):
            eval_ids.add(str(r["id"]))
            eval_qs.add(_norm_q(r["question"]))

    assert len(eval_ids) == 232, f"Expected 232 eval IDs, got {len(eval_ids)}"
    return eval_ids, eval_qs


def load_clean_train_pools(split_file: str, harvest_summary_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load strictly clean train items across all 4 benchmarks with 0% eval overlap."""
    from muse_glimmer_runner import selected_rows

    eval_ids, eval_qs = load_eval_guard(split_file)
    excluded_ids: set[str] = set()
    if harvest_summary_path.exists():
        hs = json.loads(harvest_summary_path.read_text(encoding="utf-8"))
        for info in (hs.get("per_benchmark") or {}).values():
            for eid in info.get("excluded_overlap_ids") or []:
                excluded_ids.add(str(eid))

    pools: dict[str, list[dict[str, Any]]] = {}

    # 1. FinanceBench train
    fb_clean = []
    for r in selected_rows(split_file, "train"):
        qid = str(r["financebench_id"])
        nq = _norm_q(r["question"])
        if qid in eval_ids or qid in excluded_ids or nq in eval_qs:
            continue
        item = dict(r)
        item["benchmark"] = "financebench"
        item["id"] = qid
        fb_clean.append(item)
    pools["financebench"] = fb_clean

    # 2. MultiBench train splits
    for bm in ("finagentbench", "finretrieval", "finsearchcomp"):
        fp = ROOT / "data" / "multibench" / f"{bm}_train.jsonl"
        rows = [json.loads(l) for l in fp.read_text(encoding="utf-8").splitlines() if l.strip()]
        clean = []
        for r in rows:
            qid = str(r["id"])
            nq = _norm_q(r["question"])
            if qid in eval_ids or qid in excluded_ids or nq in eval_qs:
                continue
            item = dict(r)
            item["benchmark"] = bm
            clean.append(item)
        pools[bm] = clean

    total = sum(len(v) for v in pools.values())
    counts = {k: len(v) for k, v in pools.items()}
    print(f"[train_pool] Loaded {total} zero-leakage train items: {counts}", flush=True)
    # Hard verification
    for bm, items in pools.items():
        for it in items:
            assert it["id"] not in eval_ids, f"LEAK ID: {it['id']}"
            assert _norm_q(it["question"]) not in eval_qs, f"LEAK Q: {it['id']}"
    return pools


def start_vllm_server(model_ref: str, port: int = 8010) -> str:
    """Start vLLM container on sparkyone serving either a HF repo ID or local checkpoint dir."""
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    cmd = [
        "docker", "run", "-d",
        "--name", CONTAINER_NAME,
        "--gpus", "all",
        "--ipc=host",
        "--network=host",
        "-v", f"{Path.home() / '.cache/huggingface'}:/root/.cache/huggingface",
    ]
    p = Path(model_ref).expanduser()
    if p.exists() and p.is_dir():
        abs_dir = str(p.resolve())
        cmd.extend(["-v", f"{abs_dir}:/ckpt:ro"])
        served_path = "/ckpt"
        served_name = "qwen35-grpo"
    else:
        served_path = model_ref
        served_name = model_ref

    cmd.extend([
        "--entrypoint", "vllm",
        DOCKER_IMAGE,
        "serve", served_path,
        "--served-model-name", served_name,
        "--host", "127.0.0.1",
        "--port", str(port),
        "--max-model-len", "32768",
        "--gpu-memory-utilization", "0.85",
        "--enable-auto-tool-choice",
        "--tool-call-parser", "qwen3_coder",
        "--reasoning-parser", "qwen3",
    ])
    print(f"[vllm] Starting {CONTAINER_NAME} for {model_ref} (served as {served_name})...", flush=True)
    subprocess.run(cmd, check=True)

    url = f"http://127.0.0.1:{port}/v1/models"
    for i in range(120):
        try:
            with urllib.request.urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    print(f"[vllm] Ready on :{port} after {i * 3}s", flush=True)
                    return served_name
        except Exception:
            pass
        time.sleep(3)
    logs = subprocess.run(["docker", "logs", "--tail", "40", CONTAINER_NAME], capture_output=True, text=True)
    raise RuntimeError(f"vLLM failed to start on :{port}:\n{logs.stdout}\n{logs.stderr}")


def stop_vllm_server() -> None:
    subprocess.run(["docker", "rm", "-f", CONTAINER_NAME], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3)
    print(f"[vllm] Stopped and removed {CONTAINER_NAME}", flush=True)


async def run_grpo_episode(
    *,
    benchmark: str,
    row: dict[str, Any],
    session: Any,
    base_url: str,
    model: str,
    max_tool_calls: int,
    max_tokens: int = 3072,
    temperature: float = 0.7,
) -> dict[str, Any]:
    """Run one on-policy Financeharness v3.5 episode and capture full chat trajectory for GRPO."""
    import harness_v2_patches as v2p
    from financeharness_v3 import UniformResearchMemory
    from muse_glimmer_runner import parse_provider_tool_calls, parse_tool_arguments
    from eval_openai_4bench import SUBMIT_NUDGE, _exec_tool, _normalize_packed_messages, _openai_chat_sync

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
                _openai_chat_sync,
                base_url,
                "EMPTY",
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
                    content += f"\n[BUDGET: {rem} tool call(s) remaining. Synthesize your best verified answer (or abstain if unanswerable) and call `finish` now.]"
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

        # Forced final synthesis turn (identical to v3.5)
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
                    _openai_chat_sync,
                    base_url,
                    "EMPTY",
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


async def collect_round_rollouts(
    *,
    round_idx: int,
    batch_rows: list[dict[str, Any]],
    group_size: int,
    base_url: str,
    served_model: str,
    fb_index: Any,
    fr_db: Any,
    fb_judge: Any,
    mb_judge: Any,
    workers: int,
    temperature: float,
    max_tokens: int,
    out_path: Path,
) -> list[dict[str, Any]]:
    from muse_glimmer_runner import TeacherHarnessSession
    from benchmarks.multibench_env import MultiBenchSession

    max_calls_map = {"financebench": 15, "finagentbench": 15, "finretrieval": 15, "finsearchcomp": 24}
    sem = asyncio.Semaphore(workers)
    tasks_spec = [(row, g) for row in batch_rows for g in range(group_size)]
    total = len(tasks_spec)
    done = 0
    results: list[dict[str, Any]] = []

    async def _one(row: dict[str, Any], g: int) -> None:
        nonlocal done
        bm = row["benchmark"]
        async with sem:
            if bm == "financebench":
                sess = TeacherHarnessSession(fb_index, max_turns=15, budget_cues=True, require_citations=True)
            else:
                sess = MultiBenchSession(bm, fr_db=fr_db)
            rec = await run_grpo_episode(
                benchmark=bm,
                row=row,
                session=sess,
                base_url=base_url,
                model=served_model,
                max_tool_calls=max_calls_map[bm],
                max_tokens=max_tokens,
                temperature=temperature,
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
                    f"[R{round_idx} rollout {done}/{total}] {bm}:{row['id']} g={g} | term={rec['termination_reason']} | R={reward:.3f} | {rec['wall_s']}s",
                    flush=True,
                )

    await asyncio.gather(*[_one(r, g) for r, g in tasks_spec])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in results) + "\n", encoding="utf-8")
    return results


# ---------------------- Subprocess GRPO Update Step ----------------------

def _tokenize_with_assistant_mask(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_seq_len: int,
) -> tuple[list[int], list[int]]:
    """Tokenize full conversation via Qwen3.5 chat template and build strict assistant-token-only mask."""
    # Ensure tool_calls arguments are dicts for Qwen3.5's qwen3_coder chat template
    norm_msgs: list[dict[str, Any]] = []
    for m in messages:
        mc = dict(m)
        if mc.get("tool_calls"):
            new_tcs = []
            for tc in mc["tool_calls"]:
                tcc = dict(tc)
                fn = dict(tcc.get("function") or {})
                a = fn.get("arguments")
                if isinstance(a, str):
                    try:
                        parsed = json.loads(a)
                        if isinstance(parsed, dict):
                            fn["arguments"] = parsed
                    except Exception:
                        pass
                tcc["function"] = fn
                new_tcs.append(tcc)
            mc["tool_calls"] = new_tcs
        norm_msgs.append(mc)

    text = tokenizer.apply_chat_template(
        norm_msgs,
        tools=tools if tools else None,
        tokenize=False,
        add_generation_prompt=False,
    )
    input_ids = tokenizer.encode(text, add_special_tokens=False)

    # Identify assistant spans via <|im_start|>assistant\n ... <|im_end|>
    im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
    im_end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    asst_prefix = tokenizer.encode("assistant\n", add_special_tokens=False)
    asst_prefix_alt = tokenizer.encode("assistant", add_special_tokens=False)

    mask = [0] * len(input_ids)
    i = 0
    n = len(input_ids)
    while i < n:
        if input_ids[i] == im_start_id:
            # Check if followed by "assistant\n" or "assistant"
            start_asst = None
            if input_ids[i + 1 : i + 1 + len(asst_prefix)] == asst_prefix:
                start_asst = i + 1 + len(asst_prefix)
            elif input_ids[i + 1 : i + 1 + len(asst_prefix_alt)] == asst_prefix_alt:
                start_asst = i + 1 + len(asst_prefix_alt)
                if start_asst < n and tokenizer.decode([input_ids[start_asst]]).startswith("\n"):
                    start_asst += 1
            if start_asst is not None:
                j = start_asst
                while j < n and input_ids[j] != im_end_id:
                    mask[j] = 1
                    j += 1
                if j < n and input_ids[j] == im_end_id:
                    mask[j] = 1  # Include <|im_end|> so model learns clean stop
                    i = j + 1
                    continue
        i += 1

    if len(input_ids) > max_seq_len:
        # Keep the tail so the final synthesis & finish tool call are never truncated
        input_ids = input_ids[-max_seq_len:]
        mask = mask[-max_seq_len:]
    # Right-pad to 4 fixed buckets (4096, 8192, 12288, 16384) so Triton fla-core only autotunes 4 shapes
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else (tokenizer.eos_token_id or 0)
    buckets = [b for b in (4096, 8192, 12288, 16384) if b <= max_seq_len]
    if not buckets or buckets[-1] < max_seq_len:
        buckets.append(max_seq_len)
    target_len = next((b for b in buckets if b >= len(input_ids)), max_seq_len)
    if target_len > len(input_ids):
        pad_n = target_len - len(input_ids)
        input_ids = input_ids + [pad_id] * pad_n
        mask = mask + [0] * pad_n
    return input_ids, mask


def _masked_token_logprobs(model: Any, input_ids_t: Any, mask_idx: Any, chunk_size: int = 512) -> Any:
    """Compute log-probs ONLY on masked assistant token positions (10x faster, identical gradients).
    mask_idx: 1D LongTensor of positions in 0..T-2 (predicting input_ids_t[0, mask_idx + 1]).
    """
    import torch
    import torch.nn.functional as F

    # Unwrap PEFT or CausalLM to get backbone + lm_head without materializing full (T, 248077) logits
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    backbone = base.model
    lm_head = base.lm_head

    hidden = backbone(input_ids=input_ids_t, use_cache=False).last_hidden_state  # (1, T, H)
    sel_hidden = hidden[0, mask_idx, :]  # (M, H)
    targets = input_ids_t[0, mask_idx + 1]  # (M,)
    M = sel_hidden.shape[0]
    chunks = []
    for s in range(0, M, chunk_size):
        e = min(M, s + chunk_size)
        logits = lm_head(sel_hidden[s:e]).float()  # (c, V)
        lp = F.log_softmax(logits, dim=-1)
        chunks.append(lp.gather(-1, targets[s:e].unsqueeze(-1)).squeeze(-1))
    return torch.cat(chunks, dim=0)  # float32 (M,)


def run_grpo_update_worker(args: argparse.Namespace) -> None:
    """Runs inside a clean child process so GPU VRAM is 100% freed after merge."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    # Wire fla-core Triton Gated DeltaNet kernels into transformers Qwen3.5 (50x faster forward + backward)
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as q35_mod
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        def _fla_chunk_gdr(
            query, key, value, g, beta,
            chunk_size=64, initial_state=None, output_final_state=False,
            use_qk_l2norm_in_kernel=False, **kwargs,
        ):
            return chunk_gated_delta_rule(
                query, key, value, g, beta,
                initial_state=initial_state,
                output_final_state=output_final_state,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            )

        q35_mod.torch_chunk_gated_delta_rule = _fla_chunk_gdr
        print("[grpo_update] Replaced torch_chunk_gated_delta_rule with Triton fla-core kernel!", flush=True)
    except Exception as exc:
        print(f"[grpo_update] Warning: could not activate fla-core fast path: {exc}", flush=True)

    rollouts = [json.loads(l) for l in Path(args.rollouts_file).read_text(encoding="utf-8").splitlines() if l.strip()]

    # Group by (benchmark, id) and compute group-relative advantages
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in rollouts:
        groups.setdefault((rec["benchmark"], rec["id"]), []).append(rec)

    active: list[tuple[dict[str, Any], float]] = []
    nz_groups = 0
    for gk, items in groups.items():
        rewards = [float(x.get("reward", 0.0)) for x in items]
        mean_r = sum(rewards) / len(rewards)
        var = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std = math.sqrt(var)
        if std < 1e-4:
            continue
        nz_groups += 1
        for x, r in zip(items, rewards):
            adv = max(-3.0, min(3.0, (r - mean_r) / (std + 1e-6)))
            if x.get("messages"):
                active.append((x, adv))

    print(
        f"[grpo_update] Groups={len(groups)}, non_zero_var_groups={nz_groups}, active_trajs={len(active)}",
        flush=True,
    )

    out_dir = Path(args.out_ckpt)
    if out_dir.exists():
        shutil.rmtree(out_dir)

    if not active:
        print("[grpo_update] No non-zero-variance groups; copying current model unchanged.", flush=True)
        tok = AutoTokenizer.from_pretrained(args.cur_model, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(args.cur_model, dtype=torch.bfloat16, local_files_only=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(out_dir)
        tok.save_pretrained(out_dir)
        Path(args.metrics_out).write_text(json.dumps({
            "nz_groups": 0, "active_trajs": 0, "skipped": True
        }, indent=2))
        return

    tok = AutoTokenizer.from_pretrained(args.cur_model, local_files_only=True)
    tokenized: list[dict[str, Any]] = []
    total_toks = 0
    total_asst = 0
    for rec, adv in active:
        ids, mask = _tokenize_with_assistant_mask(tok, rec["messages"], rec.get("tools") or [], args.max_seq_len)
        asst_n = sum(mask[1:])  # shifted by 1 for next-token prediction
        if asst_n < 4:
            continue
        total_toks += len(ids)
        total_asst += asst_n
        mask_idx = [i for i, m in enumerate(mask[1:]) if m == 1]
        tokenized.append({"ids": ids, "mask_idx": mask_idx, "adv": adv, "id": rec["id"], "reward": rec["reward"]})

    asst_frac = total_asst / max(1, total_toks)
    print(
        f"[grpo_update] Tokenized {len(tokenized)} trajs | total_toks={total_toks:,} | assistant_toks={total_asst:,} ({asst_frac:.1%})",
        flush=True,
    )

    # 1. Pre-compute reference log-probs from --ref-model (if different from cur_model)
    same_ref = Path(args.ref_model).resolve() == Path(args.cur_model).resolve() if Path(args.ref_model).exists() and Path(args.cur_model).exists() else (args.ref_model == args.cur_model)
    if not same_ref and args.kl_coef > 0:
        print(f"[grpo_update] Computing ref logprobs from {args.ref_model}...", flush=True)
        ref_model = AutoModelForCausalLM.from_pretrained(
            args.ref_model, dtype=torch.bfloat16, local_files_only=True, device_map="cuda"
        )
        ref_model.eval()
        with torch.no_grad():
            for item in tokenized:
                ids_t = torch.tensor([item["ids"]], dtype=torch.long, device="cuda")
                midx_t = torch.tensor(item["mask_idx"], dtype=torch.long, device="cuda")
                lp = _masked_token_logprobs(ref_model, ids_t, midx_t).cpu()
                item["logp_ref"] = lp
        del ref_model
        torch.cuda.empty_cache()

    # 2. Load current policy model & compute old log-probs
    print(f"[grpo_update] Loading current policy {args.cur_model}...", flush=True)
    base_model = AutoModelForCausalLM.from_pretrained(
        args.cur_model, dtype=torch.bfloat16, local_files_only=True, device_map="cuda"
    )
    base_model.eval()
    t_old = time.time()
    with torch.no_grad():
        for i_old, item in enumerate(tokenized):
            ids_t = torch.tensor([item["ids"]], dtype=torch.long, device="cuda")
            midx_t = torch.tensor(item["mask_idx"], dtype=torch.long, device="cuda")
            lp = _masked_token_logprobs(base_model, ids_t, midx_t).cpu()
            item["logp_old"] = lp
            if "logp_ref" not in item:
                item["logp_ref"] = lp
            if (i_old + 1) % 10 == 0 or (i_old + 1) == len(tokenized):
                print(f"[grpo_update] old_logprobs {i_old+1}/{len(tokenized)} (len={len(item['ids'])}, M={len(item['mask_idx'])}, {time.time()-t_old:.1f}s)", flush=True)

    # 3. Attach LoRA r=32, alpha=64 + gradient checkpointing
    base_model.gradient_checkpointing_enable()
    lcfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=LM_LORA_TARGETS,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lcfg)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    rng = random.Random(args.seed)
    grad_accum = max(1, args.grad_accum)
    clip_eps = 0.2

    step_losses, step_kls, step_ratios = [], [], []
    t0 = time.time()
    for ep in range(args.grpo_epochs):
        order = list(range(len(tokenized)))
        rng.shuffle(order)
        optimizer.zero_grad()
        accum_count = 0
        for idx_i, oi in enumerate(order):
            item = tokenized[oi]
            ids_t = torch.tensor([item["ids"]], dtype=torch.long, device="cuda")
            midx_t = torch.tensor(item["mask_idx"], dtype=torch.long, device="cuda")
            lp_old = item["logp_old"].to("cuda", dtype=torch.float32)
            lp_ref = item["logp_ref"].to("cuda", dtype=torch.float32)
            adv = float(item["adv"])

            lp_new = _masked_token_logprobs(model, ids_t, midx_t)  # float32 (M,)
            log_ratio = torch.clamp(lp_new - lp_old, -5.0, 5.0)
            ratio = torch.exp(log_ratio)
            clipped_ratio = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
            surr = torch.minimum(ratio * adv, clipped_ratio * adv)

            kl_delta = torch.clamp(lp_ref - lp_new, -5.0, 5.0)
            kl = torch.exp(kl_delta) - kl_delta - 1.0

            loss = -(surr - args.kl_coef * kl).mean()
            (loss / grad_accum).backward()

            step_losses.append(float(loss.detach().cpu()))
            step_kls.append(float(kl.mean().detach().cpu()))
            step_ratios.append(float(ratio.mean().detach().cpu()))
            accum_count += 1

            if accum_count == grad_accum or idx_i == len(order) - 1:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad()
                accum_count = 0
                print(
                    f"[grpo_update] ep={ep+1}/{args.grpo_epochs} step {idx_i+1}/{len(order)} "
                    f"| loss={step_losses[-1]:.4f} kl={step_kls[-1]:.5f} | {time.time()-t0:.1f}s",
                    flush=True,
                )

        print(
            f"[grpo_update] ep={ep+1}/{args.grpo_epochs} | mean_loss={sum(step_losses)/len(step_losses):.4f} "
            f"| mean_kl={sum(step_kls)/len(step_kls):.5f} | mean_ratio={sum(step_ratios)/len(step_ratios):.4f} "
            f"| elapsed={time.time()-t0:.1f}s",
            flush=True,
        )

    # 4. Merge LoRA & save standalone bf16 checkpoint
    print(f"[grpo_update] Merging LoRA and saving checkpoint to {out_dir}...", flush=True)
    merged = model.merge_and_unload()
    merged.eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)

    metrics = {
        "nz_groups": nz_groups,
        "total_groups": len(groups),
        "active_trajs": len(tokenized),
        "assistant_tok_frac": round(asst_frac, 4),
        "mean_loss": round(sum(step_losses) / max(1, len(step_losses)), 5),
        "mean_kl": round(sum(step_kls) / max(1, len(step_kls)), 6),
        "mean_ratio": round(sum(step_ratios) / max(1, len(step_ratios)), 5),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
        "update_wall_s": round(time.time() - t0, 1),
    }
    Path(args.metrics_out).write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"[grpo_update] Done: {json.dumps(metrics)}", flush=True)


async def run_driver(args: argparse.Namespace) -> None:
    import financebench_harness as hb
    from component_reward import ComponentJudge
    from muse_glimmer_runner import LiveAdditiveJudge, split_documents
    from benchmarks.multibench_env import FinRetrievalDB, MultiBenchJudge

    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = Path(args.output_ckpt)
    fw_key = Path(args.fireworks_key_file).expanduser().read_text(encoding="utf-8").strip()

    pools = load_clean_train_pools(args.split_file, ROOT / "data/distill/harvest_summary.json")
    rng = random.Random(args.seed)
    for bm in pools:
        rng.shuffle(pools[bm])

    # Pre-build FB index and judges once
    all_docs = split_documents(args.split_file)
    print(f"[driver] Loading FinanceBench index ({len(all_docs)} docs)...", flush=True)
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

    per_bm = max(1, args.prompts_per_round // 4)
    cur_model = args.init_model
    metrics_log = work_dir / "grpo_metrics.jsonl"

    try:
        for r in range(1, args.num_rounds + 1):
            round_dir = work_dir / f"round_{r}"
            round_dir.mkdir(parents=True, exist_ok=True)
            round_ckpt = work_dir / f"round_{r}_ckpt"
            metrics_file = round_dir / "update_metrics.json"
            if round_ckpt.exists() and metrics_file.exists():
                print(f"[driver] Round {r} already complete ({round_ckpt}); skipping.", flush=True)
                cur_model = str(round_ckpt)
                continue

            # Stratified sample for round r
            batch_rows: list[dict[str, Any]] = []
            offset = (r - 1) * per_bm
            for bm in ("financebench", "finagentbench", "finretrieval", "finsearchcomp"):
                pool = pools[bm]
                chosen = [pool[(offset + k) % len(pool)] for k in range(per_bm)]
                batch_rows.extend(chosen)

            print(
                f"\n================ ROUND {r}/{args.num_rounds} (model={cur_model}, prompts={len(batch_rows)}, G={args.group_size}) ================",
                flush=True,
            )
            rollouts_file = round_dir / "rollouts.jsonl"
            if rollouts_file.exists():
                print(f"[driver] Reusing existing {rollouts_file}", flush=True)
                rollouts = [json.loads(l) for l in rollouts_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            else:
                served_name = start_vllm_server(cur_model, port=args.port)
                try:
                    rollouts = await collect_round_rollouts(
                        round_idx=r,
                        batch_rows=batch_rows,
                        group_size=args.group_size,
                        base_url=f"http://127.0.0.1:{args.port}/v1",
                        served_model=served_name,
                        fb_index=fb_index,
                        fr_db=fr_db,
                        fb_judge=fb_judge,
                        mb_judge=mb_judge,
                        workers=args.workers,
                        temperature=args.temperature,
                        max_tokens=args.max_tokens,
                        out_path=rollouts_file,
                    )
                finally:
                    stop_vllm_server()

            by_bm: dict[str, list[float]] = {}
            for rec in rollouts:
                by_bm.setdefault(rec["benchmark"], []).append(float(rec.get("reward", 0.0)))
            rollout_summary = {
                bm: {"n": len(vals), "mean_R": round(sum(vals) / max(1, len(vals)), 4)}
                for bm, vals in by_bm.items()
            }
            overall_r = round(sum(float(x.get("reward", 0.0)) for x in rollouts) / max(1, len(rollouts)), 4)
            print(f"[driver] Round {r} rollout mean_R={overall_r}: {json.dumps(rollout_summary)}", flush=True)

            # Run LoRA GRPO update in clean Triton/FLA Docker container (50x faster Gated DeltaNet)
            repo_abs = str(ROOT.resolve())
            hf_cache = str((Path.home() / ".cache/huggingface").resolve())
            triton_cache = str((ROOT / "run" / "triton_cache").resolve())
            Path(triton_cache).mkdir(parents=True, exist_ok=True)
            upd_cmd = [
                "docker", "run", "--rm",
                "--gpus", "all",
                "--ipc=host",
                "--user", f"{os.getuid()}:{os.getgid()}",
                "-e", "HOME=/tmp",
                "-e", "HF_HOME=/hf_cache",
                "-e", "TRITON_CACHE_DIR=/triton_cache",
                "-v", f"{hf_cache}:/hf_cache",
                "-v", f"{triton_cache}:/triton_cache",
                "-v", f"{repo_abs}:{repo_abs}",
                "--entrypoint", "python3",
                "qwen35-grpo-train:latest",
                "-u", str(Path(__file__).resolve()),
                "--update-worker",
                "--cur-model", str(cur_model),
                "--ref-model", str(args.init_model),
                "--rollouts-file", str(rollouts_file),
                "--out-ckpt", str(round_ckpt),
                "--metrics-out", str(metrics_file),
                "--lora-r", str(args.lora_r),
                "--lora-alpha", str(args.lora_alpha),
                "--lr", str(args.lr),
                "--kl-coef", str(args.kl_coef),
                "--grpo-epochs", str(args.grpo_epochs),
                "--grad-accum", str(args.grad_accum),
                "--max-seq-len", str(args.max_seq_len),
                "--seed", str(args.seed + r),
            ]
            subprocess.run(upd_cmd, check=True)
            upd_metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
            entry = {
                "round": r,
                "init_model": args.init_model,
                "rollout_mean_R": overall_r,
                "per_benchmark": rollout_summary,
                "update": upd_metrics,
            }
            with metrics_log.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry) + "\n")
            cur_model = str(round_ckpt)

        # Copy final merged checkpoint to --output-ckpt
        if out_ckpt.exists():
            shutil.rmtree(out_ckpt)
        shutil.copytree(cur_model, out_ckpt)
        print(f"\n=== GRPO TRAINING COMPLETE: saved final merged checkpoint to {out_ckpt} ===", flush=True)
    finally:
        stop_vllm_server()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--work-dir", default=str(ROOT / "run/qwen35_4b_rl_only_v1_train"))
    ap.add_argument("--output-ckpt", default=str(ROOT / "checkpoints/qwen35_4b_rl_only_v1"))
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--num-rounds", type=int, default=4)
    ap.add_argument("--prompts-per-round", type=int, default=24)
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--port", type=int, default=8010)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--kl-coef", type=float, default=0.02)
    ap.add_argument("--grpo-epochs", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    # Internal update-worker flags
    ap.add_argument("--update-worker", action="store_true")
    ap.add_argument("--cur-model", default="")
    ap.add_argument("--ref-model", default="")
    ap.add_argument("--rollouts-file", default="")
    ap.add_argument("--out-ckpt", default="")
    ap.add_argument("--metrics-out", default="")
    args = ap.parse_args()

    if args.update_worker:
        run_grpo_update_worker(args)
    else:
        asyncio.run(run_driver(args))


if __name__ == "__main__":
    main()
