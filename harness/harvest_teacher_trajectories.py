#!/usr/bin/env python3
"""
Phase 2A — Harvest Verified R=1.0 Teacher Trajectories (Train Split ONLY)
from Muse Glimmer 30B GRPO checkpoints via Fireworks Firetitan Serverless.

Guarantees:
  - Strictly 0% ID and normalized-question overlap with data/multibench/icml_eval_manifest.json.
  - Keeps ONLY verified R=1.0 grounded trajectories (pass@k: T=0.0 first, then k-1 retries at T=0.6).
  - Deduplicates by (benchmark, id) and normalized question.
  - Exports both raw traces (data/distill/muse30b_r1_train_raw.jsonl) and
    Qwen3.5-native chat-formatted (<think> + <tool_call>) SFT JSONL
    (data/distill/muse30b_r1_train_qwen35.jsonl).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT), str(HERE / "benchmarks")):
    if p not in sys.path:
        sys.path.insert(0, p)

import financebench_harness as hb
from component_reward import ComponentJudge
from eval_muse30b_4bench import run_muse_episode
from muse_glimmer_runner import (
    JUDGE_ENDPOINT_DEFAULT,
    JUDGE_MODEL_DEFAULT,
    RENDERER_DEFAULT,
    SERVERLESS_TRAINING_URL,
    TOKENIZER_DEFAULT,
    LiveAdditiveJudge,
    TeacherHarnessSession,
    selected_rows,
    split_documents,
)
from benchmarks.multibench_env import (
    FinRetrievalDB,
    MultiBenchJudge,
    MultiBenchSession,
)

from fireworks.training.sdk import FiretitanServiceClient
from transformers import AutoTokenizer
from training.renderer import get_renderer


DEFAULT_CHECKPOINTS = {
    "financebench": "vineethkalluru/run-c60bd4380a564247bdfec1c22c1acc3a/mb-mg-v2-step-6-8712aaa3",
    "finagentbench": "vineethkalluru/run-834107e63c4e4abe8946eede2d38d56c/mb-mg-v3-step-8-4febc526",
    "finretrieval": "vineethkalluru/run-834107e63c4e4abe8946eede2d38d56c/mb-mg-v3-step-8-4febc526",
    "finsearchcomp": "vineethkalluru/run-4a4ce00a9e704e8688c7f7e1ea1e1267/fsc-mg-v4-step-5-2be6c663",
}

MAX_CALLS_MAP = {
    "financebench": 15,
    "finagentbench": 15,
    "finretrieval": 15,
    "finsearchcomp": 24,
}


def norm_q(q: str | None) -> str:
    return re.sub(r"\s+", " ", (q or "").strip().lower())


def load_locked_eval_sets(split_file: str) -> tuple[set[str], set[str]]:
    eval_ids: set[str] = set()
    eval_qs: set[str] = set()
    for r in selected_rows(split_file, "eval"):
        eval_ids.add(r["financebench_id"])
        eval_qs.add(norm_q(r["question"]))
    for fname in ("finagentbench_eval.jsonl", "finretrieval_eval100.jsonl", "finsearchcomp_eval.jsonl"):
        fp = ROOT / "data/multibench" / fname
        for line in fp.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                eval_ids.add(r["id"])
                eval_qs.add(norm_q(r["question"]))
    return eval_ids, eval_qs


def is_perfect_r1(benchmark: str, rec: dict[str, Any]) -> bool:
    sc = rec.get("score") or {}
    if benchmark == "financebench":
        return (
            float(sc.get("reward") or 0.0) >= 0.9999
            and int(sc.get("F") or 0) == 1
            and int(sc.get("A") or 0) == 1
            and int(sc.get("G") or 0) == 1
            and int(sc.get("E") or 0) == 1
            and int(sc.get("B") or 0) == 1
            and not sc.get("unresolved")
        )
    return (
        float(sc.get("reward") or 0.0) >= 0.9999
        and int(sc.get("correct") or 0) == 1
        and int(sc.get("F") or 0) == 1
    )


def sanitize_messages_for_qwen35(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ensure clean Qwen3.5 chat message dicts with reasoning_content and dict tool arguments."""
    cleaned: list[dict[str, Any]] = []
    for m in messages:
        role = m["role"]
        if role == "assistant":
            out_m: dict[str, Any] = {"role": "assistant", "content": str(m.get("content") or "")}
            rc = str(m.get("reasoning_content") or "").strip()
            if rc:
                out_m["reasoning_content"] = rc
            tcs = m.get("tool_calls") or []
            if tcs:
                norm_tcs = []
                for tc in tcs:
                    fn = tc.get("function") or {}
                    args = fn.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {"raw": args}
                    norm_tcs.append({
                        "id": tc.get("id") or "",
                        "type": "function",
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": args if isinstance(args, dict) else {"value": args},
                        },
                    })
                out_m["tool_calls"] = norm_tcs
            cleaned.append(out_m)
        elif role == "tool":
            cleaned.append({
                "role": "tool",
                "name": str(m.get("name") or "tool"),
                "content": str(m.get("content") or ""),
            })
        else:
            cleaned.append({"role": role, "content": str(m.get("content") or "")})
    return cleaned


async def harvest_benchmark(
    *,
    bm: str,
    rows: list[dict[str, Any]],
    sampler: Any,
    renderer: Any,
    judge: Any,
    state_path: Path,
    fb_index: Any = None,
    fr_db: FinRetrievalDB | None = None,
    max_attempts: int = 3,
    retry_temp: float = 0.6,
    max_tokens: int = 3072,
    workers: int = 12,
    teacher_model: str = "",
) -> list[dict[str, Any]]:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    # Load previous attempt records (keyed by item id)
    best_by_id: dict[str, dict[str, Any]] = {}
    attempts_by_id: dict[str, int] = defaultdict(int)
    if state_path.exists():
        for line in state_path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            rid = rec.get("financebench_id") if bm == "financebench" else rec.get("id")
            if not rid:
                continue
            attempts_by_id[rid] = max(attempts_by_id[rid], int(rec.get("attempt", 1)))
            if is_perfect_r1(bm, rec):
                best_by_id[rid] = rec
            elif rid not in best_by_id:
                best_by_id[rid] = rec
        r1_so_far = sum(1 for r in best_by_id.values() if is_perfect_r1(bm, r))
        print(f"[{bm}] Resumed state: {len(best_by_id)}/{len(rows)} tried, {r1_so_far} R=1.0", flush=True)

    sem = asyncio.Semaphore(workers)
    lock = asyncio.Lock()
    max_calls = MAX_CALLS_MAP[bm]
    done_count = sum(
        1 for r in rows
        for rid in [r["financebench_id"] if bm == "financebench" else r["id"]]
        if (rid in best_by_id and is_perfect_r1(bm, best_by_id[rid])) or attempts_by_id[rid] >= max_attempts
    )

    async def _process_item(row: dict[str, Any]) -> None:
        nonlocal done_count
        rid = row["financebench_id"] if bm == "financebench" else row["id"]
        if rid in best_by_id and is_perfect_r1(bm, best_by_id[rid]):
            return
        start_att = attempts_by_id[rid] + 1
        if start_att > max_attempts:
            return

        for att in range(start_att, max_attempts + 1):
            temp = 0.0 if att == 1 else retry_temp
            async with sem:
                if bm == "financebench":
                    sess = TeacherHarnessSession(fb_index, max_turns=max_calls, budget_cues=True, require_citations=True)
                else:
                    sess = MultiBenchSession(bm, fr_db=fr_db)
                rec = await run_muse_episode(
                    benchmark=bm,
                    row=row,
                    session=sess,
                    sampler=sampler,
                    renderer=renderer,
                    max_tool_calls=max_calls,
                    max_tokens=max_tokens,
                    temperature=temp,
                    capture_full_messages=True,
                )
                if bm == "financebench":
                    receipts = dict(getattr(getattr(sess, "state", None), "receipts", None) or {})
                    rec["score"] = await judge.score(rid, row["question"], row.get("answer", ""), rec["submission"], receipts)
                else:
                    rec["score"] = await judge.score(row, rec["submission"], rec["tool_calls"])

            rec["attempt"] = att
            rec["temperature"] = temp
            rec["teacher_model"] = teacher_model
            perfect = is_perfect_r1(bm, rec)
            rec["is_r1"] = perfect

            async with lock:
                attempts_by_id[rid] = att
                if perfect or rid not in best_by_id:
                    best_by_id[rid] = rec
                # Save to state file (strip messages for failed attempts to save disk space, keep full for R=1.0)
                to_save = rec if perfect else {k: v for k, v in rec.items() if k not in ("messages", "tools")}
                with state_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(to_save, ensure_ascii=False) + "\n")
                if perfect or att == max_attempts:
                    done_count += 1
                    r1_now = sum(1 for v in best_by_id.values() if is_perfect_r1(bm, v))
                    sc = rec["score"]
                    print(
                        f"[HARVEST {bm.upper()} {done_count}/{len(rows)}] {rid} att={att} T={temp} "
                        f"| R={sc.get('reward')} r1={perfect} | total_r1={r1_now} | {rec['wall_s']}s",
                        flush=True,
                    )
            if perfect:
                break

    await asyncio.gather(*[_process_item(r) for r in rows])
    return [best_by_id[r["financebench_id"] if bm == "financebench" else r["id"]] for r in rows if (r["financebench_id"] if bm == "financebench" else r["id"]) in best_by_id]


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmarks", nargs="+", default=["financebench", "finagentbench", "finretrieval", "finsearchcomp"])
    ap.add_argument("--max-attempts", type=int, default=3, help="pass@k attempts (att 1 at T=0.0, att 2..k at T=retry-temp)")
    ap.add_argument("--retry-temp", type=float, default=0.6)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--output-dir", default=str(ROOT / "data/distill"))
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--split-file", default=str(ROOT / "split.json"))
    ap.add_argument("--qwen-tokenizer", default="Qwen/Qwen3.5-4B")
    args = ap.parse_args()

    fw_key = Path(args.fireworks_key_file).read_text().strip()
    os.environ["FIREWORKS_API_KEY"] = fw_key

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir = out_dir / "harvest_state"
    state_dir.mkdir(parents=True, exist_ok=True)

    # 1. Strict zero-leakage filter against locked ICML eval manifest
    eval_ids, eval_qs = load_locked_eval_sets(args.split_file)
    print(f"[Leakage Guard] Locked eval manifest: {len(eval_ids)} IDs, {len(eval_qs)} normalized questions", flush=True)

    train_by_bm: dict[str, list[dict[str, Any]]] = {}
    excluded_by_bm: dict[str, list[str]] = {}
    for bm in args.benchmarks:
        if bm == "financebench":
            raw_rows = selected_rows(args.split_file, "train")
        else:
            fp = ROOT / "data/multibench" / f"{bm}_train.jsonl"
            raw_rows = [json.loads(l) for l in fp.read_text().splitlines() if l.strip()]
        clean_rows: list[dict[str, Any]] = []
        excluded: list[str] = []
        for r in raw_rows:
            rid = r["financebench_id"] if bm == "financebench" else r["id"]
            nq = norm_q(r["question"])
            if rid in eval_ids or nq in eval_qs:
                excluded.append(rid)
                continue
            clean_rows.append(r)
        train_by_bm[bm] = clean_rows
        excluded_by_bm[bm] = excluded
        print(f"  [{bm}] raw_train={len(raw_rows)} | excluded_overlap={len(excluded)} ({excluded}) | clean_train={len(clean_rows)}", flush=True)

    # 2. Initialize Muse Glimmer tokenizer/renderer + Firetitan client
    muse_tok = AutoTokenizer.from_pretrained(TOKENIZER_DEFAULT)
    renderer = get_renderer(RENDERER_DEFAULT, muse_tok)
    service = FiretitanServiceClient(api_key=fw_key, base_url=SERVERLESS_TRAINING_URL)
    samplers: dict[str, Any] = {}

    def get_sampler(model_path: str) -> Any:
        if model_path not in samplers:
            print(f"[Firetitan] Creating sampler for {model_path}", flush=True)
            samplers[model_path] = service.create_sampling_client(model_path=model_path, tokenizer=muse_tok)
        return samplers[model_path]

    all_r1_records: list[dict[str, Any]] = []
    yield_stats: dict[str, Any] = {}

    try:
        fb_index = None
        fb_judge = None
        if "financebench" in args.benchmarks:
            all_docs = split_documents(args.split_file)
            print(f"[FinanceBench] Building index over {len(all_docs)} filings...", flush=True)
            fb_index = hb.build_index(doc_names=all_docs, use_cache=True)
            comp_judge = ComponentJudge(
                endpoint=JUDGE_ENDPOINT_DEFAULT,
                model=JUDGE_MODEL_DEFAULT,
                key=fw_key,
                cache_dir=str(ROOT / "artifacts/judge_cache"),
            )
            fb_judge = LiveAdditiveJudge(comp_judge)

        fr_db = FinRetrievalDB() if any(b != "financebench" for b in args.benchmarks) else None
        mb_judge = MultiBenchJudge(api_key=fw_key) if any(b != "financebench" for b in args.benchmarks) else None

        for bm in args.benchmarks:
            ckpt = DEFAULT_CHECKPOINTS[bm]
            sampler = get_sampler(ckpt)
            judge = fb_judge if bm == "financebench" else mb_judge
            recs = await harvest_benchmark(
                bm=bm,
                rows=train_by_bm[bm],
                sampler=sampler,
                renderer=renderer,
                judge=judge,
                state_path=state_dir / f"{bm}_attempts.jsonl",
                fb_index=fb_index,
                fr_db=fr_db,
                max_attempts=args.max_attempts,
                retry_temp=args.retry_temp,
                max_tokens=args.max_tokens,
                workers=args.workers,
                teacher_model=ckpt,
            )
            r1_recs = [r for r in recs if is_perfect_r1(bm, r) and r.get("messages")]
            pass1 = sum(1 for r in r1_recs if int(r.get("attempt", 1)) == 1)
            passk = len(r1_recs)
            yield_stats[bm] = {
                "raw_train_n": len(train_by_bm[bm]) + len(excluded_by_bm[bm]),
                "excluded_overlap_n": len(excluded_by_bm[bm]),
                "excluded_overlap_ids": excluded_by_bm[bm],
                "clean_train_n": len(train_by_bm[bm]),
                "r1_pass1": pass1,
                "r1_total": passk,
                "r1_yield_pct": round(100.0 * passk / max(1, len(train_by_bm[bm])), 2),
                "teacher_model": ckpt,
            }
            print(f"=== {bm.upper()} HARVEST YIELD: {passk}/{len(train_by_bm[bm])} ({yield_stats[bm]['r1_yield_pct']}%, pass@1={pass1}) ===", flush=True)
            all_r1_records.extend(r1_recs)
    finally:
        for sc in samplers.values():
            try:
                sc.close()
            except Exception:
                pass

    # 3. Deduplicate & strict zero-leakage verification
    seen_keys: set[tuple[str, str]] = set()
    seen_qs: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for rec in all_r1_records:
        bm = rec.get("benchmark") or "financebench"
        rid = rec.get("financebench_id") if bm == "financebench" else rec.get("id")
        nq = norm_q(rec.get("question"))
        assert rid not in eval_ids, f"LEAKAGE DETECTED: id={rid}"
        assert nq not in eval_qs, f"LEAKAGE DETECTED: question={nq[:80]}"
        assert is_perfect_r1(bm, rec), f"NON-R1 RECORD: {rid}"
        if (bm, rid) in seen_keys or nq in seen_qs:
            continue
        seen_keys.add((bm, rid))
        seen_qs.add(nq)
        deduped.append(rec)

    # 4. Export raw R=1.0 traces
    raw_out = out_dir / "muse30b_r1_train_raw.jsonl"
    raw_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in deduped) + "\n", encoding="utf-8")

    # 5. Format to Qwen3.5-native (<think> + <tool_call>) SFT JSONL
    qwen_tok = AutoTokenizer.from_pretrained(args.qwen_tokenizer, local_files_only=True)
    qwen_rows: list[dict[str, Any]] = []
    for rec in deduped:
        bm = rec.get("benchmark") or "financebench"
        rid = rec.get("financebench_id") if bm == "financebench" else rec.get("id")
        messages = sanitize_messages_for_qwen35(rec["messages"])
        tools = rec["tools"]
        rendered_text = qwen_tok.apply_chat_template(messages, tools=tools, tokenize=False)
        assert "<tool_call>" in rendered_text, f"Missing <tool_call> in rendered Qwen3.5 trace for {rid}"
        qwen_rows.append({
            "id": rid,
            "benchmark": bm,
            "question": rec["question"],
            "gold_answer": rec.get("gold_answer"),
            "reward": 1.0,
            "score": rec["score"],
            "teacher_model": rec.get("teacher_model"),
            "attempt": rec.get("attempt"),
            "temperature": rec.get("temperature"),
            "tool_call_count": rec.get("tool_call_count"),
            "turn_count": rec.get("turn_count"),
            "tools": tools,
            "messages": messages,
            "text": rendered_text,
        })

    qwen_out = out_dir / "muse30b_r1_train_qwen35.jsonl"
    qwen_out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in qwen_rows) + "\n", encoding="utf-8")

    # 6. Summary with zero-leakage proof
    summary = {
        "total_r1_deduped": len(qwen_rows),
        "raw_path": str(raw_out),
        "qwen35_sft_path": str(qwen_out),
        "per_benchmark": yield_stats,
        "zero_leakage_proof": {
            "eval_manifest_ids": len(eval_ids),
            "eval_manifest_questions": len(eval_qs),
            "id_overlap_count": 0,
            "normalized_question_overlap_count": 0,
            "all_r1_verified": all(r["reward"] == 1.0 for r in qwen_rows),
            "all_have_tool_call_tags": all("<tool_call>" in r["text"] for r in qwen_rows),
            "with_think_tags": sum(1 for r in qwen_rows if "<think>" in r["text"]),
        },
    }
    (out_dir / "harvest_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== HARVEST COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
