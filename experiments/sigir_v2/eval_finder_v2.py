#!/usr/bin/env python3
"""
Finance Domain (FinDER N=100 over 5,832 SEC filing passages) Complete Fair Retrieval Matrix.

Closes Claude's Claim 2 & Strawman critiques on the Finance domain by running the EXACT same
unified protocol across 4 modes on Qwen3.5-4B (using BAAI/bge-large-en-v1.5 via Modal):
  1. passive_rag_cite: Fair citation-prompted Passive Dense RAG + Reranker (top-8, max_tokens=8192)
  2. active_v35:       IRHarness Active BM25 + FIXED ReceiptLedger + run_python
  3. active_dense:     Active Dense-Tool (bge-large-en-v1.5) + FIXED ReceiptLedger + run_python
  4. active_hybrid:    Active Hybrid (BM25 + Dense RRF k=60) + FIXED ReceiptLedger + run_python
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ir_common_v2 import (
    SUBMIT_NUDGE,
    DenseSearcher,
    FastBM25,
    HybridRRFSearcher,
    UniformResearchMemory,
    chat_sync,
    make_http_embed_fn,
    normalize_packed_messages,
    parse_provider_tool_calls,
    parse_tool_arguments,
    run_python_sandbox,
)

PID_RE = re.compile(r"\bfinder_p_\d+\b", re.IGNORECASE)


def make_llm_judge(judge_url: str, judge_model: str, judge_key: str):
    sys_p = (
        "You are a strict, accurate financial QA equivalence judge. "
        "Determine whether the candidate answer is factually equivalent to the gold answer for the financial question "
        "(allowing minor formatting, rounding within 1.5%, or equivalent phrasing, but rejecting wrong figures, wrong entities, "
        "or unsupported guesses). "
        'Reply ONLY with strict JSON: {"correct": true or false, "reason": "brief"}.'
    )

    def _judge(question: str, gold: str, cand: str) -> dict[str, Any]:
        if not cand or not cand.strip():
            return {"correct": False, "reason": "empty"}
        usr = f"Question: {question}\nGold answer: {gold}\nCandidate answer: {cand[:1500]}"
        try:
            resp = chat_sync(
                judge_url, judge_key, judge_model,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr}],
                temperature=0.0, max_tokens=256, timeout=120,
            )
            txt = (resp["choices"][0].get("message", {}).get("content") or "").strip()
            m = re.search(r"\{.*\}", txt, re.DOTALL)
            if m:
                obj = json.loads(m.group(0))
                return {"correct": bool(obj.get("correct", False)), "reason": str(obj.get("reason", ""))[:180]}
            return {"correct": '"correct": true' in txt.lower(), "reason": txt[:180]}
        except Exception as exc:
            return {"correct": False, "reason": f"judge_err:{type(exc).__name__}:{str(exc)[:100]}"}

    return _judge


def get_finder_tools() -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": "bm25_search",
                "description": "Search the 5,832-passage SEC filing corpus using 1-3 targeted queries (company name/ticker, metric, year). Returns matching passage_ids and previews.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_list": {"type": "array", "items": {"type": "string"}},
                        "top_k": {"type": "integer", "default": 8},
                    },
                    "required": ["query_list"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_passages",
                "description": "Read full text of up to 4 specific passage_ids (e.g. ['finder_p_01234']).",
                "parameters": {
                    "type": "object",
                    "properties": {"passage_ids": {"type": "array", "items": {"type": "string"}}},
                    "required": ["passage_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Execute Python code for exact financial arithmetic, deltas, ratios, and percentages.",
                "parameters": {
                    "type": "object",
                    "properties": {"code": {"type": "string"}},
                    "required": ["code"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Submit the final verified answer citing exact passage_ids from the Receipt Ledger.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "citations": {"type": "array", "items": {"type": "string"}},
                        "derivation": {"type": "string"},
                    },
                    "required": ["answer", "citations"],
                },
            },
        },
    ]


def eval_finder_episode(
    *,
    row: dict[str, Any],
    mode: str,
    corpus_texts: list[str],
    corpus_pids: list[str],
    pid_to_idx: dict[str, int],
    searcher: Any,
    cache_entry: dict[str, Any] | None,
    base_url: str,
    api_key: str,
    model: str,
    judge_fn,
    max_tokens: int,
    request_timeout: int,
    max_calls: int = 12,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    llm_s = 0.0
    search_s = 0.0
    gold_pids = {p.lower() for p in row.get("gold_passage_ids") or []}

    if mode == "passive_rag_cite":
        # Cached top-8 passages from finder_top8.json: {"passage_ids": [...], "passages": [...]}
        c_pids = (cache_entry or {}).get("passage_ids") or []
        c_texts = (cache_entry or {}).get("passages") or []
        retrieved_pids = {str(pid).lower() for pid in c_pids if pid}
        ctx = "\n\n".join(f"[{pid}] {str(txt)[:2200]}" for pid, txt in zip(c_pids, c_texts))
        sys_p = (
            "You are a precise financial research analyst. Answer the question concisely using ONLY the provided SEC filing passages. "
            'Return strict JSON: {"answer": "your exact answer with units", "citations": ["finder_p_01234"]} citing the exact [finder_p_#####] passage IDs that support your answer.'
        )
        usr_p = f"Retrieved SEC filing passages:\n{ctx}\n\nQuestion: {row['question']}\n\nRespond with JSON containing `answer` and `citations`:"
        term = "finish"
        err = ""
        ans = ""
        cites: list[str] = []
        try:
            tl0 = time.perf_counter()
            resp = chat_sync(
                base_url, api_key, model,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                tools=None, temperature=0.0, max_tokens=max_tokens, timeout=request_timeout,
            )
            llm_s += time.perf_counter() - tl0
            choice = resp["choices"][0]
            if choice.get("finish_reason") == "length":
                term = "generation_token_limit"
            raw_txt = (choice.get("message", {}).get("content") or "").strip()
            ans = raw_txt
            m = re.search(r"\{.*\}", raw_txt, re.DOTALL)
            if m:
                try:
                    obj = json.loads(m.group(0))
                    if isinstance(obj, dict) and "answer" in obj:
                        ans = str(obj.get("answer", "")).strip()
                        rc = obj.get("citations") or []
                        if isinstance(rc, list):
                            cites.extend(str(x).lower() for x in rc)
                except Exception:
                    pass
            cites.extend(x.lower() for x in PID_RE.findall(raw_txt))
            cites = sorted({c for c in cites if c in retrieved_pids})
        except Exception as exc:
            term = "error"
            err = f"{type(exc).__name__}: {exc}"
        submission = {"answer": ans, "citations": cites, "derivation": ""}
        tool_calls_log: list[dict[str, Any]] = []
        receipt_count = 0
        compaction_triggered = False
    else:
        tools = get_finder_tools()
        sys_p = (
            "You are a senior financial research analyst answering a question over a multi-company SEC filing corpus. "
            "Use `bm25_search` and `read_passages` to locate and verify exact SEC filing passages, use `run_python` for all arithmetic, "
            "and ALWAYS call `finish` with your exact answer and exact `passage_id` citations (e.g. 'finder_p_01234') from the Receipt Ledger."
        )
        initial = [{"role": "system", "content": sys_p}, {"role": "user", "content": f"Question: {row['question']}"}]
        memory = UniformResearchMemory(row["question"])
        turns: list[list[dict[str, Any]]] = []
        tool_calls_log = []
        retrieved_pids = set()
        submission = None
        term = "unknown"
        err = ""
        nudged = False

        def pack_msgs():
            return normalize_packed_messages(memory.pack(initial, turns, calls_used=len(tool_calls_log), max_calls=max_calls))

        for _ in range(max_calls + 4):
            try:
                tl0 = time.perf_counter()
                resp = chat_sync(
                    base_url, api_key, model, pack_msgs(),
                    tools=tools, temperature=0.0, max_tokens=max_tokens, timeout=request_timeout,
                )
                llm_s += time.perf_counter() - tl0
            except Exception as exc:
                term = "error"
                err = f"{type(exc).__name__}: {exc}"
                break

            choice = resp["choices"][0]
            msg = choice.get("message", {})
            finish_reason = choice.get("finish_reason", "")
            content = (msg.get("content") or "").strip()
            reasoning = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
            tcalls = list(msg.get("tool_calls") or [])
            if not tcalls:
                pt = "\n".join(x for x in (reasoning, content) if x)
                tcalls = parse_provider_tool_calls(pt, len(tool_calls_log))

            if not tcalls:
                if finish_reason == "length":
                    term = "generation_token_limit"
                    break
                if not nudged and len(tool_calls_log) < max_calls:
                    nudged = True
                    turns.append([{"role": "assistant", "content": content}, {"role": "user", "content": SUBMIT_NUDGE}])
                    continue
                turns.append([
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "Call `finish` right now with your verified answer and exact passage_id citations."},
                ])
                try:
                    tl0 = time.perf_counter()
                    resp_r = chat_sync(
                        base_url, api_key, model, pack_msgs(),
                        tools=[tools[-1]], temperature=0.0, max_tokens=max_tokens,
                        timeout=request_timeout, tool_choice="required",
                    )
                    llm_s += time.perf_counter() - tl0
                    m_r = resp_r["choices"][0].get("message", {})
                    tc_r = list(m_r.get("tool_calls") or [])
                    for tc in tc_r:
                        if tc.get("function", {}).get("name") == "finish":
                            af = (parse_tool_arguments(tc["function"].get("arguments", "{}"))[0]) or {}
                            submission = {
                                "answer": str(af.get("answer", "")).strip(),
                                "citations": af.get("citations", []),
                                "derivation": str(af.get("derivation", "")).strip(),
                            }
                            tool_calls_log.append({"tool": "finish", "recovered": True})
                            term = "finish"
                            break
                except Exception as exc_r:
                    err = f"rec_{type(exc_r).__name__}: {exc_r}"
                if term != "finish":
                    term = "assistant_without_finish"
                    submission = {"answer": content, "citations": [], "derivation": ""}
                break

            turn_msgs: list[dict[str, Any]] = [{"role": "assistant", "content": content, "tool_calls": tcalls}]
            finished = False
            for tc in tcalls:
                fn = tc.get("function", {}).get("name", "")
                raw_args = tc.get("function", {}).get("arguments", "{}")
                args = (parse_tool_arguments(raw_args)[0] if isinstance(raw_args, str) else (raw_args or {})) or {}
                tc_id = tc.get("id", f"call_{len(tool_calls_log)}")

                if fn == "finish":
                    submission = {
                        "answer": str(args.get("answer", "")).strip(),
                        "citations": args.get("citations", []),
                        "derivation": str(args.get("derivation", "")).strip(),
                    }
                    obs = json.dumps({"accepted": True})
                    tool_calls_log.append({"tool": "finish"})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "finish", "content": obs})
                    memory.record_tool_result("finish", args, obs)
                    term = "finish"
                    finished = True
                    break

                if len(tool_calls_log) >= max_calls:
                    term = "tool_call_limit"
                    finished = True
                    break

                if fn == "bm25_search":
                    qlist = args.get("query_list") or []
                    if isinstance(qlist, str):
                        qlist = [qlist]
                    top_k = min(10, max(1, int(args.get("top_k", 8))))
                    hits_out, seen = [], set()
                    ts0 = time.perf_counter()
                    for q in qlist[:3]:
                        for idx, sc in searcher.search(str(q), top_k=top_k):
                            if idx in seen:
                                continue
                            seen.add(idx)
                            pid = corpus_pids[idx]
                            retrieved_pids.add(pid.lower())
                            hits_out.append({"passage_id": pid, "score": round(sc, 3), "snippet": f"[receipt_id={pid}] " + corpus_texts[idx][:700]})
                    search_s += time.perf_counter() - ts0
                    obs = json.dumps({"hits": hits_out[:top_k]}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "bm25_search", "n_hits": len(hits_out[:top_k])})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "bm25_search", "content": obs})
                    memory.record_tool_result("bm25_search", args, obs)

                elif fn == "read_passages":
                    pids = args.get("passage_ids") or []
                    if isinstance(pids, str):
                        pids = [pids]
                    out_p = []
                    for pid in pids[:4]:
                        idx = pid_to_idx.get(str(pid))
                        if idx is not None:
                            retrieved_pids.add(str(pid).lower())
                            out_p.append({"passage_id": str(pid), "text": corpus_texts[idx]})
                    obs = json.dumps({"passages": out_p}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "read_passages", "n": len(out_p)})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_passages", "content": obs})
                    memory.record_tool_result("read_passages", args, obs, meta={"source_id": [x["passage_id"] for x in out_p]})

                elif fn == "run_python":
                    res = run_python_sandbox(str(args.get("code", "")))
                    obs = json.dumps(res, ensure_ascii=False)
                    tool_calls_log.append({"tool": "run_python", "ok": res.get("ok")})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "run_python", "content": obs})
                    memory.record_tool_result("run_python", args, obs)
                else:
                    obs = json.dumps({"error": f"Unknown tool: {fn}"})
                    tool_calls_log.append({"tool": fn, "error": "unknown"})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": obs})
                    memory.record_tool_result(fn, args, obs)

            turns.append(turn_msgs)
            if finished:
                break

            if len(tool_calls_log) >= max_calls and submission is None:
                turns.append([{"role": "user", "content": "Tool-call limit reached. Call `finish` right now with your best verified answer and passage_id citations."}])
                try:
                    tl0 = time.perf_counter()
                    resp_f = chat_sync(
                        base_url, api_key, model, pack_msgs(),
                        tools=[tools[-1]], temperature=0.0, max_tokens=max_tokens,
                        timeout=request_timeout, tool_choice="required",
                    )
                    llm_s += time.perf_counter() - tl0
                    m_f = resp_f["choices"][0].get("message", {})
                    for tc in list(m_f.get("tool_calls") or []):
                        if tc.get("function", {}).get("name") == "finish":
                            af = (parse_tool_arguments(tc["function"].get("arguments", "{}"))[0]) or {}
                            submission = {
                                "answer": str(af.get("answer", "")).strip(),
                                "citations": af.get("citations", []),
                                "derivation": str(af.get("derivation", "")).strip(),
                            }
                            tool_calls_log.append({"tool": "finish", "forced_at_limit": True})
                            term = "finish"
                            break
                except Exception as exc_f:
                    err = f"limit_{type(exc_f).__name__}: {exc_f}"
                if term != "finish":
                    term = "tool_call_limit"
                break

        receipt_count = len(memory.receipts)
        compaction_triggered = memory.compaction_triggered

    pred_answer = (submission or {}).get("answer", "")
    raw_cites = (submission or {}).get("citations") or []
    if isinstance(raw_cites, str):
        raw_cites = [raw_cites]
    cited_pids = {x.lower() for c in raw_cites for x in PID_RE.findall(str(c))}
    if not cited_pids and submission:
        cited_pids = {x.lower() for x in PID_RE.findall(str(submission.get("derivation", "")) + " " + pred_answer)}

    E_recall = round(len(retrieved_pids & gold_pids) / max(1, len(gold_pids)), 4)
    E_hit = int(len(retrieved_pids & gold_pids) > 0)
    G_hit = int(len(cited_pids & gold_pids) > 0)
    F_ok = int(term == "finish" and bool(pred_answer))
    jres = judge_fn(row["question"], row["gold_answer"], pred_answer) if F_ok else {"correct": False, "reason": f"term={term}"}
    A_ok = int(F_ok and jres["correct"])
    G_acc = int(A_ok == 1 and G_hit == 1)
    wall_s = round(time.perf_counter() - t0, 2)

    return {
        "id": row["id"],
        "domain": "finder_finance",
        "mode": mode,
        "question": row["question"],
        "gold_answer": row["gold_answer"],
        "gold_ids": sorted(gold_pids),
        "pred_answer": pred_answer,
        "cited_ids": sorted(cited_pids),
        "termination_reason": term,
        "error": err,
        "F": F_ok,
        "E_hit": E_hit,
        "E_recall": E_recall,
        "A": A_ok,
        "G_hit": G_hit,
        "G_acc": G_acc,
        "judge_reason": jres.get("reason", ""),
        "tool_calls": len(tool_calls_log),
        "receipt_count": receipt_count,
        "compaction_triggered": compaction_triggered,
        "wall_s": wall_s,
        "search_s": round(search_s, 3),
        "llm_s": round(llm_s, 2),
    }


async def main_async(args: argparse.Namespace) -> None:
    rows = [json.loads(l) for l in Path(args.manifest).read_text(encoding="utf-8").splitlines() if l.strip()]
    corpus_rows = [json.loads(l) for l in Path(args.corpus).read_text(encoding="utf-8").splitlines() if l.strip()]
    corpus_texts = [r["text"] for r in corpus_rows]
    corpus_pids = [r["passage_id"] for r in corpus_rows]
    pid_to_idx = {pid: i for i, pid in enumerate(corpus_pids)}

    cache = json.loads(Path(args.cache).read_text(encoding="utf-8")) if args.cache and Path(args.cache).exists() else {}
    embed_fn = make_http_embed_fn(args.embed_url) if args.embed_url else None
    judge_fn = make_llm_judge(args.judge_url, args.judge_model, args.judge_key)

    bm25 = FastBM25(corpus_texts) if args.mode in ("active_v35", "active_hybrid") else None
    dense = None
    if args.mode in ("active_dense", "active_hybrid"):
        emb_path = Path(args.emb_cache)
        if emb_path.exists():
            vecs = np.load(emb_path)
        else:
            print(f"[finder] Embedding {len(corpus_texts)} SEC passages via {args.embed_url}...", flush=True)
            vecs = np.asarray(embed_fn(corpus_texts), dtype=np.float32)
            np.save(emb_path, vecs)
        dense = DenseSearcher(corpus_texts, embed_fn, precomputed_vecs=vecs)

    if args.mode == "active_hybrid":
        searcher = HybridRRFSearcher(bm25, dense, rrf_k=60, pool_k=30)
    elif args.mode == "active_dense":
        searcher = dense
    else:
        searcher = bm25

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    done_map: dict[str, dict[str, Any]] = {}
    if res_path.exists() and not args.overwrite:
        for l in res_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done_map[r["id"]] = r

    sem = asyncio.Semaphore(args.workers)
    lock = asyncio.Lock()

    async def _one(row: dict[str, Any]) -> None:
        rid = row["id"]
        if rid in done_map:
            return
        async with sem:
            rec = await asyncio.to_thread(
                eval_finder_episode,
                row=row, mode=args.mode, corpus_texts=corpus_texts, corpus_pids=corpus_pids,
                pid_to_idx=pid_to_idx, searcher=searcher, cache_entry=cache.get(rid),
                base_url=args.base_url, api_key=args.api_key, model=args.model,
                judge_fn=judge_fn, max_tokens=args.max_tokens, request_timeout=args.request_timeout,
            )
            async with lock:
                done_map[rid] = rec
                with res_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if len(done_map) % 10 == 0 or len(done_map) == len(rows):
                    acc = sum(x["A"] for x in done_map.values()) / len(done_map)
                    gacc = sum(x["G_acc"] for x in done_map.values()) / len(done_map)
                    e_hit = sum(x["E_hit"] for x in done_map.values()) / len(done_map)
                    print(f"[finder/{args.mode}] {len(done_map)}/{len(rows)} | E={e_hit:.3f} Acc={acc:.3f} G-Acc={gacc:.3f}", flush=True)

    await asyncio.gather(*[_one(r) for r in rows])
    ordered = [done_map[r["id"]] for r in rows if r["id"] in done_map]
    res_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
    n = max(1, len(ordered))
    f_rows = [r for r in ordered if r["F"] == 1]
    summary = {
        "domain": "finder_finance",
        "mode": args.mode,
        "model": args.model,
        "judge_model": args.judge_model,
        "n": len(ordered),
        "accuracy": round(sum(r["A"] for r in ordered) / n, 4),
        "grounded_accuracy": round(sum(r["G_acc"] for r in ordered) / n, 4),
        "finish_rate": round(len(f_rows) / n, 4),
        "E_hit_rate": round(sum(r["E_hit"] for r in ordered) / n, 4),
        "mean_E_recall": round(sum(r["E_recall"] for r in ordered) / n, 4),
        "G_hit_rate": round(sum(r["G_hit"] for r in ordered) / n, 4),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in ordered) / n, 2),
        "mean_receipts": round(sum(r["receipt_count"] for r in ordered) / n, 2),
        "mean_wall_s": round(sum(r["wall_s"] for r in ordered) / n, 2),
        "mean_search_s": round(sum(r["search_s"] for r in ordered) / n, 3),
        "mean_llm_s": round(sum(r["llm_s"] for r in ordered) / n, 2),
        "terminations": dict(Counter(r["termination_reason"] for r in ordered)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== DONE finder/{args.mode} ===\n" + json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--emb-cache", required=True)
    ap.add_argument("--mode", required=True, choices=["passive_rag_cite", "active_v35", "active_dense", "active_hybrid"])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--embed-url", default="")
    ap.add_argument("--judge-url", required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--judge-key", default="EMPTY")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--request-timeout", type=int, default=600)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
