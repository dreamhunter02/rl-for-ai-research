#!/usr/bin/env python3
"""
Cross-Domain Multi-Hop Quantitative IR Evaluator on FRAMES (N=100, 492 cached Wikipedia articles).

Evaluates 4 locked regimes (T=0.0):
  1. passive_rag:       Single-shot Dense RAG (bge-large-en-v1.5 top-25 -> bge-reranker-v2-m3 top-6).
  2. active_no_python:  Active BM25 + ReceiptLedger WITHOUT run_python (-PythonExec outside finance!).
  3. active_no_receipts: Active BM25 + run_python WITHOUT ReceiptLedger (-ReceiptLedger).
  4. active_v35:        Full IRHarness (zero-vector-DB BM25 + read_article + run_python + ReceiptLedger + finish).

Supports --no-step-a for Unmodified vs. Step A comparisons (e.g. Dory-1.0-4B).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_openai_4bench import SUBMIT_NUDGE, _normalize_packed_messages
from eval_ood_finance import FastBM25, run_python_sandbox
from financeharness_v3 import UniformResearchMemory
from muse_glimmer_runner import parse_provider_tool_calls, parse_tool_arguments


def _chat_sync(base_url, api_key, model, messages, tools=None, temperature=0.0, max_tokens=4096, timeout=600, tool_choice=None):
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_frames_tools(with_python: bool, with_receipts: bool) -> list[dict[str, Any]]:
    cit_desc = (
        "Exact Wikipedia article titles (e.g. ['James Buchanan', 'Harriet Lane']) from the Receipt Ledger supporting your answer."
        if with_receipts
        else "Wikipedia article titles supporting your answer."
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bm25_search",
                "description": "Search the 492-article Wikipedia corpus using BM25 lexical search.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_list": {"type": "array", "items": {"type": "string"}},
                        "top_k": {"type": "integer", "default": 6},
                    },
                    "required": ["query_list"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_article",
                "description": "Read a specific section/window of a Wikipedia article by title (with optional character offset).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "offset": {"type": "integer", "default": 0},
                        "length": {"type": "integer", "default": 4500},
                    },
                    "required": ["title"],
                },
            },
        },
    ]
    if with_python:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "run_python",
                    "description": "Execute Python code for exact numerical, date, or multi-step calculations.",
                    "parameters": {
                        "type": "object",
                        "properties": {"code": {"type": "string"}},
                        "required": ["code"],
                    },
                },
            }
        )
    tools.append(
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Submit the final verified answer with supporting Wikipedia article title citations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string"},
                        "citations": {"type": "array", "items": {"type": "string"}, "description": cit_desc},
                        "derivation": {"type": "string"},
                    },
                    "required": ["answer", "citations"],
                },
            },
        }
    )
    return tools


def _norm_title(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").strip().replace("_", " ")).lower()


def eval_frames_episode(
    row: dict[str, Any],
    mode: str,
    bm25: FastBM25,
    chunk_meta: list[dict[str, Any]],
    wiki: dict[str, str],
    wiki_norm_map: dict[str, str],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    cache_entry: dict[str, Any] | None,
    judge_fn,
    step_a: bool = True,
    max_calls: int = 15,
    request_timeout: int = 600,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    gold_titles_norm = {_norm_title(t) for t in row["gold_titles"]}

    if mode == "passive_rag":
        top6 = (cache_entry or {}).get("top6") or []
        retrieved_titles_norm = {_norm_title(c["title"]) for c in top6}
        ctx = "\n\n".join(f"[{c['title']}] {c['text']}" for c in top6)
        msgs = [
            {"role": "system", "content": "You are a precise multi-hop research assistant. Answer the question concisely using ONLY the provided Wikipedia excerpts."},
            {"role": "user", "content": f"Retrieved Wikipedia excerpts:\n{ctx}\n\nQuestion: {row['question']}\n\nConcise exact answer:"},
        ]
        term = "finish"
        err = ""
        ans = ""
        try:
            resp = _chat_sync(base_url, api_key, model, msgs, tools=None, temperature=temperature, max_tokens=max_tokens, timeout=request_timeout)
            choice = resp["choices"][0]
            if choice.get("finish_reason") == "length":
                term = "generation_token_limit"
            ans = (choice.get("message", {}).get("content") or "").strip()
        except Exception as exc:
            term = "error"
            err = f"{type(exc).__name__}: {exc}"
        submission = {"answer": ans, "citations": [], "derivation": ""}
        tool_calls_log = []
    else:
        with_python = mode != "active_no_python"
        with_receipts = mode != "active_no_receipts"
        tools = get_frames_tools(with_python, with_receipts)
        sys_prompt = (
            "You are a precise multi-hop research and calculation agent over a Wikipedia corpus. "
            "Use `bm25_search` and `read_article` to gather all required facts across multiple articles"
            + (", use `run_python` for ALL arithmetic, date, or unit calculations," if with_python else ",")
            + " and ALWAYS call `finish` with your exact concise answer "
            + ("and the exact Wikipedia article titles from the Receipt Ledger." if with_receipts else "and supporting Wikipedia article titles.")
        )
        initial = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Question: {row['question']}"},
        ]
        memory = UniformResearchMemory(row["question"]) if with_receipts else None
        turns: list[list[dict[str, Any]]] = []
        tool_calls_log: list[dict[str, Any]] = []
        retrieved_titles_norm: set[str] = set()
        submission = None
        term = "unknown"
        err = ""
        nudged = False

        def pack_msgs():
            if memory is not None:
                return _normalize_packed_messages(memory.pack(initial, turns, calls_used=len(tool_calls_log), max_calls=max_calls))
            flat = list(initial)
            for t in turns:
                flat.extend(t)
            return _normalize_packed_messages(flat)

        for _ in range(max_calls + 4):
            try:
                resp = _chat_sync(base_url, api_key, model, pack_msgs(), tools=tools, temperature=temperature, max_tokens=max_tokens, timeout=request_timeout)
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
                if step_a:
                    turns.append([
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": "Call `finish` right now with your exact verified answer and Wikipedia article title citations."},
                    ])
                    try:
                        resp_rec = _chat_sync(base_url, api_key, model, pack_msgs(), tools=[tools[-1]], temperature=temperature, max_tokens=max_tokens, timeout=request_timeout, tool_choice="required")
                        m_rec = resp_rec["choices"][0].get("message", {})
                        tc_rec = list(m_rec.get("tool_calls") or [])
                        if not tc_rec:
                            pt_rec = "\n".join(x for x in ((m_rec.get("reasoning_content") or ""), (m_rec.get("content") or "")) if x)
                            tc_rec = parse_provider_tool_calls(pt_rec, len(tool_calls_log))
                        for tc in tc_rec:
                            if tc.get("function", {}).get("name") == "finish":
                                ra = tc.get("function", {}).get("arguments", "{}")
                                a_rec = (parse_tool_arguments(ra)[0] if isinstance(ra, str) else (ra or {})) or {}
                                submission = {
                                    "answer": str(a_rec.get("answer", "")).strip(),
                                    "citations": a_rec.get("citations", []),
                                    "derivation": str(a_rec.get("derivation", "")).strip(),
                                }
                                tool_calls_log.append({"tool": "finish", "recovered": True})
                                term = "finish"
                                break
                    except Exception as exc_rec:
                        err = f"rec_{type(exc_rec).__name__}: {exc_rec}"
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
                    if memory is not None:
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
                    top_k = min(8, max(1, int(args.get("top_k", 6))))
                    hits_out, seen = [], set()
                    for q in qlist[:3]:
                        for idx, sc in bm25.search(str(q), top_k=top_k):
                            if idx in seen:
                                continue
                            seen.add(idx)
                            m = chunk_meta[idx]
                            retrieved_titles_norm.add(_norm_title(m["title"]))
                            tag = f"[receipt_id={m['title']}] " if with_receipts else ""
                            hits_out.append({"title": m["title"], "score": round(sc, 3), "snippet": tag + m["text"][:650]})
                    obs = json.dumps({"hits": hits_out[:top_k]}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "bm25_search", "n_hits": len(hits_out[:top_k])})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "bm25_search", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("bm25_search", args, obs)
                elif fn == "read_article":
                    req_t = str(args.get("title", "")).strip()
                    canon = wiki_norm_map.get(_norm_title(req_t))
                    if canon and canon in wiki:
                        off = max(0, int(args.get("offset", 0)))
                        ln = min(6000, max(500, int(args.get("length", 4500))))
                        txt = wiki[canon]
                        retrieved_titles_norm.add(_norm_title(canon))
                        tag = f"[receipt_id={canon}] " if with_receipts else ""
                        obs = json.dumps({"title": canon, "offset": off, "total_chars": len(txt), "text": tag + txt[off : off + ln]}, ensure_ascii=False)
                    else:
                        obs = json.dumps({"error": f"Article not found: {req_t}"})
                    tool_calls_log.append({"tool": "read_article", "title": req_t})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_article", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("read_article", args, obs)
                elif fn == "run_python" and with_python:
                    res = run_python_sandbox(str(args.get("code", "")))
                    obs = json.dumps(res, ensure_ascii=False)
                    tool_calls_log.append({"tool": "run_python", "ok": res["ok"]})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "run_python", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("run_python", args, obs)
                else:
                    obs = json.dumps({"error": f"Unknown tool: {fn}"})
                    tool_calls_log.append({"tool": fn, "error": "unknown"})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": obs})
                    if memory is not None:
                        memory.record_tool_result(fn, args, obs)
            turns.append(turn_msgs)
            if finished:
                break
            if len(tool_calls_log) >= max_calls and submission is None:
                turns.append([{"role": "user", "content": "Tool-call limit reached. Call `finish` right now with your exact verified answer and Wikipedia title citations."}])
                try:
                    resp_f = _chat_sync(base_url, api_key, model, pack_msgs(), tools=[tools[-1]], temperature=temperature, max_tokens=max_tokens, timeout=request_timeout, tool_choice="required" if step_a else "auto")
                    m_f = resp_f["choices"][0].get("message", {})
                    tc_f = list(m_f.get("tool_calls") or [])
                    if not tc_f:
                        pt_f = "\n".join(x for x in ((m_f.get("reasoning_content") or ""), (m_f.get("content") or "")) if x)
                        tc_f = parse_provider_tool_calls(pt_f, len(tool_calls_log))
                    for tc in tc_f:
                        if tc.get("function", {}).get("name") == "finish":
                            ra = tc.get("function", {}).get("arguments", "{}")
                            a_f = (parse_tool_arguments(ra)[0] if isinstance(ra, str) else (ra or {})) or {}
                            submission = {
                                "answer": str(a_f.get("answer", "")).strip(),
                                "citations": a_f.get("citations", []),
                                "derivation": str(a_f.get("derivation", "")).strip(),
                            }
                            tool_calls_log.append({"tool": "finish", "forced_limit": True})
                            term = "finish"
                            break
                except Exception:
                    pass
                if term != "finish":
                    term = "tool_call_limit"
                break

    recall_E = len(retrieved_titles_norm & gold_titles_norm) / len(gold_titles_norm) if gold_titles_norm else 0.0
    sub_ans = (submission or {}).get("answer", "") if submission else ""
    raw_cits = (submission or {}).get("citations") or [] if submission else []
    cited_norm = {_norm_title(str(c)) for c in raw_cits if str(c).strip()}
    # Match verified cited titles against retrieved gold titles
    verified_gold_cits = 0
    for gt in gold_titles_norm:
        if gt in retrieved_titles_norm and any(gt in c or c in gt for c in cited_norm if len(c) >= 3):
            verified_gold_cits += 1
    g_hit = 1 if verified_gold_cits >= 1 else 0
    if term == "finish" and sub_ans.strip():
        j = judge_fn(row["question"], row["gold_answer"], sub_ans)
        acc = 1 if j.get("correct") else 0
    else:
        j = {"correct": False, "reason": term}
        acc = 0
    g_acc = 1 if (acc == 1 and g_hit == 1) else 0
    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "id": row["id"],
        "is_quant": row.get("is_quant", False),
        "gold_answer": row["gold_answer"],
        "gold_titles": row["gold_titles"],
        "submission": submission,
        "termination_reason": term,
        "error": err,
        "tool_call_count": len(tool_calls_log),
        "wall_s": wall_s,
        "recall_E": round(recall_E, 4),
        "g_hit": g_hit,
        "acc": acc,
        "g_acc": g_acc,
        "judge": j,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/frames/frames_N100.jsonl"))
    ap.add_argument("--wiki", default=str(ROOT / "data/frames/wiki_corpus.json"))
    ap.add_argument("--cache", default=str(ROOT / "data/frames/frames_top6_cache.json"))
    ap.add_argument("--mode", choices=["passive_rag", "active_v35", "active_no_python", "active_no_receipts"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--judge-url", default="http://127.0.0.1:8001/v1")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--request-timeout", type=int, default=600)
    ap.add_argument("--no-step-a", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    wiki = json.loads(Path(args.wiki).read_text(encoding="utf-8"))
    wiki_norm_map = {_norm_title(k): k for k in wiki}
    cache = json.loads(Path(args.cache).read_text(encoding="utf-8")) if args.mode == "passive_rag" else {}

    # Build BM25 index over deduplicated Wikipedia chunks
    seen, chunk_meta, chunk_docs = set(), [], []
    for title, txt in sorted(wiki.items()):
        sig = txt[:200]
        if sig in seen:
            continue
        seen.add(sig)
        t = txt[:15000].strip()
        start = 0
        while start < len(t):
            end = min(len(t), start + 1400)
            ch = t[start:end]
            chunk_meta.append({"title": title, "text": ch})
            chunk_docs.append(f"{title} {ch}")
            if end == len(t):
                break
            start = end - 200
    bm25 = FastBM25(chunk_docs) if args.mode != "passive_rag" else None
    print(f"[FRAMES] Indexed {len(chunk_docs)} Wikipedia chunks across {len(seen)} unique articles.", flush=True)

    def judge_fn(question: str, gold: str, pred: str) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": "You are a strict multi-hop factual/numerical QA grader. Return ONLY JSON: {\"correct\": true/false, \"reason\": \"short explanation\"}. Mark correct=true only if the candidate gives the same entity, date, or numerical value (within 1.5% rounding tolerance for decimals) as the gold answer."},
            {"role": "user", "content": f"Question: {question}\nGold answer: {gold}\nCandidate answer: {pred}\n\nJSON verdict:"},
        ]
        try:
            resp = _chat_sync(args.judge_url, "EMPTY", args.judge_model, msgs, tools=None, temperature=0.0, max_tokens=256, timeout=180)
            txt = (resp["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\{[^{}]*\}", txt, re.DOTALL)
            if m:
                d = json.loads(m.group(0))
                return {"correct": bool(d.get("correct", False)), "reason": str(d.get("reason", ""))[:200]}
            return {"correct": "\"correct\": true" in txt.lower(), "reason": txt[:200]}
        except Exception as exc:
            return {"correct": False, "reason": f"judge_err: {exc}"}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    res_path.write_text("", encoding="utf-8")

    sem = asyncio.Semaphore(args.workers)
    results: list[dict[str, Any]] = []
    done = 0

    async def run_one(r: dict[str, Any]):
        nonlocal done
        async with sem:
            rec = await asyncio.to_thread(
                eval_frames_episode, r, args.mode, bm25, chunk_meta, wiki, wiki_norm_map,
                args.base_url, args.api_key, args.model, args.temperature, args.max_tokens,
                cache.get(r["id"]), judge_fn, not args.no_step_a, 15, args.request_timeout,
            )
            results.append(rec)
            done += 1
            with res_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[FRAMES {done:3d}/{len(rows)}] {r['id']} | term={rec['termination_reason']} calls={rec['tool_call_count']} E={rec['recall_E']:.2f} A={rec['acc']} G-Acc={rec['g_acc']} | {rec['wall_s']}s", flush=True)

    await asyncio.gather(*(run_one(r) for r in rows))
    n = len(results)
    q_rows = [r for r in results if r["is_quant"]]
    summary = {
        "benchmark": "frames",
        "mode": args.mode,
        "step_a": not args.no_step_a,
        "model": args.model,
        "n": n,
        "acc": round(sum(r["acc"] for r in results) / n, 4),
        "quant_acc": round(sum(r["acc"] for r in q_rows) / max(1, len(q_rows)), 4),
        "g_acc": round(sum(r["g_acc"] for r in results) / n, 4),
        "g_hit": round(sum(r["g_hit"] for r in results) / n, 4),
        "recall_E": round(sum(r["recall_E"] for r in results) / n, 4),
        "finish_rate": round(sum(1 for r in results if r["termination_reason"] == "finish") / n, 4),
        "mean_tool_calls": round(sum(r["tool_call_count"] for r in results) / n, 2),
        "mean_wall_s": round(sum(r["wall_s"] for r in results) / n, 2),
        "terminations": dict(Counter(r["termination_reason"] for r in results)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== FRAMES SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
