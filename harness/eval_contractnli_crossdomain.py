#!/usr/bin/env python3
"""
Cross-Domain Legal IR Evaluator on ContractNLI (N=100, 67 full commercial contracts).

Evaluates 4 locked regimes (T=0.0):
  1. passive_rag:       Single-shot Dense RAG (bge-large-en-v1.5 top-20 -> bge-reranker-v2-m3 top-6).
  2. active_dense:      Multi-turn active harness using dense_search (bge-large-en-v1.5).
  3. active_no_receipts: Active BM25 harness with ReceiptLedger disabled (-ReceiptLedger).
  4. active_v35:        Full IRHarness (zero-vector-DB BM25 + read_clauses + run_python + ReceiptLedger + finish).

Supports --no-step-a to compare Unmodified vs. Step A forced-finish recovery (e.g. Dory-1.0-4B).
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

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_openai_4bench import SUBMIT_NUDGE, _normalize_packed_messages
from eval_ood_finance import FastBM25, run_python_sandbox
from financeharness_v3 import UniformResearchMemory
from muse_glimmer_runner import parse_provider_tool_calls, parse_tool_arguments

CID_RE = re.compile(r"\bc\d+\b", re.IGNORECASE)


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


class LocalOrHttpDenseSearcher:
    def __init__(self, docs: list[str], embed_fn):
        self.embed_fn = embed_fn
        self.vecs = np.asarray(self.embed_fn(docs), dtype=np.float32)

    def search(self, query: str, top_k: int = 6) -> list[tuple[int, float]]:
        qv = np.asarray(self.embed_fn([query])[0], dtype=np.float32)
        sims = self.vecs @ qv
        order = np.argsort(-sims)[: min(top_k, len(sims))]
        return [(int(i), float(sims[i])) for i in order]


def get_cnli_tools(with_receipts: bool) -> list[dict[str, Any]]:
    cit_desc = (
        "Exact clause receipt IDs (e.g. ['c14', 'c15']) from the Receipt Ledger supporting your Entailment/Contradiction verdict."
        if with_receipts
        else "Clause IDs (e.g. ['c14', 'c15']) supporting your verdict."
    )
    return [
        {
            "type": "function",
            "function": {
                "name": "bm25_search",
                "description": "Search clauses of this legal contract.",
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
                "name": "read_clauses",
                "description": "Read full text of specific clause IDs (e.g. ['c10', 'c11', 'c12']).",
                "parameters": {
                    "type": "object",
                    "properties": {"clause_ids": {"type": "array", "items": {"type": "string"}}},
                    "required": ["clause_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Submit the final legal NLI verdict ('Entailment' or 'Contradiction') with supporting clause IDs.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string", "description": "Strictly 'Entailment' or 'Contradiction'."},
                        "citations": {"type": "array", "items": {"type": "string"}, "description": cit_desc},
                        "derivation": {"type": "string"},
                    },
                    "required": ["answer", "citations"],
                },
            },
        },
    ]


def grade_cnli_answer(gold: str, pred: str) -> int:
    p = (pred or "").strip().lower()
    g = gold.strip().lower()
    has_ent = "entail" in p
    has_con = "contradict" in p
    if g == "entailment":
        return 1 if (has_ent and not has_con) or p.startswith("entail") or p.startswith("yes") else 0
    return 1 if (has_con and not has_ent) or p.startswith("contradict") or p.startswith("no") else 0


def eval_cnli_episode(
    row: dict[str, Any],
    mode: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    cache_entry: dict[str, Any] | None,
    embed_fn,
    step_a: bool = True,
    max_calls: int = 12,
    request_timeout: int = 600,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    clauses = row["clauses"]
    cid_to_c = {c["cid"]: c for c in clauses}
    gold_cids = set(row["gold_cids"])

    if mode == "passive_rag":
        top6 = (cache_entry or {}).get("top6") or []
        retrieved_cids = {c["cid"] for c in top6}
        ctx = "\n\n".join(f"[{c['cid']}] {c['text']}" for c in top6)
        msgs = [
            {"role": "system", "content": "You are a precise legal contract analyst. Decide strictly whether the retrieved contract clauses entail or contradict the hypothesis. Reply with strictly 'Entailment' or 'Contradiction'."},
            {"role": "user", "content": f"Contract excerpts:\n{ctx}\n\nHypothesis: {row['hypothesis']}\n\nVerdict (Entailment or Contradiction):"},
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
        with_receipts = mode in ("active_v35", "active_dense")
        if mode == "active_dense":
            searcher = LocalOrHttpDenseSearcher([c["text"] for c in clauses], embed_fn)
        else:
            searcher = FastBM25([c["text"] for c in clauses])
        tools = get_cnli_tools(with_receipts)
        sys_prompt = (
            "You are a precise legal contract retrieval agent. Search and inspect exact contract clauses using `bm25_search` and `read_clauses`, "
            "determine whether the contract entails or contradicts the hypothesis, and ALWAYS call `finish` with answer strictly 'Entailment' or 'Contradiction' "
            + ("and the exact receipt clause IDs (e.g. 'c14') from the Receipt Ledger." if with_receipts else "and supporting clause IDs.")
        )
        initial = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Contract: {row['file_name']} ({len(clauses)} clauses: c0..c{len(clauses)-1})\n\nHypothesis: {row['hypothesis']}\n\nDetermine strictly 'Entailment' or 'Contradiction' and cite the exact supporting clause IDs."},
        ]
        memory = UniformResearchMemory(row["hypothesis"]) if with_receipts else None
        turns: list[list[dict[str, Any]]] = []
        tool_calls_log: list[dict[str, Any]] = []
        retrieved_cids: set[str] = set()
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
                        {"role": "user", "content": "Call `finish` right now with answer strictly 'Entailment' or 'Contradiction' and exact supporting clause IDs."},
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
                        for idx, sc in searcher.search(str(q), top_k=top_k):
                            if idx in seen:
                                continue
                            seen.add(idx)
                            c = clauses[idx]
                            retrieved_cids.add(c["cid"])
                            tag = f"[receipt_id={c['cid']}] " if with_receipts else ""
                            hits_out.append({"clause_id": c["cid"], "score": round(sc, 3), "text": tag + c["text"][:600]})
                    obs = json.dumps({"hits": hits_out[:top_k]}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "bm25_search", "n_hits": len(hits_out[:top_k])})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "bm25_search", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("bm25_search", args, obs)
                elif fn == "read_clauses":
                    cids = args.get("clause_ids") or []
                    out_c = []
                    for cid in cids[:6]:
                        c = cid_to_c.get(str(cid).strip().lower())
                        if c:
                            retrieved_cids.add(c["cid"])
                            tag = f"[receipt_id={c['cid']}] " if with_receipts else ""
                            out_c.append({"clause_id": c["cid"], "text": tag + c["text"]})
                    obs = json.dumps({"clauses": out_c}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "read_clauses", "cids": [x["clause_id"] for x in out_c]})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_clauses", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("read_clauses", args, obs)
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
                turns.append([{"role": "user", "content": "Tool-call limit reached. Call `finish` right now with 'Entailment' or 'Contradiction' and clause citations."}])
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

    recall_E = len(retrieved_cids & gold_cids) / len(gold_cids) if gold_cids else 0.0
    sub_ans = (submission or {}).get("answer", "") if submission else ""
    raw_cits = (submission or {}).get("citations") or [] if submission else []
    cited_cids = set()
    for c in raw_cits:
        for m in CID_RE.findall(str(c)):
            cited_cids.add(m.lower())
    verified_cits = cited_cids & retrieved_cids
    g_hit = 1 if (verified_cits & gold_cids) else 0
    acc = grade_cnli_answer(row["gold_answer"], sub_ans) if (term == "finish" and sub_ans.strip()) else 0
    g_acc = 1 if (acc == 1 and g_hit == 1) else 0
    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "id": row["id"],
        "doc_id": row["doc_id"],
        "gold_answer": row["gold_answer"],
        "gold_cids": sorted(gold_cids),
        "retrieved_cids": sorted(retrieved_cids),
        "cited_cids": sorted(cited_cids),
        "submission": submission,
        "termination_reason": term,
        "error": err,
        "tool_call_count": len(tool_calls_log),
        "wall_s": wall_s,
        "recall_E": round(recall_E, 4),
        "g_hit": g_hit,
        "acc": acc,
        "g_acc": g_acc,
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/contractnli/contractnli_N100.jsonl"))
    ap.add_argument("--cache", default=str(ROOT / "data/contractnli/cnli_top6_cache.json"))
    ap.add_argument("--mode", choices=["passive_rag", "active_v35", "active_no_receipts", "active_dense"], required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--embed-url", default="http://127.0.0.1:8002/embed")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--request-timeout", type=int, default=600)
    ap.add_argument("--no-step-a", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()

    rows = [json.loads(l) for l in Path(args.manifest).open(encoding="utf-8") if l.strip()]
    cache = json.loads(Path(args.cache).read_text(encoding="utf-8")) if args.mode == "passive_rag" else {}

    def embed_fn(texts: list[str]) -> list[list[float]]:
        req = urllib.request.Request(
            args.embed_url,
            data=json.dumps({"texts": texts}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))["embeddings"]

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
                eval_cnli_episode, r, args.mode, args.base_url, args.api_key, args.model,
                args.temperature, args.max_tokens, cache.get(r["id"]), embed_fn,
                not args.no_step_a, 12, args.request_timeout,
            )
            results.append(rec)
            done += 1
            with res_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[CNLI {done:3d}/{len(rows)}] {r['id']} | term={rec['termination_reason']} calls={rec['tool_call_count']} E={rec['recall_E']:.2f} A={rec['acc']} G-Acc={rec['g_acc']} | {rec['wall_s']}s", flush=True)

    await asyncio.gather(*(run_one(r) for r in rows))
    n = len(results)
    summary = {
        "benchmark": "contractnli",
        "mode": args.mode,
        "step_a": not args.no_step_a,
        "model": args.model,
        "n": n,
        "acc": round(sum(r["acc"] for r in results) / n, 4),
        "g_acc": round(sum(r["g_acc"] for r in results) / n, 4),
        "g_hit": round(sum(r["g_hit"] for r in results) / n, 4),
        "recall_E": round(sum(r["recall_E"] for r in results) / n, 4),
        "finish_rate": round(sum(1 for r in results if r["termination_reason"] == "finish") / n, 4),
        "mean_tool_calls": round(sum(r["tool_call_count"] for r in results) / n, 2),
        "mean_wall_s": round(sum(r["wall_s"] for r in results) / n, 2),
        "terminations": dict(Counter(r["termination_reason"] for r in results)),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== CONTRACTNLI SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
