#!/usr/bin/env python3
"""
Cross-Domain Verifiable Long-Document IR Evaluator on QASPER (N=100 unique scientific papers).

Tests whether the Four-Factor Causal Failure Decomposition
  P(Grounded Correct) = P(E) * P(F|E) * P(A|E,F) * P(G|E,F,A)
and orthogonal harness-intervention laws generalize outside finance.

Modes (all on identical locked N=100 QASPER papers, T=0.0):
  1. passive_rag: Single-shot Dense RAG (qwen3-embedding-8b top-20 -> qwen3-reranker-8b top-6).
  2. active_v35:  Zero-Vector-DB Active Harness (BM25 + read_paragraphs + run_python +
                  immutable ReceiptLedger + finish + Step A forced-finish recovery).
  3. active_no_receipts: Identical active harness with ReceiptLedger disabled (-ReceiptLedger).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
import tempfile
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
from eval_passive_rag import _read_key_file, embed_corpus, rerank_passages
from eval_ood_finance import FastBM25, run_python_sandbox
from financeharness_v3 import UniformResearchMemory
from muse_glimmer_runner import parse_provider_tool_calls, parse_tool_arguments
from benchmarks.multibench_env import MultiBenchJudge

DEFAULT_EMBED_MODEL = "nvidia/qwen/qwen3-embedding-8b"
DEFAULT_RERANK_MODEL = "nvidia/qwen/qwen3-reranker-8b"
QASPER_MANIFEST = ROOT / "data/qasper/qasper_N100.jsonl"
CACHE_DIR = ROOT / "data/qasper/passive_rag_cache"


class ModalDenseSearcher:
    def __init__(self, docs: list[str], endpoint: str):
        self.endpoint = endpoint
        self.vecs = np.asarray(self._embed(docs), dtype=np.float32)

    def _embed(self, texts: list[str]) -> list[list[float]]:
        req = urllib.request.Request(
            self.endpoint,
            data=json.dumps({"texts": texts}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            return json.loads(resp.read().decode("utf-8"))["embeddings"]

    def search(self, query: str, top_k: int = 6) -> list[tuple[int, float]]:
        qv = np.asarray(self._embed([query])[0], dtype=np.float32)
        sims = self.vecs @ qv
        order = np.argsort(-sims)[:min(top_k, len(sims))]
        return [(int(i), float(sims[i])) for i in order]

PID_RE = re.compile(r"\bp\d+\b", re.IGNORECASE)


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


def build_or_load_qasper_cache(rows: list[dict[str, Any]], hub_key: str, embed_model: str, rerank_model: str) -> dict[str, dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "qasper_top6_cache.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
        if len(data) >= len(rows):
            print(f"[cache] Loaded {len(data)} cached QASPER passive RAG entries.", flush=True)
            return data
    else:
        data = {}

    for idx, r in enumerate(rows, 1):
        rid = r["id"]
        if rid in data:
            continue
        paras = r["paragraphs"]
        texts = [f"[{p['pid']}] ({p['section']}) {p['text']}" for p in paras]
        vecs = embed_corpus([r["question"]] + texts, hub_key, embed_model, batch_size=64, workers=4, label=f"qasper_{idx}")
        q_vec = vecs[0]
        p_vecs = vecs[1:]
        q_norm = np.linalg.norm(q_vec) + 1e-12
        p_norms = np.linalg.norm(p_vecs, axis=1) + 1e-12
        sims = (p_vecs @ q_vec) / (p_norms * q_norm)
        top20_idx = np.argsort(-sims)[:min(20, len(paras))].tolist()
        cand_texts = [texts[i] for i in top20_idx]
        ranked = rerank_passages(r["question"], cand_texts, hub_key, rerank_model)
        top6 = []
        for rank_idx, score in ranked[:6]:
            orig_i = top20_idx[rank_idx]
            p = paras[orig_i]
            top6.append({"pid": p["pid"], "section": p["section"], "text": p["text"], "score": float(score)})
        data[rid] = {"top6": top6}
        if idx % 10 == 0 or idx == len(rows):
            cache_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            print(f"[cache] Cached {idx}/{len(rows)} QASPER papers", flush=True)
    return data


def get_qasper_tools(with_receipts: bool) -> list[dict[str, Any]]:
    cit_desc = (
        "List of exact paragraph receipt IDs (e.g. [p4, p12]) from the Receipt Ledger that directly support your answer."
        if with_receipts else
        "List of paragraph IDs (e.g. [p4, p12]) supporting your answer."
    )
    return [
        {
            "type": "function",
            "function": {
                "name": "bm25_search",
                "description": "Search paragraphs of this scientific paper using BM25 lexical matching.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_list": {"type": "array", "items": {"type": "string"}, "description": "1-3 search queries"},
                        "top_k": {"type": "integer", "default": 6},
                    },
                    "required": ["query_list"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "read_paragraphs",
                "description": "Read full text of specific paragraph IDs (e.g. [p0, p4, p5]) from the paper.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paragraph_ids": {"type": "array", "items": {"type": "string"}},
                    },
                    "required": ["paragraph_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Execute short Python code for calculations, counting, or table verification.",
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
                "description": "Submit the final verified answer with supporting paragraph citations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "answer": {"type": "string", "description": "Concise, exact answer to the question."},
                        "citations": {"type": "array", "items": {"type": "string"}, "description": cit_desc},
                        "derivation": {"type": "string", "description": "Brief evidence summary."},
                    },
                    "required": ["answer", "citations"],
                },
            },
        },
    ]


def eval_qasper_episode(
    row: dict[str, Any],
    mode: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    cache_entry: dict[str, Any] | None,
    judge: MultiBenchJudge,
    max_calls: int = 12,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    paras = row["paragraphs"]
    pid_to_p = {p["pid"]: p for p in paras}
    gold_pids = set(row["gold_pids"])

    if mode == "passive_rag":
        top6 = (cache_entry or {}).get("top6") or []
        retrieved_pids = {p["pid"] for p in top6}
        ctx = "\n\n".join(f"[{p['pid']}] ({p['section']}) {p['text']}" for p in top6)
        msgs = [
            {"role": "system", "content": "You are a precise scientific research assistant. Answer the question concisely using ONLY the provided paper excerpts."},
            {"role": "user", "content": f"Paper: {row['title']}\n\nRetrieved excerpts:\n{ctx}\n\nQuestion: {row['question']}\n\nAnswer concisely:"},
        ]
        term = "finish"
        err = ""
        ans = ""
        try:
            resp = _chat_sync(base_url, api_key, model, msgs, tools=None, temperature=temperature, max_tokens=max_tokens, timeout=600)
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
        with_receipts = (mode in ("active_v35", "active_dense"))
        if mode == "active_dense":
            bm25 = ModalDenseSearcher([f"{p['section']} {p['text']}" for p in paras], "https://kssaivineeth--sigir-bge-embed-embedder-embed.us-east.modal.run")
        else:
            bm25 = FastBM25([f"{p['section']} {p['text']}" for p in paras])
        tools = get_qasper_tools(with_receipts)
        sec_outline = ", ".join(dict.fromkeys(p["section"] for p in paras))[:600]
        sys_prompt = (
            "You are a precise scientific paper retrieval agent. Use `bm25_search` and `read_paragraphs` to locate exact evidence "
            "paragraphs in the paper, optionally `run_python` for calculations, and ALWAYS call `finish` with your exact answer "
            + ("and the exact receipt paragraph IDs (e.g. `p4`, `p12`) from the Receipt Ledger." if with_receipts else "and supporting paragraph IDs.")
        )
        initial = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Paper title: {row['title']}\nSections: {sec_outline}\nTotal paragraphs: {len(paras)} (p0..p{len(paras)-1})\n\nQuestion: {row['question']}"},
        ]
        memory = UniformResearchMemory(row["question"]) if with_receipts else None
        turns: list[list[dict[str, Any]]] = []
        tool_calls_log: list[dict[str, Any]] = []
        retrieved_pids: set[str] = set()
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
            packed = pack_msgs()
            try:
                resp = _chat_sync(base_url, api_key, model, packed, tools=tools, temperature=temperature, max_tokens=max_tokens, timeout=600)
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
                # Step A forced-finish recovery
                turns.append([
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "Call `finish` right now with your exact verified answer and supporting paragraph IDs."},
                ])
                try:
                    resp_rec = _chat_sync(base_url, api_key, model, pack_msgs(), tools=[tools[-1]], temperature=temperature, max_tokens=max_tokens, timeout=600, tool_choice="required")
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
                    hits_out = []
                    seen = set()
                    for q in qlist[:3]:
                        for idx, sc in bm25.search(str(q), top_k=top_k):
                            if idx in seen:
                                continue
                            seen.add(idx)
                            p = paras[idx]
                            retrieved_pids.add(p["pid"])
                            rec_tag = f"[receipt_id={p['pid']}] " if with_receipts else ""
                            hits_out.append({"paragraph_id": p["pid"], "section": p["section"], "score": round(sc, 3), "snippet": rec_tag + p["text"][:650]})
                    obs = json.dumps({"hits": hits_out[:top_k]}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "bm25_search", "n_hits": len(hits_out[:top_k])})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "bm25_search", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("bm25_search", args, obs)

                elif fn == "read_paragraphs":
                    pids = args.get("paragraph_ids") or []
                    out_p = []
                    for pid in pids[:5]:
                        p = pid_to_p.get(str(pid).strip().lower())
                        if p:
                            retrieved_pids.add(p["pid"])
                            rec_tag = f"[receipt_id={p['pid']}] " if with_receipts else ""
                            out_p.append({"paragraph_id": p["pid"], "section": p["section"], "text": rec_tag + p["text"]})
                    obs = json.dumps({"paragraphs": out_p}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "read_paragraphs", "pids": [x["paragraph_id"] for x in out_p]})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_paragraphs", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("read_paragraphs", args, obs)

                elif fn == "run_python":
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
                turns.append([{"role": "user", "content": "Tool-call limit reached. Call `finish` right now with your best verified answer and paragraph citations."}])
                try:
                    resp_f = _chat_sync(base_url, api_key, model, pack_msgs(), tools=[tools[-1]], temperature=temperature, max_tokens=max_tokens, timeout=600, tool_choice="required")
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

    # Compute exact Evidence Recall (E), Grounding (G), Accuracy (A), G-Acc
    recall_E = len(retrieved_pids & gold_pids) / len(gold_pids) if gold_pids else 0.0
    sub_ans = (submission or {}).get("answer", "") if submission else ""
    raw_cits = (submission or {}).get("citations") or [] if submission else []
    cited_pids = set()
    for c in raw_cits:
        for m in PID_RE.findall(str(c)):
            cited_pids.add(m.lower())
    # Provenance G requires: cited_pids intersects gold_pids AND was actually retrieved (no hallucinated IDs)
    verified_cits = cited_pids & retrieved_pids
    g_hit = 1 if (verified_cits & gold_pids) else 0

    if term == "finish" and sub_ans.strip():
        j = judge(row["question"], row["gold_answer"], sub_ans)
        acc = 1 if j.get("correct") else 0
    else:
        j = {"correct": False, "reason": term}
        acc = 0

    g_acc = 1 if (acc == 1 and g_hit == 1) else 0
    wall_s = round(time.perf_counter() - t0, 2)
    return {
        "id": row["id"],
        "paper_id": row["paper_id"],
        "question": row["question"],
        "gold_answer": row["gold_answer"],
        "gold_pids": sorted(gold_pids),
        "retrieved_pids": sorted(retrieved_pids),
        "cited_pids": sorted(cited_pids),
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
    ap.add_argument("--mode", choices=["passive_rag", "active_v35", "active_no_receipts", "active_dense"], required=True)
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--base-url", default="")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--judge-url", default="https://kssaivineeth--sigir-judge-32b-vllm-serve.us-east.modal.run/v1")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--inference-hub-key-file", default=str(Path.home() / ".config/inference-hub/api_key"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in QASPER_MANIFEST.open(encoding="utf-8") if l.strip()]
    cache: dict[str, dict[str, Any]] = {}
    if args.mode == "passive_rag" or args.build_cache_only:
        hub_key = _read_key_file(args.inference_hub_key_file)
        cache = build_or_load_qasper_cache(rows, hub_key, DEFAULT_EMBED_MODEL, DEFAULT_RERANK_MODEL)
        if args.build_cache_only:
            print("[DONE] Built QASPER passive RAG cache cleanly.", flush=True)
            return

    def judge(question: str, gold: str, pred: str) -> dict[str, Any]:
        msgs = [
            {"role": "system", "content": "You are a strict scientific QA grader. Compare the candidate answer against the gold answer. Return ONLY a JSON object: {\"correct\": true/false, \"reason\": \"short explanation\"}. Mark correct=true only if the candidate matches the factual content/yes-no/value of the gold answer without contradicting it."},
            {"role": "user", "content": f"Question: {question}\nGold answer: {gold}\nCandidate answer: {pred}\n\nJSON verdict:"},
        ]
        try:
            resp = _chat_sync(args.judge_url, "EMPTY", args.judge_model, msgs, tools=None, temperature=0.0, max_tokens=256, timeout=180)
            txt = (resp["choices"][0]["message"].get("content") or "").strip()
            m = re.search(r"\{[^{}]*\}", txt, re.DOTALL)
            if m:
                d = json.loads(m.group(0))
                return {"correct": bool(d.get("correct", False)), "reason": str(d.get("reason", ""))[:200]}
            return {"correct": "\"correct\": true" in txt.lower() or "true" in txt.lower()[:30], "reason": txt[:200]}
        except Exception as exc:
            return {"correct": False, "reason": f"judge_err: {exc}"}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"

    sem = asyncio.Semaphore(args.workers)
    results: list[dict[str, Any]] = []
    done = 0

    async def run_one(r: dict[str, Any]):
        nonlocal done
        async with sem:
            rec = await asyncio.to_thread(
                eval_qasper_episode, r, args.mode, args.base_url, args.api_key,
                args.model, args.temperature, args.max_tokens, cache.get(r["id"]), judge,
            )
            results.append(rec)
            done += 1
            with res_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[QASPER {done:3d}/{len(rows)}] {r['id'][:20]} | term={rec['termination_reason']} calls={rec['tool_call_count']} E={rec['recall_E']:.2f} A={rec['acc']} G-Acc={rec['g_acc']} | {rec['wall_s']}s", flush=True)

    res_path.write_text("", encoding="utf-8")
    await asyncio.gather(*(run_one(r) for r in rows))

    n = len(results)
    term_counts = Counter(r["termination_reason"] for r in results)
    summary = {
        "benchmark": "qasper",
        "mode": args.mode,
        "model": args.model,
        "n": n,
        "acc": round(sum(r["acc"] for r in results) / n, 4),
        "g_acc": round(sum(r["g_acc"] for r in results) / n, 4),
        "g_hit": round(sum(r["g_hit"] for r in results) / n, 4),
        "recall_E": round(sum(r["recall_E"] for r in results) / n, 4),
        "finish_rate": round(sum(1 for r in results if r["termination_reason"] == "finish") / n, 4),
        "mean_tool_calls": round(sum(r["tool_call_count"] for r in results) / n, 2),
        "mean_wall_s": round(sum(r["wall_s"] for r in results) / n, 2),
        "terminations": dict(term_counts),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== QASPER SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
