#!/usr/bin/env python3
"""
Zero-Shot Out-of-Distribution (OOD) Finance Retrieval & Reasoning Evaluator.

Evaluates locked zero-leakage OOD slices:
  - kensho/DocFinQA (test split, N=100, full ~550k-char SEC 10-K filings)
  - Linq-AI-Research/FinDER (N=100 over 5,832 deduplicated SEC filing passages)

Supports two modes on the exact same 200 items:
  1. `v35`: Active Financeharness v3.5 (zero-vector-DB BM25 search + page/passage read +
     sandboxed run_python + UniformResearchMemory Receipt Ledger + finish tool).
  2. `passive_rag`: Single-shot Passive Dense-Vector RAG + Cross-Encoder Reranker
     (nvidia/qwen/qwen3-embedding-8b top-40 -> nvidia/qwen/qwen3-reranker-8b top-8, cached).

Metrics logged per benchmark and macro:
  - Retrieval Recall (E): exact gold-passage recall on FinDER; exact gold-Program operand recall on DocFinQA.
  - End-to-End Accuracy (Acc): DeepSeek-V4.1-Flash judge (MultiBenchJudge).
  - Deterministic Numeric-Tolerance Accuracy (det_num_acc): on DocFinQA (1.5% relative tolerance + scale check).
  - Finish Rate (F), Mean Tool Calls, Mean Wall Latency.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from eval_openai_4bench import (
    SUBMIT_NUDGE,
    _normalize_packed_messages,
    _openai_chat_sync,
)
from eval_passive_rag import (
    _read_key_file,
    embed_corpus,
    rerank_passages,
)
from financeharness_v3 import UniformResearchMemory
from muse_glimmer_runner import parse_provider_tool_calls, parse_tool_arguments
from benchmarks.multibench_env import MultiBenchJudge


import urllib.request as _urllib_request

def _openai_chat_sync_stepa(base_url, api_key, model, messages, tools, temperature=0.0, max_tokens=8192, timeout=2400, tool_choice=None):
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"
    req = _urllib_request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with _urllib_request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

DEFAULT_EMBED_MODEL = "nvidia/qwen/qwen3-embedding-8b"
DEFAULT_RERANK_MODEL = "nvidia/qwen/qwen3-reranker-8b"
OOD_DIR = ROOT / "data/ood"
CACHE_DIR = OOD_DIR / "passive_rag_cache"

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


class FastBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.docs = docs
        self.n = len(docs)
        self.k1 = k1
        self.b = b
        self.doc_lens: list[int] = []
        self.tfs: list[Counter[str]] = []
        self.df: Counter[str] = Counter()
        self.postings: dict[str, list[int]] = {}
        total_len = 0
        for i, text in enumerate(docs):
            toks = _tokenize(text)
            self.doc_lens.append(len(toks))
            total_len += len(toks)
            tf = Counter(toks)
            self.tfs.append(tf)
            for term in tf:
                self.df[term] += 1
                self.postings.setdefault(term, []).append(i)
        self.avgdl = total_len / max(1, self.n)
        self.idf = {
            term: math.log((self.n - df + 0.5) / (df + 0.5) + 1.0)
            for term, df in self.df.items()
        }

    def search(self, query: str, top_k: int = 6) -> list[tuple[int, float]]:
        q_toks = _tokenize(query)
        scores: dict[int, float] = {}
        for term in set(q_toks):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for idx in self.postings[term]:
                f = self.tfs[idx][term]
                dl = self.doc_lens[idx]
                denom = f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] = scores.get(idx, 0.0) + idf * (f * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return ranked[:top_k]


def chunk_document(text: str, chunk_chars: int = 2400, stride: int = 2000) -> list[str]:
    if not text:
        return [""]
    chunks: list[str] = []
    n = len(text)
    pos = 0
    while pos < n:
        end = min(n, pos + chunk_chars)
        chunks.append(text[pos:end])
        if end >= n:
            break
        pos += stride
    return chunks


def run_python_sandbox(code: str, timeout_s: int = 10) -> dict[str, Any]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(code)
        tmp_path = tf.name
    try:
        proc = subprocess.run(
            [sys.executable, "-I", tmp_path],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return {
            "ok": proc.returncode == 0,
            "stdout": (proc.stdout or "")[:4000],
            "stderr": (proc.stderr or "")[:2000],
        }
    except subprocess.TimeoutExpired:
        return {"ok": False, "stdout": "", "stderr": "TimeoutExpired"}
    except Exception as exc:
        return {"ok": False, "stdout": "", "stderr": str(exc)[:500]}
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def _parse_float(s: str) -> tuple[float | None, bool]:
    s = (s or "").strip().replace("$", "").replace(",", "").replace(" ", "")
    is_pct = s.endswith("%")
    if is_pct:
        s = s[:-1]
    try:
        return float(s), is_pct
    except ValueError:
        return None, False


def deterministic_numeric_match(pred: str, gold: str, rel_tol: float = 0.015) -> bool:
    g_val, g_pct = _parse_float(gold)
    if g_val is None:
        return (gold or "").strip().lower() in (pred or "").strip().lower()
    cands = []
    for m in _NUM_RE.findall(pred or ""):
        v, is_pct = _parse_float(m)
        if v is not None:
            cands.append((v, is_pct))
    if not cands:
        return False

    def _close(a: float, b: float) -> bool:
        if abs(b) < 1e-9:
            return abs(a - b) <= 1e-4
        return abs(a - b) / abs(b) <= rel_tol

    for v, _ in cands:
        if _close(v, g_val):
            return True
        if (g_pct or abs(g_val) < 1.0) and _close(v / 100.0, g_val):
            return True
        if _close(v * 100.0, g_val):
            return True
        if g_val < 0 and _close(-v, g_val) and any(
            w in (pred or "").lower() for w in ("decreas", "declin", "drop", "loss", "down", "lower", "reduc", "negative")
        ):
            return True
        for mult in (1e3, 1e6, 1e9, 1e-3, 1e-6, 1e-9):
            if _close(v * mult, g_val):
                return True
    return False


def extract_program_operands(program: str) -> list[str]:
    if not program:
        return []
    nums: list[str] = []
    for m in re.findall(r"(?<![a-zA-Z0-9_])(\d+(?:\.\d+)?)(?![a-zA-Z0-9_])", program):
        try:
            v = float(m)
        except ValueError:
            continue
        if v in (0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 12.0, 100.0, 1000.0):
            continue
        if 1995 <= v <= 2030 and "." not in m:
            continue
        if m not in nums:
            nums.append(m)
    return nums


def compute_docfinqa_recall_E(retrieved_texts: list[str], program: str) -> float:
    operands = extract_program_operands(program)
    if not operands:
        return 1.0 if retrieved_texts else 0.0
    blob_nocomma = "\n".join(retrieved_texts).replace(",", "")
    hits = 0
    for op in operands:
        variants = {op}
        if "." in op:
            variants.add(op.rstrip("0").rstrip("."))
        if any(v in blob_nocomma for v in variants):
            hits += 1
    return round(hits / len(operands), 4)


def compute_finder_recall_E(retrieved_pids: set[str], gold_pids: list[str]) -> float:
    if not gold_pids:
        return 1.0
    gold_set = set(gold_pids)
    return round(len(retrieved_pids & gold_set) / len(gold_set), 4)


DOCFINQA_SYSTEM_PROMPT = """You are a senior financial analyst answering a question from a full SEC 10-K filing using Financeharness v3.5.
You have tools:
- `bm25_search(query_list, top_k)`: Search pages of the filing using 1-3 targeted keyword queries. Returns matching page numbers and snippets.
- `read_pages(page_numbers)`: Read the full text of up to 4 page numbers (use adjacent pages when tables span pages).
- `run_python(code)`: Execute Python for exact arithmetic, unit conversions, percentages, and ratios.
- `finish(answer, citations, derivation)`: Submit your verified final answer with exact page citations and derivation.

Rules:
1. Never guess numbers — always verify them in the filing pages before calling `finish`.
2. Use `run_python` for all multi-step calculations and verify units (millions vs thousands vs billions, % vs decimal).
3. Always end by calling `finish` with a concise, exact final answer."""

FINDER_SYSTEM_PROMPT = """You are a senior financial research analyst answering a question over a multi-company SEC filing corpus using Financeharness v3.5.
You have tools:
- `bm25_search(query_list, top_k)`: Search the SEC filing corpus using 1-3 targeted keyword queries (include company name/ticker, metric, and year). Returns matching `passage_id`s and previews.
- `read_passages(passage_ids)`: Read the full text of up to 4 `passage_id`s.
- `run_python(code)`: Execute Python for exact financial arithmetic, deltas, ratios, and percentages.
- `finish(answer, citations, derivation)`: Submit your verified final answer citing the exact `passage_id`s.

Rules:
1. Always retrieve and read the relevant SEC filing passages before answering.
2. Use `run_python` for calculations and double-check units and periods.
3. Always end by calling `finish` with a clear, exact final answer."""

DOCFINQA_TOOLS = [
    {
        "name": "bm25_search",
        "description": "BM25 keyword search over pages of the SEC filing.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_list": {"type": "array", "items": {"type": "string"}, "description": "1-3 targeted keyword queries"},
                "top_k": {"type": "integer", "default": 6},
            },
            "required": ["query_list"],
        },
    },
    {
        "name": "read_pages",
        "description": "Read full text of specific page numbers from the filing (max 4 per call).",
        "parameters": {
            "type": "object",
            "properties": {"page_numbers": {"type": "array", "items": {"type": "integer"}}},
            "required": ["page_numbers"],
        },
    },
    {
        "name": "run_python",
        "description": "Run Python code for exact calculations (print the result).",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
    {
        "name": "finish",
        "description": "Submit the final verified answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "citations": {"type": "array", "items": {"type": "string"}},
                "derivation": {"type": "string"},
            },
            "required": ["answer"],
        },
    },
]

FINDER_TOOLS = [
    {
        "name": "bm25_search",
        "description": "BM25 keyword search over the multi-company SEC filing passage corpus.",
        "parameters": {
            "type": "object",
            "properties": {
                "query_list": {"type": "array", "items": {"type": "string"}, "description": "1-3 targeted keyword queries"},
                "top_k": {"type": "integer", "default": 8},
            },
            "required": ["query_list"],
        },
    },
    {
        "name": "read_passages",
        "description": "Read full text of specific passage_ids from the corpus (max 4 per call).",
        "parameters": {
            "type": "object",
            "properties": {"passage_ids": {"type": "array", "items": {"type": "string"}}},
            "required": ["passage_ids"],
        },
    },
    {
        "name": "run_python",
        "description": "Run Python code for exact calculations (print the result).",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
    {
        "name": "finish",
        "description": "Submit the final verified answer.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {"type": "string"},
                "citations": {"type": "array", "items": {"type": "string"}},
                "derivation": {"type": "string"},
            },
            "required": ["answer"],
        },
    },
]


def run_v35_episode_sync(
    *,
    benchmark: str,
    row: dict[str, Any],
    bm25: FastBM25,
    pages_or_passages: list[str],
    passage_ids: list[str] | None,
    pid_to_idx: dict[str, int] | None,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    max_calls: int = 16,
) -> dict[str, Any]:
    t0 = time.time()
    sys_prompt = DOCFINQA_SYSTEM_PROMPT if benchmark == "docfinqa" else FINDER_SYSTEM_PROMPT
    tools = DOCFINQA_TOOLS if benchmark == "docfinqa" else FINDER_TOOLS
    hint = (
        f"(Document has {len(pages_or_passages)} pages, numbered 1..{len(pages_or_passages)}.)"
        if benchmark == "docfinqa"
        else f"(Corpus has {len(pages_or_passages)} SEC passages.)"
    )
    user_msg = f"Question: {row['question']}\n{hint}"

    initial = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_msg},
    ]
    turns: list[list[dict[str, Any]]] = []
    memory = UniformResearchMemory(question=row["question"])
    retrieved_texts: list[str] = []
    retrieved_pids: set[str] = set()
    tool_calls_log: list[dict[str, Any]] = []
    submission: dict[str, Any] | None = None
    term = "unknown"
    err_str = ""
    nudged = False

    for _ in range(max_calls + 4):
        packed = _normalize_packed_messages(
            memory.pack(initial, turns, calls_used=len(tool_calls_log), max_calls=max_calls)
        )
        try:
            resp = _openai_chat_sync(
                base_url, api_key, model, packed, tools,
                temperature=temperature, max_tokens=max_tokens, timeout=REQUEST_TIMEOUT,
            )
        except Exception as exc:
            term = "error"
            err_str = f"{type(exc).__name__}: {exc}"
            break

        choice = resp["choices"][0]
        msg = choice.get("message", {})
        finish_reason = choice.get("finish_reason", "")
        content = (msg.get("content") or "").strip()
        reasoning_text = (msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        tcalls = list(msg.get("tool_calls") or [])
        if not tcalls:
            provider_text = "\n".join(x for x in (reasoning_text, content) if x)
            tcalls = parse_provider_tool_calls(provider_text, len(tool_calls_log))

        if not tcalls:
            if finish_reason == "length":
                term = "generation_token_limit"
                break
            if not nudged and len(tool_calls_log) < max_calls:
                nudged = True
                turns.append([{"role": "assistant", "content": content}, {"role": "user", "content": SUBMIT_NUDGE}])
                continue
            if STEP_A_RECOVERY:
                turns.append([
                    {"role": "assistant", "content": content},
                    {"role": "user", "content": "You provided a prose answer without calling `finish`. Call `finish` right now with your exact verified answer, citations, and derivation."},
                ])
                packed_rec = _normalize_packed_messages(
                    memory.pack(initial, turns, calls_used=len(tool_calls_log), max_calls=max_calls)
                )
                try:
                    resp_rec = _openai_chat_sync_stepa(
                        base_url, api_key, model, packed_rec, [tools[-1]],
                        temperature=temperature, max_tokens=max_tokens,
                        timeout=REQUEST_TIMEOUT, tool_choice="required",
                    )
                    msg_rec = resp_rec["choices"][0].get("message", {})
                    tc_rec = list(msg_rec.get("tool_calls") or [])
                    if not tc_rec:
                        pt_rec = "\n".join(x for x in ((msg_rec.get("reasoning_content") or ""), (msg_rec.get("content") or "")) if x)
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
                            tool_calls_log.append({"tool": "finish", "args": a_rec, "recovered": True})
                            term = "finish"
                            break
                except Exception as exc_rec:
                    err_str = f"recovery_{type(exc_rec).__name__}: {exc_rec}"
                if term == "finish":
                    break
            term = "assistant_without_finish"
            submission = {"answer": content.strip(), "citations": [], "derivation": ""}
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
                tool_calls_log.append({"tool": "finish", "args": args})
                turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "finish", "content": json.dumps({"accepted": True})}); memory.record_tool_result("finish", args, json.dumps({"accepted": True}))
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
                top_k = min(10, max(1, int(args.get("top_k", 6 if benchmark == "docfinqa" else 8))))
                hits_out = []
                seen = set()
                for q in qlist[:3]:
                    for idx, sc in bm25.search(str(q), top_k=top_k):
                        if idx in seen:
                            continue
                        seen.add(idx)
                        txt = pages_or_passages[idx]
                        retrieved_texts.append(txt)
                        if benchmark == "docfinqa":
                            hits_out.append({"page": idx + 1, "score": round(sc, 3), "snippet": txt[:700]})
                        else:
                            pid = passage_ids[idx]
                            retrieved_pids.add(pid)
                            hits_out.append({"passage_id": pid, "score": round(sc, 3), "snippet": txt[:700]})
                obs = json.dumps({"hits": hits_out[:top_k]}, ensure_ascii=False)
                tool_calls_log.append({"tool": "bm25_search", "queries": qlist[:3], "n_hits": len(hits_out[:top_k])})
                turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "bm25_search", "content": obs}); memory.record_tool_result("bm25_search", args, obs)

            elif fn == "read_pages" and benchmark == "docfinqa":
                pnums = args.get("page_numbers") or []
                out_pages = []
                for pno in pnums[:4]:
                    try:
                        idx = int(pno) - 1
                    except Exception:
                        continue
                    if 0 <= idx < len(pages_or_passages):
                        txt = pages_or_passages[idx]
                        retrieved_texts.append(txt)
                        out_pages.append({"page": idx + 1, "text": txt})
                obs = json.dumps({"pages": out_pages}, ensure_ascii=False)
                tool_calls_log.append({"tool": "read_pages", "pages": [p["page"] for p in out_pages]})
                turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_pages", "content": obs}); memory.record_tool_result("read_pages", args, obs)

            elif fn == "read_passages" and benchmark == "finder":
                pids = args.get("passage_ids") or []
                out_p = []
                for pid in pids[:4]:
                    idx = pid_to_idx.get(str(pid)) if pid_to_idx else None
                    if idx is not None:
                        txt = pages_or_passages[idx]
                        retrieved_texts.append(txt)
                        retrieved_pids.add(str(pid))
                        out_p.append({"passage_id": str(pid), "text": txt})
                obs = json.dumps({"passages": out_p}, ensure_ascii=False)
                tool_calls_log.append({"tool": "read_passages", "passage_ids": [p["passage_id"] for p in out_p]})
                turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_passages", "content": obs}); memory.record_tool_result("read_passages", args, obs)

            elif fn == "run_python":
                code = str(args.get("code", ""))
                res = run_python_sandbox(code)
                obs = json.dumps(res, ensure_ascii=False)
                tool_calls_log.append({"tool": "run_python", "ok": res["ok"]})
                turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "run_python", "content": obs}); memory.record_tool_result("run_python", args, obs)

            else:
                obs = json.dumps({"error": f"Unknown tool: {fn}"})
                tool_calls_log.append({"tool": fn, "error": "unknown"})
                turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": fn, "content": obs}); memory.record_tool_result(fn, args, obs)

        turns.append(turn_msgs)
        if finished:
            break

        if len(tool_calls_log) >= max_calls and submission is None:
            turns.append([{"role": "user", "content": (
                "You have reached the tool-call limit. Do NOT call search or python again. "
                "Call `finish` right now with your best verified answer."
            )}])
            packed = _normalize_packed_messages(
                memory.pack(initial, turns, calls_used=len(tool_calls_log), max_calls=max_calls)
            )
            try:
                resp = _openai_chat_sync(
                    base_url, api_key, model, packed, [tools[-1]],
                    temperature=temperature, max_tokens=max_tokens, timeout=REQUEST_TIMEOUT,
                )
                msg = resp["choices"][0].get("message", {})
                tcalls = list(msg.get("tool_calls") or [])
                if not tcalls:
                    pt = "\n".join(x for x in ((msg.get("reasoning_content") or msg.get("reasoning") or "").strip(), (msg.get("content") or "").strip()) if x)
                    tcalls = parse_provider_tool_calls(pt, len(tool_calls_log))
                for tc in tcalls:
                    if tc.get("function", {}).get("name") == "finish":
                        args = parse_tool_arguments(tc["function"].get("arguments", "{}"))[0] or {}
                        submission = {
                            "answer": str(args.get("answer", "")).strip(),
                            "citations": args.get("citations", []),
                            "derivation": str(args.get("derivation", "")).strip(),
                        }
                        tool_calls_log.append({"tool": "finish", "args": args})
                        term = "finish"
                        break
                if term != "finish":
                    term = "tool_call_limit"
            except Exception as exc:
                term = "error"
                err_str = f"{type(exc).__name__}: {exc}"
            break

    wall_s = round(time.time() - t0, 2)
    recall_E = (
        compute_docfinqa_recall_E(retrieved_texts, row.get("program", ""))
        if benchmark == "docfinqa"
        else compute_finder_recall_E(retrieved_pids, row.get("gold_passage_ids", []))
    )
    return {
        "id": row["id"],
        "benchmark": benchmark,
        "question": row["question"],
        "gold_answer": row["gold_answer"],
        "submission": submission,
        "termination_reason": term,
        "error": err_str,
        "tool_call_count": len(tool_calls_log),
        "wall_s": wall_s,
        "recall_E": recall_E,
    }


PASSIVE_RAG_SYSTEM = (
    "You are a precise financial analyst. Answer the user's question using ONLY the provided retrieved passages. "
    "Show brief arithmetic if needed and clearly state the exact final numerical or factual answer with units."
)


def build_or_load_passive_cache(
    dfq_rows: list[dict[str, Any]],
    finder_rows: list[dict[str, Any]],
    finder_corpus: list[dict[str, Any]],
    hub_key: str,
    embed_model: str,
    rerank_model: str,
    top_k_dense: int = 40,
    top_k_rerank: int = 8,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dfq_cache_path = CACHE_DIR / "docfinqa_top8.json"
    fin_cache_path = CACHE_DIR / "finder_top8.json"

    if fin_cache_path.exists():
        fin_cache = json.loads(fin_cache_path.read_text(encoding="utf-8"))
        print(f"[cache:finder] Loaded cached top-{top_k_rerank} for {len(fin_cache)} queries.", flush=True)
    else:
        corpus_texts = [r["text"] for r in finder_corpus]
        corpus_pids = [r["passage_id"] for r in finder_corpus]
        c_emb_path = CACHE_DIR / "finder_corpus_emb.npy"
        if c_emb_path.exists():
            c_emb = np.load(c_emb_path)
        else:
            c_emb = embed_corpus(
                corpus_texts, hub_key, embed_model,
                batch_size=64, workers=2, label="finder_corpus",
                parts_dir=CACHE_DIR / "finder_corpus_parts",
            )
            np.save(c_emb_path, c_emb)
        q_emb = embed_corpus(
            [r["question"] for r in finder_rows], hub_key, embed_model,
            batch_size=32, workers=2, label="finder_queries",
        )
        sims = q_emb @ c_emb.T
        fin_cache = {}
        for i, row in enumerate(finder_rows):
            top_idx = np.argsort(-sims[i])[:top_k_dense].tolist()
            cand_texts = [corpus_texts[j] for j in top_idx]
            reranked = rerank_passages(row["question"], cand_texts, hub_key, rerank_model)
            sel = [top_idx[r_idx] for r_idx, _ in reranked[:top_k_rerank]]
            fin_cache[row["id"]] = {
                "passage_ids": [corpus_pids[j] for j in sel],
                "passages": [corpus_texts[j] for j in sel],
            }
            if (i + 1) % 20 == 0 or i + 1 == len(finder_rows):
                print(f"[rerank:finder] {i+1}/{len(finder_rows)}", flush=True)
        fin_cache_path.write_text(json.dumps(fin_cache, ensure_ascii=False), encoding="utf-8")

    if dfq_cache_path.exists():
        dfq_cache = json.loads(dfq_cache_path.read_text(encoding="utf-8"))
        print(f"[cache:docfinqa] Loaded cached top-{top_k_rerank} for {len(dfq_cache)} queries.", flush=True)
    else:
        doc_chunks: dict[str, list[str]] = {}
        for row in dfq_rows:
            did = row["doc_id"]
            if did not in doc_chunks:
                doc_chunks[did] = chunk_document(row["context"], chunk_chars=2400, stride=2000)

        flat_texts: list[str] = []
        doc_slices: dict[str, tuple[int, int]] = {}
        for did, chs in doc_chunks.items():
            s0 = len(flat_texts)
            flat_texts.extend(chs)
            doc_slices[did] = (s0, len(flat_texts))
        print(f"[cache:docfinqa] Total chunks across {len(doc_chunks)} filings: {len(flat_texts)}", flush=True)

        d_emb_path = CACHE_DIR / "docfinqa_chunks_emb.npy"
        if d_emb_path.exists():
            d_emb = np.load(d_emb_path)
        else:
            d_emb = embed_corpus(
                flat_texts, hub_key, embed_model,
                batch_size=64, workers=2, label="docfinqa_chunks",
                parts_dir=CACHE_DIR / "docfinqa_chunk_parts",
            )
            np.save(d_emb_path, d_emb)
        q_emb = embed_corpus(
            [r["question"] for r in dfq_rows], hub_key, embed_model,
            batch_size=32, workers=2, label="docfinqa_queries",
        )
        dfq_cache = {}
        for i, row in enumerate(dfq_rows):
            s0, s1 = doc_slices[row["doc_id"]]
            sub_emb = d_emb[s0:s1]
            sub_texts = doc_chunks[row["doc_id"]]
            sims = (q_emb[i : i + 1] @ sub_emb.T)[0]
            k_d = min(top_k_dense, len(sub_texts))
            top_idx = np.argsort(-sims)[:k_d].tolist()
            cand_texts = [sub_texts[j] for j in top_idx]
            reranked = rerank_passages(row["question"], cand_texts, hub_key, rerank_model)
            sel = [top_idx[r_idx] for r_idx, _ in reranked[:top_k_rerank]]
            dfq_cache[row["id"]] = {
                "pages": [j + 1 for j in sel],
                "passages": [sub_texts[j] for j in sel],
            }
            if (i + 1) % 20 == 0 or i + 1 == len(dfq_rows):
                print(f"[rerank:docfinqa] {i+1}/{len(dfq_rows)}", flush=True)
        dfq_cache_path.write_text(json.dumps(dfq_cache, ensure_ascii=False), encoding="utf-8")

    return dfq_cache, fin_cache


def run_passive_rag_item_sync(
    *,
    benchmark: str,
    row: dict[str, Any],
    cached: dict[str, Any],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> dict[str, Any]:
    t0 = time.time()
    passages = cached["passages"]
    ctx_blocks = [f"[Passage {i+1}]\n{p}" for i, p in enumerate(passages)]
    user_msg = "\n\n".join(ctx_blocks) + f"\n\nQuestion: {row['question']}\nAnswer:"
    messages = [
        {"role": "system", "content": PASSIVE_RAG_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    err_str = ""
    answer = ""
    term = "finish"
    try:
        resp = _openai_chat_sync(
            base_url, api_key, model, messages, tools=None,
            temperature=temperature, max_tokens=max_tokens, timeout=240,
        )
        choice = resp["choices"][0]
        answer = (choice.get("message", {}).get("content") or "").strip()
        if choice.get("finish_reason") == "length" and not answer:
            term = "generation_token_limit"
    except Exception as exc:
        term = "error"
        err_str = f"{type(exc).__name__}: {exc}"

    wall_s = round(time.time() - t0, 2)
    recall_E = (
        compute_docfinqa_recall_E(passages, row.get("program", ""))
        if benchmark == "docfinqa"
        else compute_finder_recall_E(set(cached.get("passage_ids", [])), row.get("gold_passage_ids", []))
    )
    return {
        "id": row["id"],
        "benchmark": benchmark,
        "question": row["question"],
        "gold_answer": row["gold_answer"],
        "submission": {"answer": answer, "citations": [], "derivation": ""} if answer else None,
        "termination_reason": term,
        "error": err_str,
        "tool_call_count": 0,
        "wall_s": wall_s,
        "recall_E": recall_E,
    }


OOD_JUDGE_SYS = (
    "You are a strict financial QA grader. Compare the predicted answer against the gold answer for the question. "
    "Accept mathematically equivalent representations (e.g., 12.3% vs 0.123, $5.8B vs $5,800 million, minor rounding within 1.5%, "
    "or wording differences that convey the exact same factual conclusion and numbers). "
    "Reject wrong numbers, wrong signs, missing core facts, or vague/evasive non-answers. "
    "Return ONLY valid JSON: {\"correct\": true|false, \"reason\": \"brief\"}."
)

async def score_record(judge: MultiBenchJudge, benchmark: str, rec: dict[str, Any]) -> dict[str, Any]:
    pred_ans = (rec.get("submission") or {}).get("answer", "") if rec.get("submission") else ""
    gold = rec["gold_answer"]
    if not pred_ans:
        correct = False
        reason = "no_answer"
        det_ok = False if benchmark == "docfinqa" else None
    else:
        det_ok = deterministic_numeric_match(pred_ans, gold) if benchmark == "docfinqa" else None
        user_p = f"Benchmark: {benchmark}\nQuestion: {rec['question']}\nGold Answer: {gold}\nPredicted Answer: {pred_ans}"
        raw = await asyncio.to_thread(judge._call_llm_sync, OOD_JUDGE_SYS, user_p)
        correct = judge._parse_bool_json(raw)
        reason = (raw or "")[:200]
    rec["score"] = {
        "correct": bool(correct),
        "reason": reason,
        "det_num_correct": det_ok,
    }
    return rec


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v35", "passive_rag"], required=True)
    ap.add_argument("--build-cache-only", action="store_true")
    ap.add_argument("--base-url", default="http://100.120.36.51:8000/v1")
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=3072)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--fireworks-key-file", default=str(Path.home() / ".config/fireworks/api_key"))
    ap.add_argument("--inference-hub-key-file", default=str(Path.home() / ".config/inference-hub/api_key"))
    ap.add_argument("--embed-model", default=DEFAULT_EMBED_MODEL)
    ap.add_argument("--rerank-model", default=DEFAULT_RERANK_MODEL)
    ap.add_argument("--request-timeout", type=int, default=2400)
    ap.add_argument("--step-a-recovery", action="store_true")
    args = ap.parse_args()
    global REQUEST_TIMEOUT, STEP_A_RECOVERY
    REQUEST_TIMEOUT = args.request_timeout
    STEP_A_RECOVERY = args.step_a_recovery

    dfq_rows = [json.loads(l) for l in (OOD_DIR / "docfinqa_ood100.jsonl").open(encoding="utf-8") if l.strip()]
    finder_rows = [json.loads(l) for l in (OOD_DIR / "finder_ood100.jsonl").open(encoding="utf-8") if l.strip()]
    finder_corpus = [json.loads(l) for l in (OOD_DIR / "finder_corpus.jsonl").open(encoding="utf-8") if l.strip()]

    dfq_cache: dict[str, dict[str, Any]] = {}
    fin_cache: dict[str, dict[str, Any]] = {}
    if args.mode == "passive_rag" or args.build_cache_only:
        hub_key = _read_key_file(args.inference_hub_key_file)
        dfq_cache, fin_cache = build_or_load_passive_cache(
            dfq_rows, finder_rows, finder_corpus, hub_key,
            args.embed_model, args.rerank_model,
        )
        if args.build_cache_only:
            print("[DONE] Built passive RAG cache cleanly.", flush=True)
            return

    fw_key = _read_key_file(args.fireworks_key_file)
    os.environ["FIREWORKS_API_KEY"] = fw_key
    judge = MultiBenchJudge(
        endpoint="https://api.fireworks.ai/inference/v1/chat/completions",
        model="accounts/fireworks/models/deepseek-v4p1-flash",
        api_key=fw_key,
    )

    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    overall: dict[str, Any] = {
        "model": args.model,
        "mode": args.mode,
        "base_url": args.base_url,
        "temperature": args.temperature,
        "max_tokens": args.max_tokens,
        "benchmarks": {},
    }

    doc_bm25_map: dict[str, tuple[FastBM25, list[str]]] = {}
    finder_bm25: FastBM25 | None = None
    finder_texts: list[str] = []
    finder_pids: list[str] = []
    finder_pid_to_idx: dict[str, int] = {}
    if args.mode == "v35":
        print("[v35] Building BM25 indexes for 71 DocFinQA filings + 5,832 FinDER passages...", flush=True)
        for row in dfq_rows:
            did = row["doc_id"]
            if did not in doc_bm25_map:
                chs = chunk_document(row["context"], chunk_chars=2400, stride=2000)
                doc_bm25_map[did] = (FastBM25(chs), chs)
        finder_texts = [r["text"] for r in finder_corpus]
        finder_pids = [r["passage_id"] for r in finder_corpus]
        finder_pid_to_idx = {pid: i for i, pid in enumerate(finder_pids)}
        finder_bm25 = FastBM25(finder_texts)
        print("[v35] BM25 indexes ready.", flush=True)

    for bm, rows in [("docfinqa", dfq_rows), ("finder", finder_rows)]:
        bm_dir = out_root / bm
        bm_dir.mkdir(parents=True, exist_ok=True)
        res_path = bm_dir / "results.jsonl"

        existing: dict[str, dict[str, Any]] = {}
        if res_path.exists():
            for line in res_path.open(encoding="utf-8"):
                if line.strip():
                    rec = json.loads(line)
                    existing[rec["id"]] = rec
            print(f"[{bm}] Resuming: {len(existing)}/{len(rows)} already done.", flush=True)

        todo = [r for r in rows if r["id"] not in existing]
        sem = asyncio.Semaphore(args.workers)
        lock = asyncio.Lock()

        async def _eval_one(row: dict[str, Any]) -> dict[str, Any]:
            async with sem:
                if args.mode == "v35":
                    if bm == "docfinqa":
                        bm25_obj, chs = doc_bm25_map[row["doc_id"]]
                        rec = await asyncio.to_thread(
                            run_v35_episode_sync,
                            benchmark=bm, row=row, bm25=bm25_obj,
                            pages_or_passages=chs, passage_ids=None, pid_to_idx=None,
                            base_url=args.base_url, api_key=args.api_key, model=args.model,
                            temperature=args.temperature, max_tokens=args.max_tokens,
                        )
                    else:
                        rec = await asyncio.to_thread(
                            run_v35_episode_sync,
                            benchmark=bm, row=row, bm25=finder_bm25,
                            pages_or_passages=finder_texts, passage_ids=finder_pids, pid_to_idx=finder_pid_to_idx,
                            base_url=args.base_url, api_key=args.api_key, model=args.model,
                            temperature=args.temperature, max_tokens=args.max_tokens,
                        )
                else:
                    cached = dfq_cache[row["id"]] if bm == "docfinqa" else fin_cache[row["id"]]
                    rec = await asyncio.to_thread(
                        run_passive_rag_item_sync,
                        benchmark=bm, row=row, cached=cached,
                        base_url=args.base_url, api_key=args.api_key, model=args.model,
                        temperature=args.temperature, max_tokens=args.max_tokens,
                    )
                rec = await score_record(judge, bm, rec)
                async with lock:
                    existing[rec["id"]] = rec
                    with res_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done_n = len(existing)
                    c = int(rec["score"]["correct"])
                    det_s = f" det={int(rec['score']['det_num_correct'])}" if bm == "docfinqa" else ""
                    print(
                        f"[{bm.upper()} {done_n}/{len(rows)}] {rec['id']} | term={rec['termination_reason']} "
                        f"calls={rec['tool_call_count']} E={rec['recall_E']:.2f} acc={c}{det_s} | {rec['wall_s']}s",
                        flush=True,
                    )
                return rec

        if todo:
            await asyncio.gather(*[_eval_one(r) for r in todo])

        ordered = [existing[r["id"]] for r in rows]
        with res_path.open("w", encoding="utf-8") as f:
            for rec in ordered:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        n = len(ordered)
        correct = sum(1 for r in ordered if r["score"]["correct"])
        fin_n = sum(1 for r in ordered if r["termination_reason"] == "finish")
        mean_E = sum(r["recall_E"] for r in ordered) / max(1, n)
        mean_calls = sum(r["tool_call_count"] for r in ordered) / max(1, n)
        mean_wall = sum(r["wall_s"] for r in ordered) / max(1, n)
        terms = dict(Counter(r["termination_reason"] for r in ordered))
        bm_sum: dict[str, Any] = {
            "n": n,
            "correct": correct,
            "accuracy": round(correct / max(1, n), 4),
            "recall_E": round(mean_E, 4),
            "finish_rate": round(fin_n / max(1, n), 4),
            "mean_tool_calls": round(mean_calls, 2),
            "mean_wall_s": round(mean_wall, 2),
            "terminations": terms,
        }
        if bm == "docfinqa":
            det_c = sum(1 for r in ordered if r["score"].get("det_num_correct"))
            bm_sum["det_num_correct"] = det_c
            bm_sum["det_num_accuracy"] = round(det_c / max(1, n), 4)
        (bm_dir / "summary.json").write_text(json.dumps(bm_sum, indent=2), encoding="utf-8")
        overall["benchmarks"][bm] = bm_sum
        print(f"=== {bm.upper()} SUMMARY === {json.dumps(bm_sum)}", flush=True)

    bms = overall["benchmarks"]
    overall["macro_accuracy"] = round(sum(v["accuracy"] for v in bms.values()) / len(bms), 4)
    overall["macro_recall_E"] = round(sum(v["recall_E"] for v in bms.values()) / len(bms), 4)
    overall["macro_finish_rate"] = round(sum(v["finish_rate"] for v in bms.values()) / len(bms), 4)
    (out_root / "overall_summary.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    print(f"=== OVERALL OOD SUMMARY === {json.dumps(overall, indent=2)}", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
