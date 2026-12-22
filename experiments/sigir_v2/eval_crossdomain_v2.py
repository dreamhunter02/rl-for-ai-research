#!/usr/bin/env python3
"""
Unified Audit-Fixed Cross-Domain IR Evaluator (SIGIR 2027 v2).

Supports 3 domains:
  - qasper       (Science: N=100 full NLP papers)
  - contractnli  (Legal:   N=100 full commercial NDAs, deterministic NLI grading)
  - frames       (Multi-Hop Quantitative: N=100 over 492 cached Wikipedia articles)

Supports 6 regimes:
  1. passive_rag_cite:   FAIR Single-Shot Dense RAG + Cross-Encoder Reranker (top-6) with
                         explicit chunk-ID tags, explicit citation instructions, generous
                         max_tokens (8192), and clean JSON/regex citation extraction.
  2. active_v35:         Full IRHarness (BM25 + inspection + run_python + FIXED ReceiptLedger + finish).
  3. active_no_receipts: Active BM25 WITHOUT ReceiptLedger (supports matched sliding compaction
                         via --compact-recent-turns / --compact-max-chars for causal sweeps).
  4. active_no_python:   Active BM25 + FIXED ReceiptLedger WITHOUT run_python (for FRAMES).
  5. active_dense:       Active multi-turn Dense-Tool (BAAI/bge-large-en-v1.5) + FIXED ReceiptLedger.
  6. active_hybrid:      Active multi-turn Hybrid (BM25 + Dense RRF k=60) + FIXED ReceiptLedger.

Supports clean Step A disentanglement:
  --max-tokens (3072 vs 8192)
  --step-a / --no-step-a (forced terminal finish-only turn ONLY)
  --request-timeout (120 vs 600)
  --compact-recent-turns / --compact-max-chars (for controlled compaction-threshold sweep)
  --seed / --temperature (for 3-seed stochastic replicates)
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
    pack_raw_turns,
    parse_provider_tool_calls,
    parse_tool_arguments,
    run_python_sandbox,
)

PID_RE = re.compile(r"\bp\d+\b", re.IGNORECASE)
CID_RE = re.compile(r"\bc\d+\b", re.IGNORECASE)


def norm_title(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").strip().replace("_", " ")).lower()


def grade_cnli_answer(gold: str, pred: str) -> int:
    p = (pred or "").strip().lower()
    g = gold.strip().lower()
    has_ent = "entail" in p
    has_con = "contradict" in p
    if g == "entailment":
        return 1 if (has_ent and not has_con) or p.startswith("entail") or p.startswith("yes") else 0
    return 1 if (has_con and not has_ent) or p.startswith("contradict") or p.startswith("no") else 0


def make_llm_judge(judge_url: str, judge_model: str, judge_key: str):
    sys_p = (
        "You are a strict, accurate factual equivalence judge for research QA benchmarks. "
        "Determine whether the candidate answer is factually equivalent to the gold answer for the question "
        "(allowing minor formatting, rounding within 1%, or equivalent phrasing, but rejecting wrong entities, "
        "wrong numbers, wrong dates, or unsubstantiated guesses). "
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
            return {"correct": '"correct": true' in txt.lower() or txt.lower().startswith("true"), "reason": txt[:180]}
        except Exception as exc:
            return {"correct": False, "reason": f"judge_err:{type(exc).__name__}:{str(exc)[:100]}"}

    return _judge


def parse_passive_answer_and_cites(domain: str, raw_text: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    """Extract clean answer and valid inline/JSON citations from citation-prompted Passive Dense RAG."""
    txt = (raw_text or "").strip()
    ans = txt
    cites: list[str] = []

    # 1. Try JSON payload first if model returned structured JSON
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                ans = str(obj.get("answer", "")).strip()
                raw_c = obj.get("citations") or []
                if isinstance(raw_c, str):
                    raw_c = [raw_c]
                if isinstance(raw_c, list):
                    cites.extend(str(x) for x in raw_c)
        except Exception:
            pass

    # 2. Extract inline citations from full text as well (generous fair parser)
    if domain == "qasper":
        cites.extend(x.lower() for x in PID_RE.findall(txt))
        out = [c.lower() for c in cites if c.lower() in valid_ids]
    elif domain == "contractnli":
        cites.extend(x.lower() for x in CID_RE.findall(txt))
        out = [c.lower() for c in cites if c.lower() in valid_ids]
    else:  # frames: match Wikipedia article titles
        txt_norm = norm_title(txt)
        valid_map = {norm_title(v): v for v in valid_ids}
        out = []
        for c in cites:
            cn = norm_title(c)
            if cn in valid_map:
                out.append(valid_map[cn])
        # Also detect bracketed [Title] mentions or explicit title matches in Citations: line
        for bm in re.findall(r"\[([^\[\]]{2,80})\]", txt):
            bn = norm_title(bm)
            if bn in valid_map:
                out.append(valid_map[bn])
        for vn, orig in valid_map.items():
            if len(vn) >= 4 and vn in txt_norm and orig not in out:
                # only if model explicitly mentions "cite"/"source"/"["
                if any(k in txt.lower() for k in ("source", "cit", "[", "article", "excerpts")):
                    out.append(orig)
    # Deduplicate preserving order
    seen: set[str] = set()
    dedup = []
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return ans, dedup


def get_domain_tools(domain: str, with_python: bool, with_receipts: bool) -> list[dict[str, Any]]:
    if domain == "qasper":
        cit_desc = (
            "Exact paragraph IDs (e.g. ['p4', 'p12']) from the Receipt Ledger supporting your answer."
            if with_receipts else "Paragraph IDs (e.g. ['p4', 'p12']) supporting your answer."
        )
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "bm25_search",
                    "description": "Search paragraphs of this scientific paper.",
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
                    "name": "read_paragraphs",
                    "description": "Read full text of specific paragraph IDs (e.g. ['p0', 'p4', 'p5']).",
                    "parameters": {
                        "type": "object",
                        "properties": {"paragraph_ids": {"type": "array", "items": {"type": "string"}}},
                        "required": ["paragraph_ids"],
                    },
                },
            },
        ]
        if with_python:
            tools.append({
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
            })
        tools.append({
            "type": "function",
            "function": {
                "name": "finish",
                "description": "Submit the final verified answer with supporting paragraph IDs.",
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
        })
        return tools

    if domain == "contractnli":
        cit_desc = (
            "Exact clause IDs (e.g. ['c14', 'c15']) from the Receipt Ledger supporting your Entailment/Contradiction verdict."
            if with_receipts else "Clause IDs (e.g. ['c14', 'c15']) supporting your verdict."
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

    # frames
    cit_desc = (
        "Exact Wikipedia article titles (e.g. ['James Buchanan', 'Harriet Lane']) from the Receipt Ledger supporting your answer."
        if with_receipts else "Wikipedia article titles supporting your answer."
    )
    tools = [
        {
            "type": "function",
            "function": {
                "name": "bm25_search",
                "description": "Search the 492-article Wikipedia corpus.",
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
                "description": "Read a section/window of a Wikipedia article by title (with optional character offset).",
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
        tools.append({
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
        })
    tools.append({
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
    })
    return tools


def eval_episode(
    *,
    domain: str,
    row: dict[str, Any],
    mode: str,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    cache_entry: dict[str, Any] | None,
    embed_fn,
    judge_fn,
    step_a: bool,
    request_timeout: int,
    compact_recent_turns: int,
    compact_max_chars: int,
    seed: int | None,
    # Pre-built corpus objects for FRAMES
    frames_bm25: FastBM25 | None = None,
    frames_dense: DenseSearcher | None = None,
    frames_hybrid: HybridRRFSearcher | None = None,
    frames_chunk_meta: list[dict[str, Any]] | None = None,
    frames_wiki: dict[str, str] | None = None,
    frames_wiki_norm: dict[str, str] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    llm_s = 0.0
    index_s = 0.0
    search_s = 0.0
    compaction_triggered = False
    max_dropped_turns = 0
    receipt_count = 0

    if domain == "qasper":
        rid = row["id"]
        question = row["question"]
        gold_answer = row["gold_answer"]
        units = row["paragraphs"]
        id_map = {p["pid"]: p for p in units}
        gold_ids = {x.lower() for x in row["gold_pids"]}
        max_calls = 12
    elif domain == "contractnli":
        rid = row["id"]
        question = row["hypothesis"]
        gold_answer = row["gold_answer"]
        units = row["clauses"]
        id_map = {c["cid"]: c for c in units}
        gold_ids = {x.lower() for x in row["gold_cids"]}
        max_calls = 12
    else:
        rid = row["id"]
        question = row["question"]
        gold_answer = row["gold_answer"]
        units = []
        id_map = {}
        gold_ids = {norm_title(t) for t in row["gold_titles"]}
        max_calls = 15

    # ----------------- PASSIVE DENSE RAG + CITATION PROMPTING -----------------
    if mode == "passive_rag_cite":
        top6 = (cache_entry or {}).get("top6") or []
        if domain == "qasper":
            retrieved_ids = {p["pid"].lower() for p in top6}
            valid_cite_ids = set(retrieved_ids)
            ctx = "\n\n".join(f"[{p['pid']}] ({p['section']}) {p['text']}" for p in top6)
            sys_p = (
                "You are a precise scientific research assistant. Answer the question concisely using ONLY the provided paper excerpts. "
                'Return strict JSON: {"answer": "your concise answer", "citations": ["p4", "p12"]} citing the exact [p#] excerpt IDs that support your answer.'
            )
            usr_p = f"Paper: {row['title']}\n\nRetrieved excerpts:\n{ctx}\n\nQuestion: {question}\n\nRespond with JSON containing `answer` and `citations`:"
        elif domain == "contractnli":
            retrieved_ids = {c["cid"].lower() for c in top6}
            valid_cite_ids = set(retrieved_ids)
            ctx = "\n\n".join(f"[{c['cid']}] {c['text']}" for c in top6)
            sys_p = (
                "You are a precise legal contract analyst. Decide strictly whether the retrieved contract clauses entail or contradict the hypothesis. "
                'Return strict JSON: {"answer": "Entailment" or "Contradiction", "citations": ["c14"]} citing the exact [c#] clause IDs that support your verdict.'
            )
            usr_p = f"Contract excerpts:\n{ctx}\n\nHypothesis: {question}\n\nRespond with JSON containing `answer` ('Entailment' or 'Contradiction') and `citations`:"
        else:
            retrieved_ids = {norm_title(c["title"]) for c in top6}
            valid_cite_ids = {c["title"] for c in top6}
            ctx = "\n\n".join(f"[{c['title']}] {c['text']}" for c in top6)
            sys_p = (
                "You are a precise multi-hop research assistant. Answer the question concisely using ONLY the provided Wikipedia excerpts. "
                'Return strict JSON: {"answer": "your concise exact answer", "citations": ["Exact Article Title"]} citing the exact [Title] Wikipedia articles that support your answer.'
            )
            usr_p = f"Retrieved Wikipedia excerpts:\n{ctx}\n\nQuestion: {question}\n\nRespond with JSON containing `answer` and `citations`:"

        term = "finish"
        err = ""
        ans = ""
        cites: list[str] = []
        try:
            tl0 = time.perf_counter()
            resp = chat_sync(
                base_url, api_key, model,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                tools=None, temperature=temperature, max_tokens=max_tokens,
                timeout=request_timeout, seed=seed,
            )
            llm_s += time.perf_counter() - tl0
            choice = resp["choices"][0]
            if choice.get("finish_reason") == "length":
                term = "generation_token_limit"
            raw_txt = (choice.get("message", {}).get("content") or "").strip()
            ans, cites = parse_passive_answer_and_cites(domain, raw_txt, valid_cite_ids)
        except Exception as exc:
            term = "error"
            err = f"{type(exc).__name__}: {exc}"
        submission = {"answer": ans, "citations": cites, "derivation": ""}
        tool_calls_log: list[dict[str, Any]] = []

    # ----------------- ACTIVE HARNESS MODES -----------------
    else:
        with_receipts = mode != "active_no_receipts"
        with_python = (domain != "contractnli") and (mode != "active_no_python")
        tools = get_domain_tools(domain, with_python, with_receipts)

        # Build domain searcher
        if domain in ("qasper", "contractnli"):
            texts = [u["text"] for u in units]
            if mode == "active_dense":
                searcher = DenseSearcher(texts, embed_fn)
            elif mode == "active_hybrid":
                b_s = FastBM25(texts)
                d_s = DenseSearcher(texts, embed_fn)
                searcher = HybridRRFSearcher(b_s, d_s, rrf_k=60, pool_k=24)
            else:
                searcher = FastBM25(texts)
            index_s = searcher.index_s
        else:
            if mode == "active_dense":
                searcher = frames_dense
            elif mode == "active_hybrid":
                searcher = frames_hybrid
            else:
                searcher = frames_bm25
            index_s = 0.0

        if domain == "qasper":
            sys_p = (
                "You are a precise scientific paper retrieval agent. Use `bm25_search` and `read_paragraphs` to locate exact evidence"
                + (", use `run_python` for counting/calculations," if with_python else ",")
                + " and ALWAYS call `finish` with your concise answer and "
                + ("exact paragraph IDs (e.g. 'p4') from the Receipt Ledger." if with_receipts else "supporting paragraph IDs.")
            )
            usr_p = f"Paper: {row['title']} ({len(units)} paragraphs: p0..p{len(units)-1})\n\nQuestion: {question}\n\nFind exact evidence and call `finish` with your concise answer and paragraph IDs."
        elif domain == "contractnli":
            sys_p = (
                "You are a precise legal contract retrieval agent. Search and inspect exact contract clauses using `bm25_search` and `read_clauses`, "
                "determine whether the contract entails or contradicts the hypothesis, and ALWAYS call `finish` with answer strictly 'Entailment' or 'Contradiction' and "
                + ("exact clause IDs (e.g. 'c14') from the Receipt Ledger." if with_receipts else "supporting clause IDs.")
            )
            usr_p = f"Contract: {row['file_name']} ({len(units)} clauses: c0..c{len(units)-1})\n\nHypothesis: {question}\n\nDetermine strictly 'Entailment' or 'Contradiction' and cite the exact supporting clause IDs."
        else:
            sys_p = (
                "You are a precise multi-hop research and calculation agent over a Wikipedia corpus. "
                "Use `bm25_search` and `read_article` to gather all required facts across multiple articles"
                + (", use `run_python` for ALL arithmetic, date, or unit calculations," if with_python else ",")
                + " and ALWAYS call `finish` with your exact concise answer and "
                + ("exact Wikipedia article titles from the Receipt Ledger." if with_receipts else "supporting Wikipedia article titles.")
            )
            usr_p = f"Question: {question}"

        initial = [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}]
        memory = UniformResearchMemory(question) if with_receipts else None
        turns: list[list[dict[str, Any]]] = []
        tool_calls_log = []
        retrieved_ids: set[str] = set()
        submission = None
        term = "unknown"
        err = ""
        nudged = False

        def pack_msgs():
            nonlocal compaction_triggered, max_dropped_turns
            if memory is not None:
                msgs = memory.pack(
                    initial, turns,
                    calls_used=len(tool_calls_log), max_calls=max_calls,
                    recent_turns=compact_recent_turns, max_chars=compact_max_chars,
                )
                compaction_triggered = compaction_triggered or memory.compaction_triggered
                max_dropped_turns = max(max_dropped_turns, memory.max_dropped_turns)
                return normalize_packed_messages(msgs)
            msgs, trig, dropped = pack_raw_turns(
                initial, turns,
                recent_turns=compact_recent_turns, max_chars=compact_max_chars,
            )
            compaction_triggered = compaction_triggered or trig
            max_dropped_turns = max(max_dropped_turns, dropped)
            return normalize_packed_messages(msgs)

        for _ in range(max_calls + 4):
            try:
                tl0 = time.perf_counter()
                resp = chat_sync(
                    base_url, api_key, model, pack_msgs(),
                    tools=tools, temperature=temperature, max_tokens=max_tokens,
                    timeout=request_timeout, seed=seed,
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
                if step_a:
                    turns.append([
                        {"role": "assistant", "content": content},
                        {"role": "user", "content": "Call `finish` right now with your exact verified answer and citations."},
                    ])
                    try:
                        tl0 = time.perf_counter()
                        resp_rec = chat_sync(
                            base_url, api_key, model, pack_msgs(),
                            tools=[tools[-1]], temperature=temperature, max_tokens=max_tokens,
                            timeout=request_timeout, tool_choice="required", seed=seed,
                        )
                        llm_s += time.perf_counter() - tl0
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
                    ts0 = time.perf_counter()
                    for q in qlist[:3]:
                        for idx, sc in searcher.search(str(q), top_k=top_k):
                            if idx in seen:
                                continue
                            seen.add(idx)
                            if domain == "qasper":
                                u = units[idx]
                                retrieved_ids.add(u["pid"].lower())
                                tag = f"[receipt_id={u['pid']}] " if with_receipts else ""
                                hits_out.append({"pid": u["pid"], "section": u["section"], "score": round(sc, 3), "text": tag + u["text"][:600]})
                            elif domain == "contractnli":
                                u = units[idx]
                                retrieved_ids.add(u["cid"].lower())
                                tag = f"[receipt_id={u['cid']}] " if with_receipts else ""
                                hits_out.append({"clause_id": u["cid"], "score": round(sc, 3), "text": tag + u["text"][:600]})
                            else:
                                m = frames_chunk_meta[idx]
                                retrieved_ids.add(norm_title(m["title"]))
                                tag = f"[receipt_id={m['title']}] " if with_receipts else ""
                                hits_out.append({"title": m["title"], "score": round(sc, 3), "snippet": tag + m["text"][:650]})
                    search_s += time.perf_counter() - ts0
                    obs = json.dumps({"hits": hits_out[:top_k]}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "bm25_search", "n_hits": len(hits_out[:top_k])})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "bm25_search", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("bm25_search", args, obs)

                elif fn == "read_paragraphs" and domain == "qasper":
                    pids = args.get("paragraph_ids") or []
                    if isinstance(pids, str):
                        pids = [pids]
                    out_p = []
                    for pid in pids[:6]:
                        k = str(pid).strip().lower()
                        if k in id_map:
                            u = id_map[k]
                            retrieved_ids.add(k)
                            out_p.append({"pid": u["pid"], "section": u["section"], "text": u["text"]})
                    obs = json.dumps({"paragraphs": out_p}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "read_paragraphs", "n": len(out_p)})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_paragraphs", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("read_paragraphs", args, obs, meta={"source_id": [x["pid"] for x in out_p]})

                elif fn == "read_clauses" and domain == "contractnli":
                    cids = args.get("clause_ids") or []
                    if isinstance(cids, str):
                        cids = [cids]
                    out_c = []
                    for cid in cids[:6]:
                        k = str(cid).strip().lower()
                        if k in id_map:
                            u = id_map[k]
                            retrieved_ids.add(k)
                            out_c.append({"clause_id": u["cid"], "text": u["text"]})
                    obs = json.dumps({"clauses": out_c}, ensure_ascii=False)
                    tool_calls_log.append({"tool": "read_clauses", "n": len(out_c)})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_clauses", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("read_clauses", args, obs, meta={"source_id": [x["clause_id"] for x in out_c]})

                elif fn == "read_article" and domain == "frames":
                    t_req = str(args.get("title", "")).strip()
                    off = max(0, int(args.get("offset", 0) or 0))
                    length = min(6000, max(500, int(args.get("length", 4500) or 4500)))
                    canon = frames_wiki_norm.get(norm_title(t_req))
                    if canon is None:
                        tn = norm_title(t_req)
                        for k_norm, k_orig in frames_wiki_norm.items():
                            if tn and (tn in k_norm or k_norm in tn):
                                canon = k_orig
                                break
                    if canon is None:
                        obs = json.dumps({"error": f"Article not found: {t_req}"})
                    else:
                        full_txt = frames_wiki[canon]
                        retrieved_ids.add(norm_title(canon))
                        obs = json.dumps({
                            "title": canon, "offset": off, "total_chars": len(full_txt),
                            "text": full_txt[off : off + length],
                        }, ensure_ascii=False)
                    tool_calls_log.append({"tool": "read_article", "title": canon or t_req})
                    turn_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "read_article", "content": obs})
                    if memory is not None:
                        memory.record_tool_result("read_article", args, obs, meta={"source_id": canon or t_req})

                elif fn == "run_python" and with_python:
                    res = run_python_sandbox(str(args.get("code", "")))
                    obs = json.dumps(res, ensure_ascii=False)
                    tool_calls_log.append({"tool": "run_python", "ok": res.get("ok")})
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
                turns.append([{"role": "user", "content": "Tool-call limit reached. Call `finish` right now with your best verified answer and citations."}])
                try:
                    tl0 = time.perf_counter()
                    resp_f = chat_sync(
                        base_url, api_key, model, pack_msgs(),
                        tools=[tools[-1]], temperature=temperature, max_tokens=max_tokens,
                        timeout=request_timeout, tool_choice="required" if step_a else "auto", seed=seed,
                    )
                    llm_s += time.perf_counter() - tl0
                    m_f = resp_f["choices"][0].get("message", {})
                    tc_f = list(m_f.get("tool_calls") or [])
                    if not tc_f:
                        pt_f = "\n".join(x for x in ((m_f.get("reasoning_content") or ""), (m_f.get("content") or "")) if x)
                        tc_f = parse_provider_tool_calls(pt_f, len(tool_calls_log))
                    for tc in tc_f:
                        if tc.get("function", {}).get("name") == "finish":
                            ra = tc.get("function", {}).get("arguments", "{}")
                            af = (parse_tool_arguments(ra)[0] if isinstance(ra, str) else (ra or {})) or {}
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

        if memory is not None:
            receipt_count = len(memory.receipts)

    # ----------------- SCORING -----------------
    pred_answer = (submission or {}).get("answer", "")
    raw_cites = (submission or {}).get("citations") or []
    if isinstance(raw_cites, str):
        raw_cites = [raw_cites]

    if domain == "qasper":
        cited_ids = {x.lower() for c in raw_cites for x in PID_RE.findall(str(c))}
        if not cited_ids and submission:
            cited_ids = {x.lower() for x in PID_RE.findall(str(submission.get("derivation", "")) + " " + pred_answer)}
        E_recall = round(len(retrieved_ids & gold_ids) / max(1, len(gold_ids)), 4)
        E_hit = int(len(retrieved_ids & gold_ids) > 0)
        G_hit = int(len(cited_ids & gold_ids) > 0)
        F_ok = int(term == "finish" and bool(pred_answer))
        jres = judge_fn(question, gold_answer, pred_answer) if F_ok else {"correct": False, "reason": f"term={term}"}
        A_ok = int(F_ok and jres["correct"])
        j_reason = jres.get("reason", "")
    elif domain == "contractnli":
        cited_ids = {x.lower() for c in raw_cites for x in CID_RE.findall(str(c))}
        if not cited_ids and submission:
            cited_ids = {x.lower() for x in CID_RE.findall(str(submission.get("derivation", "")) + " " + pred_answer)}
        E_recall = round(len(retrieved_ids & gold_ids) / max(1, len(gold_ids)), 4)
        E_hit = int(len(retrieved_ids & gold_ids) > 0)
        G_hit = int(len(cited_ids & gold_ids) > 0)
        F_ok = int(term == "finish" and bool(pred_answer))
        A_ok = int(F_ok and grade_cnli_answer(gold_answer, pred_answer) == 1)
        j_reason = "deterministic"
    else:
        cited_ids = {norm_title(str(c)) for c in raw_cites if str(c).strip()}
        E_recall = round(len(retrieved_ids & gold_ids) / max(1, len(gold_ids)), 4)
        E_hit = int(len(retrieved_ids & gold_ids) > 0)
        G_hit = int(len(cited_ids & gold_ids) > 0)
        F_ok = int(term == "finish" and bool(pred_answer))
        jres = judge_fn(question, gold_answer, pred_answer) if F_ok else {"correct": False, "reason": f"term={term}"}
        A_ok = int(F_ok and jres["correct"])
        j_reason = jres.get("reason", "")

    G_acc = int(A_ok == 1 and G_hit == 1)
    wall_s = round(time.perf_counter() - t0, 2)

    rec = {
        "id": rid,
        "domain": domain,
        "mode": mode,
        "question": question,
        "gold_answer": gold_answer,
        "gold_ids": sorted(gold_ids),
        "pred_answer": pred_answer,
        "cited_ids": sorted(cited_ids),
        "retrieved_ids_count": len(retrieved_ids),
        "termination_reason": term,
        "error": err,
        "F": F_ok,
        "E_hit": E_hit,
        "E_recall": E_recall,
        "A": A_ok,
        "G_hit": G_hit,
        "G_acc": G_acc,
        "judge_reason": j_reason,
        "tool_calls": len(tool_calls_log),
        "python_calls": sum(1 for x in tool_calls_log if x.get("tool") == "run_python"),
        "receipt_count": receipt_count,
        "compaction_triggered": compaction_triggered,
        "max_dropped_turns": max_dropped_turns,
        "wall_s": wall_s,
        "index_s": round(index_s, 3),
        "search_s": round(search_s, 3),
        "llm_s": round(llm_s, 3),
    }
    if domain == "frames":
        rec["is_quant"] = bool(row.get("is_quant", False))
    return rec


def summarize(records: list[dict[str, Any]], meta: dict[str, Any]) -> dict[str, Any]:
    n = max(1, len(records))
    f_rows = [r for r in records if r["F"] == 1]
    f0_rows = [r for r in records if r["F"] == 0]
    a_rows = [r for r in records if r["A"] == 1]

    # Mutually exclusive 4-factor joint failure attribution
    j_e0 = sum(1 for r in records if r["E_hit"] == 0)
    j_e1_f0 = sum(1 for r in records if r["E_hit"] == 1 and r["F"] == 0)
    j_e1_f1_a0 = sum(1 for r in records if r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 0)
    j_e1_f1_a1_g0 = sum(1 for r in records if r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 1 and r["G_hit"] == 0)
    j_full_pass = sum(1 for r in records if r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 1 and r["G_hit"] == 1)

    out = dict(meta)
    out.update({
        "n": len(records),
        "accuracy": round(sum(r["A"] for r in records) / n, 4),
        "grounded_accuracy": round(sum(r["G_acc"] for r in records) / n, 4),
        "finish_rate": round(len(f_rows) / n, 4),
        "acc_given_finish": round(sum(r["A"] for r in f_rows) / max(1, len(f_rows)), 4),
        "citation_faithfulness_given_acc": round(sum(r["G_hit"] for r in a_rows) / max(1, len(a_rows)), 4),
        "E_hit_rate": round(sum(r["E_hit"] for r in records) / n, 4),
        "mean_E_recall": round(sum(r["E_recall"] for r in records) / n, 4),
        "G_hit_rate": round(sum(r["G_hit"] for r in records) / n, 4),
        "P_E_hit_given_F0": round(sum(r["E_hit"] for r in f0_rows) / max(1, len(f0_rows)), 4) if f0_rows else None,
        "joint_4factor": {
            "E0": j_e0,
            "E1_F0": j_e1_f0,
            "E1_F1_A0": j_e1_f1_a0,
            "E1_F1_A1_G0": j_e1_f1_a1_g0,
            "E1_F1_A1_G1": j_full_pass,
        },
        "compaction_rate": round(sum(1 for r in records if r["compaction_triggered"]) / n, 4),
        "mean_receipts": round(sum(r["receipt_count"] for r in records) / n, 2),
        "mean_tool_calls": round(sum(r["tool_calls"] for r in records) / n, 2),
        "mean_python_calls": round(sum(r["python_calls"] for r in records) / n, 2),
        "mean_wall_s": round(sum(r["wall_s"] for r in records) / n, 2),
        "mean_index_s": round(sum(r["index_s"] for r in records) / n, 3),
        "mean_search_s": round(sum(r["search_s"] for r in records) / n, 3),
        "mean_llm_s": round(sum(r["llm_s"] for r in records) / n, 2),
        "terminations": dict(Counter(r["termination_reason"] for r in records)),
    })
    if records and "is_quant" in records[0]:
        q_rows = [r for r in records if r.get("is_quant")]
        nq_rows = [r for r in records if not r.get("is_quant")]
        out["quant_n"] = len(q_rows)
        out["quant_accuracy"] = round(sum(r["A"] for r in q_rows) / max(1, len(q_rows)), 4)
        out["quant_grounded_accuracy"] = round(sum(r["G_acc"] for r in q_rows) / max(1, len(q_rows)), 4)
        out["nonquant_n"] = len(nq_rows)
        out["nonquant_accuracy"] = round(sum(r["A"] for r in nq_rows) / max(1, len(nq_rows)), 4)
    return out


async def main_async(args: argparse.Namespace) -> None:
    rows = [json.loads(line) for line in Path(args.manifest).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.limit > 0:
        rows = rows[: args.limit]
    cache = json.loads(Path(args.cache).read_text(encoding="utf-8")) if args.cache and Path(args.cache).exists() else {}

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"

    done_map: dict[str, dict[str, Any]] = {}
    if res_path.exists() and not args.overwrite:
        for line in res_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done_map[r["id"]] = r

    embed_fn = make_http_embed_fn(args.embed_url) if args.embed_url else None
    judge_fn = make_llm_judge(args.judge_url, args.judge_model, args.judge_key) if args.domain != "contractnli" else None

    # Pre-build FRAMES corpus searchers once
    frames_bm25 = frames_dense = frames_hybrid = None
    frames_chunk_meta = frames_wiki = frames_wiki_norm = None
    if args.domain == "frames":
        frames_wiki = json.loads(Path(args.wiki).read_text(encoding="utf-8"))
        frames_wiki_norm = {norm_title(k): k for k in frames_wiki}
        frames_chunk_meta = []
        chunk_texts = []
        for title, txt in frames_wiki.items():
            for off in range(0, max(1, len(txt)), 1800):
                seg = txt[off : off + 2100]
                if seg.strip():
                    frames_chunk_meta.append({"title": title, "offset": off, "text": seg})
                    chunk_texts.append(f"{title}\n{seg}")
        if args.mode in ("active_v35", "active_no_receipts", "active_no_python", "active_hybrid"):
            frames_bm25 = FastBM25(chunk_texts)
        if args.mode in ("active_dense", "active_hybrid"):
            emb_path = Path(args.frames_emb_cache)
            if emb_path.exists():
                vecs = np.load(emb_path)
            else:
                print(f"[frames] Embedding {len(chunk_texts)} chunks via {args.embed_url}...", flush=True)
                vecs = np.asarray(embed_fn(chunk_texts), dtype=np.float32)
                np.save(emb_path, vecs)
            frames_dense = DenseSearcher(chunk_texts, embed_fn, precomputed_vecs=vecs)
        if args.mode == "active_hybrid":
            frames_hybrid = HybridRRFSearcher(frames_bm25, frames_dense, rrf_k=60, pool_k=30)

    sem = asyncio.Semaphore(args.workers)
    lock = asyncio.Lock()

    async def _run_one(row: dict[str, Any]) -> None:
        rid = row["id"]
        if rid in done_map:
            return
        async with sem:
            rec = await asyncio.to_thread(
                eval_episode,
                domain=args.domain,
                row=row,
                mode=args.mode,
                base_url=args.base_url,
                api_key=args.api_key,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                cache_entry=cache.get(rid),
                embed_fn=embed_fn,
                judge_fn=judge_fn,
                step_a=not args.no_step_a,
                request_timeout=args.request_timeout,
                compact_recent_turns=args.compact_recent_turns,
                compact_max_chars=args.compact_max_chars,
                seed=args.seed,
                frames_bm25=frames_bm25,
                frames_dense=frames_dense,
                frames_hybrid=frames_hybrid,
                frames_chunk_meta=frames_chunk_meta,
                frames_wiki=frames_wiki,
                frames_wiki_norm=frames_wiki_norm,
            )
            async with lock:
                done_map[rid] = rec
                with res_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                if len(done_map) % 10 == 0 or len(done_map) == len(rows):
                    acc = sum(x["A"] for x in done_map.values()) / len(done_map)
                    gacc = sum(x["G_acc"] for x in done_map.values()) / len(done_map)
                    fr = sum(x["F"] for x in done_map.values()) / len(done_map)
                    print(
                        f"[{args.domain}/{args.mode}] {len(done_map)}/{len(rows)} | "
                        f"Acc={acc:.3f} G-Acc={gacc:.3f} F={fr:.3f} | last={rid} ({rec['wall_s']}s)",
                        flush=True,
                    )

    await asyncio.gather(*[_run_one(r) for r in rows])
    ordered = [done_map[r["id"]] for r in rows if r["id"] in done_map]
    # Rewrite clean deduplicated jsonl
    res_path.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in ordered) + "\n", encoding="utf-8")
    summary = summarize(
        ordered,
        {
            "domain": args.domain,
            "mode": args.mode,
            "model": args.model,
            "step_a": not args.no_step_a,
            "max_tokens": args.max_tokens,
            "request_timeout": args.request_timeout,
            "temperature": args.temperature,
            "seed": args.seed,
            "compact_recent_turns": args.compact_recent_turns,
            "compact_max_chars": args.compact_max_chars,
            "judge_model": args.judge_model if args.domain != "contractnli" else "deterministic",
        },
    )
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"=== DONE {args.domain}/{args.mode} ({out_dir.name}) ===\n" + json.dumps(summary, indent=2), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["qasper", "contractnli", "frames"])
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cache", default="")
    ap.add_argument("--wiki", default="")
    ap.add_argument("--frames-emb-cache", default="")
    ap.add_argument("--mode", required=True, choices=[
        "passive_rag_cite", "active_v35", "active_no_receipts",
        "active_no_python", "active_dense", "active_hybrid",
    ])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--model", required=True)
    ap.add_argument("--embed-url", default="")
    ap.add_argument("--judge-url", default="")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--judge-key", default="EMPTY")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--request-timeout", type=int, default=600)
    ap.add_argument("--no-step-a", action="store_true")
    ap.add_argument("--compact-recent-turns", type=int, default=3)
    ap.add_argument("--compact-max-chars", type=int, default=26000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--output-dir", required=True)
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
