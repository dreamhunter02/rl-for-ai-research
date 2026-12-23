#!/usr/bin/env python3
"""Unified SIGIR/EMNLP/COLM 2027 Verifiable Retrieval Evaluator (v3).

Covers all 5 verifiable collections in one consistent harness:
  - financebench (N=150 full SEC filings, page-level provenance)
  - docfinqa     (N=100 full SEC 10-Ks, chunk-level operand provenance + det_num_acc)
  - contractnli  (N=100 full NDAs, deterministic NLI + clause provenance)
  - qasper       (N=100 full NLP papers, paragraph provenance)
  - frames       (N=100 multi-hop quantitative QA over 492 Wikipedia articles)

Modes:
  - gold_single_turn          : "The Loop Tax" isolated baseline (gold spans in 1 turn)
  - closed_book               : Parametric memorization bound (question only)
  - full_context              : Whole document in context (Document-Length Crossover)
  - passive_rag_cite          : Single-shot Reranked Dense RAG + citations (supports --disable-thinking)
  - generic_react             : Standard bare ReAct agent (search + read + finish, no IRHarness primitives)
  - active_bm25               : Full IRHarness (CPU BM25)
  - active_bm25_rerank        : IRHarness + BM25 -> bge-reranker-v2-m3
  - active_qwen3_rerank       : IRHarness + Qwen3-Embedding-4B -> bge-reranker-v2-m3
  - active_bgem3_hybrid_rerank: IRHarness + bge-m3 (Dense+LearnedSparse) -> bge-reranker-v2-m3
  - active_no_python          : IRHarness without run_python
  - active_no_receipts        : IRHarness without ReceiptLedger (with optional compaction)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SCRATCH = HERE.parent
DATA_V3 = HERE / "data"
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from ir_common_v3 import (
    SUBMIT_NUDGE,
    BGEM3HybridRerankSearcher,
    FastBM25,
    Qwen3DenseRerankSearcher,
    RerankedBM25Searcher,
    UniformResearchMemory,
    chat_sync,
    embed_bgem3_http,
    embed_qwen3_http,
    normalize_packed_messages,
    pack_raw_turns,
    parse_provider_tool_calls,
    parse_tool_arguments,
    rerank_http,
    run_python_sandbox,
)

PID_RE = re.compile(r"\bp\d+\b", re.IGNORECASE)
CID_RE = re.compile(r"\bc\d+\b", re.IGNORECASE)
CHID_RE = re.compile(r"\bch\d+\b", re.IGNORECASE)
PAGE_RE = re.compile(r"\b(?:p|page\s*)(\d+)\b", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?")


def norm_title(t: str) -> str:
    return re.sub(r"\s+", " ", (t or "").strip().replace("_", " ")).lower()


def chunk_text(text: str, chunk_chars: int = 2400, stride: int = 2000) -> list[str]:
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


def det_numeric_match(gold: str, pred: str, rel_tol: float = 0.015) -> int:
    def _extract_nums(s: str) -> list[tuple[float, bool]]:
        out = []
        for m in _NUM_RE.findall(str(s or "")):
            is_pct = m.endswith("%")
            try:
                v = float(m.replace(",", "").rstrip("%"))
                out.append((v, is_pct))
            except Exception:
                pass
        return out

    g_nums = _extract_nums(gold)
    p_nums = _extract_nums(pred)
    if not g_nums or not p_nums:
        return 0
    gv, g_pct = g_nums[0]
    for pv, p_pct in p_nums:
        cands = [pv]
        if g_pct and not p_pct:
            cands.append(pv * 100.0)
        if not g_pct and p_pct:
            cands.append(pv / 100.0)
        for c in cands:
            if abs(gv) < 1e-9:
                if abs(c) < 1e-4:
                    return 1
            elif abs(c - gv) / max(1e-9, abs(gv)) <= rel_tol:
                return 1
    return 0


def grade_cnli(gold: str, pred: str) -> int:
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
        "(allowing minor formatting, rounding within 1.5%, equivalent percentage/decimal representation, or equivalent phrasing, "
        "but rejecting wrong entities, wrong numbers, wrong signs, wrong dates, or unsubstantiated guesses). "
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


def parse_single_turn_answer_and_cites(domain: str, raw_text: str, valid_ids: set[str]) -> tuple[str, list[str]]:
    txt = (raw_text or "").strip()
    ans = txt
    cites: list[str] = []
    m = re.search(r"\{.*\}", txt, re.DOTALL)
    if m:
        try:
            obj = json.loads(m.group(0))
            if isinstance(obj, dict) and "answer" in obj:
                ans = str(obj.get("answer", "")).strip()
                rc = obj.get("citations") or []
                if isinstance(rc, str):
                    rc = [rc]
                if isinstance(rc, list):
                    cites.extend(str(x) for x in rc)
        except Exception:
            pass

    out: list[str] = []
    if domain == "qasper":
        cites.extend(x.lower() for x in PID_RE.findall(txt))
        out = [c.lower() for c in cites if c.lower() in valid_ids]
    elif domain == "contractnli":
        cites.extend(x.lower() for x in CID_RE.findall(txt))
        out = [c.lower() for c in cites if c.lower() in valid_ids]
    elif domain == "financebench":
        for c in cites:
            m2 = re.search(r"(\d+)", str(c))
            if m2 and f"p{int(m2.group(1))}" in valid_ids:
                out.append(f"p{int(m2.group(1))}")
        for m2 in PAGE_RE.findall(txt):
            pid = f"p{int(m2)}"
            if pid in valid_ids:
                out.append(pid)
    elif domain == "docfinqa":
        cites.extend(x.lower() for x in CHID_RE.findall(txt))
        out = [c.lower() for c in cites if c.lower() in valid_ids]
    else:  # frames
        txt_norm = norm_title(txt)
        valid_map = {norm_title(v): v for v in valid_ids}
        for c in cites:
            cn = norm_title(c)
            if cn in valid_map:
                out.append(valid_map[cn])
        for bm in re.findall(r"\[([^\[\]]{2,80})\]", txt):
            bn = norm_title(bm)
            if bn in valid_map:
                out.append(valid_map[bn])
        for vn, orig in valid_map.items():
            if len(vn) >= 4 and vn in txt_norm and orig not in out:
                if any(k in txt.lower() for k in ("source", "cit", "[", "article", "excerpt")):
                    out.append(orig)
    dedup = []
    seen = set()
    for x in out:
        if x not in seen:
            seen.add(x)
            dedup.append(x)
    return ans, dedup


# ---------------------------------------------------------------------------
# Unified Domain Adapter (loads items + per-item units/gold spans/tools)
# ---------------------------------------------------------------------------

def load_domain_dataset(domain: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    meta: dict[str, Any] = {}
    if domain == "financebench":
        items = [json.loads(l) for l in open(DATA_V3 / "financebench_150.jsonl")]
        docs_map = json.loads((DATA_V3 / "financebench_docs.json").read_text())
        meta["docs_map"] = docs_map
        return items, meta
    if domain == "docfinqa":
        items = [json.loads(l) for l in open(DATA_V3 / "docfinqa_100.jsonl")]
        return items, meta
    if domain == "contractnli":
        items = [json.loads(l) for l in open(SCRATCH / "contractnli_N100.jsonl")]
        return items, meta
    if domain == "qasper":
        items = [json.loads(l) for l in open(SCRATCH / "qasper_N100.jsonl")]
        return items, meta
    if domain == "frames":
        items = [json.loads(l) for l in open(SCRATCH / "frames_N100.jsonl")]
        wiki = json.loads((SCRATCH / "wiki_corpus.json").read_text())
        # Build flat chunk index over the 492 Wikipedia articles
        chunk_texts: list[str] = []
        chunk_titles: list[str] = []
        title_to_text: dict[str, str] = {}
        for title, body in wiki.items():
            txt = body["text"] if isinstance(body, dict) else str(body)
            title_to_text[title] = txt
            for ci, ch in enumerate(chunk_text(txt, 2200, 1800)):
                chunk_texts.append(f"[{title} | part {ci}] {ch}")
                chunk_titles.append(title)
        meta["wiki"] = title_to_text
        meta["wiki_norm_map"] = {norm_title(t): t for t in title_to_text}
        meta["chunk_texts"] = chunk_texts
        meta["chunk_titles"] = chunk_titles
        meta["bm25_global"] = FastBM25(chunk_texts)
        return items, meta
    raise ValueError(f"Unknown domain: {domain}")


def get_item_units(domain: str, row: dict[str, Any], meta: dict[str, Any]) -> dict[str, Any]:
    """Return standardized units, gold_ids, gold_texts, full_text, total_chars for any item."""
    if domain == "financebench":
        pages = meta["docs_map"][row["doc_name"]]
        unit_ids = [f"p{i+1}" for i in range(len(pages))]
        unit_texts = [f"[p{i+1}] {p}" for i, p in enumerate(pages)]
        gold_ids = [f"p{p}" for p in row["gold_pages"]]
        gold_texts = []
        for gp in row["gold_pages"]:
            if 1 <= gp <= len(pages):
                gold_texts.append(f"[p{gp}]\n{pages[gp - 1]}")
        if not gold_texts:
            gold_texts = [f"[p1]\n{t}" for t in row.get("gold_evidence_texts", [])]
        full_text = "\n\n".join(unit_texts)
        return {
            "unit_ids": unit_ids,
            "unit_texts": unit_texts,
            "raw_units": pages,
            "gold_ids": gold_ids,
            "gold_texts": gold_texts,
            "full_text": full_text,
            "total_chars": row["total_chars"],
            "header": f"SEC Filing: {row['doc_name']} ({row['company']}, {len(pages)} pages, {row['total_chars']:,} chars)",
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "is_numeric": bool(row.get("is_numeric", False)),
            "read_tool": "read_pages",
            "read_arg": "page_numbers",
            "cite_example": "['p42', 'p43']",
        }

    if domain == "docfinqa":
        chunks = chunk_text(row["context"], 2400, 2000)
        unit_ids = [f"ch{i}" for i in range(len(chunks))]
        unit_texts = [f"[ch{i}] {c}" for i, c in enumerate(chunks)]
        raw_ops = [op for op in (row.get("program_operands") or []) if op not in ("100", "1000", "1000000", "10", "12")]
        ans_nums = [n.replace(",", "").rstrip("%") for n in _NUM_RE.findall(str(row.get("gold_answer", ""))) if len(n.replace(",", "").replace(".", "").rstrip("%")) >= 2]
        operands = raw_ops or ans_nums
        scored = []
        for i, c in enumerate(chunks):
            cn = c.replace(",", "")
            hits = sum(1 for op in operands if op.replace(",", "") in cn)
            if hits > 0:
                scored.append((hits, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        gold_idxs = []
        covered = set()
        for hits, i in scored:
            cn = chunks[i].replace(",", "")
            new_ops = {op for op in operands if op.replace(",", "") in cn} - covered
            if new_ops or not gold_idxs:
                gold_idxs.append(i)
                covered |= {op for op in operands if op.replace(",", "") in cn}
            if len(gold_idxs) >= 3 and len(covered) >= len(operands):
                break
        if not gold_idxs:
            bm = FastBM25(chunks)
            gold_idxs = [i for i, _ in bm.search(row["question"] + " " + str(row["gold_answer"]), top_k=3)]
        gold_ids = [f"ch{i}" for i in gold_idxs]
        gold_texts = [f"[ch{i}]\n{chunks[i]}" for i in gold_idxs]
        return {
            "unit_ids": unit_ids,
            "unit_texts": unit_texts,
            "raw_units": chunks,
            "gold_ids": gold_ids,
            "gold_texts": gold_texts,
            "full_text": "\n\n".join(unit_texts),
            "total_chars": row["total_chars"],
            "header": f"SEC 10-K Document ({len(chunks)} chunks, {row['total_chars']:,} chars)",
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "is_numeric": True,
            "operands": operands,
            "read_tool": "read_chunks",
            "read_arg": "chunk_ids",
            "cite_example": "['ch12', 'ch13']",
        }

    if domain == "contractnli":
        raw_clauses = row["clauses"]
        clauses = [c["text"] if isinstance(c, dict) else str(c) for c in raw_clauses]
        unit_ids = [c["cid"].lower() if isinstance(c, dict) and "cid" in c else f"c{i}" for i, c in enumerate(raw_clauses)]
        unit_texts = [f"[{uid}] {txt}" for uid, txt in zip(unit_ids, clauses)]
        raw_g = row.get("gold_cids") or row.get("gold_clauses") or row.get("gold_ids") or []
        gold_ids = [f"c{g}" if isinstance(g, int) else str(g).lower() for g in raw_g]
        uid_to_txt = dict(zip(unit_ids, clauses))
        gold_texts = [f"[{gid}]\n{uid_to_txt[gid]}" for gid in gold_ids if gid in uid_to_txt]
        full_text = "\n\n".join(unit_texts)
        q_text = row.get("question") or f"Does this NDA entail or contradict the hypothesis? Reply Entailment or Contradiction.\nHypothesis: {row['hypothesis']}"
        return {
            "unit_ids": unit_ids,
            "unit_texts": unit_texts,
            "raw_units": clauses,
            "gold_ids": gold_ids,
            "gold_texts": gold_texts,
            "full_text": full_text,
            "total_chars": len(full_text),
            "header": f"Legal NDA ({len(clauses)} clauses, {len(full_text):,} chars)",
            "question": q_text,
            "gold_answer": row["gold_answer"],
            "is_numeric": False,
            "read_tool": "read_clauses",
            "read_arg": "clause_ids",
            "cite_example": "['c14', 'c15']",
        }

    if domain == "qasper":
        raw_paras = row["paragraphs"]
        paras = [
            (f"[{p['section']}] {p['text']}" if isinstance(p, dict) and p.get("section") else (p["text"] if isinstance(p, dict) else str(p)))
            for p in raw_paras
        ]
        unit_ids = [p["pid"].lower() if isinstance(p, dict) and "pid" in p else f"p{i}" for i, p in enumerate(raw_paras)]
        unit_texts = [f"[{uid}] {txt}" for uid, txt in zip(unit_ids, paras)]
        raw_g = row.get("gold_pids") or row.get("gold_paragraphs") or row.get("gold_ids") or []
        gold_ids = [f"p{g}" if isinstance(g, int) else str(g).lower() for g in raw_g]
        uid_to_txt = dict(zip(unit_ids, paras))
        gold_texts = [f"[{gid}]\n{uid_to_txt[gid]}" for gid in gold_ids if gid in uid_to_txt]
        full_text = "\n\n".join(unit_texts)
        return {
            "unit_ids": unit_ids,
            "unit_texts": unit_texts,
            "raw_units": paras,
            "gold_ids": gold_ids,
            "gold_texts": gold_texts,
            "full_text": full_text,
            "total_chars": len(full_text),
            "header": f"Scientific Paper: {row.get('title', 'NLP Paper')} ({len(paras)} paragraphs, {len(full_text):,} chars)",
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "is_numeric": False,
            "read_tool": "read_paragraphs",
            "read_arg": "paragraph_ids",
            "cite_example": "['p4', 'p12']",
        }

    if domain == "frames":
        raw_g = row.get("gold_titles") or row.get("gold_ids") or []
        wiki_norm = meta["wiki_norm_map"]
        wiki = meta["wiki"]
        gold_ids = [wiki_norm.get(norm_title(t), t) for t in raw_g]
        gold_texts = []
        for gt in gold_ids:
            txt = wiki.get(gt, "")
            if txt:
                # Cap per gold article to 14k chars so multi-article gold packs cleanly into single-turn prompt
                gold_texts.append(f"[{gt}]\n{txt[:14000]}")
        total_chars = sum(len(wiki.get(gt, "")) for gt in gold_ids)
        return {
            "unit_ids": list(wiki.keys()),
            "unit_texts": meta["chunk_texts"],
            "raw_units": None,
            "gold_ids": gold_ids,
            "gold_texts": gold_texts,
            "full_text": "",  # Multi-article corpus (492 articles = ~12M chars) does not fit in single context
            "total_chars": 12_000_000,
            "gold_chars": total_chars,
            "header": "Wikipedia Knowledge Base (492 cached articles, 6,774 chunks)",
            "question": row["question"],
            "gold_answer": row["gold_answer"],
            "is_numeric": bool(row.get("is_quant", False)),
            "read_tool": "read_article",
            "read_arg": "title",
            "cite_example": "['Article Title 1', 'Article Title 2']",
        }
    raise ValueError(domain)


def compute_evidence_metrics(domain: str, gold_ids: list[str], retrieved_ids: set[str], cited_ids: list[str], meta: dict[str, Any], row: dict[str, Any], uinfo: dict[str, Any]) -> dict[str, Any]:
    if domain == "frames":
        gset = {norm_title(x) for x in gold_ids}
        rset = {norm_title(x) for x in retrieved_ids}
        cset = {norm_title(x) for x in cited_ids}
    else:
        gset = {str(x).lower() for x in gold_ids}
        rset = {str(x).lower() for x in retrieved_ids}
        cset = {str(x).lower() for x in cited_ids}

    if domain == "docfinqa" and uinfo.get("operands"):
        ops = [op.replace(",", "") for op in uinfo["operands"]]
        raw = uinfo["raw_units"]
        ret_text = " ".join(raw[int(rid[2:])] for rid in rset if rid.startswith("ch") and rid[2:].isdigit() and int(rid[2:]) < len(raw)).replace(",", "")
        cit_text = " ".join(raw[int(cid[2:])] for cid in cset if cid.startswith("ch") and cid[2:].isdigit() and int(cid[2:]) < len(raw)).replace(",", "")
        e_hits = sum(1 for op in ops if op in ret_text)
        g_hits = sum(1 for op in ops if op in cit_text)
        e_recall = e_hits / max(1, len(ops))
        e_hit = 1 if e_hits > 0 else 0
        auth_cites = cset & rset
        g_hit = 1 if (auth_cites and (g_hits > 0 or bool(auth_cites & gset))) else 0
        return {"E_hit": e_hit, "E_recall": round(e_recall, 4), "E_full": 1 if e_recall >= 0.999 else 0, "G_hit": g_hit}

    if not gset:
        return {"E_hit": 1, "E_recall": 1.0, "E_full": 1, "G_hit": 1 if cset else 0}
    inter_e = gset & rset
    e_recall = len(inter_e) / len(gset)
    e_hit = 1 if inter_e else 0
    # Authentic provenance: cited ID must be both retrieved AND a gold unit
    auth_cites = cset & rset
    g_hit = 1 if (auth_cites & gset) else 0
    return {"E_hit": e_hit, "E_recall": round(e_recall, 4), "E_full": 1 if e_recall >= 0.999 else 0, "G_hit": g_hit}


def build_tools(domain: str, uinfo: dict[str, Any], with_python: bool, with_receipts: bool, generic_react: bool = False) -> list[dict[str, Any]]:
    read_tool = uinfo["read_tool"]
    read_arg = uinfo["read_arg"]
    if generic_react:
        search_desc = "Search the document(s) for relevant snippets."
        cit_desc = f"Source IDs supporting your answer (e.g., {uinfo['cite_example']})."
    else:
        search_desc = "Search for relevant units matching your keyword queries (returns top-5 ranked snippets)."
        cit_desc = (
            f"Exact verified unit IDs from the Receipt Ledger (e.g., {uinfo['cite_example']})."
            if with_receipts else f"Exact unit IDs (e.g., {uinfo['cite_example']}) supporting your answer."
        )

    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "bm25_search" if not generic_react else "search",
                "description": search_desc,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_list": {"type": "array", "items": {"type": "string"}, "description": "1-3 concise search queries."},
                        "top_k": {"type": "integer", "default": 5},
                    },
                    "required": ["query_list"],
                },
            },
        }
    ]
    if domain == "frames":
        tools.append({
            "type": "function",
            "function": {
                "name": read_tool,
                "description": "Read a Wikipedia article by exact title (returns bounded text excerpt; specify start_char to read further).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "title": {"type": "string"},
                        "start_char": {"type": "integer", "default": 0},
                    },
                    "required": ["title"],
                },
            },
        })
    else:
        tools.append({
            "type": "function",
            "function": {
                "name": read_tool,
                "description": f"Read full verbatim text of specific unit IDs (e.g., {uinfo['cite_example']}, up to 4 per call).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        read_arg: {"type": "array", "items": {"type": "string"}},
                    },
                    "required": [read_arg],
                },
            },
        })

    if with_python and not generic_react:
        tools.append({
            "type": "function",
            "function": {
                "name": "run_python",
                "description": "Execute short Python code in an isolated sandbox for exact arithmetic, percentages, ratios, or date differences.",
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
            "description": "Submit your final verified answer and supporting citations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}, "description": cit_desc},
                },
                "required": ["answer", "citations"],
            },
        },
    })
    return tools


def build_item_searcher(domain: str, mode: str, uinfo: dict[str, Any], meta: dict[str, Any], args: argparse.Namespace, embed_cache: dict[str, Any]):
    """Build per-item or shared searcher holding top_k=5 and snippet size strictly constant."""
    docs = uinfo["unit_texts"]
    if mode in ("active_bm25", "generic_react", "active_no_python", "active_no_receipts"):
        return meta["bm25_global"] if domain == "frames" else FastBM25(docs)
    if mode == "active_bm25_rerank":
        if domain == "frames":
            s = RerankedBM25Searcher.__new__(RerankedBM25Searcher)
            s.docs = docs
            s.bm25 = meta["bm25_global"]
            s.rerank_url = args.rerank_url
            s.pool_k = 20
            s.index_s = 0.0
            s.search_s = 0.0
            s.gpu_ms = 0.0
            return s
        return RerankedBM25Searcher(docs, args.rerank_url, pool_k=20)
    if mode == "active_qwen3_rerank":
        key = "frames_global" if domain == "frames" else uinfo["cache_key"]
        pre = embed_cache.get(key)
        return Qwen3DenseRerankSearcher(docs, args.qwen3_embed_url, args.rerank_url, precomputed_vecs=pre, pool_k=20)
    if mode == "active_bgem3_hybrid_rerank":
        key = "frames_global" if domain == "frames" else uinfo["cache_key"]
        pre = embed_cache.get(key)
        pre_d = pre["dense"] if isinstance(pre, dict) else None
        pre_s = pre["sparse"] if isinstance(pre, dict) else None
        return BGEM3HybridRerankSearcher(docs, args.bgem3_embed_url, args.rerank_url, precomputed_dense=pre_d, precomputed_sparse=pre_s, pool_k=20)
    return meta["bm25_global"] if domain == "frames" else FastBM25(docs)


def run_single_turn_mode(
    domain: str,
    mode: str,
    row: dict[str, Any],
    uinfo: dict[str, Any],
    meta: dict[str, Any],
    args: argparse.Namespace,
    judge_fn,
    embed_cache: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    valid_ids = set(uinfo["unit_ids"])
    retrieved_ids: set[str] = set()
    search_s = 0.0
    gpu_ms = 0.0
    fits_in_context = True

    if mode == "closed_book":
        sys_p = "Answer the question concisely and accurately from your knowledge. Reply ONLY with strict JSON: {\"answer\": \"...\", \"citations\": []}."
        usr_p = f"Question: {uinfo['question']}"
    elif mode == "gold_single_turn":
        # THE LOOP TAX BASELINE: exact gold evidence handed directly in 1 turn
        retrieved_ids = set(uinfo["gold_ids"])
        ev_block = "\n\n---\n\n".join(uinfo["gold_texts"])
        sys_p = (
            "You are given the exact verified evidence excerpt(s) needed to answer the question. "
            "Compute carefully and reply ONLY with strict JSON: "
            f'{{"answer": "<concise exact answer>", "citations": {uinfo["cite_example"]}}}.'
        )
        usr_p = f"{uinfo['header']}\n\nEvidence:\n{ev_block}\n\nQuestion: {uinfo['question']}"
    elif mode == "full_context":
        if domain == "frames" or uinfo["total_chars"] > args.full_context_max_chars:
            fits_in_context = False
            return {
                "id": row["id"], "domain": domain, "mode": mode, "question": uinfo["question"],
                "gold_answer": uinfo["gold_answer"], "gold_ids": uinfo["gold_ids"],
                "pred_answer": "", "cited_ids": [], "total_chars": uinfo["total_chars"],
                "fits_in_context": False, "termination_reason": "context_overflow", "error": None,
                "F": 0, "E_hit": 0, "E_recall": 0.0, "E_full": 0, "A": 0, "det_num_acc": 0,
                "G_hit": 0, "G_acc": 0, "judge_reason": "context_overflow",
                "tool_calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
                "wall_s": 0.0, "search_s": 0.0, "gpu_ms": 0.0, "is_numeric": uinfo["is_numeric"],
            }
        retrieved_ids = set(uinfo["unit_ids"])
        sys_p = (
            "You are given the complete document below with unit IDs in brackets. "
            "Answer the question accurately using only the document and cite the exact supporting unit IDs. "
            f'Reply ONLY with strict JSON: {{"answer": "<concise exact answer>", "citations": {uinfo["cite_example"]}}}.'
        )
        usr_p = f"{uinfo['header']}\n\nFull Document:\n{uinfo['full_text']}\n\nQuestion: {uinfo['question']}"
    elif mode == "passive_rag_cite":
        # Single-shot Modern Reranked Dense RAG (Qwen3-Embedding-4B top-20 -> bge-reranker-v2-m3 top-6)
        searcher = build_item_searcher(domain, "active_qwen3_rerank" if args.qwen3_embed_url else "active_bm25_rerank", uinfo, meta, args, embed_cache)
        hits = searcher.search(uinfo["question"], top_k=6)
        search_s = getattr(searcher, "search_s", 0.0)
        gpu_ms = getattr(searcher, "gpu_ms", 0.0)
        excerpts = []
        for idx, _ in hits:
            if domain == "frames":
                title = meta["chunk_titles"][idx]
                retrieved_ids.add(title)
                excerpts.append(meta["chunk_texts"][idx][:2400])
            else:
                uid = uinfo["unit_ids"][idx]
                retrieved_ids.add(uid)
                excerpts.append(uinfo["unit_texts"][idx][:2400])
        sys_p = (
            "You are given the top-6 retrieved excerpts with unit IDs in brackets. "
            "Answer accurately using the excerpts and cite the exact supporting unit IDs. "
            f'Reply ONLY with strict JSON: {{"answer": "<concise exact answer>", "citations": {uinfo["cite_example"]}}}.'
        )
        usr_p = f"{uinfo['header']}\n\nRetrieved Excerpts:\n" + "\n\n".join(excerpts) + f"\n\nQuestion: {uinfo['question']}"
    else:
        raise ValueError(mode)

    enable_thinking = False if args.disable_thinking else None
    term_reason = "finish"
    err = None
    raw_content = ""
    ptoks = ctoks = 0
    try:
        resp = chat_sync(
            args.base_url, args.api_key, args.model,
            [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            timeout=args.request_timeout,
            seed=args.seed,
            enable_thinking=enable_thinking,
        )
        ch = resp["choices"][0]
        finish_reason = ch.get("finish_reason", "")
        raw_content = (ch.get("message", {}).get("content") or "").strip()
        usage = resp.get("usage") or {}
        ptoks = int(usage.get("prompt_tokens", 0) or 0)
        ctoks = int(usage.get("completion_tokens", 0) or 0)
        if finish_reason == "length" and not raw_content:
            term_reason = "generation_token_limit"
        elif finish_reason == "length":
            term_reason = "generation_token_limit"
    except Exception as exc:
        err = f"{type(exc).__name__}:{str(exc)[:160]}"
        term_reason = "api_error"

    finished = 1 if (term_reason == "finish" and bool(raw_content)) else 0
    ans, cites = parse_single_turn_answer_and_cites(domain, raw_content, valid_ids) if raw_content else ("", [])
    ev = compute_evidence_metrics(domain, uinfo["gold_ids"], retrieved_ids, cites, meta, row, uinfo)

    if finished and ans:
        if domain == "contractnli":
            acc = grade_cnli(uinfo["gold_answer"], ans)
            jreason = "deterministic"
        elif args.skip_judge:
            acc = -1
            jreason = "pending_judge"
        else:
            jr = judge_fn(uinfo["question"], uinfo["gold_answer"], ans)
            acc = 1 if jr["correct"] else 0
            jreason = jr["reason"]
    else:
        acc = 0
        jreason = term_reason
    det_num = det_numeric_match(uinfo["gold_answer"], ans) if (finished and ans and uinfo["is_numeric"]) else 0
    g_acc = (1 if (finished and acc == 1 and ev["G_hit"]) else 0) if acc >= 0 else -1

    return {
        "id": row["id"], "domain": domain, "mode": mode, "question": uinfo["question"],
        "gold_answer": uinfo["gold_answer"], "gold_ids": uinfo["gold_ids"],
        "pred_answer": ans[:1200], "cited_ids": cites, "total_chars": uinfo["total_chars"],
        "fits_in_context": fits_in_context, "termination_reason": term_reason, "error": err,
        "F": finished, "E_hit": ev["E_hit"], "E_recall": ev["E_recall"], "E_full": ev["E_full"],
        "A": acc, "det_num_acc": det_num, "G_hit": ev["G_hit"], "G_acc": g_acc, "judge_reason": jreason,
        "tool_calls": 0, "python_calls": 0, "receipt_count": 0,
        "prompt_tokens": ptoks, "completion_tokens": ctoks,
        "wall_s": round(time.perf_counter() - t0, 3), "search_s": round(search_s, 4), "gpu_ms": round(gpu_ms, 3),
        "is_numeric": uinfo["is_numeric"],
    }


def run_active_episode(
    domain: str,
    mode: str,
    row: dict[str, Any],
    uinfo: dict[str, Any],
    meta: dict[str, Any],
    args: argparse.Namespace,
    judge_fn,
    embed_cache: dict[str, Any],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    is_react = (mode == "generic_react")
    with_python = (not is_react) and (mode != "active_no_python") and (domain in ("financebench", "docfinqa", "frames", "qasper")) and (not args.no_python)
    with_receipts = (not is_react) and (mode != "active_no_receipts") and (not args.no_receipts)
    use_step_a = (not is_react) and args.step_a

    searcher = build_item_searcher(domain, mode, uinfo, meta, args, embed_cache)
    tools = build_tools(domain, uinfo, with_python=with_python, with_receipts=with_receipts, generic_react=is_react)
    finish_only_tools = [t for t in tools if t["function"]["name"] == "finish"]
    search_tool_name = "search" if is_react else "bm25_search"
    read_tool_name = uinfo["read_tool"]
    read_arg_name = uinfo["read_arg"]

    if is_react:
        sys_p = (
            f"You are a helpful ReAct research assistant working on: {uinfo['header']}. "
            f"Use `{search_tool_name}` and `{read_tool_name}` to find the evidence, then call `finish` with your answer and supporting unit IDs."
        )
    else:
        py_hint = " Use `run_python` for any multi-step arithmetic, ratios, percentages, or date math." if with_python else ""
        rec_hint = " Every read unit is pinned verbatim in the Citable Evidence Ledger; cite exact unit IDs in `finish`." if with_receipts else " Cite exact unit IDs in `finish`."
        sys_p = (
            f"You are a precision verifiable retrieval agent operating on {uinfo['header']}. "
            f"Search via `{search_tool_name}`, inspect full verbatim evidence via `{read_tool_name}` (up to 4 units per call),{py_hint}{rec_hint} "
            f"Budget: at most {args.max_calls} tool calls. Always conclude by calling `finish` with your exact answer and verified citations."
        )

    initial = [
        {"role": "system", "content": sys_p},
        {"role": "user", "content": f"Question: {uinfo['question']}"},
    ]
    mem = UniformResearchMemory(uinfo["question"]) if with_receipts else None
    turns: list[list[dict[str, Any]]] = []
    retrieved_ids: set[str] = set()
    read_ids_seen: set[str] = set()
    search_sigs_seen: set[str] = set()
    turn_log: list[dict[str, Any]] = []

    calls_used = 0
    python_calls = 0
    ptoks = ctoks = 0
    final_ans = ""
    final_cites: list[str] = []
    term_reason = "tool_call_limit"
    err = None
    compaction_triggered = False
    max_dropped_turns = 0
    enable_thinking = False if args.disable_thinking else None

    def _current_e():
        ev_now = compute_evidence_metrics(domain, uinfo["gold_ids"], retrieved_ids, [], meta, row, uinfo)
        return ev_now["E_hit"], ev_now["E_recall"], ev_now["E_full"]

    def _exec_tool(name: str, targs: dict[str, Any]) -> tuple[str, dict[str, Any], bool, bool]:
        nonlocal python_calls
        is_dup = False
        is_reread = False
        if name == search_tool_name:
            qlist = targs.get("query_list") or ([targs["query"]] if targs.get("query") else [])
            if isinstance(qlist, str):
                qlist = [qlist]
            qlist = [str(q).strip() for q in qlist if str(q).strip()][:3]
            sig = "|".join(sorted(q.lower() for q in qlist))
            is_dup = sig in search_sigs_seen
            search_sigs_seen.add(sig)
            top_k = min(5, max(1, int(targs.get("top_k", 5) or 5)))
            hits_out = []
            seen_idx = set()
            for q in qlist:
                for idx, sc in searcher.search(q, top_k=top_k):
                    if idx in seen_idx:
                        continue
                    seen_idx.add(idx)
                    if domain == "frames":
                        title = meta["chunk_titles"][idx]
                        snippet = meta["chunk_texts"][idx][:420]
                        hits_out.append({"title": title, "score": round(sc, 3), "snippet": snippet})
                    else:
                        uid = uinfo["unit_ids"][idx]
                        snippet = uinfo["unit_texts"][idx][:420]
                        hits_out.append({"id": uid, "score": round(sc, 3), "snippet": snippet})
            return json.dumps({"hits": hits_out[:top_k * 2]}, ensure_ascii=False), {"tool": name}, is_dup, False

        if name == read_tool_name:
            if domain == "frames":
                title_q = str(targs.get("title", "")).strip()
                start_c = max(0, int(targs.get("start_char", 0) or 0))
                matched = meta["wiki_norm_map"].get(norm_title(title_q))
                if not matched:
                    # Fuzzy fallback on exact substring
                    nq = norm_title(title_q)
                    for nt, orig in meta["wiki_norm_map"].items():
                        if nq and (nq in nt or nt in nq):
                            matched = orig
                            break
                if not matched:
                    return json.dumps({"error": f"Article not found: {title_q}"}), {"tool": name}, False, False
                key = f"{matched}:{start_c}"
                is_reread = matched in read_ids_seen
                is_dup = key in read_ids_seen
                read_ids_seen.add(matched)
                read_ids_seen.add(key)
                retrieved_ids.add(matched)
                txt = meta["wiki"][matched][start_c : start_c + 4500]
                return json.dumps({"title": matched, "start_char": start_c, "text": txt}, ensure_ascii=False), {"tool": name, "source_id": matched}, is_dup, is_reread
            else:
                req_ids = targs.get(read_arg_name) or []
                if isinstance(req_ids, (str, int)):
                    req_ids = [str(req_ids)]
                req_ids = [str(x).strip() for x in req_ids][:4]
                out_units = []
                raw = uinfo["raw_units"]
                any_reread = False
                for rid in req_ids:
                    m = re.search(r"\d+", rid)
                    if not m:
                        continue
                    num = int(m.group(0))
                    if domain == "financebench":
                        idx = num - 1
                        norm_id = f"p{num}"
                    elif domain == "docfinqa":
                        idx = num
                        norm_id = f"ch{num}"
                    elif domain == "contractnli":
                        idx = num
                        norm_id = f"c{num}"
                    else:
                        idx = num
                        norm_id = f"p{num}"
                    if 0 <= idx < len(raw):
                        if norm_id in read_ids_seen:
                            any_reread = True
                        read_ids_seen.add(norm_id)
                        retrieved_ids.add(norm_id)
                        out_units.append({"id": norm_id, "text": raw[idx][:3200]})
                return json.dumps({"units": out_units}, ensure_ascii=False), {"tool": name, "source_id": [u["id"] for u in out_units]}, False, any_reread

        if name == "run_python":
            python_calls += 1
            res = run_python_sandbox(str(targs.get("code", "")))
            return json.dumps(res, ensure_ascii=False), {"tool": name}, False, False

        return json.dumps({"error": f"Unknown tool {name}"}), {"tool": name}, False, False

    def _pack_msgs() -> list[dict[str, Any]]:
        nonlocal compaction_triggered, max_dropped_turns
        if with_receipts and mem is not None:
            msgs = mem.pack(
                initial, turns,
                calls_used=calls_used, max_calls=args.max_calls,
                recent_turns=args.compact_recent_turns,
                max_chars=args.compact_max_chars,
                include_state=True,
            )
            compaction_triggered = mem.compaction_triggered
            max_dropped_turns = mem.max_dropped_turns
            return normalize_packed_messages(msgs)
        msgs, comp, drop = pack_raw_turns(
            initial, turns,
            recent_turns=args.compact_recent_turns,
            max_chars=args.compact_max_chars,
        )
        if comp:
            compaction_triggered = True
            max_dropped_turns = max(max_dropped_turns, drop)
        return normalize_packed_messages(msgs)

    finished = 0
    step_a_attempted = False
    for step_idx in range(args.max_calls + 2):
        if calls_used >= args.max_calls:
            if use_step_a and not step_a_attempted:
                step_a_attempted = True
                msgs = _pack_msgs()
                msgs.append({"role": "user", "content": SUBMIT_NUDGE})
                try:
                    resp = chat_sync(
                        args.base_url, args.api_key, args.model, msgs,
                        tools=finish_only_tools, tool_choice="required",
                        temperature=args.temperature, max_tokens=args.max_tokens,
                        timeout=args.request_timeout, seed=args.seed, enable_thinking=enable_thinking,
                    )
                    u = resp.get("usage") or {}
                    ptoks += int(u.get("prompt_tokens", 0) or 0)
                    ctoks += int(u.get("completion_tokens", 0) or 0)
                    msg = resp["choices"][0]["message"]
                    tcs = msg.get("tool_calls") or parse_provider_tool_calls(msg.get("content") or "", calls_used)
                    for tc in tcs:
                        if tc["function"]["name"] == "finish":
                            ta, _ = parse_tool_arguments(tc["function"].get("arguments"))
                            if ta:
                                final_ans = str(ta.get("answer", "")).strip()
                                rc = ta.get("citations") or []
                                final_cites = [str(x) for x in (rc if isinstance(rc, list) else [rc])]
                                finished = 1
                                term_reason = "finish_step_a"
                                break
                except Exception as exc:
                    err = f"step_a_err:{type(exc).__name__}:{str(exc)[:120]}"
            break

        msgs = _pack_msgs()
        try:
            resp = chat_sync(
                args.base_url, args.api_key, args.model, msgs,
                tools=tools, tool_choice="auto",
                temperature=args.temperature, max_tokens=args.max_tokens,
                timeout=args.request_timeout, seed=args.seed, enable_thinking=enable_thinking,
            )
        except Exception as exc:
            err = f"{type(exc).__name__}:{str(exc)[:160]}"
            term_reason = "api_error"
            break

        u = resp.get("usage") or {}
        step_pt = int(u.get("prompt_tokens", 0) or 0)
        step_ct = int(u.get("completion_tokens", 0) or 0)
        ptoks += step_pt
        ctoks += step_ct

        ch = resp["choices"][0]
        fr = ch.get("finish_reason", "")
        msg = ch.get("message", {})
        content = msg.get("content") or ""
        tcs = msg.get("tool_calls") or parse_provider_tool_calls(content, calls_used)

        if not tcs:
            if fr == "length":
                term_reason = "generation_token_limit"
                eh, er, ef = _current_e()
                turn_log.append({"turn": step_idx + 1, "tool": "TRUNCATED", "E_hit": eh, "E_recall": er, "E_full": ef, "is_dup": False, "is_reread": False, "ctoks": step_ct})
                break
            # Prose reply without finish -> trigger Step A if enabled
            if use_step_a and not step_a_attempted:
                step_a_attempted = True
                turns.append([{"role": "assistant", "content": content[:2000]}, {"role": "user", "content": SUBMIT_NUDGE}])
                msgs2 = _pack_msgs()
                try:
                    resp2 = chat_sync(
                        args.base_url, args.api_key, args.model, msgs2,
                        tools=finish_only_tools, tool_choice="required",
                        temperature=args.temperature, max_tokens=args.max_tokens,
                        timeout=args.request_timeout, seed=args.seed, enable_thinking=enable_thinking,
                    )
                    u2 = resp2.get("usage") or {}
                    ptoks += int(u2.get("prompt_tokens", 0) or 0)
                    ctoks += int(u2.get("completion_tokens", 0) or 0)
                    msg2 = resp2["choices"][0]["message"]
                    tcs2 = msg2.get("tool_calls") or parse_provider_tool_calls(msg2.get("content") or "", calls_used)
                    for tc in tcs2:
                        if tc["function"]["name"] == "finish":
                            ta, _ = parse_tool_arguments(tc["function"].get("arguments"))
                            if ta:
                                final_ans = str(ta.get("answer", "")).strip()
                                rc = ta.get("citations") or []
                                final_cites = [str(x) for x in (rc if isinstance(rc, list) else [rc])]
                                finished = 1
                                term_reason = "finish_step_a_prose"
                                break
                except Exception as exc:
                    err = f"step_a_prose_err:{type(exc).__name__}:{str(exc)[:120]}"
                if not finished:
                    term_reason = "assistant_without_finish"
                break
            term_reason = "assistant_without_finish"
            eh, er, ef = _current_e()
            turn_log.append({"turn": step_idx + 1, "tool": "PROSE_EXIT", "E_hit": eh, "E_recall": er, "E_full": ef, "is_dup": False, "is_reread": False, "ctoks": step_ct})
            break

        # Process tool calls
        turn_msgs: list[dict[str, Any]] = [{"role": "assistant", "content": content, "tool_calls": tcs}]
        for tc in tcs:
            fn = tc["function"]["name"]
            ta, parse_err = parse_tool_arguments(tc["function"].get("arguments"))
            if fn == "finish":
                if ta:
                    final_ans = str(ta.get("answer", "")).strip()
                    rc = ta.get("citations") or []
                    final_cites = [str(x) for x in (rc if isinstance(rc, list) else [rc])]
                finished = 1 if final_ans else 0
                term_reason = "finish" if finished else "empty_finish"
                eh, er, ef = _current_e()
                turn_log.append({"turn": step_idx + 1, "tool": "finish", "E_hit": eh, "E_recall": er, "E_full": ef, "is_dup": False, "is_reread": False, "ctoks": step_ct})
                break
            calls_used += 1
            if parse_err or ta is None:
                res_str = json.dumps({"error": f"Invalid tool arguments: {parse_err}"})
                meta_d = {"tool": fn}
                is_dup = is_reread = False
            else:
                res_str, meta_d, is_dup, is_reread = _exec_tool(fn, ta)
            if with_receipts and mem is not None:
                mem.record_tool_result(fn, ta or {}, res_str, meta_d)
            turn_msgs.append({"role": "tool", "tool_call_id": tc.get("id", f"call_{calls_used}"), "content": res_str})
            eh, er, ef = _current_e()
            turn_log.append({"turn": step_idx + 1, "tool": fn, "E_hit": eh, "E_recall": er, "E_full": ef, "is_dup": is_dup, "is_reread": is_reread, "ctoks": step_ct})
        turns.append(turn_msgs)
        if finished or term_reason == "empty_finish":
            break

    # Normalize citations against valid IDs
    valid_ids = set(uinfo["unit_ids"])
    norm_cites: list[str] = []
    if domain == "financebench":
        for c in final_cites:
            m2 = re.search(r"(\d+)", str(c))
            if m2 and f"p{int(m2.group(1))}" in valid_ids:
                norm_cites.append(f"p{int(m2.group(1))}")
    elif domain == "frames":
        vmap = meta["wiki_norm_map"]
        for c in final_cites:
            matched = vmap.get(norm_title(c))
            if matched:
                norm_cites.append(matched)
    else:
        for c in final_cites:
            cl = str(c).strip().lower()
            if cl in valid_ids:
                norm_cites.append(cl)
    norm_cites = list(dict.fromkeys(norm_cites))

    ev = compute_evidence_metrics(domain, uinfo["gold_ids"], retrieved_ids, norm_cites, meta, row, uinfo)
    if finished and final_ans:
        if domain == "contractnli":
            acc = grade_cnli(uinfo["gold_answer"], final_ans)
            jreason = "deterministic"
        elif args.skip_judge:
            acc = -1
            jreason = "pending_judge"
        else:
            jr = judge_fn(uinfo["question"], uinfo["gold_answer"], final_ans)
            acc = 1 if jr["correct"] else 0
            jreason = jr["reason"]
    else:
        acc = 0
        jreason = term_reason

    det_num = det_numeric_match(uinfo["gold_answer"], final_ans) if (finished and final_ans and uinfo["is_numeric"]) else 0
    g_acc = (1 if (finished and acc == 1 and ev["G_hit"]) else 0) if acc >= 0 else -1

    # Evidence-to-Finish waste-turn statistics
    first_hit_turn = next((t["turn"] for t in turn_log if t["E_hit"] == 1), None)
    full_gold_turn = next((t["turn"] for t in turn_log if t["E_full"] == 1), None)
    post_gold = [t for t in turn_log if full_gold_turn is not None and t["turn"] > full_gold_turn and t["tool"] != "finish"]
    post_gold_turns = len(post_gold)
    post_gold_dup_searches = sum(1 for t in post_gold if t["is_dup"])
    post_gold_rereads = sum(1 for t in post_gold if t["is_reread"])

    return {
        "id": row["id"], "domain": domain, "mode": mode, "question": uinfo["question"],
        "gold_answer": uinfo["gold_answer"], "gold_ids": uinfo["gold_ids"],
        "pred_answer": final_ans[:1200], "cited_ids": norm_cites,
        "retrieved_ids_count": len(retrieved_ids), "total_chars": uinfo["total_chars"],
        "termination_reason": term_reason, "error": err,
        "F": finished, "E_hit": ev["E_hit"], "E_recall": ev["E_recall"], "E_full": ev["E_full"],
        "A": acc, "det_num_acc": det_num, "G_hit": ev["G_hit"], "G_acc": g_acc, "judge_reason": jreason,
        "tool_calls": calls_used, "python_calls": python_calls,
        "receipt_count": len(mem.receipts) if mem is not None else 0,
        "compaction_triggered": compaction_triggered, "max_dropped_turns": max_dropped_turns,
        "first_gold_hit_turn": first_hit_turn, "full_gold_turn": full_gold_turn,
        "post_gold_turns": post_gold_turns, "post_gold_dup_searches": post_gold_dup_searches,
        "post_gold_rereads": post_gold_rereads, "turn_log": turn_log,
        "prompt_tokens": ptoks, "completion_tokens": ctoks,
        "wall_s": round(time.perf_counter() - t0, 3),
        "search_s": round(getattr(searcher, "search_s", 0.0), 4),
        "gpu_ms": round(getattr(searcher, "gpu_ms", 0.0), 3),
        "is_numeric": uinfo["is_numeric"],
    }


def precompute_embeddings_if_needed(domain: str, mode: str, items: list[dict[str, Any]], meta: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    """Precompute and disk-cache Qwen3-Embedding-4B or BGE-M3 embeddings so per-turn search is in-process."""
    cache: dict[str, Any] = {}
    need_qwen3 = mode in ("active_qwen3_rerank", "passive_rag_cite") and bool(args.qwen3_embed_url)
    need_bgem3 = mode == "active_bgem3_hybrid_rerank" and bool(args.bgem3_embed_url)
    if not need_qwen3 and not need_bgem3:
        return cache

    cache_dir = DATA_V3 / "emb_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    if domain == "frames":
        texts = meta["chunk_texts"]
        if need_qwen3:
            p = cache_dir / "frames_qwen3_emb4b.npy"
            if p.exists():
                cache["frames_global"] = np.load(p)
            else:
                print(f"[emb] Computing Qwen3-Embedding-4B for FRAMES ({len(texts)} chunks)...", flush=True)
                vecs, gms = embed_qwen3_http(args.qwen3_embed_url, texts, is_query=False)
                np.save(p, vecs)
                print(f"[emb] Saved {p} ({vecs.shape}, gpu_ms={gms:.1f})", flush=True)
                cache["frames_global"] = vecs
        if need_bgem3:
            pd = cache_dir / "frames_bgem3_dense.npy"
            ps = cache_dir / "frames_bgem3_sparse.json"
            if pd.exists() and ps.exists():
                cache["frames_global"] = {"dense": np.load(pd), "sparse": json.loads(ps.read_text())}
            else:
                print(f"[emb] Computing BGE-M3 dense+sparse for FRAMES ({len(texts)} chunks)...", flush=True)
                dvecs, svecs, gms = embed_bgem3_http(args.bgem3_embed_url, texts)
                np.save(pd, dvecs)
                ps.write_text(json.dumps(svecs))
                print(f"[emb] Saved {pd} ({dvecs.shape}, gpu_ms={gms:.1f})", flush=True)
                cache["frames_global"] = {"dense": dvecs, "sparse": svecs}
        return cache

    # Per-document caching (deduped by doc_name for financebench, doc_id/item_id for others)
    tag = "qwen3_emb4b" if need_qwen3 else "bgem3"
    doc_texts_map: dict[str, list[str]] = {}
    for row in items:
        u = get_item_units(domain, row, meta)
        ck = row["doc_name"] if domain == "financebench" else row["id"]
        if ck not in doc_texts_map:
            doc_texts_map[ck] = u["unit_texts"]

    np_path = cache_dir / f"{domain}_{tag}_vecs.npz"
    sp_path = cache_dir / f"{domain}_{tag}_sparse.json"
    if need_qwen3:
        if np_path.exists():
            npz = np.load(np_path)
            for k in npz.files:
                cache[k] = npz[k]
        missing = [k for k in doc_texts_map if k not in cache]
        if missing:
            print(f"[emb] Computing Qwen3-Embedding-4B for {domain} ({len(missing)} docs)...", flush=True)
            t0 = time.perf_counter()
            for idx_k, k in enumerate(missing, 1):
                vecs, _ = embed_qwen3_http(args.qwen3_embed_url, doc_texts_map[k], is_query=False)
                cache[k] = vecs
                if idx_k % 20 == 0 or idx_k == len(missing):
                    print(f"  [{domain}] {idx_k}/{len(missing)} docs embedded ({time.perf_counter()-t0:.1f}s)", flush=True)
            np.savez_compressed(np_path, **cache)
    if need_bgem3:
        dense_map: dict[str, np.ndarray] = {}
        sparse_map: dict[str, list[dict[str, float]]] = {}
        if np_path.exists() and sp_path.exists():
            npz = np.load(np_path)
            for k in npz.files:
                dense_map[k] = npz[k]
            sparse_map = json.loads(sp_path.read_text())
        missing = [k for k in doc_texts_map if k not in dense_map]
        if missing:
            print(f"[emb] Computing BGE-M3 dense+sparse for {domain} ({len(missing)} docs)...", flush=True)
            t0 = time.perf_counter()
            for idx_k, k in enumerate(missing, 1):
                dv, sv, _ = embed_bgem3_http(args.bgem3_embed_url, doc_texts_map[k], )
                dense_map[k] = dv
                sparse_map[k] = sv
                if idx_k % 20 == 0 or idx_k == len(missing):
                    print(f"  [{domain}] {idx_k}/{len(missing)} docs embedded ({time.perf_counter()-t0:.1f}s)", flush=True)
            np.savez_compressed(np_path, **dense_map)
            sp_path.write_text(json.dumps(sparse_map))
        for k in doc_texts_map:
            cache[k] = {"dense": dense_map[k], "sparse": sparse_map[k]}
    return cache


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res_path = out_dir / "results.jsonl"
    sum_path = out_dir / "summary.json"

    items, meta = load_domain_dataset(args.domain)
    if args.limit and args.limit > 0:
        items = items[: args.limit]

    # Resume cleanly
    done_ids: set[str] = set()
    existing_rows: list[dict[str, Any]] = []
    if res_path.exists() and not args.overwrite:
        for line in open(res_path):
            if line.strip():
                r = json.loads(line)
                if r["id"] not in done_ids:
                    done_ids.add(r["id"])
                    existing_rows.append(r)

    pending = [r for r in items if r["id"] not in done_ids]
    print(f"[{args.domain} | {args.mode} | {args.model}] total={len(items)} done={len(done_ids)} pending={len(pending)}", flush=True)

    embed_cache = precompute_embeddings_if_needed(args.domain, args.mode, items, meta, args) if pending else {}
    judge_fn = make_llm_judge(args.judge_url, args.judge_model, args.judge_key)

    sem = asyncio.Semaphore(args.concurrency)
    write_lock = asyncio.Lock()
    single_turn_modes = {"gold_single_turn", "closed_book", "full_context", "passive_rag_cite"}

    async def _worker(row: dict[str, Any]) -> None:
        uinfo = get_item_units(args.domain, row, meta)
        uinfo["cache_key"] = row["doc_name"] if args.domain == "financebench" else row["id"]
        async with sem:
            if args.mode in single_turn_modes:
                rec = await asyncio.to_thread(run_single_turn_mode, args.domain, args.mode, row, uinfo, meta, args, judge_fn, embed_cache)
            else:
                rec = await asyncio.to_thread(run_active_episode, args.domain, args.mode, row, uinfo, meta, args, judge_fn, embed_cache)
        async with write_lock:
            with open(res_path, "a") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            existing_rows.append(rec)
            n = len(existing_rows)
            if n % 25 == 0 or n == len(items):
                acc_m = sum(x["A"] for x in existing_rows) / n * 100
                gacc_m = sum(x["G_acc"] for x in existing_rows) / n * 100
                f_m = sum(x["F"] for x in existing_rows) / n * 100
                e_m = sum(x["E_hit"] for x in existing_rows) / n * 100
                print(f"  [{args.domain}|{args.mode}] {n}/{len(items)} | Acc={acc_m:.1f}% G-Acc={gacc_m:.1f}% F={f_m:.1f}% E={e_m:.1f}%", flush=True)

    if pending:
        await asyncio.gather(*[_worker(r) for r in pending])

    # Deduplicate by id in canonical dataset order and write final summary
    by_id = {r["id"]: r for r in existing_rows}
    ordered = [by_id[r["id"]] for r in items if r["id"] in by_id]
    with open(res_path, "w") as f:
        for r in ordered:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    n = max(1, len(ordered))
    fit_rows = [r for r in ordered if r.get("fits_in_context", True)]
    num_rows = [r for r in ordered if r.get("is_numeric")]
    term_counts: dict[str, int] = {}
    for r in ordered:
        tr = r.get("termination_reason", "unknown")
        term_counts[tr] = term_counts.get(tr, 0) + 1

    # Joint 4-factor exclusive counts
    e0 = sum(1 for r in ordered if r["E_hit"] == 0)
    e1f0 = sum(1 for r in ordered if r["E_hit"] == 1 and r["F"] == 0)
    e1f1a0 = sum(1 for r in ordered if r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 0)
    e1f1a1g0 = sum(1 for r in ordered if r["E_hit"] == 1 and r["F"] == 1 and r["A"] == 1 and r["G_acc"] == 0)
    passed = sum(1 for r in ordered if r["G_acc"] == 1)

    summary = {
        "domain": args.domain, "mode": args.mode, "model": args.model,
        "N": len(ordered), "N_fits": len(fit_rows),
        "max_tokens": args.max_tokens, "temperature": args.temperature, "seed": args.seed,
        "step_a": args.step_a, "disable_thinking": args.disable_thinking,
        "Acc": round(sum(r["A"] for r in ordered) / n, 4),
        "Acc_on_fits": round(sum(r["A"] for r in fit_rows) / max(1, len(fit_rows)), 4),
        "Acc_numeric": round(sum(r["A"] for r in num_rows) / max(1, len(num_rows)), 4) if num_rows else None,
        "det_num_acc": round(sum(r.get("det_num_acc", 0) for r in num_rows) / max(1, len(num_rows)), 4) if num_rows else None,
        "G_acc": round(sum(r["G_acc"] for r in ordered) / n, 4),
        "G_hit": round(sum(r["G_hit"] for r in ordered) / n, 4),
        "F": round(sum(r["F"] for r in ordered) / n, 4),
        "E_hit": round(sum(r["E_hit"] for r in ordered) / n, 4),
        "E_recall": round(sum(r["E_recall"] for r in ordered) / n, 4),
        "E_full": round(sum(r["E_full"] for r in ordered) / n, 4),
        "joint_4factor": {"E0": e0, "E1F0": e1f0, "E1F1A0": e1f1a0, "E1F1A1G0": e1f1a1g0, "Pass": passed},
        "termination_counts": term_counts,
        "mean_tool_calls": round(sum(r["tool_calls"] for r in ordered) / n, 3),
        "mean_python_calls": round(sum(r.get("python_calls", 0) for r in ordered) / n, 3),
        "mean_prompt_tokens": round(sum(r.get("prompt_tokens", 0) for r in ordered) / n, 1),
        "mean_completion_tokens": round(sum(r.get("completion_tokens", 0) for r in ordered) / n, 1),
        "mean_wall_s": round(sum(r["wall_s"] for r in ordered) / n, 2),
        "mean_search_s": round(sum(r["search_s"] for r in ordered) / n, 4),
        "mean_gpu_ms": round(sum(r.get("gpu_ms", 0.0) for r in ordered) / n, 2),
        "compaction_rate": round(sum(1 for r in ordered if r.get("compaction_triggered")) / n, 4),
        "mean_post_gold_turns": round(sum(r.get("post_gold_turns", 0) for r in ordered) / n, 3),
    }
    sum_path.write_text(json.dumps(summary, indent=2))
    print(f"DONE [{args.domain}|{args.mode}|{args.model}] -> Acc={summary['Acc']*100:.1f}% G-Acc={summary['G_acc']*100:.1f}% F={summary['F']*100:.1f}% E={summary['E_hit']*100:.1f}% ({sum_path})", flush=True)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", required=True, choices=["financebench", "docfinqa", "contractnli", "qasper", "frames"])
    ap.add_argument("--mode", required=True, choices=[
        "gold_single_turn", "closed_book", "full_context", "passive_rag_cite",
        "generic_react", "active_bm25", "active_bm25_rerank",
        "active_qwen3_rerank", "active_bgem3_hybrid_rerank",
        "active_no_python", "active_no_receipts",
    ])
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--judge-url", default="https://kssaivineeth--sigir-v3-judges-serve-qwen32b.us-east.modal.run/v1")
    ap.add_argument("--judge-model", default="Qwen/Qwen2.5-32B-Instruct")
    ap.add_argument("--judge-key", default="EMPTY")
    ap.add_argument("--qwen3-embed-url", default="")
    ap.add_argument("--bgem3-embed-url", default="")
    ap.add_argument("--rerank-url", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--max-calls", type=int, default=12)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--request-timeout", type=int, default=600)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--full-context-max-chars", type=int, default=380000)
    ap.add_argument("--step-a", dest="step_a", action="store_true", default=True)
    ap.add_argument("--no-step-a", dest="step_a", action="store_false")
    ap.add_argument("--disable-thinking", action="store_true", default=False)
    ap.add_argument("--no-python", action="store_true", default=False)
    ap.add_argument("--no-receipts", action="store_true", default=False)
    ap.add_argument("--compact-recent-turns", type=int, default=3)
    ap.add_argument("--compact-max-chars", type=int, default=26000)
    ap.add_argument("--overwrite", action="store_true", default=False)
    ap.add_argument("--skip-judge", action="store_true", default=False)
    return ap.parse_args()


if __name__ == "__main__":
    asyncio.run(main_async(parse_args()))
