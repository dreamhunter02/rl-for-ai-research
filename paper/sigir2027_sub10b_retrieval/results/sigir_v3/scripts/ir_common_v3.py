#!/usr/bin/env python3
"""Unified IRHarness Core (v3) — Full instrumentation for SIGIR/EMNLP/COLM 2027.

Upgrades over v2:
  1. Per-request `enable_thinking` toggle (supports Thinking-Off Passive RAG and Qwen3-4B Thinking).
  2. Token usage accounting (`prompt_tokens`, `completion_tokens`) on every LLM turn.
  3. Co-located Modern Neural-IR Searchers with constant returned snippet budget and
     separated server-side `gpu_ms` vs. CPU `cpu_ms` timing:
       - FastBM25 (CPU-only)
       - RerankedSearcher (BM25 + bge-reranker-v2-m3)
       - Qwen3DenseRerankSearcher (Qwen3-Embedding-4B + bge-reranker-v2-m3, in-process exact cosine)
       - BGEM3HybridRerankSearcher (bge-m3 Dense + Learned-Sparse + bge-reranker-v2-m3)
  4. Native per-turn evidence & waste-turn logging for Evidence-to-Finish curves.
"""
from __future__ import annotations

import ast
import json
import math
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from typing import Any

import numpy as np

SUBMIT_NUDGE = (
    "You have gathered evidence but have not yet called `finish`. "
    "Do NOT write a prose-only reply. Call `finish` right now with your exact verified answer and citations."
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall((text or "").lower())


def _toks(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", str(text or "").lower()) if len(t) > 1}


class FastBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        t0 = time.perf_counter()
        self.docs = docs
        self.n = len(docs)
        self.k1 = k1
        self.b = b
        self.doc_tfs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.postings: dict[str, list[int]] = {}
        df: Counter[str] = Counter()
        for i, d in enumerate(docs):
            toks = tokenize(d)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for tok in tf:
                df[tok] += 1
                self.postings.setdefault(tok, []).append(i)
        self.avgdl = sum(self.doc_lens) / max(1, self.n)
        self.idf = {tok: math.log(1.0 + (self.n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}
        self.index_s = time.perf_counter() - t0
        self.search_s = 0.0
        self.gpu_ms = 0.0

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        qtoks = tokenize(query)
        if not qtoks or self.n == 0:
            self.search_s += time.perf_counter() - t0
            return []
        scores: dict[int, float] = {}
        for t in set(qtoks):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.doc_tfs[i][t]
                denom = f + self.k1 * (1.0 - self.b + self.b * self.doc_lens[i] / max(1.0, self.avgdl))
                scores[i] = scores.get(i, 0.0) + idf * (f * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
        if not ranked and self.n > 0:
            ranked = [(i, 0.0) for i in range(min(top_k, self.n))]
        self.search_s += time.perf_counter() - t0
        return [(int(i), float(s)) for i, s in ranked]


def post_json(url: str, payload: dict[str, Any], api_key: str = "EMPTY", timeout: int = 600, max_retries: int = 4) -> dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    last_err: Exception | None = None
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:350]
            last_err = RuntimeError(f"HTTP {exc.code}: {body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep(min(20.0, 2.0 * (2 ** attempt)))
                continue
            raise last_err from None
        except Exception as exc:
            last_err = exc
            if attempt < max_retries - 1 and not isinstance(exc, TimeoutError):
                time.sleep(min(10.0, 1.5 * (2 ** attempt)))
                continue
            raise
    raise last_err or RuntimeError("request failed")


def rerank_http(rerank_url: str, query: str, passages: list[str]) -> tuple[list[float], float]:
    if not passages:
        return [], 0.0
    resp = post_json(rerank_url, {"query": query, "passages": passages}, timeout=180, max_retries=4)
    return [float(x) for x in resp["scores"]], float(resp.get("gpu_ms", 0.0))


def embed_qwen3_http(embed_url: str, texts: list[str], is_query: bool = False) -> tuple[np.ndarray, float]:
    vecs: list[list[float]] = []
    gpu_ms = 0.0
    for i in range(0, len(texts), 64):
        batch = [t[:2800] for t in texts[i : i + 64]]
        resp = post_json(embed_url, {"texts": batch, "is_query": is_query}, timeout=240, max_retries=4)
        vecs.extend(resp["embeddings"])
        gpu_ms += float(resp.get("gpu_ms", 0.0))
    return np.asarray(vecs, dtype=np.float32), gpu_ms


def embed_bgem3_http(embed_url: str, texts: list[str]) -> tuple[np.ndarray, list[dict[str, float]], float]:
    dense: list[list[float]] = []
    sparse: list[dict[str, float]] = []
    gpu_ms = 0.0
    for i in range(0, len(texts), 64):
        batch = [t[:2800] for t in texts[i : i + 64]]
        resp = post_json(embed_url, {"texts": batch, "return_sparse": True}, timeout=240, max_retries=4)
        dense.extend(resp["dense"])
        sparse.extend(resp["sparse"])
        gpu_ms += float(resp.get("gpu_ms", 0.0))
    return np.asarray(dense, dtype=np.float32), sparse, gpu_ms


class RerankedBM25Searcher:
    """Active BM25 (pool_k=20) -> bge-reranker-v2-m3 (top_k=5), zero vector DB."""

    def __init__(self, docs: list[str], rerank_url: str, pool_k: int = 20) -> None:
        self.docs = docs
        self.bm25 = FastBM25(docs)
        self.rerank_url = rerank_url
        self.pool_k = pool_k
        self.index_s = self.bm25.index_s
        self.search_s = 0.0
        self.gpu_ms = 0.0

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        cands = self.bm25.search(query, top_k=max(self.pool_k, top_k))
        if not cands:
            self.search_s += time.perf_counter() - t0
            return []
        idxs = [i for i, _ in cands]
        passages = [self.docs[i] for i in idxs]
        scores, gms = rerank_http(self.rerank_url, query, passages)
        self.gpu_ms += gms
        ranked = sorted(zip(idxs, scores), key=lambda x: -x[1])[:top_k]
        self.search_s += time.perf_counter() - t0
        return [(int(i), float(s)) for i, s in ranked]


class Qwen3DenseRerankSearcher:
    """Active Qwen3-Embedding-4B (in-process exact cosine, pool_k=20) -> bge-reranker-v2-m3."""

    def __init__(
        self,
        docs: list[str],
        embed_url: str,
        rerank_url: str,
        precomputed_vecs: np.ndarray | None = None,
        pool_k: int = 20,
    ) -> None:
        t0 = time.perf_counter()
        self.docs = docs
        self.embed_url = embed_url
        self.rerank_url = rerank_url
        self.pool_k = pool_k
        self.gpu_ms = 0.0
        if precomputed_vecs is not None:
            self.vecs = np.asarray(precomputed_vecs, dtype=np.float32)
            self.index_s = 0.0
        else:
            self.vecs, gms = embed_qwen3_http(embed_url, docs, is_query=False)
            self.index_s = time.perf_counter() - t0
            self.gpu_ms += gms
        self.n = len(self.vecs)
        self.search_s = 0.0

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        if self.n == 0:
            self.search_s += time.perf_counter() - t0
            return []
        qv, egms = embed_qwen3_http(self.embed_url, [query], is_query=True)
        self.gpu_ms += egms
        sims = self.vecs @ qv[0]
        pk = min(max(self.pool_k, top_k), self.n)
        top_idxs = np.argsort(-sims)[:pk].tolist()
        if self.rerank_url:
            scores, rgms = rerank_http(self.rerank_url, query, [self.docs[i] for i in top_idxs])
            self.gpu_ms += rgms
            ranked = sorted(zip(top_idxs, scores), key=lambda x: -x[1])[:top_k]
        else:
            ranked = [(i, float(sims[i])) for i in top_idxs[:top_k]]
        self.search_s += time.perf_counter() - t0
        return [(int(i), float(s)) for i, s in ranked]


class BGEM3HybridRerankSearcher:
    """Active BGE-M3 Hybrid (Dense + Learned-Sparse lexical weights, RRF pool_k=20) -> bge-reranker-v2-m3."""

    def __init__(
        self,
        docs: list[str],
        embed_url: str,
        rerank_url: str,
        precomputed_dense: np.ndarray | None = None,
        precomputed_sparse: list[dict[str, float]] | None = None,
        pool_k: int = 20,
    ) -> None:
        t0 = time.perf_counter()
        self.docs = docs
        self.embed_url = embed_url
        self.rerank_url = rerank_url
        self.pool_k = pool_k
        self.gpu_ms = 0.0
        if precomputed_dense is not None and precomputed_sparse is not None:
            self.dense = np.asarray(precomputed_dense, dtype=np.float32)
            self.sparse = precomputed_sparse
            self.index_s = 0.0
        else:
            self.dense, self.sparse, gms = embed_bgem3_http(embed_url, docs)
            self.index_s = time.perf_counter() - t0
            self.gpu_ms += gms
        # Build inverted index over learned sparse weights for O(nnz) scoring
        self.sparse_postings: dict[str, list[tuple[int, float]]] = {}
        for i, lw in enumerate(self.sparse):
            for tok, w in lw.items():
                self.sparse_postings.setdefault(tok, []).append((i, float(w)))
        self.n = len(self.dense)
        self.search_s = 0.0

    def search(self, query: str, top_k: int = 5) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        if self.n == 0:
            self.search_s += time.perf_counter() - t0
            return []
        q_dense, q_sparse_list, egms = embed_bgem3_http(self.embed_url, [query])
        self.gpu_ms += egms
        pk = min(max(self.pool_k, top_k), self.n)
        # Dense ranking
        d_sims = self.dense @ q_dense[0]
        d_top = np.argsort(-d_sims)[:pk].tolist()
        # Learned-sparse ranking
        s_scores: dict[int, float] = {}
        q_lw = q_sparse_list[0] if q_sparse_list else {}
        for tok, qw in q_lw.items():
            for idx, dw in self.sparse_postings.get(tok, ()):
                s_scores[idx] = s_scores.get(idx, 0.0) + float(qw) * dw
        s_top = [i for i, _ in sorted(s_scores.items(), key=lambda x: -x[1])[:pk]]
        # RRF fusion of dense + learned sparse -> top pool_k -> cross-encoder rerank
        rrf: dict[int, float] = {}
        for r, i in enumerate(d_top, 1):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (60.0 + r)
        for r, i in enumerate(s_top, 1):
            rrf[i] = rrf.get(i, 0.0) + 1.0 / (60.0 + r)
        cand_idxs = [i for i, _ in sorted(rrf.items(), key=lambda x: -x[1])[:pk]]
        if self.rerank_url and cand_idxs:
            scores, rgms = rerank_http(self.rerank_url, query, [self.docs[i] for i in cand_idxs])
            self.gpu_ms += rgms
            ranked = sorted(zip(cand_idxs, scores), key=lambda x: -x[1])[:top_k]
        else:
            ranked = [(i, rrf[i]) for i in cand_idxs[:top_k]]
        self.search_s += time.perf_counter() - t0
        return [(int(i), float(s)) for i, s in ranked]


def run_python_sandbox(code: str, timeout_s: float = 2.5) -> dict[str, Any]:
    if not code or not code.strip():
        return {"ok": False, "error": "Empty code"}
    try:
        tree = ast.parse(code, mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
                return {"ok": False, "error": f"Forbidden syntax: {type(node).__name__}"}
            if isinstance(node, ast.Attribute) and str(node.attr).startswith("__"):
                return {"ok": False, "error": "Dunder attribute access forbidden"}
    except SyntaxError as exc:
        return {"ok": False, "error": f"SyntaxError: {str(exc)[:160]}"}

    runner = (
        "import ast, io, json, math, statistics\n"
        "from contextlib import redirect_stdout\n"
        "from decimal import Decimal\n"
        "code = json.loads(input())\n"
        "safe_b = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) "
        "for k in ['abs','all','any','bool','dict','enumerate','float','int','len','list','max','min','pow','print','range','round','set','sorted','str','sum','tuple','zip']}\n"
        "env = {'__builtins__': safe_b, 'math': math, 'statistics': statistics, 'Decimal': Decimal}\n"
        "tree = ast.parse(code, mode='exec')\n"
        "buf = io.StringIO(); last_val = None\n"
        "try:\n"
        "    if tree.body and isinstance(tree.body[-1], ast.Expr):\n"
        "        exec_body = ast.Module(body=tree.body[:-1], type_ignores=[])\n"
        "        expr_node = ast.Expression(body=tree.body[-1].value)\n"
        "        with redirect_stdout(buf):\n"
        "            exec(compile(exec_body, '<run_python>', 'exec'), env, env)\n"
        "            last_val = eval(compile(expr_node, '<run_python>', 'eval'), env, env)\n"
        "    else:\n"
        "        with redirect_stdout(buf):\n"
        "            exec(compile(tree, '<run_python>', 'exec'), env, env)\n"
        "    out = {'ok': True}\n"
        "    s = buf.getvalue().strip()\n"
        "    if s: out['stdout'] = s[:1950]\n"
        "    if last_val is not None:\n"
        "        out['result'] = round(last_val, 8) if isinstance(last_val, float) and math.isfinite(last_val) else str(last_val)[:500]\n"
        "    print(json.dumps(out, ensure_ascii=False))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'ok': False, 'error': f'{type(e).__name__}: {str(e)[:180]}'}))\n"
    )
    try:
        cp = subprocess.run(
            [sys.executable, "-I", "-c", runner],
            input=json.dumps(code),
            text=True,
            capture_output=True,
            timeout=timeout_s,
        )
        if cp.stdout.strip():
            return json.loads(cp.stdout.strip().splitlines()[-1])
        return {"ok": False, "error": cp.stderr.strip()[:180] or "No output"}
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": f"Execution timed out after {timeout_s}s"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {str(exc)[:140]}"}


class UniformResearchMemory:
    INSPECTION_TOOLS = {
        "read", "read_table", "grep_document",
        "read_paragraphs", "read_clauses", "read_article",
        "read_pages", "read_passages", "read_chunks",
    }

    def __init__(self, question: str, *, max_receipts_in_view: int = 8, max_state_chars: int = 9000) -> None:
        self.question = question
        self.q_toks = _toks(question)
        self.max_receipts_in_view = max_receipts_in_view
        self.max_state_chars = max_state_chars
        self.receipts: dict[str, dict[str, Any]] = {}
        self.recent_actions: list[str] = []
        self.failed_paths: list[str] = []
        self.calculations: list[str] = []
        self.seen_sigs: set[str] = set()
        self.repeated_calls: list[str] = []
        self._next_rid = 1
        self.compaction_triggered = False
        self.max_dropped_turns = 0

    def record_tool_result(self, name: str, args: dict[str, Any], content: str, meta: dict[str, Any] | None = None) -> str | None:
        sig = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        short_arg = json.dumps(args, ensure_ascii=False)[:100]
        is_dup = sig in self.seen_sigs
        self.seen_sigs.add(sig)
        if is_dup and name != "finish":
            self.repeated_calls.append(f"{name}({short_arg})")

        low = content.lower()
        is_empty = any(k in low for k in ('"error"', '"results": []', '"hits": []', '"paragraphs": []', '"clauses": []', '"pages": []', '"chunks": []'))
        if is_empty:
            self.failed_paths.append(f"{name}({short_arg}) -> empty/error")
            self.recent_actions.append(f"{name}({short_arg}) [empty]")
            return None

        if name in ("calculate", "run_python"):
            self.calculations.append(f"{name}: {content[:220]}")
            self.recent_actions.append(f"{name} -> {content[:80]}")
            return None

        if name in self.INSPECTION_TOOLS:
            rid = f"r{self._next_rid}"
            self._next_rid += 1
            m = dict(meta or {})
            m.setdefault("tool", name)
            src_id = (
                m.get("source_id")
                or args.get("paragraph_ids")
                or args.get("clause_ids")
                or args.get("title")
                or args.get("page_numbers")
                or args.get("chunk_ids")
            )
            hdr = f"[{rid} | {name} | {src_id}]"
            self.receipts[rid] = {
                "receipt_id": rid,
                "header": hdr,
                "meta": m,
                "text": content,
                "toks": _toks(hdr + " " + content[:3000]),
                "order": self._next_rid,
            }
            self.recent_actions.append(f"{name}({short_arg}) -> {rid}")
            return rid

        self.recent_actions.append(f"{name}({short_arg})")
        return None

    def render_state_block(self, calls_used: int, max_calls: int) -> str:
        lines = [f"=== HARNESS RESEARCH STATE (calls: {calls_used}/{max_calls}, receipts: {len(self.receipts)}) ==="]
        if self.recent_actions:
            lines.append("Recent actions: " + " | ".join(self.recent_actions[-6:]))
        if self.failed_paths:
            lines.append("Failed/empty paths (do not repeat): " + " | ".join(self.failed_paths[-4:]))
        if self.repeated_calls:
            lines.append("Repeated calls detected: " + " | ".join(self.repeated_calls[-3:]))
        if self.calculations:
            lines.append("Verified Python outputs: " + " | ".join(self.calculations[-4:]))
        if self.receipts:
            scored = sorted(
                self.receipts.values(),
                key=lambda r: (-len(self.q_toks & r["toks"]), -r["order"]),
            )
            lines.append("Citable Evidence Ledger (preserved verbatim across compaction):")
            for r in scored[: self.max_receipts_in_view]:
                snippet = r["text"].replace("\n", " ")[:600]
                lines.append(f"  {r['header']} {snippet}")
        block = "\n".join(lines)
        if len(block) > self.max_state_chars:
            block = block[: self.max_state_chars - 20] + "\n...[state trimmed]"
        return block

    def pack(
        self,
        initial: list[dict[str, Any]],
        turns: list[list[dict[str, Any]]],
        *,
        calls_used: int,
        max_calls: int,
        recent_turns: int = 3,
        max_chars: int = 26000,
        include_state: bool = True,
    ) -> list[dict[str, Any]]:
        out = [dict(initial[0])]
        user_msg = str(initial[1]["content"])
        if include_state and (self.recent_actions or self.receipts):
            state_block = self.render_state_block(calls_used, max_calls)
            user_msg = f"{user_msg}\n\n{state_block}"
        out.append({"role": "user", "content": user_msg})

        window = turns[-recent_turns:] if recent_turns > 0 else list(turns)
        kept: list[list[dict[str, Any]]] = []
        # Budget recent turns separately from ledger state_block when max_chars > 0
        used = sum(len(json.dumps(m, ensure_ascii=False)) for m in initial)
        for t in reversed(window):
            sz = sum(len(json.dumps(m, ensure_ascii=False)) for m in t)
            if kept and max_chars > 0 and used + sz > max_chars:
                break
            kept.append(t)
            used += sz
        dropped = len(turns) - len(kept)
        if dropped > 0:
            self.compaction_triggered = True
            self.max_dropped_turns = max(self.max_dropped_turns, dropped)
        for t in reversed(kept):
            out.extend(t)
        return out


def pack_raw_turns(
    initial: list[dict[str, Any]],
    turns: list[list[dict[str, Any]]],
    *,
    recent_turns: int = 0,
    max_chars: int = 0,
) -> tuple[list[dict[str, Any]], bool, int]:
    out = [dict(m) for m in initial]
    if recent_turns <= 0 and max_chars <= 0:
        for t in turns:
            out.extend(t)
        return out, False, 0
    window = turns[-recent_turns:] if recent_turns > 0 else list(turns)
    kept: list[list[dict[str, Any]]] = []
    used = sum(len(json.dumps(m, ensure_ascii=False)) for m in out)
    for t in reversed(window):
        sz = sum(len(json.dumps(m, ensure_ascii=False)) for m in t)
        if kept and max_chars > 0 and used + sz > max_chars:
            break
        kept.append(t)
        used += sz
    dropped = len(turns) - len(kept)
    for t in reversed(kept):
        out.extend(t)
    return out, dropped > 0, dropped


def normalize_packed_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        d = dict(m)
        if d.get("content") is None:
            d["content"] = ""
        out.append(d)
    return out


def parse_tool_arguments(raw: Any) -> tuple[dict[str, Any] | None, str | None]:
    if isinstance(raw, dict):
        return raw, None
    s = str(raw or "").strip()
    if not s:
        return {}, None
    try:
        obj = json.loads(s)
        return (obj, None) if isinstance(obj, dict) else (None, "not_dict")
    except Exception:
        m = re.search(r"\{.*\}", s, re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    return obj, None
            except Exception:
                pass
        return None, "json_error"


def parse_provider_tool_calls(text: str, start_idx: int = 0) -> list[dict[str, Any]]:
    if not text:
        return []
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.DOTALL):
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict) and obj.get("name"):
                calls.append({
                    "id": f"call_{start_idx + len(calls)}",
                    "type": "function",
                    "function": {
                        "name": obj["name"],
                        "arguments": json.dumps(obj.get("arguments", {}), ensure_ascii=False),
                    },
                })
        except Exception:
            pass
    return calls


def chat_sync(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    temperature: float = 0.0,
    max_tokens: int = 4096,
    timeout: int = 600,
    tool_choice: Any = None,
    seed: int | None = None,
    enable_thinking: bool | None = None,
) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if seed is not None:
        payload["seed"] = int(seed)
    if enable_thinking is not None:
        payload["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"
    try:
        return post_json(url, payload, api_key=api_key, timeout=timeout, max_retries=2)
    except RuntimeError as exc:
        if "HTTP 400" in str(exc) and tools and payload.get("tool_choice") != "auto":
            payload["tool_choice"] = "auto"
            return post_json(url, payload, api_key=api_key, timeout=timeout, max_retries=2)
        if "HTTP 400" in str(exc) and "chat_template_kwargs" in payload:
            payload.pop("chat_template_kwargs", None)
            return post_json(url, payload, api_key=api_key, timeout=timeout, max_retries=2)
        raise
