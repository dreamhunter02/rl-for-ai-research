#!/usr/bin/env python3
"""Unified, dependency-free IRHarness core (v2 — audit-fixed).

Fixes applied after adversarial SIGIR review audit:
  1. UniformResearchMemory.INSPECTION_TOOLS now registers ALL domain inspection tools
     (`read_paragraphs`, `read_clauses`, `read_article`, `read_pages`, `read_passages`,
     in addition to the FinanceBench/FinAgentBench/FinRetrieval inspection tools) so
     the Citable Evidence Ledger is genuinely populated across all 4 domains.
  2. Configurable compaction parameters (`recent_turns`, `max_chars`, `compact_enabled`)
     plus per-episode compaction tracking (`compaction_triggered`, `dropped_turns`) to
     support controlled within-domain compaction-threshold experiments.
  3. Clean `DenseSearcher` and `HybridRRFSearcher` (BM25 + Dense Reciprocal Rank Fusion,
     k=60) with explicit wall-clock latency instrumentation (`index_s`, `search_s`).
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
        df: Counter[str] = Counter()
        for d in docs:
            toks = tokenize(d)
            tf = Counter(toks)
            self.doc_tfs.append(tf)
            self.doc_lens.append(len(toks))
            for tok in tf:
                df[tok] += 1
        self.avgdl = sum(self.doc_lens) / max(1, self.n)
        self.idf = {tok: math.log(1.0 + (self.n - c + 0.5) / (c + 0.5)) for tok, c in df.items()}
        self.index_s = time.perf_counter() - t0
        self.search_s = 0.0

    def score_all(self, query: str) -> np.ndarray:
        qtoks = tokenize(query)
        scores = np.zeros(self.n, dtype=np.float32)
        if not qtoks or self.n == 0:
            return scores
        for i, tf in enumerate(self.doc_tfs):
            dl = self.doc_lens[i]
            denom_base = self.k1 * (1.0 - self.b + self.b * dl / max(1.0, self.avgdl))
            s = 0.0
            for t in qtoks:
                f = tf.get(t, 0)
                if f:
                    s += self.idf.get(t, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_base)
            scores[i] = s
        return scores

    def search(self, query: str, top_k: int = 6) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        scores = self.score_all(query)
        k = min(top_k, self.n)
        if k <= 0:
            self.search_s += time.perf_counter() - t0
            return []
        order = np.argsort(-scores)[:k]
        out = [(int(i), float(scores[i])) for i in order if scores[i] > 0]
        if not out:
            out = [(int(i), float(scores[i])) for i in order]
        self.search_s += time.perf_counter() - t0
        return out


class DenseSearcher:
    def __init__(self, docs: list[str], embed_fn, precomputed_vecs: np.ndarray | None = None) -> None:
        t0 = time.perf_counter()
        self.embed_fn = embed_fn
        if precomputed_vecs is not None:
            self.vecs = np.asarray(precomputed_vecs, dtype=np.float32)
            self.index_s = 0.0
        else:
            self.vecs = np.asarray(self.embed_fn(docs), dtype=np.float32)
            self.index_s = time.perf_counter() - t0
        self.n = len(self.vecs)
        self.search_s = 0.0

    def search(self, query: str, top_k: int = 6) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        if self.n == 0:
            self.search_s += time.perf_counter() - t0
            return []
        qv = np.asarray(self.embed_fn([query])[0], dtype=np.float32)
        sims = self.vecs @ qv
        k = min(top_k, self.n)
        order = np.argsort(-sims)[:k]
        out = [(int(i), float(sims[i])) for i in order]
        self.search_s += time.perf_counter() - t0
        return out


class HybridRRFSearcher:
    """Reciprocal Rank Fusion (k=60) over FastBM25 + DenseSearcher."""

    def __init__(self, bm25: FastBM25, dense: DenseSearcher, rrf_k: int = 60, pool_k: int = 30) -> None:
        self.bm25 = bm25
        self.dense = dense
        self.rrf_k = rrf_k
        self.pool_k = pool_k
        self.index_s = bm25.index_s + dense.index_s
        self.search_s = 0.0

    def search(self, query: str, top_k: int = 6) -> list[tuple[int, float]]:
        t0 = time.perf_counter()
        pk = max(self.pool_k, top_k * 3)
        b_hits = self.bm25.search(query, top_k=pk)
        d_hits = self.dense.search(query, top_k=pk)
        rrf: dict[int, float] = {}
        for rank, (idx, _) in enumerate(b_hits, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        for rank, (idx, _) in enumerate(d_hits, start=1):
            rrf[idx] = rrf.get(idx, 0.0) + 1.0 / (self.rrf_k + rank)
        ranked = sorted(rrf.items(), key=lambda x: -x[1])[:top_k]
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
    """Automatic Receipt Ledger + Working Memory packer (all 4 domains registered)."""

    INSPECTION_TOOLS = {
        "read", "read_table", "grep_document",
        "read_paragraphs", "read_clauses", "read_article",
        "read_pages", "read_passages",
        "get_company_fundamentals", "sec_company_facts", "sec_search_filing",
        "yfinance_history", "yfinance_info", "fetch_url", "fred_series", "wikipedia_lookup",
    }

    def __init__(
        self,
        question: str,
        *,
        max_receipts_in_view: int = 8,
        max_state_chars: int = 9000,
    ) -> None:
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

    def record_tool_result(
        self,
        name: str,
        args: dict[str, Any],
        content: str,
        meta: dict[str, Any] | None = None,
    ) -> str | None:
        sig = f"{name}:{json.dumps(args, sort_keys=True, ensure_ascii=False)}"
        short_arg = json.dumps(args, ensure_ascii=False)[:100]
        is_dup = sig in self.seen_sigs
        self.seen_sigs.add(sig)
        if is_dup and name != "finish":
            self.repeated_calls.append(f"{name}({short_arg})")

        low = content.lower()
        is_empty = (
            '"error"' in low
            or '"records": []' in low
            or '"matches": []' in low
            or '"excerpts": []' in low
            or '"results": []' in low
            or '"hits": []' in low
            or '"paragraphs": []' in low
            or '"clauses": []' in low
        )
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
            # Build clean structured header including exact domain source IDs (pid/cid/title/page)
            src_id = (
                m.get("source_id")
                or args.get("paragraph_ids")
                or args.get("clause_ids")
                or args.get("title")
                or args.get("page_numbers")
                or args.get("passage_ids")
                or args.get("document_id")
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
            scored = []
            for r in self.receipts.values():
                ov = len(self.q_toks & r["toks"])
                scored.append((ov, r["order"], r))
            scored.sort(key=lambda x: (-x[0], -x[1]))
            lines.append("Citable Evidence Ledger (preserved verbatim across compaction):")
            for _, _, r in scored[: self.max_receipts_in_view]:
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
        used = sum(len(json.dumps(m, ensure_ascii=False)) for m in out)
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
    """Pack raw conversation turns WITHOUT ReceiptLedger (optionally applying matched sliding compaction)."""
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
    out: list[dict[str, Any]] = []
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
    calls: list[dict[str, Any]] = []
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
            body = exc.read().decode("utf-8", errors="replace")[:300]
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
    if tools:
        payload["tools"] = tools
        payload["tool_choice"] = tool_choice if tool_choice is not None else "auto"
    try:
        return post_json(url, payload, api_key=api_key, timeout=timeout, max_retries=2)
    except RuntimeError as exc:
        if "HTTP 400" in str(exc) and tools and payload.get("tool_choice") != "auto":
            payload["tool_choice"] = "auto"
            return post_json(url, payload, api_key=api_key, timeout=timeout, max_retries=2)
        raise


def make_http_embed_fn(embed_url: str):
    def _embed(texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), 64):
            batch = [t[:2000] for t in texts[i : i + 64]]
            resp = post_json(embed_url, {"texts": batch}, api_key="EMPTY", timeout=180, max_retries=4)
            out.extend(resp["embeddings"])
        return out
    return _embed
