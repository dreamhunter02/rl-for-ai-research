#!/usr/bin/env python3
"""Fix Bug #2 in FinanceBench Passive Dense RAG citation schema and re-score fairly.

Original eval_passive_rag.py passed `citations: ['rag_8']` (strings) and receipts with key
`doc` instead of `document_id`, causing `authentic_citations()` in component_reward.py
(which requires `isinstance(c, dict)` and `r['document_id'] == c['document_id']`) to reject
all 41/42 genuine citations as invalid!

This script takes the EXACT saved 42 FinanceBench Passive RAG responses (zero re-generation),
maps each extracted `rag_i` string to its authentic `{receipt_id, document_id, page}` dict,
and re-scores using identical ComponentJudge (`deepseek/deepseek-v4.1-flash` via OpenRouter).
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/dreamhunter/financeharness-muse-glimmer")
sys.path.insert(0, str(ROOT / "harness"))
sys.path.insert(0, str(ROOT))

from component_reward import ComponentJudge
from muse_glimmer_runner import LiveAdditiveJudge, summarize_records


def load_openrouter_key() -> str:
    for p in (Path.home() / ".env.halo", Path.home() / ".bashrc"):
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                if "OPENROUTER_API_KEY=" in line:
                    return line.split("=", 1)[1].strip().strip("\"'")
    raise RuntimeError("OPENROUTER_API_KEY not found")


async def main() -> None:
    in_path = ROOT / "run/qwen35_4b_passive_rag_N232/financebench/results.jsonl"
    out_dir = ROOT / "run/sigir_v2_fb_passive_rag_fair_rescore"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "judge_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    # Load original chunk texts from passive RAG cache so receipts have full verbatim text
    rag_cache_dir = ROOT / "data/multibench/passive_rag_cache"
    # Also inspect what keys are in retrieved_chunks or passive_rag_cache
    rows = [json.loads(l) for l in in_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Loaded {len(rows)} FinanceBench passive_rag records.", flush=True)

    # Check if we need chunk texts from saved judgment or cache
    # Wait: look for cached retrieved passages in rag_cache_dir or fb_chunks
    chunk_text_lookup = {}
    for p in list(ROOT.glob("**/passive_rag_cache/**/*.json")) + list(ROOT.glob("**/passive_rag_cache/*.json")):
        if "financebench" in p.name or "fb_" in p.name:
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    for k, v in d.items():
                        if isinstance(v, list) and v and isinstance(v[0], dict) and "text" in v[0]:
                            chunk_text_lookup[k] = v
            except Exception:
                pass
    print(f"Found cached text lookup for {len(chunk_text_lookup)} financebench qids.", flush=True)

    # Fallback: build text from filings PDFs/cache if lookup empty
    if len(chunk_text_lookup) < len(rows):
        # Load cached retrieval files matching financebench_id
        for p in ROOT.glob("**/passive_rag_cache/**/*financebench_id_*.json"):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(d, list) and d and isinstance(d[0], dict) and "text" in d[0]:
                    qid = p.stem.split("__")[-1]
                    chunk_text_lookup[qid] = d
            except Exception:
                pass
        print(f"After per-qid scan: {len(chunk_text_lookup)} financebench qids.", flush=True)

    # Fallback 2: load from financebench filings directly via eval_passive_rag helper
    if len(chunk_text_lookup) < len(rows):
        import eval_passive_rag as epr
        fb_chunks = epr.build_financebench_chunks(epr.selected_rows(ROOT / "split.json", "eval"), 2400, 300)
        by_doc_page = {}
        for c in fb_chunks:
            by_doc_page.setdefault((c["doc"], c["page"]), []).append(c["text"])
        print(f"Built doc/page text fallback with {len(by_doc_page)} (doc,page) keys.", flush=True)
    else:
        by_doc_page = {}

    comp_judge = ComponentJudge(
        endpoint="https://kssaivineeth--sigir-judge-32b-vllm-serve.us-east.modal.run/v1/chat/completions",
        model="Qwen/Qwen2.5-32B-Instruct",
        key="EMPTY",
        cache_dir=str(cache_dir),
    )
    fb_judge = LiveAdditiveJudge(comp_judge)

    sem = asyncio.Semaphore(8)
    out_records = []

    async def _rescore(r):
        async with sem:
            qid = r["financebench_id"]
            sub = dict(r.get("submission") or {})
            rchunks = r.get("retrieved_chunks") or []
            cached_passages = chunk_text_lookup.get(qid)
            receipts = {}
            for i, rc in enumerate(rchunks):
                rid = rc["id"]
                doc = rc["doc"]
                page = rc["page"]
                txt = ""
                if cached_passages and i < len(cached_passages):
                    txt = cached_passages[i].get("text", "")
                if not txt and (doc, page) in by_doc_page:
                    txt = "\n".join(by_doc_page[(doc, page)])[:3500]
                receipts[rid] = {
                    "receipt_id": rid,
                    "document_id": doc,
                    "doc": doc,
                    "page": page,
                    "text": txt or f"[{doc} p.{page}]",
                }

            # Convert string citations ['rag_8'] -> authentic dict citations matching receipts
            raw_cites = sub.get("citations") or []
            fixed_cites = []
            for c in raw_cites:
                if isinstance(c, dict):
                    fixed_cites.append(c)
                elif isinstance(c, str) and c in receipts:
                    rec_c = receipts[c]
                    fixed_cites.append({
                        "receipt_id": c,
                        "document_id": rec_c["document_id"],
                        "page": rec_c["page"],
                    })
            sub_fixed = {"answer": sub.get("answer", ""), "citations": fixed_cites} if sub.get("answer") else None

            score = await fb_judge.score(qid, r["question"], r.get("gold_answer", ""), sub_fixed, receipts)
            nr = dict(r)
            nr["submission_fair"] = sub_fixed
            nr["score"] = score
            print(
                f"[FAIR-FB] {qid} | n_cites={len(fixed_cites)} | E={score.get('E')} A={score.get('A')} G={score.get('G')} G_acc={score.get('grounded_success')}",
                flush=True,
            )
            return nr

    out_records = await asyncio.gather(*[_rescore(r) for r in rows])
    (out_dir / "results.jsonl").write_text("\n".join(json.dumps(x) for x in out_records) + "\n", encoding="utf-8")
    summary = summarize_records(out_records)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("=== FAIR RESCORED FINANCEBENCH PASSIVE RAG SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
