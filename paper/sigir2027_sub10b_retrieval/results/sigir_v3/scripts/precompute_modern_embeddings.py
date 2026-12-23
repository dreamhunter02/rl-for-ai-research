#!/usr/bin/env python3
"""Precompute and disk-cache Qwen3-Embedding-4B and BGE-M3 (dense + learned sparse)
embeddings across all 5 verifiable collections on the Modal L40S retriever server."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import eval_v3
from ir_common_v3 import embed_bgem3_http, embed_qwen3_http, rerank_http

QWEN3_URL = "http://127.0.0.1:8100/embed_qwen3"
BGEM3_URL = "http://127.0.0.1:8100/embed_bgem3"
RERANK_URL = "http://127.0.0.1:8100/rerank"

CACHE_DIR = HERE / "data" / "emb_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def smoke_test():
    print("[smoke] Warming up ModernRetriever (Qwen3-Emb-4B + BGE-M3 + bge-reranker-v2-m3)...", flush=True)
    v1, g1 = embed_qwen3_http(QWEN3_URL, ["revenue growth in FY2022"], is_query=True)
    d2, s2, g2 = embed_bgem3_http(BGEM3_URL, ["revenue growth in FY2022"])
    sc, g3 = rerank_http(RERANK_URL, "revenue growth", ["Revenue grew 12% in FY2022.", "The sky is blue."])
    print(f"[smoke] OK! qwen3={v1.shape} ({g1:.1f}ms) | bgem3={d2.shape} sparse_nnz={len(s2[0])} ({g2:.1f}ms) | rerank={sc} ({g3:.1f}ms)", flush=True)


def precompute_all():
    smoke_test()
    timings = {}

    for domain in ["contractnli", "qasper", "frames", "financebench", "docfinqa"]:
        items, meta = eval_v3.load_domain_dataset(domain)
        t_dom = time.perf_counter()

        if domain == "frames":
            texts = meta["chunk_texts"]
            pq = CACHE_DIR / "frames_qwen3_emb4b.npy"
            if not pq.exists():
                print(f"[frames] Embedding {len(texts)} chunks with Qwen3-Embedding-4B...", flush=True)
                vecs, gms = embed_qwen3_http(QWEN3_URL, texts, is_query=False)
                np.save(pq, vecs)
                timings["frames_qwen3_gpu_ms"] = round(gms, 1)
                print(f"[frames] Qwen3-Emb saved: {vecs.shape}, gpu_ms={gms:.1f}", flush=True)
            pd = CACHE_DIR / "frames_bgem3_dense.npy"
            ps = CACHE_DIR / "frames_bgem3_sparse.json"
            if not (pd.exists() and ps.exists()):
                print(f"[frames] Embedding {len(texts)} chunks with BGE-M3 (dense+sparse)...", flush=True)
                dv, sv, gms = embed_bgem3_http(BGEM3_URL, texts)
                np.save(pd, dv)
                ps.write_text(json.dumps(sv))
                timings["frames_bgem3_gpu_ms"] = round(gms, 1)
                print(f"[frames] BGE-M3 saved: {dv.shape}, gpu_ms={gms:.1f}", flush=True)
            continue

        # Per-document deduplicated map
        doc_map = {}
        for r in items:
            u = eval_v3.get_item_units(domain, r, meta)
            ck = r["doc_name"] if domain == "financebench" else r["id"]
            if ck not in doc_map:
                doc_map[ck] = u["unit_texts"]
        total_units = sum(len(v) for v in doc_map.values())
        print(f"[{domain}] {len(doc_map)} unique docs, {total_units} total units.", flush=True)

        # 1. Qwen3-Embedding-4B
        pq = CACHE_DIR / f"{domain}_qwen3_emb4b_vecs.npz"
        q_cache = {}
        if pq.exists():
            npz = np.load(pq)
            for k in npz.files:
                q_cache[k] = npz[k]
        missing_q = [k for k in doc_map if k not in q_cache]
        if missing_q:
            gms_tot = 0.0
            for i, k in enumerate(missing_q, 1):
                v, gms = embed_qwen3_http(QWEN3_URL, doc_map[k], is_query=False)
                q_cache[k] = v
                gms_tot += gms
                if i % 15 == 0 or i == len(missing_q):
                    print(f"  [{domain} qwen3] {i}/{len(missing_q)} docs (gpu_ms={gms_tot:.0f})", flush=True)
            np.savez_compressed(pq, **q_cache)
            timings[f"{domain}_qwen3_gpu_ms"] = round(gms_tot, 1)

        # 2. BGE-M3 (dense + learned sparse)
        pd = CACHE_DIR / f"{domain}_bgem3_vecs.npz"
        ps = CACHE_DIR / f"{domain}_bgem3_sparse.json"
        d_cache = {}
        s_cache = {}
        if pd.exists() and ps.exists():
            npz = np.load(pd)
            for k in npz.files:
                d_cache[k] = npz[k]
            s_cache = json.loads(ps.read_text())
        missing_b = [k for k in doc_map if k not in d_cache]
        if missing_b:
            gms_tot = 0.0
            for i, k in enumerate(missing_b, 1):
                dv, sv, gms = embed_bgem3_http(BGEM3_URL, doc_map[k])
                d_cache[k] = dv
                s_cache[k] = sv
                gms_tot += gms
                if i % 15 == 0 or i == len(missing_b):
                    print(f"  [{domain} bgem3] {i}/{len(missing_b)} docs (gpu_ms={gms_tot:.0f})", flush=True)
            np.savez_compressed(pd, **d_cache)
            ps.write_text(json.dumps(s_cache))
            timings[f"{domain}_bgem3_gpu_ms"] = round(gms_tot, 1)

        print(f"[{domain}] All embeddings cached in {time.perf_counter()-t_dom:.1f}s.", flush=True)

    (CACHE_DIR / "index_build_timings.json").write_text(json.dumps(timings, indent=2))
    print("ALL EMBEDDING CACHES COMPLETE!", json.dumps(timings, indent=2), flush=True)


if __name__ == "__main__":
    precompute_all()
