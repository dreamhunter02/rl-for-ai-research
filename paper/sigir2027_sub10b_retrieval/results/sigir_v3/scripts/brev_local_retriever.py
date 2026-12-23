#!/usr/bin/env python3
"""Localhost Modern Neural-IR Server for Brev H100 (GPU 1):
  - Qwen/Qwen3-Embedding-4B (~8 GB bf16)
  - BAAI/bge-m3 (~2.2 GB fp16, dense + learned sparse)
  - BAAI/bge-reranker-v2-m3 (~1.2 GB fp16)
Serves /embed_qwen3, /embed_bgem3, /rerank on http://127.0.0.1:8100
with exact CUDA-synchronized `gpu_ms` timing and ~0.2ms localhost overhead.
"""
from __future__ import annotations

import time
import torch
import uvicorn
from fastapi import FastAPI
from FlagEmbedding import BGEM3FlagModel
from sentence_transformers import CrossEncoder, SentenceTransformer

app = FastAPI()
qwen3 = None
bgem3 = None
reranker = None


@app.on_event("startup")
def load_models():
    global qwen3, bgem3, reranker
    print("[retriever] Loading Qwen3-Embedding-4B, BGE-M3, bge-reranker-v2-m3 on CUDA...", flush=True)
    qwen3 = SentenceTransformer(
        "Qwen/Qwen3-Embedding-4B",
        device="cuda",
        model_kwargs={"torch_dtype": torch.bfloat16},
    )
    qwen3.max_seq_length = 1024
    bgem3 = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, device="cuda")
    reranker = CrossEncoder(
        "BAAI/bge-reranker-v2-m3",
        device="cuda",
        max_length=1024,
        automodel_args={"torch_dtype": torch.float16},
    )
    print("[retriever] ALL 3 RETRIEVAL MODELS LOADED!", flush=True)


@app.get("/health")
def health():
    return {"ok": qwen3 is not None and bgem3 is not None and reranker is not None}


@app.post("/embed_qwen3")
def embed_qwen3(payload: dict):
    texts = payload.get("texts") or []
    is_query = bool(payload.get("is_query", False))
    if not texts:
        return {"embeddings": [], "gpu_ms": 0.0}
    if is_query:
        texts = [
            f"Instruct: Given a search query, retrieve relevant document passages that answer the query\nQuery: {t}"
            for t in texts
        ]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    vecs = qwen3.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0
    return {"embeddings": vecs.astype("float32").tolist(), "gpu_ms": round(gpu_ms, 3)}


@app.post("/embed_bgem3")
def embed_bgem3(payload: dict):
    texts = payload.get("texts") or []
    return_sparse = bool(payload.get("return_sparse", True))
    if not texts:
        return {"dense": [], "sparse": [], "gpu_ms": 0.0}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = bgem3.encode(
        texts,
        batch_size=64,
        max_length=1024,
        return_dense=True,
        return_sparse=return_sparse,
        return_colbert_vecs=False,
    )
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0
    dense = out["dense_vecs"].astype("float32").tolist()
    sparse = []
    if return_sparse and out.get("lexical_weights") is not None:
        for lw in out["lexical_weights"]:
            items = sorted(lw.items(), key=lambda x: -float(x[1]))[:64]
            sparse.append({str(k): round(float(v), 4) for k, v in items if float(v) > 0.0})
    return {"dense": dense, "sparse": sparse, "gpu_ms": round(gpu_ms, 3)}


@app.post("/rerank")
def rerank(payload: dict):
    query = payload.get("query") or ""
    passages = payload.get("passages") or []
    if not passages:
        return {"scores": [], "gpu_ms": 0.0}
    pairs = [[query, p[:3500]] for p in passages]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    scores = reranker.predict(pairs, batch_size=64, show_progress_bar=False)
    torch.cuda.synchronize()
    gpu_ms = (time.perf_counter() - t0) * 1000.0
    return {"scores": [float(s) for s in scores], "gpu_ms": round(gpu_ms, 3)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8100, log_level="warning")
