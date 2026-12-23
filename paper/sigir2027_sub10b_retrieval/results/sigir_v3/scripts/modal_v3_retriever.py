"""Co-located Modern Neural-IR Server on Modal L40S (sigir-v3-retriever):
  - Qwen/Qwen3-Embedding-4B (2026/2027-standard dense retriever)
  - BAAI/bge-m3 (dense + learned sparse lexical weights)
  - BAAI/bge-reranker-v2-m3 (symmetric cross-encoder reranker)
Returns exact server-side GPU compute time `gpu_ms` separately from HTTP transport.
"""
import time
import modal

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "transformers>=4.51.0",
        "sentence-transformers>=4.0.0",
        "FlagEmbedding>=1.3.3",
        "peft",
        "fastapi",
        "uvicorn",
        "numpy",
    )
)

hf_vol = modal.Volume.from_name("sigir-hf-cache", create_if_missing=True)
app = modal.App("sigir-v3-retriever")


@app.cls(
    image=image,
    gpu="L40S",
    scaledown_window=300,
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/root/.cache/huggingface": hf_vol},
)
@modal.concurrent(max_inputs=24)
class ModernRetriever:
    @modal.enter()
    def load(self):
        import torch
        from sentence_transformers import SentenceTransformer, CrossEncoder
        from FlagEmbedding import BGEM3FlagModel

        self.qwen3 = SentenceTransformer(
            "Qwen/Qwen3-Embedding-4B",
            device="cuda",
            model_kwargs={"torch_dtype": torch.bfloat16},
        )
        self.qwen3.max_seq_length = 1024
        self.bgem3 = BGEM3FlagModel("BAAI/bge-m3", use_fp16=True, device="cuda")
        self.reranker = CrossEncoder(
            "BAAI/bge-reranker-v2-m3",
            device="cuda",
            max_length=1024,
            automodel_args={"torch_dtype": torch.float16},
        )

    @modal.fastapi_endpoint(method="POST")
    def embed_qwen3(self, payload: dict):
        import torch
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
        vecs = self.qwen3.encode(
            texts,
            normalize_embeddings=True,
            batch_size=32,
            show_progress_bar=False,
        )
        torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0
        return {"embeddings": vecs.astype("float32").tolist(), "gpu_ms": round(gpu_ms, 3)}

    @modal.fastapi_endpoint(method="POST")
    def embed_bgem3(self, payload: dict):
        import torch
        texts = payload.get("texts") or []
        return_sparse = bool(payload.get("return_sparse", True))
        if not texts:
            return {"dense": [], "sparse": [], "gpu_ms": 0.0}
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.bgem3.encode(
            texts,
            batch_size=32,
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
                # Keep top-64 lexical tokens per doc/query for fast sparse scoring
                items = sorted(lw.items(), key=lambda x: -float(x[1]))[:64]
                sparse.append({str(k): round(float(v), 4) for k, v in items if float(v) > 0.0})
        return {"dense": dense, "sparse": sparse, "gpu_ms": round(gpu_ms, 3)}

    @modal.fastapi_endpoint(method="POST")
    def rerank(self, payload: dict):
        import torch
        query = payload.get("query") or ""
        passages = payload.get("passages") or []
        if not passages:
            return {"scores": [], "gpu_ms": 0.0}
        pairs = [[query, p[:3500]] for p in passages]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        scores = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        torch.cuda.synchronize()
        gpu_ms = (time.perf_counter() - t0) * 1000.0
        return {"scores": [float(s) for s in scores], "gpu_ms": round(gpu_ms, 3)}
