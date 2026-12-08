# rag

Retrieval service for knowledge turns. See [ADR-0005](../../docs/adr/0005-rag-for-voice.md).

**Contract (gRPC):**
- `Search(query, lang, filters)` → top-k passages with IDs, scores, source and validity dates · p95 ≤ 80 ms.
- `Prefetch(partial_text, lang, call_id)` → warms the per-call cache from pass-1 partials.

**Pipeline:** sparse/BM25 + dense search in Qdrant → reciprocal-rank fusion → multilingual reranker on top ~20 → top 3. Language, product and validity-date filters on every query. Embedder and reranker run batched on GPU (shared with STT via MPS).
