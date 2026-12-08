# ADR-0005: RAG for voice

- **Status:** Accepted (embedder/reranker choice pending benchmark)
- **Date:** 2026-12-08

## Context

Callers ask policy, FAQ and product questions whose answers change over time and must not be improvised. Putting all of that in the system prompt bloats every turn (hurting prefix caching and TTFT) and goes stale. Voice adds constraints chat RAG doesn't have:

- **Latency:** the whole turn budget is ~600 ms; retrieval can't add a serial 200 ms.
- **Input:** queries are ASR transcripts — noisy, code-mixed, sometimes romanized Hinglish.
- **Output:** answers are spoken — 1–2 sentences, no lists, no URLs.
- **Risk:** a wrong or expired policy read aloud is a compliance problem.

## Decision

1. **Retrieval is a tool, not a pipeline stage.** The LLM calls `search_knowledge(query, lang, product?)` only on knowledge turns.
2. **Hybrid retrieval:** sparse/BM25 + dense vectors in Qdrant, merged with reciprocal-rank fusion; rerank the top ~20 with a multilingual cross-encoder; pass the top 3 passages.
3. **Filters:** language, product/segment, and validity dates on every query.
4. **Latency:**
   - `Prefetch(partial_text)` fires on pass-1 partials when end-of-turn probability rises; the result is reused if the final transcript is close.
   - Per-call cache and a semantic cache for frequent questions.
   - Embedder + reranker batched on GPU, co-located with STT via MPS.
   - Budget: retrieval p95 ≤ 80 ms.
5. **Grounding:** policy answers come only from retrieved passages; passage IDs are logged per turn; nothing relevant → say so and offer a human transfer.
6. **Ingestion (`kb/`):** chunk for speech (one answerable fact per chunk, ~100–250 tokens, title/section path as context), versioned indexes with rollback, re-index on source change.
7. **Models to benchmark on our own KB** (not chosen yet): BGE-M3 and multilingual-e5-large-instruct as embedders; bge-reranker-v2-m3 as reranker. Check current Indic retrieval leaderboards before benchmarking; candidates change quickly.

## Consequences

- New service `services/rag/`, new pipeline `kb/`, new eval set (300 questions per language with gold passages; recall@k, MRR, faithfulness, answer correctness).
- Gate for Phase 4: recall@5 ≥ 90%, faithfulness ≥ 95%, retrieval p95 ≤ 80 ms.
- Hinglish: evaluate querying as-transcribed vs transliterated to Devanagari (or both) per embedder.
- Each knowledge source needs a named owner; stale sources are a top risk.
