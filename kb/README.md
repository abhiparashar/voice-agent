# kb

Knowledge ingestion pipeline for RAG: parse sources (policies, FAQs, product catalogue, SOPs) → clean → chunk for spoken answers (one answerable fact per chunk, ~100–250 tokens, title/section path as context) → embed (dense + sparse) → index in Qdrant.

- Metadata per chunk: language, product, customer segment, valid-from / valid-to, source ID, owner.
- Versioned indexes with one-command rollback; re-index on source change.
- Gap loop: questions with no good passage (from the flywheel) become KB tasks.
