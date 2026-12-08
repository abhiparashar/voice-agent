# ADR-0004: LLM shortlist and serving

- **Status:** Proposed — final pick comes from the [LLM evaluation plan](../llm-eval-plan.md)
- **Date:** 2026-12-08

## Context

The LLM sits between STT pass 2 and TTS. It must hit p95 TTFT ≤ 250 ms, call tools reliably, and reply correctly in Indian English, Hindi, Tamil, Marathi and Hinglish.

Notes on Gemma 4 (checked 2026-12-08):

- **There is no official Gemma "voice" model.** Google's release log shows Gemma 4 (E2B, E4B, 26B A4B, 31B), MTP drafters, Gemma 4 12B Unified, EmbeddingGemma 2 and CellGemma — nothing speech-to-speech.
- **Gemma 4 26B A4B is text + image only.** Audio input exists only on E2B, E4B and 12B. It fits the LLM slot, not STT/TTS.
- **Why it's a strong candidate:** MoE with ~4B active params (fast decode), Google's MTP drafters for speculative decoding, native tool calling and system prompts, Apache 2.0. Reported TTFT on vLLM + FP8 + H100: ~100–300 ms.
- **Memory follows total params:** ~26 GB in FP8 → fits one L40S/H100 with KV-cache headroom.
- **Unknown:** no public Hindi/Tamil/Marathi benchmarks — must be tested.
- Salesforce SOV-Omni-1-Mini (Whisper encoder + Gemma 4 31B, Dec 2026) is English-only and turn-based — not usable for our languages yet.

## Decision

Evaluate nine models (see eval plan): Gemma 4 26B A4B, Nemotron 3 Nano 30B-A3B, Qwen4-35B-A3B, Gemma 4 31B, Qwen3.8-27B, Sarvam-105B-1711, Gnani Evon v3.3, Gemma 4 E4B (floor), plus our production API model (ceiling).

Serving defaults for every candidate:

```bash
vllm serve <model-fp8-checkpoint> \
  --max-model-len 8192 \
  --limit-mm-per-prompt '{"image":0,"video":0}' \
  --enable-prefix-caching \
  --enable-auto-tool-choice --tool-call-parser <model's parser>
# + speculative decoding (MTP for Gemma 4; EAGLE / n-gram for others)
```

- Thinking mode **off** in the voice loop.
- Stable prefix (system prompt + tool schemas) first, for prefix caching.
- Lower temperature on tool turns; test against the vendor's recommended sampling.
- Measure tokens-per-word in each language — it drives TTFT, TTS start time and cost.

## Consequences

- Expected outcome: a fast MoE (e.g. Gemma 4 26B A4B) wins on speed per GPU; an Indic specialist (e.g. Sarvam-105B) may win Tamil/Marathi quality → language routing is a supported option.
- Audio-native LLMs (Gemma 4 E4B/12B with audio in) are a later experiment against the cascade, not v1.
