# stt-final (STT pass 2 + language ID)

Offline, high-accuracy STT run once per turn on the whole utterance. Model: Indic-Transcribe-core / flex (license sign-off pending; fallback Tara + IndicConformer). See [ADR-0001](../../docs/adr/0001-two-pass-stt.md) and [ADR-0003](../../docs/adr/0003-language-detection.md).

**Contract (gRPC):**
- `Transcribe(pcm ≤ 30 s, lang, mode)` → final text, language, confidence · target p95 ≤ 80 ms for 5 s of audio.
- `Identify(pcm)` → ranked language distribution, restricted by the caller to `{en, hi, ta, mr}`.

Dynamic batching across calls; 16 kHz mono input.
