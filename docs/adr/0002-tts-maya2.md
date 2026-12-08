# ADR-0002: TTS — Maya 2 Native, language passed explicitly

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

TTS must cover Indian English, Hindi, Tamil, Marathi and Hinglish, stream with low time-to-first-audio, batch across calls, and carry a commercial-friendly license.

| Model | Languages (of ours) | Streaming / batching | Language selection | License |
|---|---|---|---|---|
| [Maya 2 Native](https://huggingface.co/DhanushKorada/maya2-native) | en, hi, ta, mr (+8 more) | WebSocket streaming, continuous batching; p50 111 ms TTFA at 224 streams on one H100 NVL | **Explicit** language code required | Apache-2.0 (Mimi codec CC-BY-4.0) |
| [Indic-Speak](https://huggingface.co/bodhan-ai/indic-speak) | 23 incl. ours | Returns a full waveform; no streaming interface documented | Voice/speaker selects language | Indic Open Model License (hosted use needs sign-off) |
| [Indic Parler-TTS](https://huggingface.co/ai4bharat/indic-parler-tts) | hi, ta, mr, Indian English | No latency figures published | Inferred from text | Apache 2.0 |
| [IndicF5](https://huggingface.co/ai4bharat/IndicF5) | hi, ta, mr (no English) | No streaming; needs reference audio per call | Undocumented (presumably from text) | MIT |
| Magpie TTS Multilingual | Hindi only of ours | Yes | Explicit | NVIDIA Open Model License |

Measured Maya CER: Hindi 1.52%, Tamil 4.42%, Marathi 1.66%; code-mix 3.51% (scorer v2).

## Decision

Use **Maya 2 Native**. The agent passes `language` (`en`/`hi`/`ta`/`mr`) on **every** request, chosen by:

1. `call.lang`, set once per call by language detection ([ADR-0003](0003-language-detection.md)).
2. A per-clause script router: Tamil script → `ta`; Devanagari → `call.lang` (Hindi vs Marathi can't be told apart by script); a full Latin-script sentence (≥ 3 words) → `en`; anything else → `call.lang`.

Hinglish is sent as `hi`, in Devanagari with English words in Latin script (the form Maya was measured on). Romanized Hinglish is never sent to TTS. One voice per call, never switched mid-call.

## Consequences

- Our normalizer runs before TTS; either disable Maya's built-in normalization or test that double-normalizing doesn't mangle text.
- No word timestamps documented → barge-in truncation estimates the cut point from played audio duration.
- Maya's server ships without authentication → add auth in front of it before production.
- svara-TTS (Apache-2.0, LoRA-friendly) is the path for a custom brand voice; Piper is the CPU fallback tier.
