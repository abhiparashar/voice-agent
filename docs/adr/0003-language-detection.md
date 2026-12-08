# ADR-0003: Language detection strategy

- **Status:** Accepted
- **Date:** 2026-12-08

## Context

Every downstream choice depends on the caller's language: STT pass-2 language, LLM route, TTS `language` and voice. Options:

- **Detect from text in TTS** — unreliable: Hindi and Marathi share Devanagari, and short clauses ("OK", "₹250") misdetect. Our agent already knows the language anyway.
- **Detect from audio in STT** — the right place. [Indic-Transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) identifies the language when `lang` is omitted (one extra decoder step) and exposes `identify()` with a ranked distribution.

Caveat: its detection is uneven. [Indic-Transcribe-flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex) reports per-language LID accuracy of 0.98 for Tamil but 0.26 for Hindi, attributed to confusable neighbours (Bhojpuri, Maithili, Urdu are absorbed by Hindi). The card recommends passing `lang` whenever it is known.

## Decision

1. **Use priors first:** campaign / phone-number language, the caller's previous calls, IVR choice.
2. **Otherwise detect once per call:** buffer the caller's first 2–3 s of speech, run `identify()`, **restrict the ranking to {en, hi, ta, mr} and renormalize**. Store as `call.lang`.
3. **Low confidence → ask once:** "Hindi, English, Tamil ya Marathi?"
4. **After that, pass `lang` explicitly** to STT pass 2, the LLM route and TTS.
5. **Switch only if** the caller stays in another language for 2 consecutive turns.

Hinglish is not a separate label: detection returns `hi` (or `en`); the transcript carries the mix.

## Consequences

- Must measure detection on 200 labelled calls per language, including 8 kHz audio and Hindi-vs-Marathi pairs, before trusting it.
- Alternatives considered: open-vakgyata (dedicated Indic LID, but CC-BY-NC-4.0 — not for commercial use); Whisper large-v3 used only for LID on the first 3 s (MIT; validate on 8 kHz Indian audio first).
