# ADR-0001: Two-pass STT

- **Status:** Accepted (pending license sign-off for pass 2)
- **Date:** 2026-12-08

## Context

We need accurate transcripts in Indian English, Hindi, Tamil, Marathi and Hinglish, plus low-latency partials for barge-in and turn detection. Open Indic STT models today are either accurate but offline, or streaming but much less accurate:

| Model | Mode | Hindi | Tamil | Marathi | English | License |
|---|---|---|---|---|---|---|
| [Indic-Transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) | Offline (≤ 45 s per call) | 3.5 | 9.0 | 5.7 | not reported | Indic Open Model License |
| [SraVaani-0.5-live](https://huggingface.co/ARTPARK-IISc/SraVaani-0.5-live) @ 480 ms lookahead | Streaming | 19.3 | 32.8 | 25.2 | 27.4 | MIT |

(Indic-Transcribe numbers are OIWER on Voice of India; SraVaani numbers are WER from its card. Not directly comparable, but the gap is large.)

## Decision

- **Pass 1 (streaming, every frame):** SraVaani-0.5-live → partials for barge-in and turn detection.
- **Pass 2 (end of turn, whole utterance):** Indic-Transcribe-core (flex in mixed-script mode for Hinglish). This is the transcript the LLM sees.
- If pass 2 exceeds 150 ms, fall back to the pass-1 text.
- Voice-agent turns are short (2–10 s), and Indic-Transcribe reports RTFx 911 on one H100, so pass 2 should add tens of milliseconds.

## Consequences

- Two STT services (`services/stt-stream`, `services/stt-final`), which can share one GPU.
- **License risk:** Indic-Transcribe's license requires Bodhan AI's written sign-off for running it as an API or hosted service that others call. Until that is granted, the license-clean fallback is:
  - [Tara](https://huggingface.co/Trelis/tara) (Apache 2.0, Whisper large-v3 based) for Hindi / English / Hinglish.
  - IndicConformer 600M (MIT) fine-tuned on our call audio for Tamil and Marathi.
- Alternative pass 1 for Hindi/English: Nemotron 3.5 ASR Streaming (no Tamil/Marathi out of the box).
- All published numbers are on wideband audio; both passes must be evaluated and fine-tuned on 8 kHz call audio.
