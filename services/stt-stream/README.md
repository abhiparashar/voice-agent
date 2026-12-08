# stt-stream (STT pass 1)

Streaming STT server. Model: SraVaani-0.5-live (fallback: Nemotron 3.5 ASR Streaming). See [ADR-0001](../../docs/adr/0001-two-pass-stt.md).

**Contract (WebSocket):** in = 16 kHz PCM, 20 ms frames + optional language hint · out = partial transcripts, word timings, end-of-speech probability · must support backpressure and close on hang-up. Stateless across calls; batches streams on the GPU.
