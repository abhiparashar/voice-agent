# tts

Wrapper around the Maya 2 Native streaming server. See [ADR-0002](../../docs/adr/0002-tts-maya2.md).

**Contract (WebSocket):** in = clause text + `voice` + `language` (always explicit: `en`/`hi`/`ta`/`mr`) + `context_id` · out = 24 kHz PCM in 80 ms frames · must support cancel and flush by `context_id`.

The wrapper adds authentication (Maya's server has none), metrics and the 24 → 8 kHz resample for PSTN.
