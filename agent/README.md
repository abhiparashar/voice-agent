# agent

LiveKit Agents worker (Python, CPU). **The only stateful process per call** — one job per call.

| Folder | Responsibility |
|---|---|
| `plugins/` | `stt_twopass.py` (pass-1 stream + pass-2 final), `llm_vllm.py` (OpenAI-compatible client, abortable), `tts_maya.py` (WebSocket, cancel by context ID), `rag_client.py` (`search_knowledge` tool + prefetch on partials) |
| `turn/` | DeepFilterNet denoise, Silero VAD, turn detector, endpointing delays, barge-in rules, backchannel lists per language |
| `dialog/` | Call state in Redis (`call.lang`, `call.voice`, history), tool router, filler audio, history truncation on barge-in |
| `normalize/` | Per-language normalizers (₹, numbers, dates, phone, IDs), script contract checker, clause chunker (incl. danda `।`) |

Rules: every downstream call is cancellable; every turn emits the trace events defined in the [build plan](../docs/build-plan.md#repo-structure-and-service-contracts).

Phase 1: tools live here as mock functions; one STT service; Hindi + English.
