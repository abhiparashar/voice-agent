# Cascaded Voice Agent Build Plan

_As of 2026-12-08 · owner: @abhiparashar_

## Goal, scope and targets

Goal: build a self-hosted, production-grade cascaded voice agent (streaming STT → open-weight LLM → streaming TTS) for Indian English, Hindi, Tamil, Marathi and Hinglish. It must reach ≤ 600 ms p50 server-side voice-to-voice latency, which is about 1 s on a phone call.

- **In scope:** telephony (SIP/PSTN) and WebRTC, turn detection and barge-in, tool calling, a **RAG knowledge layer** for policy, FAQ and product questions, **GPU optimization** of every model service (profiling, quantization, speculative decoding, CUDA graphs, custom Triton kernels, GPU sharing), observability, evaluation, autoscaling, and the data flywheel.
- **Out of scope for v1:** speech-to-speech and audio-native models (tracked as experiments only), cloning real people's voices, and languages beyond these five.
- **Assumptions (change if wrong):**
  - Cloud GPUs of L40S or H100 class in an Indian region.
  - v1 is sized for 100 concurrent calls at peak.
  - English and Hindi carry most of the traffic.

**Service-level objectives (v1)**

| Metric | Target | Measured from → to |
| --- | --- | --- |
| Server-side voice-to-voice, p50 | ≤ 600 ms | End of user speech → first TTS audio leaving the agent |
| Server-side voice-to-voice, p95 | ≤ 900 ms | Same |
| Phone voice-to-voice, p50 | ≈ 1.0–1.2 s | Caller's ear; telephony adds roughly 300–600 ms |
| Wrong interruptions (agent cuts the caller off) | < 3% of turns | Turn-detector log vs. labelled sample |
| Task success on the eval set | Within 10 points of the reference, per language | Eval harness |
| Call setup success | ≥ 99.9% | SIP and room join logs |

**Latency budget (server-side p50)**

| Stage | Budget | Main lever |
| --- | --- | --- |
| Endpointing (deciding the caller finished) | 200–300 ms | Audio turn detector, so less silence is needed |
| STT pass 2 final transcript | ~50 ms | Fast offline model on a short utterance |
| LLM time-to-first-token | 150–250 ms | Prefix caching, FP8, few active parameters |
| TTS time-to-first-audio | ~110 ms | Maya 2 Native: p50 111 ms at 224 streams on one H100 NVL |
| Agent overhead and in-cluster network | ≤ 50 ms | Co-located services, persistent gRPC/WebSocket connections |
| RAG retrieval (knowledge turns only) | ≤ 80 ms p95, mostly hidden | Prefetch on pass-1 partials, GPU-batched embedder + reranker, per-call and semantic caches |

The stages add up to 560–760 ms on a normal turn. On knowledge turns, retrieval runs in parallel with endpointing (prefetched from partial transcripts), so it should add little or nothing if prefetch hits. Hitting 600 ms therefore requires the low end of the endpointing and LLM ranges, which is why turn detection and LLM serving get the most engineering time.

## Architecture at a glance

The system splits into planes that scale independently. CPU agent workers hold one call each, and shared GPU services batch work across all calls. That split keeps cost per call low.

```mermaid
flowchart TB
  subgraph Media["Media plane · CPU"]
    PSTN["Phone caller<br/>PSTN, 8 kHz"] <--> SIP["SIP gateway<br/>trunk + livekit-sip"] <--> SFU["LiveKit SFU<br/>one room per call"]
    WEB["Web / app user<br/>WebRTC, 48 kHz"] <--> SFU
  end
  subgraph Agent["Agent plane · CPU · one job per call"]
    DN["Denoise<br/>DeepFilterNet"] --> VAD["VAD<br/>Silero"] --> TD["Turn detector<br/>audio model"] --> DLG["Dialog<br/>tools, Redis"] --> NRM["Normalizer<br/>script, chunks"]
  end
  subgraph Inference["Inference plane · GPU pools, batched across calls"]
    S1["STT pass 1<br/>streaming partials"]
    S2["STT pass 2<br/>final at end of turn"]
    LLM["LLM<br/>vLLM, FP8"]
    TTS["TTS<br/>Maya 2 Native"]
    RAG["RAG<br/>embedder + reranker (GPU)<br/>hybrid index (Qdrant)"]
  end
  subgraph DC["Data and control planes"]
    FLY["Data flywheel<br/>record, redact, label, fine-tune, gate"]
    OBS["Observability<br/>OpenTelemetry, Prometheus, DCGM"]
    KB["Knowledge ingestion<br/>docs → chunks → index"]
  end
  SFU <-->|audio in and out| DN
  DLG <-->|streams, cancellable| S1
  DLG <--> S2
  DLG <--> LLM
  DLG <-->|search_knowledge| RAG
  NRM <--> TTS
  KB --> RAG
  Agent -->|traces, recordings| DC
  Inference --> DC
```

**How a turn flows:**

1. Caller audio reaches the agent through the SFU.
2. The agent denoises it, detects the end of the turn, and sends the audio to STT.
3. It sends the transcript to the LLM, normalizes the reply clause by clause, and streams each clause to TTS.
4. The synthesized audio goes back out through the same room.

Every step emits trace events, and consented calls feed the data flywheel.

## Final stack

Every layer has a v1 pick and a fallback. Where a license may block the v1 pick, the fallback is the license-clean choice. Every model sits behind a service interface so it can be swapped.

| Layer | v1 pick | Fallback | Why |
| --- | --- | --- | --- |
| Media transport | LiveKit server (WebRTC SFU) | — | Open source, worker-pool dispatch, Kubernetes-ready |
| Telephony | Indian SIP trunk → livekit-sip | — | Brings PSTN calls into rooms as 8 kHz audio |
| Orchestration | LiveKit Agents (Python) with custom plugins | Pipecat | Most integrated production path; plugins call your self-hosted services |
| Noise suppression | DeepFilterNet on agent CPU | RNNoise | Phone-line noise hurts both VAD and STT |
| VAD | Silero VAD | — | Cheap speech/non-speech gate on CPU |
| Turn detection | LiveKit turn detector v1-mini (CPU) | Smart Turn v3 (BSD-2, 23 languages) | Hears the end of a turn from the audio, so less silence is needed |
| STT pass 1 (streaming) | SraVaani-0.5-live (MIT) | Nemotron 3.5 ASR Streaming, fine-tuned for Tamil and Marathi | Partial transcripts for barge-in and turn detection |
| STT pass 2 (final) | Indic-Transcribe-core / flex | Tara (Hindi, English, Hinglish) + IndicConformer fine-tuned (Tamil, Marathi) | Best measured Indic accuracy; hosted use needs Bodhan AI's written sign-off |
| LLM | Decided by the [LLM evaluation plan](llm-eval-plan.md) | — | Shortlist: Gemma 4 26B A4B, Nemotron 3 Nano, Qwen4-35B-A3B, Sarvam-105B-1711 and five more |
| LLM serving | vLLM: FP8, prefix caching, speculative decoding | SGLang | Continuous batching, OpenAI-compatible API |
| Text normalization | Our own per-language normalizer + script contract | — | Numbers, ₹, dates and IDs are where TTS breaks most |
| TTS | Maya 2 Native (Apache-2.0) | svara-TTS (LoRA brand voice); Piper (CPU tier) | 12 languages incl. hi/ta/mr/en, WebSocket streaming, continuous batching |
| RAG embeddings | Multilingual embedder benchmarked on our KB (candidates: BGE-M3, multilingual-e5-large-instruct; check current Indic retrieval leaderboards) | Per-language embedders | Must handle Hindi, Tamil, Marathi, English and romanized Hinglish queries |
| RAG reranker | Multilingual cross-encoder (candidate: bge-reranker-v2-m3) | No reranker, fusion only | Lifts top-3 precision so the LLM sees fewer, better passages |
| Vector + keyword index | Qdrant (dense + sparse hybrid) | pgvector + Postgres full-text | Hybrid search, payload filters (language, product, validity dates) |
| GPU profiling | Nsight Systems, Nsight Compute, PyTorch profiler, DCGM exporter | — | Every optimization starts from a profile, not a guess |
| GPU runtime | CUDA graphs, torch.compile, TensorRT / TensorRT-LLM where supported, custom Triton kernels | — | Remove launch overhead, fuse memory-bound ops |
| GPU sharing | NVIDIA MPS for small co-located models; MIG on H100 for isolation | Separate GPUs | Packs STT + embedder + reranker onto one GPU without starving any |
| Dialog state | Redis | — | Lets a call recover if its worker dies |
| Platform | Kubernetes, one GPU node pool per model service | — | Each pool scales on its own |
| Observability | OpenTelemetry, Prometheus, Grafana, Loki | — | One trace per turn across all services |

## Repo structure and service contracts

Use one monorepo with one folder per deployable. The agent talks to each model service over a streaming contract that supports cancellation, so barge-in can stop work mid-flight.

```text
voice-agent/
  agent/              LiveKit Agents worker (CPU)
    plugins/          stt_twopass.py, llm_vllm.py, tts_maya.py
    turn/             VAD + turn-detector wrappers, barge-in logic
    dialog/           state (Redis), tool router, history truncation
    normalize/        per-language text normalizers, script contract
  services/
    stt-stream/       pass-1 streaming server (WebSocket, batched)
    stt-final/        pass-2 offline server (gRPC, dynamic batching)
    tts/              Maya 2 Native server wrapper (WebSocket)
    llm/              vLLM configs, chat templates, tool-parser tests
    rag/              retrieval server: embedder + reranker + hybrid search
  kb/                 knowledge ingestion: parse, clean, chunk, embed, index
  perf/               profiles, benchmarks, Triton kernels, optimization reports
  tools/              mock and real tool backends
  eval/               STT WER, TTS CER/MOS, LLM harness, RAG evals, simulated calls
  load/               load generator + SIP call generator
  data/               flywheel: ingest, label, train, release
  deploy/             Helm charts, Terraform, GPU node pools
  observability/      dashboards, alerts, trace schema
```

| Interface | Transport | Agent sends | Service streams back | Must support |
| --- | --- | --- | --- | --- |
| STT pass 1 | WebSocket | 16 kHz PCM in 20 ms frames + language hint | Partial transcripts, word timings, end-of-speech probability | Backpressure; close on hang-up |
| STT pass 2 | gRPC | Whole utterance PCM (≤ 30 s) + language | Final text, language ID, confidence | p95 ≤ 80 ms for 5 s of audio |
| LLM | HTTP SSE (OpenAI chat completions) | Messages, tools, stable system prompt for prefix caching | Tokens + tool calls | Abort mid-stream on barge-in |
| TTS | WebSocket | Text clause by clause + voice + language + context ID | 24 kHz PCM in 80 ms frames | Cancel and flush by context ID |
| Tools | HTTP/gRPC | JSON arguments | JSON result | 2 s timeout; filler audio after 300 ms |
| RAG | gRPC | Query text + language + call context (product, customer segment); `Prefetch` with partial text | Top-k passages with IDs, scores, source and validity dates | p95 ≤ 80 ms; prefetch results cached per turn; language and validity filters |

**Event model:** each turn emits timestamped events on one OpenTelemetry trace keyed by `call_id` and `turn_id`:

`speech_start` → `partial` → `end_of_turn` → `final_transcript` → `llm_first_token` → `first_clause` → `tts_first_audio` → `playback_start`, plus `rag_prefetch`, `rag_result`, `barge_in` and `turn_end`.

Every latency metric in this plan is a difference between two of these events.

**Barge-in truncation:** keep in the LLM history only the words the caller actually heard. Maya's documentation does not mention word timestamps. If it has none, estimate the cut point from the audio duration already played and the characters per clause.

## Build roadmap

The build takes about 18 weeks for two engineers. Each phase ends at a measurable gate, and the latency target tightens from 800 ms to 600 ms as the phases progress. Phases 2 to 6 overlap: RAG (phase 4) and GPU optimization (phase 6) run as their own workstreams.

| Phase | W1 | W2 | W3 | W4 | W5 | W6 | W7 | W8 | W9 | W10 | W11 | W12 | W13 | W14 | W15 | W16 | W17 | W18 | Exit gate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 · Skeleton | ■ | ■ | | | | | | | | | | | | | | | | | Hindi call end to end |
| 2 · Real-time behaviour | | | ■ | ■ | ■ | | | | | | | | | | | | | | ≤ 800 ms p50 server-side |
| 3 · Model services | | | | ■ | ■ | ■ | ■ | | | | | | | | | | | | Contract tests pass |
| 4 · RAG knowledge layer | | | | | | ■ | ■ | ■ | ■ | | | | | | | | | | recall@5 ≥ 90%, p95 ≤ 80 ms |
| 5 · Evaluation + CI gates | | | | | ■ | ■ | ■ | ■ | ■ | ■ | ■ | | | | | | | | LLM picked, gates in CI |
| 6 · GPU optimization | | | | | | | | ■ | ■ | ■ | ■ | ■ | | | | | | | ≤ 600 ms p50; perf report per service |
| 7 · Scale and reliability | | | | | | | | | | | | ■ | ■ | ■ | | | | | p95 ≤ 900 ms at 100 calls |
| 8 · Data flywheel | | | | | | | | | | | | | | ■ | ■ | ■ | ■ | | Tuned STT beats base |
| 9 · Hardening and launch | | | | | | | | | | | | | | | | | ■ | ■ | Canary meets SLOs 1 week |

1. **Skeleton (W1–2)**
   - Docker Compose dev stack: LiveKit server, livekit-sip, Redis and one agent worker.
   - Simple baseline models (non-streaming is fine): one STT, one small LLM on vLLM, Piper or another basic TTS.
   - A SIP test number and a WebRTC test page.
   - An OpenTelemetry trace for every turn, from day one.
   - Gate: a 3-turn Hindi phone call with a mock tool completes, with latency visible per stage.
2. **Real-time behaviour (W3–5)**
   - Stream every stage: STT partials, LLM tokens, clause chunker into streaming TTS.
   - Silero VAD + turn detector, with endpointing delays.
   - Barge-in: abort the LLM and TTS, flush audio, truncate history.
   - Two-pass STT and language-ID routing.
   - Normalizer and script contract v1 for Hindi and English.
   - Gate: ≤ 800 ms p50 server-side.
3. **Model services (W4–7)**
   - The two STT servers and the Maya TTS server built to the service contracts, with batching.
   - vLLM deployments for the LLM candidates.
   - Tamil and Marathi added end to end.
   - Gate: cancel, backpressure and timeout contract tests pass.
4. **RAG knowledge layer (W6–9)**
   - Knowledge ingestion pipeline (`kb/`): parse policies, FAQs, product data → clean → chunk for spoken answers → embed → index, with versioned indexes.
   - Retrieval service (`services/rag/`): hybrid BM25 + dense search, reciprocal-rank fusion, multilingual reranker, language and validity filters.
   - `search_knowledge` tool in the agent, prefetch on pass-1 partials, per-call and semantic caches.
   - Grounded answering: policy answers only from retrieved passages; "transfer to a human" when nothing relevant is found.
   - RAG eval set: 300 questions per language, including romanized Hinglish and ASR-noisy queries.
   - Gate: recall@5 ≥ 90%, faithfulness ≥ 95%, retrieval p95 ≤ 80 ms.
5. **Evaluation + CI gates (W5–11)**
   - Run the [LLM evaluation plan](llm-eval-plan.md), including knowledge-turn scenarios that use RAG.
   - STT WER harness on 8 kHz and wideband audio; TTS CER and listening tests; RAG retrieval and faithfulness evals.
   - 100-call end-to-end regression set using simulated callers.
   - Gate: LLM chosen; release gate running in CI.
6. **GPU optimization (W8–12)**
   - Baseline profile of every GPU service with Nsight Systems / PyTorch profiler; roofline analysis of the hottest kernels with Nsight Compute.
   - LLM: FP8 / NVFP4 quantization with per-language quality checks, prefix caching, speculative decoding (MTP / EAGLE) with acceptance-rate tracking, chunked prefill, batch-size vs p95 TTFT curve, speculative start on the pass-1 transcript.
   - STT and TTS: CUDA graphs for fixed-shape streaming steps, torch.compile, TensorRT export where supported, batching-window tuning, chunk and lookahead sweeps, first-clause sizing.
   - One custom Triton kernel in the hot path (e.g. fused audio resample + normalize, or a fused norm/activation in the TTS decoder) that beats the PyTorch baseline.
   - GPU sharing: STT pass 1 + pass 2 + RAG embedder and reranker on one GPU with MPS; test MIG partitions on H100; measure interference.
   - Gate: ≤ 600 ms p50 server-side; a before/after perf report in `perf/` for every GPU service; streams per GPU and GPUs per 100 calls measured.
7. **Scale and reliability (W12–14)**
   - Helm charts, GPU node pools, autoscaling on streams and queue depth, warm pools.
   - Admission control, graceful drain, call recovery from Redis.
   - SIP load test to 150 concurrent calls; chaos tests.
   - Gate: p95 ≤ 900 ms at 100 concurrent calls.
8. **Data flywheel (W14–17)**
   - Consent and recording, redaction pipeline, labelling tool, versioned datasets.
   - First STT fine-tune on 8 kHz call audio; turn-detector fine-tune; RAG gap analysis (questions with no good passage feed KB updates).
   - Gate: the tuned STT beats the base model on our own calls.
9. **Hardening and launch (W17–18)**
   - Authentication on every model service (Maya's server ships without any).
   - Network policies, secrets handling and a PII audit (including the knowledge base).
   - Runbooks, on-call alerts, a 5% canary for one week, then full rollout.
   - Gate: the canary meets every SLO for a week.

## Component deep-dives

Each component below lists the decisions to make and the traps to avoid. Turn detection and text normalization usually decide how good the agent feels, more than model choice does.

### Transport and telephony

- Run LiveKit server and livekit-sip on their own nodes, separate from agent workers. In a LiveKit community load test, a shared 8-vCPU box ran out of CPU at around 25 sessions.
- SIP trunk: inbound numbers, outbound caller ID, G.711 µ-law at 8 kHz.
- Resampling: 8 kHz up to 16 kHz for STT, and TTS's 24 kHz down to 8 kHz for the phone line, with a proper low-pass filter.
- Call features: DTMF, transfer to a human (SIP REFER), answering-machine detection for outbound calls, and recording via egress after a consent prompt.
- Measure jitter and packet loss on the media path; bad audio looks like an STT bug.

### Turn detection and barge-in

- Audio path: noise suppression → Silero VAD → audio turn detector → endpointing delay.
- Start from LiveKit's defaults with a turn detector (minimum delay 0.3 s, maximum 2.5 s), then tune per language on labelled calls.
- Treat it as barge-in only when two things are true: the caller has spoken for more than 250 ms during playback, and the pass-1 partial contains a real word. Then stop TTS, abort the LLM stream and flush the audio buffers.
- Ignore backchannels ("haan", "hmm", "ok", "sari") using a list for each language.
- On phone calls the agent's own voice can leak back into the input. Raise the VAD threshold during playback, or the agent will interrupt itself.

### Two-pass STT

- **Pass 1** runs on every frame. It produces partials; language ID from the first 2–3 s of the call picks the pass-2 language, the LLM route and the TTS voice (see [ADR-0003](adr/0003-language-detection.md)).
- **Pass 2** runs at end of turn on the whole utterance. For Hinglish, use flex's mixed-script mode or Tara. If pass 2 takes more than 150 ms, fall back to the pass-1 text.
- **Inverse text normalization** turns spoken numbers into digits ("do sau pachaas" → 250) before the LLM sees them, because tool arguments need digits.
- Fine-tune both passes on 8 kHz call audio, including our product and brand names.

### LLM and dialog

- Use the model the evaluation picks, on vLLM in FP8 with thinking off and a low temperature for tool turns.
- Put stable content first (system prompt, tool schemas) and changing content after it, so prefix caching skips most of the prompt.
- **Speculative start:** begin the LLM on the pass-1 text when the turn detector is confident. If the pass-2 transcript differs materially, discard that output and restart.
- **Tools:**
  - Play filler audio after 300 ms.
  - Use a 2 s timeout.
  - Make tools idempotent so a retry can't duplicate an action.
  - Confirm aloud before anything irreversible.
- **Context:** keep the last 8–10 turns plus a running summary, so long calls stay inside the context window.
- **Guardrails:** an allowed-topics policy, PII redaction in logs, and refusing instructions spoken by the caller.

### Text normalization and script contract

- **Script contract:** Hindi and Marathi in Devanagari, Tamil in Tamil script, and English words inside Hinglish in Latin script — or whichever form wins the TTS evaluation. State it in the system prompt and check every reply with a regex.
- **Normalizer per language:** ₹ amounts and numbers become words (₹1,250 → "बारह सौ पचास रुपये"), phone numbers are read digit by digit, order IDs character by character, and emails and URLs are spelled out.
- **Clause chunker:** split at punctuation, including the danda (।). Keep the first chunk to 4–15 words so audio starts early.
- Test with at least 200 golden input/output pairs per language.

### TTS

- Serve Maya 2 Native behind a WebSocket wrapper. Choose one voice per language through native-speaker listening tests, and keep the persona consistent across languages.
- **Language is passed explicitly on every request** (Maya does not infer it from text) — see [ADR-0002](adr/0002-tts-maya2.md).
- Stream its 80 ms frames, keep the first clause short, and support cancel by context ID.
- Resample 24 kHz to 8 kHz for the phone line and normalize loudness.
- Keep a pronunciation lexicon for brand names. URLs and long digit strings are known weak spots, so the normalizer must handle them before TTS sees them.
- The model adds no audio watermark, so disclose up front that the caller is speaking to an AI assistant.

### RAG for voice

Voice RAG differs from chat RAG in three ways: a hard latency budget, answers that must be *spoken* in one or two sentences, and queries that arrive as noisy, code-mixed transcripts.

- **When it runs:** only on knowledge turns. The LLM calls a `search_knowledge` tool for policy, FAQ and product questions; normal dialog turns skip retrieval entirely.
- **Ingestion (`kb/`):**
  - Sources: policies, FAQs, product catalogue, SOPs.
  - Clean, then chunk for speech: one answerable fact per chunk, roughly 100–250 tokens, with title and section path kept as context.
  - Metadata on every chunk: language, product, customer segment, valid-from/valid-to dates, source ID.
  - Versioned indexes with one-command rollback; re-index on every source change.
- **Retrieval (`services/rag/`):**
  - Hybrid search: sparse/BM25 + dense vectors, merged with reciprocal-rank fusion.
  - Rerank the top ~20 with a multilingual cross-encoder; pass the top 3 to the LLM.
  - Filter by language and validity date so expired policies never reach the caller.
  - Hinglish: query both as transcribed and transliterated (romanized → Devanagari); test which works better for the chosen embedder.
- **Latency tricks:**
  - Prefetch: when the turn detector's end-of-turn probability rises, query with the pass-1 partial; reuse the result if the final transcript is close enough.
  - Per-call cache (callers repeat themselves) and a semantic cache for the most frequent questions.
  - Embedder and reranker run batched on the GPU in the inference plane, sharing a GPU with STT via MPS.
- **Grounded spoken answers:**
  - For policy questions the LLM answers only from retrieved passages, in 1–2 sentences, with no lists or URLs read aloud.
  - Passage IDs are logged with the turn for audit, never spoken.
  - Nothing relevant retrieved → say so and offer a transfer to a human; never improvise policy.
- **Evals:** 300 questions per language (generated, then native-speaker reviewed), including romanized Hinglish and ASR-noisy variants. Track recall@k, MRR, faithfulness, answer correctness and retrieval latency.

### GPU optimization

Every optimization follows the same loop: **profile → form a hypothesis → change one thing → measure → write it up**. Each round produces a short report in `perf/<service>/<date>.md` with the profile, the change, before/after numbers and quality checks.

- **Tooling:**
  - Nsight Systems for timelines: CPU/GPU gaps, kernel-launch overhead, synchronization stalls.
  - Nsight Compute for per-kernel analysis: roofline position, memory throughput, occupancy.
  - PyTorch profiler for framework-level hotspots; DCGM exporter for SM utilization, memory bandwidth and power in Prometheus.
- **LLM (decode is memory-bandwidth bound, prefill is compute bound):**
  - FP8 / NVFP4 weights with a per-language quality check; Tamil and Marathi often lose more than English.
  - Speculative decoding (MTP drafters for Gemma 4, EAGLE or n-gram for others); track the acceptance rate, not just tokens/s.
  - Prefix caching, chunked prefill, KV-cache sizing; plot the batch-size vs p95 TTFT curve to choose `max-num-seqs`.
- **STT and TTS (many small fixed-shape steps):**
  - CUDA graphs to remove per-step launch overhead; torch.compile; TensorRT export where the model supports it.
  - Tune the dynamic-batching window: a longer window means more throughput but adds latency to every stream.
- **Custom kernel:** write at least one Triton kernel in a real hot path (for example a fused audio resample + normalize, or a fused norm/activation in the TTS decoder) and benchmark it against the PyTorch baseline.
- **GPU sharing:**
  - NVIDIA MPS to co-locate small models (STT pass 1, pass 2, RAG embedder, reranker) on one GPU.
  - MIG partitions on H100 when a noisy neighbour must not affect latency.
  - Measure interference: p95 of each service alone vs. co-located.
- **Capacity math:** use Little's law (concurrency = arrival rate × time in system) to turn per-GPU throughput into GPUs per 100 calls and cost per call-minute.

## Infrastructure and capacity

v1 needs roughly 5–7 GPUs for 100 concurrent calls, including one spare per pool; the RAG embedder and reranker share the STT GPU via MPS unless Phase 6 shows interference. Every pool scales on its own load signal. Treat the sizing below as an estimate until the Phase 7 load test replaces it.

| Node pool | Runs | Hardware (assumed) | Scales on |
| --- | --- | --- | --- |
| Media | LiveKit SFU, livekit-sip | CPU, high network bandwidth | Active rooms |
| Agent | LiveKit Agents workers, VAD, turn detector, normalizer | 8 vCPU nodes, ~20 calls each (measure) | Active calls |
| STT | Pass-1 streaming + pass-2 final | 1 L40S or H100, + 1 spare | Active streams |
| LLM | vLLM replicas | 1–2 H100 or L40S per replica, + 1 spare | Queue depth and p95 TTFT |
| TTS | Maya 2 Native | 1 H100, + 1 spare | Active streams |
| RAG | Embedder + reranker (GPU, shared with STT via MPS); Qdrant (CPU, memory-heavy nodes) | Shared GPU; 3-node Qdrant | Knowledge-turn QPS and p95 retrieval latency |
| Batch | Evals, labelling, fine-tuning | Spot GPUs | Job queue |

**Sizing logic for 100 concurrent calls (estimates):**

- **TTS:** the agent speaks about 40% of call time, so about 40 streams at once. Maya measured 224 streams per H100 NVL, so one GPU is plenty.
- **STT:** pass 1 listens to all 100 calls continuously. Nemotron 3.5 Streaming handles about 240 streams at 80 ms per H100; check SraVaani's real concurrency, which its card doesn't publish.
- **LLM:** one turn every ~8 s per call is about 12.5 requests per second, each with a mostly cached prompt and ~40 output tokens. The load test sets the replica count.

**Scaling and admission control:**

- **Autoscale on load, not CPU:** use active streams and queue depth. Keep a warm minimum of replicas, model weights on local NVMe and pre-pulled images, because a new GPU node takes minutes to become ready.
- **Admission control:** before accepting a call, the dispatcher checks headroom (LLM p95 TTFT, free TTS streams). If there's none, it queues the call or plays a polite "please call back".
- **Deploys:** drain agent workers gracefully and never kill a worker with live calls. Roll out with surge capacity.
- **Regions:** Mumbai as primary, a second Indian region as failover, and the SIP trunk in the same region. Confirm data-residency rules with legal.

**Cost model:** cost per call-minute = (GPU hours × price + CPU + telephony) ÷ call-minutes. Track it weekly next to latency, because every optimization trades one against the other.

## Observability, testing and evaluation

Every call produces one trace, and no release ships without passing its eval gates. Latency and quality regressions are caught in CI, not by callers.

**Dashboards**

- Voice-to-voice p50 and p95 per language, plus a waterfall of the stages for any single turn.
- Wrong-interruption rate, barge-in rate and average turns per call.
- STT confidence and the pass-2 fallback rate.
- LLM TTFT, tool error and timeout rates, and script-rule violations.
- TTS time-to-first-audio and active streams; GPU utilization and queue depth per pool.
- RAG: retrieval p95, prefetch hit rate, cache hit rate, no-result rate (a proxy for knowledge gaps).
- GPU (DCGM): SM utilization, memory bandwidth, memory used, power and temperature per GPU and per MPS client.
- Cost per call-minute.

**Alerts:** p95 voice-to-voice over 900 ms for 5 minutes; call setup failures over 0.1%; error rate over 1% on any model service; SIP trunk errors; GPU memory over 90%.

| Test layer | What it covers | Runs |
| --- | --- | --- |
| Unit | Normalizers, clause chunker, script regex, history truncation | Every commit |
| Contract | Each service's streaming, cancel, backpressure and timeouts | Every commit |
| Integration | Agent with mock model services and mock tools | Every commit |
| Eval gates | STT WER per language on 8 kHz audio; TTS CER from several ASR judges; LLM harness; 100-call end-to-end regression set | Every release |
| End-to-end | Simulated callers (TTS audio) dialling in over SIP | Nightly |
| Load | SIP call generator ramping 1 → 100 → 150 concurrent calls | Weekly and before release |
| Chaos | Kill a worker mid-call, evict a GPU pod, drop the SIP trunk | Monthly |

**Eval sets:**

- STT: our own call audio, plus Vistaar (Indic languages), Svarah (Indian English), Voice of India and CS-FLEURS (code-switching).
- LLM: the 600-conversation set from the [LLM evaluation plan](llm-eval-plan.md).
- RAG: 300 questions per language with gold passages (recall@k, MRR, faithfulness, answer correctness).
- Performance: a fixed benchmark per GPU service (streams per GPU, p95 at target load) re-run on every model or runtime change.
- TTS: native-speaker listening tests in Tamil and Marathi every quarter.

A release is blocked if any language regresses by more than 2 points against the current production version.

## Data flywheel and fine-tuning loop

The flywheel turns production calls into training data every month. It is what lets the system improve beyond the open base models, and it is how the largest Indian voice platforms got ahead.

1. **Consent and capture.** Play a consent prompt. Record caller and agent on separate channels, together with the call's trace.
2. **Redact.** Remove names, phone numbers and account numbers from transcripts and audio before storage. Set a retention limit, for example 90 days.
3. **Auto-label.** Store the STT pass-2 transcripts. Tag low-confidence turns, wrong interruptions, failed tasks and script-rule violations.
4. **Select.** Take every flagged turn plus a random 2% of calls.
5. **Human QA.** Native-speaker annotators correct transcripts, mark the true end of each turn, rate TTS pronunciation and grade LLM replies.
6. **Train.**
   - Monthly: fine-tune STT on 8 kHz call audio and the turn detector on labelled turn ends; update the TTS pronunciation lexicon.
   - Quarterly: train an LLM LoRA from graded failures.
7. **Gate and release.**
   - Pass the eval gates.
   - Run a canary on 5% of traffic for one week.
   - Roll out fully, with automatic rollback on any SLO breach.
   - Then the loop starts again at step 1.

Compliance: India's Digital Personal Data Protection Act requires consent, purpose limits and retention rules for this data. Get legal sign-off on steps 1 and 2 before recording any real call.

## Risks and open questions

The biggest risks are licensing and Tamil/Marathi quality. Both have fallbacks that are planned from day one, not added later.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| License blocks a model (Bodhan hosted-use clause, NVIDIA Open Model License, Mimi CC-BY attribution, Gnani on-request weights) | Rework after integration | License register before Phase 1; keep the license-clean fallback stack working |
| Tamil and Marathi quality below target | Failed calls in two languages | Route LLM by language; fine-tune STT through the flywheel; LoRA a dedicated voice |
| Endpointing too slow, or cuts callers off | Feels laggy or rude | Audio turn detector tuned per language, then fine-tuned on our calls |
| Latency spikes under load | p95 blows the SLO | Separate GPU pools, admission control, load tests before every release |
| Agent interrupts itself (echo on phone lines) | Broken conversations | Higher VAD threshold during playback; check echo on PSTN calls |
| A model project is retired or unmaintained | Forced migration | Every model behind an interface; re-evaluate the field quarterly |
| Cost per minute creeps up | Margin loss | Track cost per call-minute weekly beside latency |
| RAG states a wrong or expired policy | Compliance and trust damage | Grounded-only answers, validity-date filters, faithfulness eval in CI, transfer when nothing matches |
| Stale knowledge base | Agent gives outdated answers | Re-index on source change, versioned indexes, KB owner per source |
| GPU sharing interference | p95 spikes for co-located services | Measure alone vs co-located; MIG isolation or separate GPUs if the gap exceeds budget |
| Quantization hurts Indic quality | Silent drop in Tamil/Marathi | Per-language quality check on every precision change |

**Open questions**

- [ ] Peak concurrent calls and traffic share by language?
- [ ] Which GPUs, cloud provider and Indian region?
- [ ] Will Bodhan AI grant written sign-off for hosted use of Indic-Transcribe?
- [ ] Hinglish script convention: Devanagari with Latin English words, or fully romanized?
- [ ] Which call domains and tools ship first?
- [ ] Recording consent wording and data-retention period?
- [ ] Which knowledge sources (policies, FAQs, catalogue) go into the RAG index first, and who owns each?

## Sources

- [Daily: Building voice agents with NVIDIA open models](https://www.daily.co/blog/building-voice-agents-with-nvidia-open-models/): per-stage latencies, how silence padding forces STT to finalize, phone and WebRTC overheads.
- [Maya 2 Native model card](https://huggingface.co/DhanushKorada/maya2-native) (a copy of maya-research/maya2-native): concurrency, time to first audio, CER per language, explicit language codes, licenses.
- [Nemotron 3.5 ASR Streaming](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b): supported locales, chunk sizes, concurrent streams, license.
- [SraVaani-0.5-live](https://huggingface.co/ARTPARK-IISc/SraVaani-0.5-live): streaming WER per language, lookahead settings.
- [Indic-Transcribe-core](https://huggingface.co/bodhan-ai/indic-transcribe-core) and [Indic-Transcribe-flex](https://huggingface.co/bodhan-ai/indic-transcribe-flex): accuracy, language ID, transcription modes, Indic Open Model License terms.
- [Trelis Tara](https://huggingface.co/Trelis/tara): Hindi and Hinglish WER, license.
- [Indic-Speak](https://huggingface.co/bodhan-ai/indic-speak): TTS alternative, license.
- [Magpie TTS Multilingual](https://huggingface.co/blog/nvidia/magpie-tts-multilingual-voice-agents): languages and latency (Hindi only, among this plan's languages).
