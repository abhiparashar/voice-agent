# voice-agent

A self-hosted, production-grade **cascaded voice agent** — streaming STT → open-weight LLM (+ RAG knowledge layer) → streaming TTS — for **Indian English, Hindi, Tamil, Marathi and Hinglish**, built end to end to understand, measure and GPU-optimize every stage.

**Target:** ≤ 600 ms p50 server-side voice-to-voice latency (≈ 1 s on a phone call), on hardware we control.

> Status: **Phase 0 — planning complete.** Phase 1 (skeleton) is next. See the [build plan](docs/build-plan.md).

## Architecture

```mermaid
flowchart TB
  subgraph Media["Media plane · CPU"]
    PSTN["Phone caller<br/>PSTN, 8 kHz"] <--> SIP["SIP gateway<br/>trunk + livekit-sip"] <--> SFU["LiveKit SFU<br/>one room per call"]
    WEB["Web / app user<br/>WebRTC, 48 kHz"] <--> SFU
  end
  subgraph Agent["Agent plane · CPU · one job per call"]
    DN["Denoise<br/>DeepFilterNet"] --> VAD["VAD<br/>Silero"] --> TD["Turn detector<br/>audio model"] --> DLG["Dialog<br/>tools, Redis state"] --> NRM["Normalizer<br/>script contract, chunker"]
  end
  subgraph Inference["Inference plane · GPU pools, batched across calls"]
    S1["STT pass 1<br/>streaming partials + LID"]
    S2["STT pass 2<br/>final at end of turn"]
    LLM["LLM<br/>vLLM, FP8"]
    TTS["TTS<br/>Maya 2 Native"]
    RAG["RAG<br/>embedder + reranker<br/>hybrid index"]
  end
  subgraph DC["Data and control planes"]
    FLY["Data flywheel<br/>record, redact, label, fine-tune, gate"]
    OBS["Observability<br/>OpenTelemetry, Prometheus, DCGM"]
    KB["Knowledge ingestion<br/>docs → chunks → index"]
  end
  SFU <-->|audio in and out| DN
  DLG <--> S1
  DLG <--> S2
  DLG <--> LLM
  DLG <-->|search_knowledge| RAG
  NRM <--> TTS
  KB --> RAG
  Agent --> DC
  Inference --> DC
```

**Key design rules**

1. **The agent is the only stateful process per call.** Every model service is stateless and serves any call, so GPU pools batch across calls and scale independently.
2. **Every model service implements the streaming contract from day one** — cancellation, backpressure, timeouts — even while a stub model sits behind it.
3. **The agent talks to the LLM only through the OpenAI-compatible API**, so swapping models is a config change.
4. **Language is decided once per call** (STT language ID + priors) and passed explicitly to STT pass 2, the LLM route, RAG and TTS. See [ADR-0003](docs/adr/0003-language-detection.md).
5. **RAG only on knowledge turns, prefetched from partial transcripts**, with grounded 1–2 sentence spoken answers. See [ADR-0005](docs/adr/0005-rag-for-voice.md).
6. **Every GPU optimization starts from a profile and ends with a before/after report** in [`perf/`](perf/).

## Services

| # | Service | Folder | We write | Runs on | Role |
|---|---|---|---|---|---|
| 1 | LiveKit server (SFU) | `deploy/` | Config | CPU | Media rooms, one per call |
| 2 | livekit-sip | `deploy/` | Config | CPU | PSTN in/out |
| 3 | Redis | `deploy/` | Config | CPU | Call state, dispatch |
| 4 | agent | [`agent/`](agent/) | **Yes** | CPU | VAD, turn detection, barge-in, dialog, tools, normalizer |
| 5 | stt-stream (pass 1) | [`services/stt-stream/`](services/stt-stream/) | Wrapper | GPU | Streaming partials + language ID |
| 6 | stt-final (pass 2) | [`services/stt-final/`](services/stt-final/) | Wrapper | GPU (shared via MPS) | Accurate final transcript |
| 7 | llm | [`services/llm/`](services/llm/) | vLLM config + tests | GPU | The LLM |
| 8 | tts | [`services/tts/`](services/tts/) | Wrapper | GPU | Maya 2 Native streaming |
| 9 | rag | [`services/rag/`](services/rag/) | **Yes** | GPU (shared via MPS) + Qdrant | Hybrid retrieval + reranking for knowledge turns |
| 10 | tools | [`tools/`](tools/) | **Yes** | CPU | Mock backends first, real APIs later |

Supporting pipelines (not on the call path): [`kb/`](kb/) knowledge ingestion, [`data/`](data/) flywheel, [`eval/`](eval/), [`perf/`](perf/), [`load/`](load/).

## Stack (v1 picks)

| Layer | v1 pick | Fallback |
|---|---|---|
| Transport | LiveKit server + livekit-sip | — |
| Orchestration | LiveKit Agents (Python), custom plugins | Pipecat |
| VAD / turn detection | Silero VAD + LiveKit turn detector | Smart Turn v3 |
| STT pass 1 | SraVaani-0.5-live (MIT) | Nemotron 3.5 ASR Streaming (fine-tuned ta/mr) |
| STT pass 2 + LID | Indic-Transcribe-core / flex ¹ | Tara (hi/en/Hinglish) + IndicConformer (ta/mr) |
| LLM | Chosen by the [LLM evaluation plan](docs/llm-eval-plan.md) | — |
| LLM serving | vLLM (FP8, prefix caching, speculative decoding) | SGLang |
| RAG | Multilingual embedder + reranker (benchmark BGE-M3, multilingual-e5; bge-reranker-v2-m3), Qdrant hybrid search | pgvector + Postgres FTS |
| TTS | Maya 2 Native (Apache-2.0) | svara-TTS (LoRA voice), Piper (CPU tier) |
| GPU optimization | Nsight Systems/Compute, PyTorch profiler, DCGM, CUDA graphs, torch.compile, TensorRT(-LLM), Triton kernels, MPS/MIG | — |

¹ Hosted use needs Bodhan AI's written sign-off — see [ADR-0001](docs/adr/0001-two-pass-stt.md).

## Roadmap (18 weeks)

| Phase | Weeks | Exit gate |
|---|---|---|
| - [ ] 1 · Skeleton | W1–2 | 3-turn Hindi phone call with a mock tool, latency visible per stage |
| - [ ] 2 · Real-time behaviour | W3–5 | ≤ 800 ms p50 server-side |
| - [ ] 3 · Model services | W4–7 | Cancel, backpressure and timeout contract tests pass |
| - [ ] 4 · RAG knowledge layer | W6–9 | recall@5 ≥ 90%, faithfulness ≥ 95%, retrieval p95 ≤ 80 ms |
| - [ ] 5 · Evaluation + CI gates | W5–11 | LLM chosen; release gate running in CI |
| - [ ] 6 · GPU optimization | W8–12 | ≤ 600 ms p50; before/after perf report for every GPU service; one custom Triton kernel beats baseline |
| - [ ] 7 · Scale and reliability | W12–14 | p95 ≤ 900 ms at 100 concurrent calls |
| - [ ] 8 · Data flywheel | W14–17 | Tuned STT beats base on our own calls |
| - [ ] 9 · Hardening and launch | W17–18 | 5% canary meets every SLO for a week |

## Docs

- [Build plan](docs/build-plan.md) — goals, SLOs, latency budget, stack, contracts, roadmap, component deep-dives (incl. RAG and GPU optimization), infra, observability, flywheel, risks
- [LLM evaluation plan](docs/llm-eval-plan.md) — 9-model shortlist, harness, metrics, test set, scoring, learning map
- Architecture decision records:
  - [ADR-0001 Two-pass STT](docs/adr/0001-two-pass-stt.md)
  - [ADR-0002 TTS: Maya 2 Native with explicit language](docs/adr/0002-tts-maya2.md)
  - [ADR-0003 Language detection strategy](docs/adr/0003-language-detection.md)
  - [ADR-0004 LLM shortlist and serving](docs/adr/0004-llm-shortlist.md)
  - [ADR-0005 RAG for voice](docs/adr/0005-rag-for-voice.md)

## Repo layout

```text
voice-agent/
  agent/              LiveKit Agents worker (CPU)
    plugins/          stt_twopass.py, llm_vllm.py, tts_maya.py, rag_client.py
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
  deploy/             Docker Compose (dev), Helm, Terraform, GPU node pools
  observability/      dashboards, alerts, trace schema
  docs/               plans and ADRs
```
