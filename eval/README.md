# eval

| Area | What | Data |
|---|---|---|
| `stt/` | WER/OIWER per language, 8 kHz and wideband; LID accuracy | Own calls, Vistaar, Svarah, Voice of India, CS-FLEURS |
| `tts/` | CER with several ASR judges; native-speaker listening tests | Golden sentences per language |
| `llm/` | The harness from the [LLM evaluation plan](../docs/llm-eval-plan.md): caller simulator, mock tools, scorers | 600 localized scenarios |
| `rag/` | recall@k, MRR, faithfulness, answer correctness, retrieval latency | 300 questions per language with gold passages, incl. Hinglish and ASR-noisy queries |
| `e2e/` | Simulated callers over SIP; 100-call regression set | — |

Release gate: block if any language regresses > 2 points vs production.
