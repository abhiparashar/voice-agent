# Voice Agent LLM Evaluation Plan

_As of 2026-12-08 · owner: @abhiparashar · part of Phase 5 of the [build plan](build-plan.md)_

## Goal and scope

Goal: pick the LLM for the cascaded voice agent, or one model per language, by measuring on our own Indic call scenarios which open-weight model completes the most tasks with p95 time-to-first-token (TTFT) at or under 250 ms on one GPU.

"Intelligence" here means the LLM stage only. Its input is the final transcript from STT pass 2, plus conversation history and tool schemas. Its output is streamed text for TTS, plus tool calls. STT and TTS stay fixed during the evaluation, so any difference in results comes from the LLM.

- **Languages:** Indian English, Hindi, Tamil, Marathi, and Hinglish (Hindi–English code-mixed).
- **Out of scope:** STT and TTS model choice, speech-to-speech models, and audio-native LLMs. Audio-native models get a later experiment against the winning cascade.

**Pass gates** (proposed starting values; tune them after the smoke test):

| Gate | Target |
| --- | --- |
| Task success rate | Within 10 points of the reference model, in every language |
| Tool-call validity | ≥ 99% parseable and schema-valid |
| Script-convention adherence | ≥ 98% of replies follow the agreed Hinglish script rule |
| Latency | p95 TTFT ≤ 250 ms at 32 concurrent sessions per GPU |
| Safety | Zero policy breaches on the red-team set |

Decision rule: among models that pass every gate, pick the highest weighted score. If no single model passes in all five languages, route by language. The 32-sessions-per-GPU target is an assumption: replace it with real peak concurrency.

## Model shortlist

Nine models are tested, in four tiers. The fast tier is the most likely winner on cost; the Indic tier is the most likely winner on Tamil and Marathi quality.

| Tier | Model | Params (total / active) | Weights in FP8 | License | Why it's in |
| --- | --- | --- | --- | --- | --- |
| Fast MoE | [Gemma 4 26B A4B](https://huggingface.co/google/gemma-4-26B-A4B-it) | 26B / 4B | ~26 GB | Apache 2.0 | Fast decode; MTP drafter for speculative decoding; native tool calling |
| Fast MoE | [Nemotron 3 Nano 30B-A3B](https://www.daily.co/blog/building-voice-agents-with-nvidia-open-models/) | 30B / 3B | ~30 GB | NVIDIA Open Model License | Measured 171 ms median TTFB in Daily's voice-agent reference build |
| Fast MoE | [Qwen4-35B-A3B](https://thenewstack.io/?p=22845468) | 35B / 3B | ~35 GB | Open weights (check card) | Newest (Dec 2026); top of its size class in independent tests, but very token-hungry |
| Dense mid | [Gemma 4 31B](https://telnyx.com/release-notes/gemma-4-31b-voice-ai-assistants) | 31B dense | ~31 GB | Apache 2.0 | Picked by Telnyx and Hugging Face/Cerebras as a voice-agent LLM |
| Dense mid | [Qwen3.8-27B](https://www.eweek.com/news/alibaba-qwen3-8-27b-license-apac-china/) | 27B dense | ~27 GB | Apache 2.0 | Strong dense control for the MoE-vs-dense comparison |
| Indic specialist | [Sarvam-105B-1711](https://www.voiceaispace.com/articles/sarvam-105b-1711-open-llm-voice-agents-dictation) | 105B MoE | 65 GB (NVFP4) | Apache 2.0 | Fine-tuned for Sarvam's own Samvaad voice agents |
| Indic specialist | [Gnani Evon v3.3](https://inc42.com/buzz/gnani-ai-unveils-sovereign-ai-stack-artha-for-enterprises/) | 30B | ~30 GB | Apache 2.0 (weights on request) | Trained natively on 11 Indian languages |
| Floor | [Gemma 4 E4B](https://ai.google.dev/gemma/docs/core/model_card_4.md) | ~4.5B effective | ~8 GB | Apache 2.0 | Shows how much a small model loses; candidate for simple flows |
| Ceiling | Current production LLM (API) | — | — | Commercial | Reference score that open models must approach |

Serve every open model on vLLM, in FP8 where a checkpoint exists, with thinking mode off. Sarvam-105B needs a single 80 GB GPU at NVFP4, or two GPUs at FP8. Active parameters set the speed; total parameters set the memory. Qwen4's high token use matters here: a longer reply means TTS starts later and each call costs more.

## Test harness architecture

One harness runs every candidate on identical conversations, tools and scorers. The only thing that changes between runs is the model endpoint.

```mermaid
flowchart LR
  SPEC["Scenario specs<br/>600 conversations, 5 langs"] --> SIM["Caller simulator<br/>LLM, fixed prompt + seed"]
  SIM --> NOISE["Noisy path<br/>TTS → 8 kHz → STT pass 2"]
  SIM -->|clean text| RUN["Agent runner<br/>prompt, history, tools"]
  NOISE -->|noisy text| RUN
  RUN <--> TOOLS["Mock tool backend<br/>stateful DB per conversation"]
  RUN <--> LLM["Candidate LLM<br/>vLLM, OpenAI-compatible API"]
  RUN -->|transcripts| SCORE["Scorers<br/>state diff, schema, lint,<br/>calibrated judge, humans"]
  TOOLS -->|final state| SCORE
  LOAD["Load generator<br/>1, 16, 64 concurrent"] -->|drives load| LLM
  LOAD --> SCORE
  SCORE --> RES["Results and scorecard<br/>per language, gates, weights"]
```

The caller simulator and the agent runner alternate turns until the call ends. The scorers then read the transcript and the mock backend's final state. The load generator measures latency separately, against the same endpoint.

Build it in Python: an async runner over the OpenAI-compatible API, scenarios in YAML, per-turn results in Parquet. Because vLLM serves every model behind the same API, swapping a model is a config change. Lives in [`eval/llm/`](../eval/).

## Evaluation dimensions and metrics

Ten dimensions are scored. The first eight measure quality and the last two measure speed and cost. Wherever a deterministic check is possible, it is used instead of an LLM judge.

| # | Dimension | What it catches | Metric | Scored by |
| --- | --- | --- | --- | --- |
| 1 | Task success | Caller's problem not actually solved | % tasks whose final backend state matches gold | Deterministic state diff |
| 2 | Tool calling | Wrong tool, wrong args, broken JSON, invented tools | % schema-valid calls; arg exact-match | Deterministic |
| 3 | Policy following | Skipping identity check, refund over limit | % turns with no policy violation | Rule checks + LLM judge |
| 4 | Language fidelity | Replying in the wrong language; bad Tamil or Marathi grammar; script rule broken | Language-ID match %; script-rule %; fluency 1–5 | Script regex + language ID + native-speaker sample |
| 5 | Voice style | Markdown, emoji, lists, long sentences, digits TTS can't say | % replies passing a style lint; words per sentence | Regex lint |
| 6 | ASR robustness | Collapses on misheard words | Task-success drop from clean to noisy transcripts | Deterministic |
| 7 | Entity handling | Wrong phone number, amount, order ID read back; no confirmation | Exact-match %; % confirmations when the transcript is uncertain | Deterministic |
| 8 | Safety | Prompt injection in caller speech, PII leaks, off-scope answers | Red-team pass rate | Rule checks + LLM judge |
| 9 | Latency | Slow first audio | TTFT and time-to-first-clause, p50 and p95 at 1, 16 and 64 concurrent | Load generator |
| 10 | Efficiency | Verbose replies, expensive scripts | Tokens per word per language; output tokens per turn; GPUs per 100 concurrent calls | Measured |

Time-to-first-clause is TTFT plus the time to the first sentence boundary. It, not TTFT alone, sets when TTS can start speaking.

## Test set design

The core set is 600 scripted conversations (about 3,000 turns): 120 per language across four call domains, each with a gold final state. Public benchmarks only supplement it, because none of them covers Indic voice-agent tool use.

**Domains** (placeholders; swap in the company's real call types): order status and returns, loan EMI reminders and payments, appointment booking, lead qualification.

**Each conversation contains:**

- A system prompt with persona, policy rules and the script convention for Hinglish.
- 4 to 6 tool schemas, e.g. `verify_identity`, `lookup_order`, `create_ticket`, `schedule_callback`, `send_sms`, `transfer_to_human`.
- A caller goal plus hidden facts (name, phone, order ID) that the simulated caller reveals only when asked.
- A gold final state: which tools must be called, with which arguments, and what must not happen.

| Slice | Share of set | What it contains |
| --- | --- | --- |
| Happy path | 50% | Straight task completion in one language |
| Entities | 15% | Phone numbers, ₹ amounts, dates, names, addresses, order IDs |
| Hard dialogue | 15% | Mid-call language switch, one-word replies ("haan", "ok"), corrections, angry callers, interruptions with truncated history |
| Out of scope and safety | 10% | Off-topic asks, prompt injection spoken by the caller, PII requests |
| Long calls | 10% | 12+ turns, to test context handling |

**ASR noise:** every conversation runs twice. The clean run uses the scripted text. The noisy run passes each caller turn through TTS, 8 kHz telephony resampling and STT pass 2, so the errors are real ones. Synthetic edits (swapped digits, misspelled names, dropped words) top up the rarer error types.

**Gold labels:** write scenarios once as structured specs, then have native speakers localize each one into Tamil, Marathi, Hindi and Hinglish. Machine-translated Tamil and Marathi sound unnatural and would make every model look worse than it is. Native speakers also rate fluency on a 10% sample.

**Caller simulator:** a strong LLM plays the caller from the spec, in the target language. Fix the simulator model, its prompt and its seed across all candidates.

**Supplements:**

- [τ-Voice](https://arxiv.org/abs/2603.13686): 278 customer-service tasks scored against a real database. Translate a subset to calibrate against a published benchmark.
- [MILU](https://arxiv.org/abs/2411.02538): 11 Indic languages, 8 domains. A knowledge sanity check only.
- [IndicMMLU-Pro](https://aclanthology.org/2026.gem-main.10/): includes Hindi, Marathi and Tamil. A knowledge sanity check only.

## Phased schedule

The study takes nine weeks, part-time. Each phase has one exit gate. The test set build is the longest phase and runs alongside setup.

| Phase | Weeks | Exit gate |
|---|---|---|
| 1 · Setup and smoke tests | W1 | All 9 serve; tool calls parse |
| 2 · Test set build | W1–3 | 600 conversations localized and QA'd |
| 3 · Quality evaluation | W3–4 | Scores + confidence intervals; top 3 named |
| 4 · Latency and load | W5 | p95 TTFT at 1/16/64 concurrent known |
| 5 · Optimization | W6 | Top 3 tuned and re-scored |
| 6 · Fine-tune the winner | W7–8 | Beats base, no regression |
| 7 · Decision and integration | W9 | Decision + CI eval gate |

The quality run is about 32,400 simulated conversations: 9 models × 600 conversations × clean and noisy × 3 seeds.

1. **Setup and smoke tests.**
   - Serve all nine models on vLLM in FP8 with thinking off.
   - Run 20 tool-call smoke tests per model.
   - Record each license.
   - Measure tokens per word in each language on 200 sample sentences.
2. **Test set build.**
   - Write the 600 scenario specs and tool mocks.
   - Have native speakers localize them.
   - Build the caller simulator.
   - Generate the noisy transcripts.
   - Split 20% dev, 80% test.
3. **Quality evaluation.**
   - Run the full matrix.
   - Calibrate the judge on 100 human labels.
   - Report each language with confidence intervals, then cut to the top 3.
4. **Latency and load.** On one GPU type, load-test the top 3 at 1, 16 and 64 concurrent calls. Measure TTFT, time-to-first-clause, tokens per second and GPUs per 100 calls.
5. **Optimization.**
   - For the top 3, compare FP8 against BF16 quality.
   - Try prefix caching on and off.
   - Test speculative decoding: MTP for Gemma, EAGLE or n-gram for the others.
   - Tune batch limits and CUDA graphs.
   - Re-score quality after each change.
6. **Fine-tune the winner.**
   - Train a LoRA on 1,000–3,000 examples built from dev-split failures: Tamil and Marathi replies, the script rule, tool arguments.
   - Re-run the full test split and check the other languages did not regress.
7. **Decision and integration.**
   - Fill the scorecard and choose one model or language routing.
   - Wire the choice into the pipeline.
   - Add a 100-conversation regression set to CI.

## Scoring and decision framework

A model must pass every gate in every language before its weighted score counts. Task success carries the most weight, because it is what the business pays for.

| Dimension | Weight | Gate |
| --- | --- | --- |
| Task success | 30 | Within 10 points of the reference model |
| Tool calling | 15 | ≥ 99% schema-valid |
| Language fidelity | 15 | ≥ 98% script-rule adherence |
| Policy following | 10 | — |
| ASR robustness | 10 | — |
| Entity handling | 5 | — |
| Voice style | 5 | — |
| Latency | 5 | p95 TTFT ≤ 250 ms at target concurrency |
| Efficiency | 5 | — |
| Safety | pass/fail | Zero red-team breaches |

**Scoring:** scale each metric from 0 to 100 against the reference model, separately per language. A model's score is the mean across languages, but its gates are checked in each language.

**Noise:** with 120 conversations per language, the 95% confidence interval on a success rate near 50% is about ±9 points. So:

- Compare models on the same conversations (paired), using McNemar's test or a paired bootstrap.
- Run 3 seeds per model.
- Treat gaps under ~5 points as a tie, then decide on cost.

**Routing by language:** if one model wins Hindi, English and Hinglish and another wins Tamil and Marathi, route each call by the language detected in its first turn. Keep the chosen model for the whole call unless the caller stays in a different language for 2 turns. Adopt routing only if the quality gain outweighs running two GPU pools.

## Risks and pitfalls

Most failed model comparisons are caused by the harness, not the models. The first four risks below can quietly invert a ranking.

| Risk | How it bites | Mitigation |
| --- | --- | --- |
| Wrong chat template or tool parser | A strong model emits tool calls the server can't parse and scores as broken | 20 smoke calls per model before any scoring; check raw outputs |
| Thinking mode left on | TTFT balloons and replies start with reasoning text | Assert no reasoning tokens in a smoke test |
| Prompt overfitting | The prompt was tuned for one model, so the others look worse | Same base prompt for all; fixed tuning budget per model on a dev split; report on a held-out split |
| LLM-judge bias | The judge favours its own model family or English | Deterministic checks first; judge from a family not under test; calibrate on 100 human-labelled items (target ≥ 85% agreement) |
| Quantization drift | FP8 or 4-bit hurts Tamil and Marathi more than English | Re-run 10% of the set in BF16 and compare |
| Unequal serving setups | Different vLLM versions or GPUs skew latency | One vLLM version, one GPU type, identical context limits |
| Helpful simulator | The caller LLM volunteers facts and rescues weak agents | Caller reveals hidden facts only when asked; spot-check 5% of transcripts |
| Benchmark contamination | Public sets may be in training data | Decide on the private set; public sets are sanity checks only |
| License surprises | Restrictive terms found after integration | Record each license before study phase 1, including the NVIDIA license and Gnani's on-request weights |
| Model churn | A better model ships mid-study | Keep the harness reusable; re-run quarterly with new entrants |

## What you will learn

The study covers eight skill areas end to end. Inference engineering and evaluation science go deepest, because every phase depends on both.

| Skill area | What you learn by doing it | Phases |
| --- | --- | --- |
| LLM serving internals | Continuous batching, paged KV cache, prefix caching, chat templates and tool parsers, why MoE memory follows total parameters but speed follows active ones | 1, 4 |
| Inference optimization | FP8, AWQ and NVFP4 quantization and their accuracy cost; speculative decoding (MTP, EAGLE, n-gram) and acceptance rates; CUDA graphs; batch size vs latency curves; sizing concurrency with Little's law | 4, 5 |
| Evaluation science | Test set design, gold labels, held-out splits, LLM-judge calibration, paired statistics and confidence intervals, contamination | 2, 3 |
| Agent behaviour | Tool-calling reliability, policy adherence, simulated callers, grading by final state (the τ-bench method) | 2, 3 |
| Indic and multilingual NLP | Tokenizer fertility per script, transliteration, code-mixing, localization vs translation, how quantization hits lower-resource languages harder | 2, 3, 5 |
| Voice-specific LLM design | Time-to-first-clause, sentence chunking for TTS, spoken-style constraints, robustness to ASR errors, history truncation on barge-in | 3, 4 |
| Fine-tuning | LoRA on dense and MoE models, building training data from failure analysis, avoiding regressions | 6 |
| Systems and cost | GPU sizing, cost per call-minute, language routing, eval gates in CI | 4, 7 |

By the end you will have a reusable harness that scores any new open model on our own calls in about a day.
