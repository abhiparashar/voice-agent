# data

The data flywheel: consent + dual-channel recording → PII redaction → auto-label (pass-2 transcripts, flags) → selection (all flagged + 2% random) → human QA → monthly STT / turn-detector fine-tunes, quarterly LLM LoRA → eval gate → 5% canary. See the [build plan](../docs/build-plan.md#data-flywheel-and-fine-tuning-loop). No real call is recorded before legal sign-off (DPDP Act).
