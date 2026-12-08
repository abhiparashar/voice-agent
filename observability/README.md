# observability

OpenTelemetry trace schema (one trace per call, events per turn: `speech_start` → `partial` → `end_of_turn` → `final_transcript` → `llm_first_token` → `first_clause` → `tts_first_audio` → `playback_start`, plus `barge_in`, `turn_end`), Grafana dashboards and alert rules (p95 V2V > 900 ms for 5 min, call setup failures > 0.1%, service error rate > 1%, GPU memory > 90%).
