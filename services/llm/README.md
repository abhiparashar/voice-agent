# llm

vLLM deployment configs per candidate model, chat templates and tool-parser tests. See [ADR-0004](../../docs/adr/0004-llm-shortlist.md) and the [LLM evaluation plan](../../docs/llm-eval-plan.md).

**Contract:** OpenAI-compatible chat completions over HTTP SSE; tokens + tool calls; the agent aborts the stream on barge-in. Thinking off; prefix caching on; FP8 where available.

Each model gets: `configs/<model>.yaml` (serve flags), a 20-call tool-parsing smoke test, and a tokens-per-word measurement for each language.
