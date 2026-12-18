# 008 – Observability

## Why
Every interaction must be inspectable as traces (not ad hoc logs), with token usage, cost,
latency and the orchestration structure visible for the demo.

## Requirements
- GIVEN a user turn THEN it produces one Langfuse trace with every node, agent iteration, MCP tool
  call and LLM generation, including tokens, cost and latency.
- GIVEN a conversation THEN its traces are grouped by `session_id = thread_id` and `user_id`.
- GIVEN eval runs THEN deterministic checks are attached as scores per trace, and judge scores per
  session.
- GIVEN the trace tree THEN each step has a descriptive name.
- GIVEN no Langfuse keys THEN everything degrades to a no-op.

## Design decisions
- The Langfuse LangChain `CallbackHandler` is attached per invocation. OpenRouter is asked to
  return real usage and cost.
- `run_name` is set on every LLM step: `analyze_turn`, `search_agent_think`,
  `search_agent_final_answer`, `estimate_nutrition`, `localize_recipe`, `present_candidates`,
  `write_reply`, `generate_dish_image`.
- A graph export script produces Mermaid and PNG diagrams of both graphs (`docs/`).

## Tasks
- [x] Callback handler, session/user metadata, tags (`cli`, `eval`, scenario id)
- [x] Scores pushed from the eval runner
- [x] Descriptive step names
- [x] Graph diagrams

## Outcome
- Costs, tokens and latency appear per generation and per trace (about $0.001 and 4k tokens for a
  selection turn).
- **The image span appeared as a separate trace.** It is now a runnable nested in `present_recipe`.
- **Unit tests were exporting spans** to the real project, because a decorator read the settings at
  import time. A `conftest.py` now blanks the credentials before any import.
