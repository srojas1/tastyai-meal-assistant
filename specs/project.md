# TastyAI – Project spec

## Vision
TastyAI (formerly TastyMonthly, a recipe magazine) needs a conversational assistant that
recommends meals from natural-language requests in any language, refines suggestions
through follow-up questions and delivers a structured recipe plus an AI-generated image.

## Scope
- Multi-turn conversation: request → 2–3 suggestions → refine / compare → select → full recipe.
- Automatic language detection; the whole session continues in the user's language.
- Recipes come only from the provided dataset (RecipeNLG, ~2.2M rows), cleaned and loaded into
  a vector database.
- Memory: context within a session, plus durable user preferences across sessions.
- Observability (traces with tokens, cost, latency) and an evaluation suite usable as a CI gate.

## Constraints
- Models through OpenRouter only, on a limited budget.
- Agentic architecture: a coordinating agent that owns the state; at least one specialised agent
  that is genuinely agentic; MCP where it adds value; justify agent vs tool vs function.
- Spec-driven development with a coding agent.

## Non-goals
- A web UI (a terminal chat is enough for the demo).
- Exact nutrition (estimates are acceptable if labelled as such).
- Running instructions in the deliverable (not required by the brief).

## Deliverables
Code, `ARCHITECTURE.md`, these specs, and a 5–10 min demo video showing a 4–5 message session
and its traces/metrics in the observability tool.

## Stages
| # | Change | Driven by |
|---|---|---|
| 001 | Data pipeline | Brief: dataset must be cleaned and loaded |
| 002 | Recipe catalogue MCP server | Brief: MCP where it adds value |
| 003 | Recipe search agent | Brief: one genuinely agentic component |
| 004 | Orchestrator and conversation flow | Brief: coordinating agent owns the state |
| 005 | Memory | Brief: efficient session + cross-session memory |
| 006 | Presentation and faithfulness | Live testing (hallucinated dishes, schema errors) |
| 007 | Image generation | Brief: image per final recipe; provider API changes |
| 008 | Observability | Brief: traces, not ad hoc logs |
| 009 | Evals and CI | Brief: deterministic + LLM-as-judge regression suite |
| 010 | Nutrition constraints and safety | Findings from eval runs 1 and 2 |
