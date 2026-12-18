# 003 – Recipe search agent

## Why
Retrieval quality depends on decisions that cannot be scripted up front: which constraints are
hard filters and which are soft, how to phrase the semantic query, whether the results are good
enough, and what to relax (and in what order) when they are not. This is the component that
justifies being genuinely agentic.

## Requirements
- GIVEN a brief (constraints, the user's message, the long-term profile, ids already shown) WHEN the
  agent runs THEN it loops LLM → MCP tool → LLM until it has the requested number of good results or
  its budget (4 searches) runs out.
- GIVEN too few results WHEN retrying THEN it rephrases, or relaxes one soft constraint at a time in
  this order: cuisine → meal type → time (+50%) → carb level. It NEVER relaxes exclusions, diets
  or ids already shown.
- GIVEN the final answer WHEN returned THEN it is structured (ids, relaxed constraints, note), and
  every id must have appeared in a tool result. Invented ids are discarded in code.
- The agent is stateless: everything it needs comes in the brief.

## Design decisions
- A LangGraph subgraph: `think` (LLM with tools bound) → `ToolNode` → `think` …, then `finalize`
  with structured output.
- If the budget runs out with a pending tool call, that call is dropped before finalising (the API
  requires every tool call to be answered).
- *Rejected:* a fixed retrieval pipeline. It cannot recover from empty or poor results.

## Tasks
- [x] Agent loop with an iteration budget
- [x] Structured final answer, with ids validated against tool results
- [x] Brief builder that includes the profile's hard constraints

## Outcome
- **The agent spent 5 searches without relaxing the blocking filter** (the "peruvian" case). The
  prompt alone was not enough. The MCP `hint` (002) gives it concrete evidence, and the prompt
  now says to relax the filter the hint points to.
- **Relevance, not only filters:** eval run 1 showed "Cuban Lunch Candies" suggested for a vegetarian
  lunch (it matched "lunch" and passed every filter). The agent now drops results that do not
  fit the requested meal and prefers specifically named dishes over generic titles.
- **Variable result count:** the orchestrator can ask for more ids (`k`), for over-fetching before
  deduplication and nutrition filters (see 010).
