# 002 – Recipe catalogue MCP server

## Why
The catalogue (Qdrant plus the embedding model) is the one data source that several consumers
need: the search agent as LLM tools, the orchestrator for deterministic lookups, the eval suite
for verification, and any future client. Exposing it through MCP gives a typed,
self-describing contract and isolates the vector DB and the ~130 MB model in their own process.

## Requirements
- GIVEN a query and optional filters (time, carb level, cuisine, meal type, diet tags,
  include/exclude ingredients, exclude ids) WHEN `search_recipes` is called THEN it returns compact
  summaries that satisfy every filter.
- GIVEN a recipe id WHEN `get_recipe` is called THEN it returns the full recipe.
- GIVEN several ids WHEN `get_recipe_summaries` is called THEN it returns summaries for a comparison.
- GIVEN any tool WHEN it returns THEN the payload is a single JSON object (never a bare list).
- `list_filter_values` exposes the allowed categorical values.

## Design decisions
- FastMCP server over stdio. The app keeps **one long-lived session** open, because spawning
  the server per call would reload the embedding model every time.
- Ingredient exclusion uses a Qdrant full-text index (`MatchText`).
- *Not MCP:* image generation (a single HTTP call with one caller) and profiles/checkpoints
  (app-internal state with transactional needs).

## Tasks
- [x] Tools: search, get, summaries, filter values
- [x] Long-lived MCP client gateway, used both for LLM tools and for deterministic calls
- [x] Embedded Qdrant mode (`path:`) for offline tests and CI

## Outcome
- **"cena peruana" returned nothing.** The model filtered on `cuisine="peruvian"`, which is not a
  catalogue value (Peruvian dishes live under `latin american`). The server now normalises
  nationalities to the closest bucket (peruvian → latin american, lebanese → middle eastern, …)
  and keeps the nationality in the semantic query, so ceviche and ají de gallina rank first.
- **A zero-result search now returns a `hint`** reporting how many matches each filter is
  blocking ("without cuisine: 40"), so the agent knows what to relax.
- **Allergen safety:** because NER is incomplete (see 001), the text index for exclusions also
  covers the raw ingredient lines. Otherwise "peanut butter" in a raw line could slip past a
  peanut exclusion.
