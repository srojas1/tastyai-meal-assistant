# TastyAI – Architecture

## 1. Overview

TastyAI is a conversational meal recommender. A user writes in any language. The assistant
suggests 2–3 recipes from the RecipeNLG catalogue and handles follow-ups ("something faster",
"which has fewer carbs?"). When the user picks one, it returns the full structured recipe and an
AI-generated image, all in the user's language.

The design rests on one rule learned in testing: **a model chooses and phrases, code enforces.**
Everything that must be true (which recipes exist, their numbers, time limits, allergies) is
checked or rendered in code; prompts only shape wording and judgement. §5 lists those
guardrails and the failures that made each one necessary.

Graph diagrams of the orchestrator and the search agent: [`docs/graph.md`](docs/graph.md)
(PNG: `docs/graph.png`, `docs/search_agent.png`).

```mermaid
flowchart LR
    U[User] --> O
    subgraph App process
      O[Orchestrator agent<br/>LangGraph + checkpointer]
      S[Recipe Search Agent<br/>ReAct loop]
      N[Nutrition estimator<br/>function + cache]
      I[Image tool<br/>OpenRouter]
      F[Recipe renderer<br/>function]
      M[(Profile store<br/>SQLite)]
      C[(Checkpoints<br/>SQLite)]
    end
    subgraph MCP server process
      T[search_recipes / get_recipe /<br/>get_recipe_summaries / list_filter_values]
      Q[(Qdrant + FastEmbed)]
    end
    O -- delegates --> S
    S -- MCP tools --> T
    O -- deterministic MCP calls --> T
    T --> Q
    O --> N & I & F
    O <--> M
    O <--> C
    O & S & N & I -. traces .-> L[Langfuse]
```

## 2. Components: agent, tool, or function?

The guiding rule: **a component is an agent only if it has to make open-ended decisions in a
loop.** Everything else is a tool (an external capability with side effects or I/O) or a
plain function (deterministic transformation).

| Component | Kind | Why |
|---|---|---|
| **Orchestrator** | Agent (coordinator) | Owns the conversation and its state. Interprets each turn (intent, constraint delta, selection, language) and decides which path to run. It is a graph with LLM-driven routing, not a free-form loop, because the set of possible actions is small and known. |
| **Recipe Search Agent** | **Agent (genuinely agentic)** | Retrieval quality depends on decisions nobody can script up front: which filters are hard and which are soft, how to phrase the semantic query, whether the results are good enough, and what to relax (and in what order) when they are not. It runs an LLM → tool → LLM loop with an iteration budget, then returns a structured outcome. |
| Recipe catalogue (search, get, summaries) | Tools behind **MCP** | Pure data access. See §4. |
| Nutrition estimation | Function + cache | One structured LLM call with nothing to decide. Batched per turn, only for the candidates that will be shown, and cached per recipe id. |
| Candidate presentation | Function (LLM phrases, code renders) | The model translates names and writes one line per candidate; names, times and numbers are rendered from data. |
| Image generation | Tool | A single external call. Invoked deterministically for the chosen recipe only, and cached. |
| Translation of the final recipe | Function (LLM structured output) | Pure transformation. Skipped entirely for English users. |
| Markdown rendering | Function (code) | Numbers (time, nutrition) never go through an LLM, so translation can't corrupt them. |
| Language detection | Part of the orchestrator's `understand` step | The `understand` call already runs every turn, so a separate detector would add cost and latency for no gain. Short messages also fool statistical detectors. |
| Long-term memory update | Function | Uses fields that `understand` already extracts, so it costs no extra LLM call. |

Deliberately **not** agents: a "comparison agent" (comparison is just answering from the
candidate data already in state), a "translator agent", and a "formatter agent". Making them
agents would add latency, cost and failure points without adding any decision-making.

## 3. Conversational state and memory

**Where the context lives.** The orchestrator owns a typed `OrchestratorState`:
messages, session language, active constraints, current candidates, ids already shown, the
selected recipe, and the user profile. The specialised agent is stateless: it gets a
self-contained brief each time and returns a structured result. That keeps it reusable and
testable in isolation, and there is exactly one source of truth for the conversation.

**Short-term memory (within a session).** LangGraph's `AsyncSqliteSaver` checkpoints the full
state after every node, keyed by `thread_id`. A new turn resumes exactly where the last one
ended, and survives process restarts. Prompts receive the structured state plus only the last 8
messages, so token usage stays flat as conversations grow. The structured fields carry what
matters ("italian, low carb, ≤30 min, already shown #12, #45").

**Constraint semantics.** `new_search` replaces the constraints. `refine` merges them: scalars
override and exclusions accumulate. Relative requests ("faster than the Cacciatore") are turned
into absolute values using the candidates' data.

**Long-term memory (across sessions).** There is one small JSON profile per user in SQLite:
language, diet tags, excluded ingredients (allergies or dislikes), free-form durable notes, and
recently chosen recipes. Only facts the user states as permanent are saved ("I'm allergic to
peanuts", not "I want pasta tonight"). The profile is loaded on the first turn of each thread
and enforced as **hard constraints** in every search.

## 4. MCP placement

The recipe catalogue (Qdrant + embedding model) runs as an **MCP server in its own process**,
and the app talks to it over stdio through a single long-lived session.

What this buys:
- **One contract, many consumers.** The search agent uses it as LLM tools, the orchestrator
  calls it deterministically, and the eval suite uses it to verify results. Future clients (a web
  app, another team's agent, Claude Desktop) can use it unchanged.
- **Isolation.** The vector DB client and the ~130 MB embedding model live outside the agent
  process, and the backing store can change (Qdrant → pgvector) without touching agent code.
- **Self-describing tools.** Typed arguments and docstrings are the tool schema the agent sees.
- **A good place for catalogue knowledge.** The server maps nationalities the catalogue doesn't
  have to the closest bucket (peruvian → latin american), keeping the nationality as a semantic
  signal. When a search returns nothing, it also adds a `hint` saying how many matches each filter
  is blocking, which gives the agent evidence for what to relax.

Where MCP was **not** used, and why:
- Image generation: it is a single HTTP call used by one caller. An MCP server would add a hop
  and a process without enabling any reuse.
- Profiles and checkpoints: these are app-internal state with transactional needs, so they stay
  in-process.

## 5. Guardrails in code

Each guardrail below was added after a prompt-only rule failed in a live test or an eval run.

| Guardrail | Where | Failure that made it necessary |
|---|---|---|
| Time limits need a quote from the user (`time_evidence`); otherwise the limit is dropped and the reason is logged in the trace | `orchestrator.ground_time_constraint` | For "una cena italiana baja en carbohidratos", the model added `max_minutes: 30` even after a stricter prompt rule. |
| The candidate list is rendered by code; unknown ids are dropped | `formatting.render_candidates` | The search returned real Peruvian recipes, but the responder answered with Causa, Lomo Saltado and Anticuchos, none of them in the catalogue. |
| After a selection, no free-form LLM call: intro + rendered recipe + image | `orchestrator.respond` | The responder wrote its own invented recipe above the real one. |
| The agent's ids are validated against the ids its tools returned | `search_agent.finalize` | Defensive: an agent can name ids it never saw. |
| Conservative allergen expansion (peanut → peanut products + tree nuts; shellfish, fish, egg, dairy, soy, sesame groups) | `orchestrator.expand_allergens` | Eval run 2: a peanut-allergic user was offered a noodle salad with almonds and walnuts. |
| Per-serving nutrition limits (`max_carbs_g`, `max_calories`) applied after estimation, over-fetching first | `orchestrator.apply_nutrition_limits` | Eval run 1: "fewer carbs" returned options with more estimated grams, because the heuristic labelled them `low`. |
| Candidates deduplicated by name | `orchestrator.dedupe_by_name` | Two "Ramen Noodle Salad" options shown together. |
| Strict structured-output schemas with fixed fields only | `formatting.Labels` | A free-form `dict` field made selection fail with HTTP 400. |

## 6. Data pipeline

RecipeNLG has 2.2M rows. It has no cooking time, nutrition, cuisine or meal type, and it
contains duplicates and malformed rows. The pipeline (`src/tastyai/data/clean.py`) does this:

1. **Streams** the CSV/Parquet in 50k-row chunks. Memory stays bounded through per-cuisine
   reservoir sampling.
2. **Validates and cleans:** titles (length, non-ASCII ratio), step and ingredient counts, HTML
   entities, whitespace, duplicated ingredients. **Dedupes** on title plus core ingredients.
3. **Derives the missing fields deterministically, at zero cost:**
   - *Time:* durations parsed from the directions (ranges use the upper bound, "overnight" = 8 h)
     plus a prep allowance per ingredient and step.
   - *Cuisine:* weighted keyword scoring on the title (×3) and ingredients.
   - *Meal type:* keywords in the title. Dishes with a protein and no other type are "main".
   - *Carb level:* starchy or sugary ingredients, with strong carbs (pasta, rice, bread…)
     counted double and low-carb swaps (zucchini noodles, almond flour…) excluded.
   - *Diet tags:* vegetarian, vegan, gluten-free, dairy-free, low-carb from ingredient
     vocabularies.
4. **Selects ~15k recipes** by quality score with a round-robin across cuisines, so
   minority cuisines survive and uncategorised recipes are capped at 40%.
5. **Embeds locally** with FastEmbed `bge-small-en-v1.5` (ONNX, no API cost) and loads into
   Qdrant with payload indexes for every filter.

Nutrition is **lazily estimated** by an LLM only for recipes a user actually sees: one batched
call per turn, cached forever. Every number shown is labelled as an estimate.

`data/processed/data_report.json` records how many rows each rule dropped and the final
distributions.

**Finding from the real data:** RecipeNLG's `NER` column is often incomplete. In real
records it dropped the steak from "Spicy Sriracha Meatballs", the beef from a "Beef Shish
Kebab" and the spaghetti from "Chicken & Spaghetti Casserole". Relying on it alone labelled
meat dishes as vegan and pasta dishes as low-carb, and would have let allergens slip past the
exclusion filters. Detection therefore runs on NER, the raw ingredient lines and the title
together. The exclusion filter's text index also covers the raw lines.

**Sharded cleaning:** `--shards N --shard-index i` splits the CSV by byte ranges so N workers
can clean it in parallel. `--merge-shards` then dedupes across shards and runs the final
selection. On a 4-core machine the full 2.2M rows take about 6 minutes.

| Full-run result | Value |
|---|---|
| Rows read | 2,231,142 |
| Valid and unique | ~1.94M |
| Dropped (step count / duplicates / ingredient count / title) | 200,908 / ~48.8k / 34,263 / 3,503 |
| Selected | 15,000 (round-robin across 14 cuisine buckets) |

## 7. Multilingual behaviour

The session language is fixed from the first message (ISO 639-1, detected inside
`understand`). The catalogue and the search agent work in English. Replies are written in the
session language: candidate names and one-line reasons are translated by the model, and the
facts beside them are rendered by code. The final recipe is translated through structured output
(text and UI labels), with code-rendered numbers. If the translation fails, the recipe is shown
in English rather than lost. Tested in Spanish, English, French and German, including slang
("un cevichito pueser" is resolved as a selection).

## 8. Observability and evaluation

- **Tracing:** a Langfuse `CallbackHandler` is attached to every graph invocation. Each turn is
  one trace containing the orchestrator nodes, the search agent's iterations, MCP tool calls
  and every LLM generation, with tokens, cost and latency. Traces are grouped by
  `session_id = thread_id` and `user_id`. Every step has a descriptive name (`analyze_turn`,
  `search_agent_think`, `search_agent_final_answer`, `estimate_nutrition`, `localize_recipe`,
  `present_candidates`, `write_reply`, `generate_dish_image`). Image generation is wrapped as a
  runnable so it nests inside `present_recipe`. A selection turn costs about $0.001 and 4k tokens.
- **Deterministic evals** (`evals/checks.py`): these assert on structured state, so they stay
  stable across model changes. Examples: the session language, the language of the reply,
  intent, candidates satisfying every constraint, refinement actually being faster or lower in
  carbs, no repeats, comparisons not triggering a new search, a complete recipe, an image file,
  allergies persisted and enforced in a new session, and latency.
- **LLM-as-a-judge** (`evals/judge.py`): a model from a different family scores each
  conversation 1–5 on relevance, refinement, language, faithfulness (no invented numbers) and
  helpfulness.
- **Regression gate:** `evals/run_evals.py` pushes every score to Langfuse (per trace and per
  session), writes JSON and Markdown reports, and exits non-zero below the thresholds. GitHub
  Actions runs unit tests on every push, and the eval suite on `main` and on manual dispatch
  against a committed 3k-recipe subset.
- **Offline end-to-end test:** `tests/test_graph_offline.py` runs the real graph, MCP server,
  embedded Qdrant, checkpointer and profile store with a scripted fake LLM, so wiring
  regressions are caught for free.
- **Results across iterations** (snapshots in [`evals/baselines/`](evals/baselines/)):

| Run | Checks | Judge pass | What it showed |
|---|---|---|---|
| 1 | 57/57 | 4/5 | The judge caught what the checks missed: "fewer carbs" returned *more* estimated grams; candy suggested for a lunch. |
| 2 | 57/57 | 4/5 | German 3.4 → 4.6 and vegetarian 4.2 → 4.8 after the fixes. New finding: tree nuts for a peanut allergy, duplicate names. |
| 3 | 57/57 | 5/5 | All scenarios pass; memory scenario 3.0 → 5.0. |

  The first CI run exposed a bug in the runner itself: every scenario crashed (the secrets were
  added after the job started), yet the report showed a 100% judge pass rate, because crashed
  scenarios were not counted. They now count as failures. CI is green on `main`.

## 9. Models and cost discipline

| Role | Default model (OpenRouter) | Notes |
|---|---|---|
| Orchestrator (understand, nutrition, translation) | `openai/gpt-4o-mini` | Structured output, cheap |
| Search agent | `openai/gpt-4o-mini` | Tool calling |
| Responder | `openai/gpt-4o-mini` | temperature 0.4 |
| Judge | `google/gemini-3.8-flash` | Different family from the app models |
| Image | `google/gemini-2.5-flash-image` | Final recipe only, cached; via OpenRouter's images endpoint |
| Embeddings | `BAAI/bge-small-en-v1.5` (local) | $0 |

Cost levers: local embeddings, an iteration budget on the agent, structured state instead of
long histories, nutrition estimated only for shown candidates (batched and cached), translation
skipped for English, no free-form call after a selection, images cached per recipe and turned off
in CI.

Model ids change: during development the judge model was retired (HTTP 404), and OpenRouter
moved image generation to a dedicated endpoint. Every model id is a setting (`.env`), and the eval
runner treats a judge outage as a failed score rather than a crash.

## 10. Key technologies

LangGraph (orchestration, checkpointing), LangChain OpenAI client (via OpenRouter), MCP Python
SDK (FastMCP) + `langchain-mcp-adapters`, Qdrant + FastEmbed, Langfuse, pytest, GitHub Actions,
uv.

## 11. Methodology and challenges

**Process.** The system was built in stages (data, MCP catalogue, search agent, orchestrator,
memory, presentation, image, observability, evals/CI), each tested live in the terminal chat and
then by the eval suite. The specs in [`specs/`](specs/) record each stage: requirements, decisions
with the alternatives rejected, and an *Outcome* section with what testing revealed and how the
spec changed. They were written after the first implementation pass, from the project's real
history, so they document the process rather than claim to precede it.

**Main challenges and how they were solved**

- *No structured metadata in RecipeNLG:* deterministic derivation at zero cost, plus lazy LLM
  nutrition for the recipes users actually see.
- *Incomplete `NER` column:* detection reads NER, the raw ingredient lines and the title; the
  allergen filter index covers the raw lines too.
- *Models inventing constraints and dishes:* moved from prompt rules to code guardrails (§5).
- *Refinement relative to previous suggestions:* `understand` sees the candidates' data and emits
  absolute values (minutes, carb grams); already-shown ids are excluded.
- *Cuisines users name that the catalogue lacks:* normalisation and blocking-filter hints in the
  MCP server, instead of a longer agent prompt.
- *Heuristic labels vs numbers users read:* checks and filters compare estimated grams, not
  labels.
- *Provider drift (retired models, new endpoints, account balance for images):* model ids are
  configuration, failures are visible (localised notice for the user, reason in the trace) and
  never crash the conversation.

**Known limitations.** Times and nutrition are estimates, and cuisine and diet labels come from
keyword heuristics, so some misclassifications remain. The CI evals run on a 3k-recipe subset, so
their options can differ from a local run on 15k. There is no web UI; the demo uses a terminal chat.
