# 004 – Orchestrator and conversation flow

## Why
One component must own the conversation: interpret each turn, keep the constraints and
candidates, decide what runs next, and answer in the user's language. Specialised components
receive self-contained tasks and return structured results.

## Requirements
- GIVEN the first message WHEN analysed THEN the session language (ISO 639-1) is fixed and every
  later reply uses it.
- GIVEN any message WHEN analysed THEN one structured call returns: language, intent (`new_search`,
  `refine`, `compare`, `select`, `question`, `smalltalk`), the constraint delta for this message,
  the selected recipe id and durable preferences.
- GIVEN `new_search` THEN the constraints are replaced. GIVEN `refine` THEN they are merged (scalars
  override, exclusions accumulate) and the current candidates are excluded from the new search.
- GIVEN a relative request ("something faster than the Cacciatore") THEN it becomes an absolute
  value derived from the candidates' data.
- GIVEN `compare` or `question` THEN it is answered from the candidates already in state, with no
  new search.
- GIVEN `select` with a valid id THEN the full recipe is fetched, translated, rendered and an
  image is generated.

## Design decisions
- LangGraph: `load_context → understand → (search | present_recipe | respond) → respond → save_memory`.
- Routing is LLM-driven through `understand`, but the graph is fixed. The set of actions is small
  and known, so a free-form loop would add cost and failure points without adding value.
- Language detection lives inside `understand`. That call runs every turn anyway, and statistical
  detectors are unreliable on short messages.
- Prompts get the structured state plus only the last 8 messages, so tokens stay flat as the
  conversation grows.

## Tasks
- [x] State schema and constraint merge semantics
- [x] Intent routing and the five nodes
- [x] Terminal chat client, with session resume (`--session`)

## Outcome
- **Invented time limit:** for "una cena italiana baja en carbohidratos", the model added
  `max_minutes: 30`. A stricter prompt rule was not enough. Fix in code: the model must quote the
  user's words asking about time (`time_evidence`), and if the quote is missing or does not appear
  in the message, the limit is dropped and the reason is recorded in the trace.
- **Unsupported wishes** ("algo grasoso") were mapped onto an unrelated filter (carb level = high).
  Wishes the filters cannot express now go only into the semantic `dish_description`.
- **Slang works:** "un cevichito pueser" was correctly resolved as `select`.
