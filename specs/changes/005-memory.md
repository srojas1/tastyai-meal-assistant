# 005 – Memory

## Why
The assistant must keep context across the turns of a conversation (short-term) and remember
durable facts about the user across sessions (long-term), without the cost growing with every
message.

## Requirements
- GIVEN a `thread_id` WHEN a new turn arrives THEN the full conversation state (messages,
  language, constraints, candidates, ids shown, selection) is restored, even after a restart.
- GIVEN a message stating a permanent fact ("I'm allergic to peanuts", "I'm vegetarian") WHEN
  analysed THEN it is saved to the user's profile. One-off wishes ("pasta tonight") are not saved.
- GIVEN a new session for the same user WHEN searching THEN the profile's exclusions and diets are
  enforced as hard constraints.
- GIVEN a selected recipe THEN it is recorded in the profile's history.
- Updating long-term memory costs no extra LLM call.

## Design decisions
- Short-term: the LangGraph `AsyncSqliteSaver` checkpointer, keyed by `thread_id`.
- Long-term: one small JSON profile per user in SQLite (language, diet tags, exclusions, notes,
  last 20 chosen recipes). It is filled from the `durable_preferences` field that `understand`
  already extracts.
- The specialised agent stays stateless. The orchestrator is the single source of truth.

## Tasks
- [x] Checkpointer wired into the graph
- [x] Profile store, merged at the end of every turn
- [x] Profile constraints enforced in every search
- [x] Offline test: an allergy stated in thread 1 is enforced in thread 2

## Outcome
- **Eval run 2 found an unsafe suggestion:** the peanut allergy was enforced, but a noodle salad
  with almonds and walnuts was suggested. Conservative allergen expansion is now done in code:
  the profile stores what the user said ("peanuts"), and the search blocks the whole family
  (peanut products and tree nuts, given frequent co-allergy and cross-contact). Groups also exist
  for shellfish, fish, egg, dairy, soy and sesame. The memory scenario went from 3.0 to 5.0 in
  eval run 3.
