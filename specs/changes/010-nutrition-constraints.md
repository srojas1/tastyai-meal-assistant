# 010 – Nutrition constraints (driven by eval run 1)

## Why
In the German scenario, "fewer carbohydrates" returned options labelled `low` by the heuristic,
but with **more** estimated carbs (40–50 g) than the previous options (30–40 g). The deterministic
check passed because it compared labels, not grams. The judge failed it (3.4). Users read grams,
so refinements must be judged on grams.

## Requirements
- GIVEN "fewer carbs" or "lighter" relative to the current options THEN `understand` sets
  `max_carbs_g` / `max_calories` from the lowest values among the current candidates.
- GIVEN numeric limits WHEN searching THEN the agent over-fetches, nutrition is estimated, and only
  candidates within the limits are shown.
- GIVEN no candidate within the limits THEN the lowest ones are shown and the reply says so.
- The check `fewer_carbs_than_previous` compares estimated grams when available (both the max and
  the mean must drop).

## Design decisions
- The vector DB cannot filter on estimated nutrition (it is computed after retrieval), so the
  limits are applied as a post-filter in the orchestrator.

## Tasks
- [x] `max_carbs_g`, `max_calories` in `Constraints`
- [x] Over-fetch plus `apply_nutrition_limits`
- [x] Stricter deterministic check

## Outcome
German scenario: judge 3.4 → 4.6 (run 2) → 4.6 (run 3); the stricter check passes.
