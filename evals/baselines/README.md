# Eval baselines

Committed snapshots of eval runs (`evals/reports/` is git-ignored), kept to show how the system
improved between iterations.

| Run | Checks | Judge pass | Notes |
|---|---|---|---|
| `2026-12-17-run1-before-judge-fixes` | 57/57 (100%) | 4/5 (80%) | The judge flagged what the checks missed: the German "fewer carbs" refinement returned options with *more* estimated carbs (40-50 g vs 30-40 g) because the check compared heuristic carb labels, not grams; the vegetarian-lunch scenario suggested "Cuban Lunch Candies". |
| `2026-12-17-run2-after-judge-fixes` | 57/57 (100%) | 4/5 (80%) | German 3.4 → 4.6 and vegetarian 4.2 → 4.8 after the fixes. New finding in the memory scenario (3.0): the peanut allergy was enforced, but a noodle salad with almonds and walnuts was suggested, two options shared the same name, and the judge could not see candidates' ingredients. |
| `2026-12-18-run3-after-allergen-fixes` | 57/57 (100%) | 5/5 (100%) | Memory scenario 3.0 → 5.0. Judge means: 5.0 / 5.0 / 4.6 / 5.0 / 4.6. Turn latency median 13.9s, max 15.6s. |

Fixes after run 1: numeric nutrition constraints (`max_carbs_g`, `max_calories`) applied on
estimated nutrition, a stricter `fewer_carbs_than_previous` check on grams, plural sweets mapped
to dessert, generic titles ("Mexican Dish") deprioritised, and a relevance rule in the search agent.

Fixes after run 2: conservative allergen expansion in code (a peanut allergy also excludes peanut
products and tree nuts), candidates deduplicated by name, the judge now sees each candidate's main
ingredients, and the memory scenario checks for tree nuts too.
