# 009 – Evals and CI

## Why
Changes to prompts, models or data must be checked automatically, the way a regression suite
runs in CI/CD in production. The brief asks for both deterministic code checks and LLM-as-a-judge.

## Requirements
- GIVEN the scenarios (multi-turn, multi-session, in ES, EN, FR and DE) WHEN the suite runs THEN each
  turn goes through the real app, and deterministic checks assert on structured state: session
  language, reply language, intent, candidates satisfying constraints, faster or lower-carb
  refinements, no repeats, comparisons without a new search, a complete recipe, the image, and an
  allergy persisted and enforced in a new session.
- GIVEN a finished conversation THEN a judge from a different model family scores relevance,
  refinement, language, faithfulness and helpfulness from 1 to 5. A scenario passes with a mean of
  at least 3.5 and no score below 3.
- GIVEN pass rates below the thresholds (85% checks, 80% judge) THEN the runner exits non-zero.
- GIVEN a failure in one scenario or in the judge THEN it is recorded as a failure and the run continues.
- GIVEN a push to `main` THEN CI runs unit tests and lint on every push, and the evals against a
  committed 3k-recipe subset.

## Design decisions
- Checks read structured state, not free text, so they stay stable across model versions.
- `tests/test_graph_offline.py` runs the real graph, MCP server, embedded Qdrant and memory with a
  scripted fake LLM: wiring regressions are caught at no cost.
- Eval snapshots are committed in `evals/baselines/`, to show improvement between runs.

## Tasks
- [x] Scenarios, checks, judge, runner, JSON + Markdown reports
- [x] Langfuse scores
- [x] GitHub Actions workflow
- [x] Baselines

## Outcome
- **The judge model was retired** (`google/gemini-2.5-flash` returned 404) and was replaced by
  `google/gemini-3.8-flash`. The runner was made resilient to such failures.
- **Run 1:** checks 100%, judge 4/5. The judge caught what the checks missed (see 010).
- **Run 2:** checks 100%, judge 4/5. German 3.4 → 4.6 and vegetarian 4.2 → 4.8, plus a new allergen
  finding (see 005).
- **Run 3:** checks 100%, judge 5/5.
- **First CI run:** every scenario crashed (the secrets were added after the job started), yet the
  report said "judge pass rate 100%", because crashed scenarios were not counted. Fixed. CI then went
  green with the secrets.
