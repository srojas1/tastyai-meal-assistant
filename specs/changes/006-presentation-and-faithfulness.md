# 006 – Presentation and faithfulness

## Why
Live testing showed that a free-form responder invents things, even with explicit prompt rules.
Recommendations must contain only real catalogue recipes and real numbers. This change was
driven entirely by testing.

## Requirements
- GIVEN candidates WHEN presenting them THEN names, times and nutrition come from data. The model
  only translates names and writes one line per candidate, keyed by id, and unknown ids are dropped.
- GIVEN a selected recipe WHEN presenting it THEN the text (title, ingredients, steps, labels) is
  translated through structured output, while numbers are rendered by code.
- GIVEN a selection WHEN replying THEN the reply is a short intro, the rendered recipe and the image,
  with no free-form LLM call.
- GIVEN two candidates with the same name THEN only one is shown.
- GIVEN a time above 3 hours THEN the reply says it includes marinating or resting time.

## Design decisions
- "Faithfulness by construction": the LLM writes words, code writes facts.
- English users skip the translation call entirely.

## Tasks
- [x] `CandidatePresentation` structured output plus a code renderer
- [x] `LocalizedRecipe` with fixed label fields, plus a Markdown renderer
- [x] Name deduplication before nutrition estimation (so no money is spent on hidden candidates)

## Outcome (the failures that drove each requirement)
- The search returned *Awesome Peruvian Beef Entree*, *Papa a la Huancaína* and *Peruvian Chicken
  With Spicy Rice*, but the responder answered with **Causa, Lomo Saltado and Anticuchos**, none of
  them from the catalogue. That led to the code-rendered candidate list.
- Selecting a recipe crashed with **HTTP 400**: a free-form `dict` field (labels) is rejected by
  strict structured-output schemas. Fixed labels replaced it, and every schema was checked.
- After selection, the responder wrote **its own invented recipe** above the real one. The intro is
  now generated together with the translation, and the free-form call was removed from that path.
- Two candidates named "Ramen Noodle Salad" appeared together (eval run 2). That led to deduplication.
