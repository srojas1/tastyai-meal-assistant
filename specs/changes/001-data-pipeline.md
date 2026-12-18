# 001 – Data pipeline

## Why
RecipeNLG has ~2.2M rows with only `title`, `ingredients`, `directions`, `link`, `source` and
`NER` (normalised ingredient names). It has no cooking time, nutrition, cuisine or meal type,
and it contains duplicates and malformed rows. The assistant needs those attributes to filter
("low-carb Italian dinner, under 30 minutes"), and embedding all 2.2M rows is neither necessary
nor affordable.

## Requirements
- GIVEN the raw CSV WHEN the pipeline runs THEN it streams the file in chunks and never holds the
  full dataset in memory.
- GIVEN a row with an invalid title, fewer than 2 or more than 25 steps, or fewer than 3
  ingredients WHEN cleaning THEN the row is dropped and counted under its rule in a data report.
- GIVEN two rows with the same title and core ingredients WHEN cleaning THEN only one is kept.
- GIVEN a valid row WHEN cleaning THEN it gets the derived fields `minutes`, `cuisine`,
  `meal_types`, `carb_level` and `diet_tags`, deterministically and at zero API cost.
- GIVEN the cleaned rows WHEN selecting THEN ~15k recipes are kept, balanced across cuisines so
  minority cuisines survive, with uncategorised recipes capped at 40%.
- GIVEN the selection WHEN loading THEN recipes are embedded locally and upserted into Qdrant
  with payload indexes for every filter.

## Design decisions
- **Time:** durations parsed from the directions (ranges use the upper bound, "overnight" = 8 h)
  plus a prep allowance per ingredient and step. It is labelled "estimated" everywhere.
- **Cuisine:** weighted keyword scoring (title ×3, ingredients ×1) with a minimum score.
- **Carb level and diets:** ingredient vocabularies with "safe" phrases (almond flour is not
  gluten, zucchini noodles are not pasta).
- **Nutrition:** not derived here. It is estimated lazily by an LLM only for recipes a user sees
  (see 004), which avoids paying for 15k estimates.
- **Embeddings:** FastEmbed `bge-small-en-v1.5`, run locally with no API cost. The corpus is
  English and the search agent writes English queries, so a multilingual model is not needed.
- **Selection:** per-cuisine reservoir sampling for bounded memory, then a quality-ranked
  round-robin across cuisines.
- *Rejected:* LLM enrichment of every recipe (cost), and a random sample (minority cuisines vanish).

## Tasks
- [x] Pure, unit-tested cleaning rules plus a data report (`data_report.json`)
- [x] Derived fields: time, cuisine, meal type, carb level, diet tags
- [x] Diverse subset selection
- [x] Qdrant collection, payload indexes and batch upsert
- [x] Ingest CLI: `--clean-only`, `--skip-clean`

## Outcome
- **The `NER` column is incomplete.** Sampling real output showed "Beef Shish Kebab" tagged
  vegan (the beef was missing from NER), "Spicy Sriracha Meatballs" vegetarian (the steak was
  missing) and "Chicken & Spaghetti Casserole" low-carb (the spaghetti was missing). Detection
  now runs on NER plus the raw ingredient lines plus the title.
- **Vocabulary iterations from sampling:** crescent rolls, empanadas, sandwiches and plural
  "pizzas" were not detected as carbs, and misspellings ("fettucine") slipped through. Plural
  sweets ("candies") were treated as main dishes. Each was fixed and the data re-cleaned so the
  code and the data stay consistent.
- **Generic titles** ("Mexican Dish", "Italian Delight") produced vague answers. They are now
  deprioritised by the quality score.
- **Sharded cleaning:** the tool environment cut long-running processes, so `--shards N
  --shard-index i` splits the CSV by byte ranges and `--merge-shards` dedupes and selects. On a
  4-core machine the full run takes about 6 minutes.
- **Final run:** 2,231,142 rows read, ~1.94M valid and unique, 15,000 selected across 14 cuisine
  buckets.
