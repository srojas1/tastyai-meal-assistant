"""Build the small, committed recipe subset used by the eval suite in CI.

CI cannot download and clean 2.2M rows on every run, so we commit ~3k already-cleaned
recipes (same pipeline, same cuisine round-robin) and load those into a throwaway Qdrant.

    uv run python scripts/make_eval_subset.py --size 3000
"""

import argparse
from collections import defaultdict
from pathlib import Path

from tastyai.data.clean import select_subset
from tastyai.data.ingest import load_processed

OUT = Path("evals/data/recipes_eval.jsonl")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("data/processed/recipes.jsonl"))
    parser.add_argument("--size", type=int, default=3000)
    args = parser.parse_args()

    pool = defaultdict(list)
    for r in load_processed(args.input):
        pool[r.cuisine or "unknown"].append(r)
    subset = select_subset(pool, args.size)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as fh:
        for r in subset:
            fh.write(r.model_dump_json() + "\n")
    print(f"Wrote {len(subset)} recipes to {OUT}")


if __name__ == "__main__":
    main()
