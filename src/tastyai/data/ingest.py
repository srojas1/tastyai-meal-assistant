"""Clean RecipeNLG, keep a diverse subset and load it into Qdrant.

Usage:
    python -m tastyai.data.ingest                      # clean + load, uses RAW_DATA_PATH
    python -m tastyai.data.ingest --input data/raw/RecipeNLG.csv --max-recipes 5000
    python -m tastyai.data.ingest --clean-only         # only write data/processed/recipes.jsonl
    python -m tastyai.data.ingest --skip-clean         # embed + load an existing recipes.jsonl

Sharded cleaning (parallel, or when a single long-running process is not possible):
    python -m tastyai.data.ingest --shards 4 --shard-index 0   # ... repeat for 1, 2, 3
    python -m tastyai.data.ingest --merge-shards                # dedupe + select + write

The raw file is streamed; only a bounded sample is ever held in memory.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.progress import Progress

from tastyai.config import get_settings
from tastyai.data import vectorstore
from tastyai.data.clean import clean_rows, dedupe_key, select_subset
from tastyai.data.schemas import Recipe

console = Console()
csv.field_size_limit(sys.maxsize)


def iter_rows(path: Path, chunksize: int = 50_000) -> Iterator[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=chunksize):
            yield from batch.to_pylist()
    else:
        for chunk in pd.read_csv(path, chunksize=chunksize, dtype=str, keep_default_na=False):
            yield from chunk.to_dict(orient="records")


def iter_csv_byte_range(path: Path, start: int, end: int) -> Iterator[dict]:
    """Rows whose first line starts in [start, end). Lets N workers split one big CSV.

    The first partial line after `start` is skipped (it belongs to the previous shard).
    A row straddling `end` may be read by two shards; dedupe in the merge step removes it.
    """
    with path.open("rb") as fb:
        header = next(csv.reader([fb.readline().decode("utf-8", "replace")]))
        if start > 0:
            fb.seek(start)
            fb.readline()

        def lines() -> Iterator[str]:
            while fb.tell() < end:
                line = fb.readline()
                if not line:
                    return
                yield line.decode("utf-8", "replace")

        for record in csv.reader(lines()):
            if len(record) == len(header):
                yield dict(zip(header, record, strict=True))


def write_jsonl(path: Path, recipes: list[Recipe]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in recipes:
            fh.write(r.model_dump_json() + "\n")


def load_processed(path: Path) -> list[Recipe]:
    with path.open() as fh:
        return [Recipe.model_validate_json(line) for line in fh if line.strip()]


def run_clean(input_path: Path, output_path: Path, max_recipes: int) -> list[Recipe]:
    console.print(f"[bold]Cleaning[/] {input_path} -> keeping up to {max_recipes} recipes")
    start = time.time()
    recipes, report = clean_rows(iter_rows(input_path), max_recipes=max_recipes)
    write_jsonl(output_path, recipes)
    report["seconds"] = round(time.time() - start, 1)
    report_path = output_path.with_name("data_report.json")
    report_path.write_text(json.dumps(report, indent=2))
    console.print(f"Read {report['rows_read']:,} rows, {report['rows_valid_unique']:,} valid unique, "
                  f"selected {report['rows_selected']:,} in {report['seconds']}s")
    console.print(f"Report: {report_path}")
    return recipes


def run_shard(input_path: Path, shard_dir: Path, shards: int, index: int, max_recipes: int) -> None:
    size = input_path.stat().st_size
    start, end = size * index // shards, size * (index + 1) // shards
    t0 = time.time()
    recipes, report = clean_rows(iter_csv_byte_range(input_path, start, end), max_recipes=max_recipes)
    write_jsonl(shard_dir / f"shard-{index}.jsonl", recipes)
    report["seconds"] = round(time.time() - t0, 1)
    (shard_dir / f"shard-{index}.report.json").write_text(json.dumps(report, indent=2))
    console.print(f"shard {index}/{shards}: read {report['rows_read']:,}, kept {len(recipes):,} "
                  f"in {report['seconds']}s")


def run_merge(shard_dir: Path, output_path: Path, max_recipes: int) -> list[Recipe]:
    pool: dict[str, list[Recipe]] = defaultdict(list)
    seen: set[str] = set()
    cross_shard_dupes = 0
    for path in sorted(shard_dir.glob("shard-*.jsonl")):
        for r in load_processed(path):
            key = dedupe_key(r.name, r.ingredient_names)
            if key in seen:
                cross_shard_dupes += 1
                continue
            seen.add(key)
            pool[r.cuisine or "unknown"].append(r)
    selected = select_subset(pool, max_recipes)
    write_jsonl(output_path, selected)

    # Combine shard reports into one data report
    report: dict = {"rows_read": 0, "rows_valid_unique": 0, "dropped": Counter(), "valid_by_cuisine": Counter(),
                    "seconds_per_shard": []}
    for path in sorted(shard_dir.glob("shard-*.report.json")):
        rep = json.loads(path.read_text())
        report["rows_read"] += rep["rows_read"]
        report["rows_valid_unique"] += rep["rows_valid_unique"]
        report["dropped"].update(rep["dropped"])
        report["valid_by_cuisine"].update(rep["valid_by_cuisine"])
        report["seconds_per_shard"].append(rep["seconds"])
    report["dropped"]["duplicate_across_shards"] = cross_shard_dupes
    report["dropped"] = dict(report["dropped"].most_common())
    report["valid_by_cuisine"] = dict(report["valid_by_cuisine"].most_common())
    report["rows_selected"] = len(selected)
    report["selected_cuisines"] = dict(Counter(r.cuisine or "unknown" for r in selected).most_common())
    report["selected_meal_types"] = dict(Counter(m for r in selected for m in r.meal_types).most_common())
    report["selected_diet_tags"] = dict(Counter(d for r in selected for d in r.diet_tags).most_common())
    report["selected_carb_levels"] = dict(Counter(r.carb_level for r in selected).most_common())
    output_path.with_name("data_report.json").write_text(json.dumps(report, indent=2))
    console.print(f"Merged {len(seen):,} unique candidates -> selected {len(selected):,} -> {output_path}")
    return selected


def run_load(recipes: list[Recipe], batch_size: int = 256, recreate: bool = True) -> None:
    vectorstore.ensure_collection(recreate=recreate)
    with Progress(console=console) as progress:
        task = progress.add_task("Embedding + upserting", total=len(recipes))
        for i in range(0, len(recipes), batch_size):
            batch = recipes[i : i + batch_size]
            vectorstore.upsert(batch)
            progress.advance(task, len(batch))
    console.print(f"[green]Loaded {len(recipes):,} recipes into "
                  f"'{get_settings().qdrant_collection}'[/]")


def main() -> None:
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=settings.raw_data_path)
    parser.add_argument("--output", type=Path, default=settings.processed_path)
    parser.add_argument("--max-recipes", type=int, default=settings.max_recipes)
    parser.add_argument("--skip-clean", action="store_true")
    parser.add_argument("--clean-only", action="store_true")
    parser.add_argument("--shards", type=int)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--merge-shards", action="store_true")
    args = parser.parse_args()
    shard_dir = args.output.parent / "shards"

    if args.shards is not None:
        run_shard(args.input, shard_dir, args.shards, args.shard_index, args.max_recipes)
        return
    if args.merge_shards:
        recipes = run_merge(shard_dir, args.output, args.max_recipes)
    elif args.skip_clean:
        recipes = load_processed(args.output)
    else:
        recipes = run_clean(args.input, args.output, args.max_recipes)
    if not args.clean_only and not args.merge_shards:
        run_load(recipes)
        vectorstore.get_client().close()


if __name__ == "__main__":
    main()
