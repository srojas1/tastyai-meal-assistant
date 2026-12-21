"""Lazy nutrition enrichment.

RecipeNLG has no nutrition data. Estimating it for all 15k recipes up front would burn
budget on recipes nobody will ever see, so we estimate only for the candidates shown to a
user, in ONE batched call per turn, and cache the result per recipe id (SQLite).
This is a stateless function + cache, not an agent: there is nothing to decide.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from pydantic import BaseModel, Field

from tastyai.config import get_settings
from tastyai.data.schemas import Nutrition
from tastyai.llm import orchestrator_llm


class _Estimate(BaseModel):
    recipe_id: int
    servings: int = Field(description="Reasonable number of servings for the quantities given")
    calories: float = Field(description="Per serving")
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float


class _Batch(BaseModel):
    estimates: list[_Estimate]


PROMPT = """Estimate per-serving nutrition for each recipe from its ingredients AND its steps
(steps sometimes add ingredients, e.g. "add 8 oz spaghetti").
Use typical USDA values, infer servings from the quantities, and round sensibly.
Return one estimate per recipe_id.

{recipes}"""


class NutritionCache:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or get_settings().state_dir / "nutrition_cache.sqlite"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS nutrition_v2 (recipe_id INTEGER PRIMARY KEY, data TEXT)")

    def get_many(self, ids: list[int]) -> dict[int, Nutrition]:
        if not ids:
            return {}
        with sqlite3.connect(self.path) as conn:
            q = f"SELECT recipe_id, data FROM nutrition_v2 WHERE recipe_id IN ({','.join('?' * len(ids))})"
            return {rid: Nutrition(**json.loads(d)) for rid, d in conn.execute(q, ids)}

    def put_many(self, items: dict[int, Nutrition]) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO nutrition_v2 VALUES (?, ?)",
                [(rid, n.model_dump_json()) for rid, n in items.items()],
            )


async def estimate_nutrition(recipes: list[dict], cache: NutritionCache, config: dict | None = None) -> dict[int, Nutrition]:
    """recipes: full recipe dicts (need id + ingredients). Returns {id: Nutrition}."""
    ids = [r["id"] for r in recipes]
    known = cache.get_many(ids)
    missing = [r for r in recipes if r["id"] not in known]
    if missing:
        block = "\n\n".join(
            f"recipe_id={r['id']} | {r['name']}\n" + "\n".join(f"- {i}" for i in r["ingredients"])
            + "\nSteps: " + " ".join(r.get("steps") or [])[:1500]
            for r in missing
        )
        llm = orchestrator_llm().with_structured_output(_Batch).with_config(run_name="estimate_nutrition")
        batch: _Batch = await llm.ainvoke(PROMPT.format(recipes=block), config=config)
        fresh = {
            e.recipe_id: Nutrition(**e.model_dump(exclude={"recipe_id"}), estimated=True)
            for e in batch.estimates
            if e.recipe_id in ids
        }
        cache.put_many(fresh)
        known.update(fresh)
    return known
