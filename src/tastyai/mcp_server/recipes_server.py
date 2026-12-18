"""MCP server that exposes the recipe catalogue (Qdrant) as tools.

Why MCP here: the catalogue is the one data source that several consumers need
(the search agent, the orchestrator, the eval suite, and any future client such as a
web app or another team's agent). Putting it behind MCP gives a stable, self-describing
tool contract, isolates the vector DB + embedding model in its own process, and lets
us swap Qdrant for something else without touching agent code.

All tools return a dict (never a bare list) so the payload is a single JSON object.
"""

from __future__ import annotations

from typing import Literal

from mcp.server.fastmcp import FastMCP

from tastyai.data import vectorstore
from tastyai.data.clean import CUISINE_KEYWORDS

mcp = FastMCP("tastyai-recipes", log_level="WARNING")

MealType = Literal["main", "breakfast", "dessert", "salad", "soup", "appetizer", "drink", "bread"]
CarbLevel = Literal["low", "medium", "high"]


# Nationalities / regions users say -> the cuisine buckets that exist in the catalogue
CUISINE_ALIASES = {
    "peruvian": "latin american", "brazilian": "latin american", "argentinian": "latin american",
    "argentine": "latin american", "colombian": "latin american", "venezuelan": "latin american",
    "cuban": "latin american", "chilean": "latin american", "caribbean": "latin american",
    "puerto rican": "latin american", "south american": "latin american", "latin": "latin american",
    "tex-mex": "mexican", "texmex": "mexican",
    "creole": "cajun", "southern": "cajun", "louisiana": "cajun",
    "lebanese": "middle eastern", "turkish": "middle eastern", "persian": "middle eastern",
    "israeli": "middle eastern", "moroccan": "middle eastern", "arabic": "middle eastern",
    "mediterranean": "greek", "cantonese": "chinese", "szechuan": "chinese", "sichuan": "chinese",
}
FILTER_NAMES = ["cuisine", "meal_type", "max_minutes", "max_carb_level", "diet_tags",
                "include_ingredients", "exclude_ingredients"]


def normalize_cuisine(cuisine: str | None) -> tuple[str | None, str | None]:
    """Return (catalogue cuisine, note). Unknown cuisines are dropped from the filter, with a note."""
    if not cuisine:
        return None, None
    c = cuisine.strip().lower()
    if c in CUISINE_KEYWORDS:
        return c, None
    if c in CUISINE_ALIASES:
        mapped = CUISINE_ALIASES[c]
        return mapped, f"cuisine '{c}' is not a catalogue value; searched '{mapped}' and ranked '{c}' dishes first"
    return None, f"cuisine '{c}' is not a catalogue value and was ignored; allowed: {sorted(CUISINE_KEYWORDS)}"


@mcp.tool()
def search_recipes(
    query: str,
    max_minutes: int | None = None,
    max_carb_level: CarbLevel | None = None,
    cuisine: str | None = None,
    meal_type: MealType | None = None,
    diet_tags: list[str] | None = None,
    include_ingredients: list[str] | None = None,
    exclude_ingredients: list[str] | None = None,
    exclude_ids: list[int] | None = None,
    limit: int = 6,
) -> dict:
    """Semantic recipe search with optional hard filters.

    Args:
        query: Short English description of the dish wanted (e.g. "creamy chicken skillet").
        max_minutes: Upper bound on the estimated total time.
        max_carb_level: "low", "medium" or "high" (heuristic carb level).
        cuisine: One of the values returned by `list_filter_values` (nationalities like
            "peruvian" are mapped to the closest bucket automatically).
        meal_type: Course of the meal ("main" = lunch/dinner dish).
        diet_tags: All must apply, e.g. ["vegetarian", "gluten-free", "low-carb", "dairy-free"].
        include_ingredients: Ingredients that must appear (single words work best).
        exclude_ingredients: Ingredients that must NOT appear (allergies, dislikes).
        exclude_ids: Recipe ids already shown to the user.
        limit: Max results (1-10).

    When there are no results, `hint` reports how many results each filter is blocking,
    so you know which one to relax.
    """
    notes = []
    catalogue_cuisine, note = normalize_cuisine(cuisine)
    if note:
        notes.append(note)
        if catalogue_cuisine and cuisine.lower() not in query.lower():
            query = f"{cuisine.lower()} {query}"  # keep the nationality as a semantic signal
    filters = {
        "max_minutes": max_minutes, "max_carb_level": max_carb_level, "cuisine": catalogue_cuisine,
        "meal_type": meal_type, "diet_tags": diet_tags, "include_ingredients": include_ingredients,
        "exclude_ingredients": exclude_ingredients, "exclude_ids": exclude_ids,
    }
    recipes = vectorstore.search(query, limit=max(1, min(limit, 10)), **filters)
    out: dict = {"count": len(recipes), "results": [r.summary() for r in recipes]}
    if notes:
        out["notes"] = notes
    if not recipes:
        blocking = {}
        for name in FILTER_NAMES:
            if filters.get(name):
                relaxed = {**filters, name: None}
                blocking[f"without {name}"] = vectorstore.count(**relaxed)
        out["hint"] = {"matches_if_you_drop_one_filter": blocking,
                       "advice": "Relax the filter that unlocks results (never exclusions or diets the user stated)."}
    return out


@mcp.tool()
def get_recipe(recipe_id: int) -> dict:
    """Full recipe (ingredients with quantities and step-by-step instructions)."""
    found = vectorstore.get_many([recipe_id])
    if not found:
        return {"error": f"Recipe {recipe_id} not found"}
    return {"recipe": found[0].model_dump()}


@mcp.tool()
def get_recipe_summaries(recipe_ids: list[int]) -> dict:
    """Compact summaries for several recipes, e.g. to compare candidates side by side."""
    return {"results": [r.summary() for r in vectorstore.get_many(recipe_ids)]}


@mcp.tool()
def list_filter_values() -> dict:
    """Allowed values for the categorical filters of `search_recipes`."""
    return {
        "cuisines": sorted(CUISINE_KEYWORDS),
        "meal_types": list(MealType.__args__),
        "diet_tags": ["vegetarian", "vegan", "gluten-free", "dairy-free", "low-carb"],
        "carb_levels": ["low", "medium", "high"],
    }


@mcp.resource("recipes://stats")
def stats() -> str:
    """Basic collection stats."""
    from tastyai.config import get_settings

    info = vectorstore.get_client().get_collection(get_settings().qdrant_collection)
    return f"points={info.points_count}"
