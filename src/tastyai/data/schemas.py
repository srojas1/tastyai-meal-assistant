"""Canonical recipe schema shared by the data pipeline, the MCP server and the agents."""

from typing import Literal

from pydantic import BaseModel, Field

CarbLevel = Literal["low", "medium", "high"]


class Nutrition(BaseModel):
    """Per-serving nutrition. RecipeNLG has no nutrition data, so this is LLM-estimated lazily."""

    servings: int
    calories: float
    protein_g: float
    carbs_g: float
    fat_g: float
    fiber_g: float = 0.0
    estimated: bool = True


class Recipe(BaseModel):
    id: int
    name: str
    ingredients: list[str]  # original lines with quantities, for display
    ingredient_names: list[str]  # normalised names (RecipeNLG NER column), for matching
    steps: list[str]
    minutes: int  # estimated total time (see clean.estimate_minutes)
    cuisine: str | None = None
    meal_types: list[str] = Field(default_factory=list)
    diet_tags: list[str] = Field(default_factory=list)
    carb_level: CarbLevel = "medium"
    source: str = ""
    link: str = ""

    def summary(self) -> dict:
        """Compact view used for candidate lists and comparisons (keeps token usage low)."""
        return {
            "id": self.id,
            "name": self.name,
            "minutes": self.minutes,
            "cuisine": self.cuisine,
            "meal_types": self.meal_types,
            "diet_tags": self.diet_tags,
            "carb_level": self.carb_level,
            "n_ingredients": len(self.ingredients),
            "n_steps": len(self.steps),
            "main_ingredients": self.ingredient_names[:8],
        }

    def embedding_text(self) -> str:
        parts = [self.name + "."]
        if self.cuisine:
            parts.append(f"{self.cuisine.title()} cuisine.")
        if self.meal_types:
            parts.append(f"Meal: {', '.join(self.meal_types)}.")
        if self.diet_tags:
            parts.append(f"Diet: {', '.join(self.diet_tags)}.")
        parts.append(f"Ingredients: {', '.join(self.ingredient_names[:15])}.")
        if self.steps:
            parts.append(self.steps[0][:200])
        return " ".join(parts)
