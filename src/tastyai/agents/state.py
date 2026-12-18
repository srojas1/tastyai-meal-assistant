"""Conversation state owned by the orchestrator, plus the structured models it exchanges."""

from __future__ import annotations

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Intent = Literal["new_search", "refine", "compare", "select", "question", "smalltalk"]


class Constraints(BaseModel):
    """What the user wants, normalised to English and to the catalogue's filter vocabulary."""

    dish_description: str | None = Field(
        None, description="Short English description of the desired dish, e.g. 'italian chicken dinner'"
    )
    cuisine: str | None = Field(None, description="Lowercase cuisine, e.g. 'italian', 'mexican'")
    meal_type: Literal["main", "breakfast", "dessert", "salad", "soup", "appetizer", "drink", "bread"] | None = Field(
        None, description="'main' for lunch/dinner dishes"
    )
    max_minutes: int | None = Field(None, description="Upper bound on total time in minutes")
    max_carb_level: Literal["low", "medium", "high"] | None = None
    max_carbs_g: float | None = Field(
        None, description="Per-serving carbs limit in grams; use for relative requests such as 'fewer carbs "
        "than these', computed from the current candidates' carbs_g"
    )
    max_calories: float | None = Field(
        None, description="Per-serving calories limit; use for relative requests such as 'something lighter'"
    )
    diet_tags: list[str] = Field(
        default_factory=list, description="Any of: vegetarian, vegan, gluten-free, dairy-free, low-carb"
    )
    include_ingredients: list[str] = Field(default_factory=list)
    exclude_ingredients: list[str] = Field(default_factory=list)

    def merge(self, update: Constraints) -> Constraints:
        """Refinement semantics: new scalar values override, list values accumulate."""
        data = self.model_dump()
        for key, value in update.model_dump().items():
            if isinstance(value, list):
                if value:
                    data[key] = sorted(set(data[key]) | set(value)) if key != "include_ingredients" else value
            elif value is not None:
                data[key] = value
        return Constraints(**data)


class DurablePreferences(BaseModel):
    """Long-lived facts the user stated about themselves (saved to long-term memory)."""

    diet_tags: list[str] = Field(default_factory=list)
    exclude_ingredients: list[str] = Field(default_factory=list, description="Allergies or strong dislikes")
    notes: list[str] = Field(default_factory=list, description="Other durable preferences, in English")

    def is_empty(self) -> bool:
        return not (self.diet_tags or self.exclude_ingredients or self.notes)


class TurnAnalysis(BaseModel):
    """Structured understanding of the latest user message."""

    language: str = Field(description="ISO 639-1 code of the language the user wrote in, e.g. 'es', 'en'")
    intent: Intent = Field(
        description=(
            "new_search: a new request; refine: change/narrow the current suggestions; "
            "compare: compare already suggested recipes; select: user picked one recipe; "
            "question: question about a suggested recipe; smalltalk: anything else"
        )
    )
    constraints: Constraints = Field(
        default_factory=Constraints,
        description="Only constraints expressed or implied in THIS message, as absolute values",
    )
    time_evidence: str | None = Field(
        None,
        description="Exact words copied from the latest user message that ask about time, speed or "
        "duration (e.g. 'no tengo mucho tiempo', 'under 20 minutes'). null if the message says nothing about time.",
    )
    selected_recipe_id: int | None = Field(
        None, description="Id of the candidate the user picked or asks about, if any"
    )
    durable_preferences: DurablePreferences = Field(default_factory=DurablePreferences)
    reasoning: str = Field(description="One short sentence explaining the interpretation")


class SearchOutcome(BaseModel):
    """Final answer of the recipe search agent."""

    recipe_ids: list[int] = Field(description="Recipe ids taken from tool results (as many as requested), best first")
    relaxed_constraints: list[str] = Field(
        default_factory=list, description="Constraints that had to be relaxed to find results"
    )
    notes: str = Field(description="One or two sentences on why these recipes fit")


class OrchestratorState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    profile: dict
    language: str
    analysis: dict
    constraints: dict
    candidates: list[dict]
    shown_ids: list[int]
    search_notes: str
    relaxed_constraints: list[str]
    selected_recipe: dict | None
    image_path: str | None
    image_status: str | None
    turn: int
