"""Final recipe presentation: LLM translates the text, code renders the structure.

Numbers (time, nutrition) never go through the LLM: they are rendered from the data,
so translation cannot corrupt them.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from tastyai.data.schemas import Nutrition


class Labels(BaseModel):
    """Fixed fields (no free-form dict): strict structured-output schemas reject open objects."""

    time: str = "Total time"
    servings: str = "Servings"
    ingredients: str = "Ingredients"
    steps: str = "Steps"
    nutrition: str = "Nutrition per serving"
    calories: str = "Calories"
    protein: str = "Protein"
    carbs: str = "Carbs"
    fat: str = "Fat"
    fiber: str = "Fiber"
    estimated: str = "estimated"
    image_unavailable: str = "The dish image could not be generated right now."


class LocalizedRecipe(BaseModel):
    intro: str = Field(description="1-2 short sentences in the target language congratulating the user "
                       "on their choice of this dish. No ingredients or steps here.")
    title: str
    ingredients: list[str] = Field(description="Same order and quantities as the source")
    steps: list[str] = Field(description="Same order as the source")
    tip: str = Field(description="One short practical tip for this dish")
    labels: Labels = Field(description="UI labels translated into the target language")


DEFAULT_LABELS = Labels()


def english_recipe(recipe: dict) -> LocalizedRecipe:
    """No translation needed for English users: skip the LLM call entirely."""
    return LocalizedRecipe(
        intro=f"Great choice! Here is the full recipe for {recipe['name']}.",
        title=recipe["name"], ingredients=recipe["ingredients"], steps=recipe["steps"],
        tip="", labels=DEFAULT_LABELS,
    )


def render_recipe_markdown(loc: LocalizedRecipe, minutes: int, nutrition: Nutrition | None) -> str:
    L = loc.labels.model_dump()
    lines = [f"## {loc.title}", "", f"**{L['time']}:** ~{minutes} min ({L['estimated']})"]
    if nutrition:
        lines.append(f"**{L['servings']}:** {nutrition.servings}")
    lines += ["", f"### {L['ingredients']}"] + [f"- {i}" for i in loc.ingredients]
    lines += ["", f"### {L['steps']}"] + [f"{n}. {s}" for n, s in enumerate(loc.steps, 1)]
    if nutrition:
        lines += [
            "",
            f"### {L['nutrition']} ({L['estimated']})",
            f"| {L['calories']} | {L['protein']} | {L['carbs']} | {L['fat']} | {L['fiber']} |",
            "|---|---|---|---|---|",
            f"| {nutrition.calories:.0f} kcal | {nutrition.protein_g:.0f} g | {nutrition.carbs_g:.0f} g "
            f"| {nutrition.fat_g:.0f} g | {nutrition.fiber_g:.0f} g |",
        ]
    if loc.tip:
        lines += ["", f"> {loc.tip}"]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Candidate list: the LLM writes the words, code writes the facts
# ---------------------------------------------------------------------------

class CandidateLine(BaseModel):
    id: int = Field(description="Recipe id, copied from the candidate data")
    name: str = Field(description="Dish name translated naturally into the target language")
    why: str = Field(description="Max 15 words: why it fits the request, in the target language")


class CandidatePresentation(BaseModel):
    intro: str = Field(description="One sentence introducing the options; describe only what the user "
                       "asked for, never claim a property (e.g. 'high-carb') the user did not request")
    items: list[CandidateLine]
    relaxed_note: str | None = Field(None, description="One sentence if constraints were relaxed, else null")
    question: str = Field(description="Short closing question asking which one they like")
    carbs_label: str = Field(description="Translation of 'carbs'")
    protein_label: str = Field(description="Translation of 'protein'")
    long_wait_label: str = Field(description="Translation of 'includes marinating/resting time'")


def render_candidates(pres: CandidatePresentation, candidates: list[dict]) -> str:
    """Only real candidates, in search order, with numbers from the data. Items the model
    invented (unknown ids) are dropped; candidates it skipped still appear with their own name."""
    by_id = {item.id: item for item in pres.items}
    lines = [pres.intro, ""]
    for n, c in enumerate(candidates, 1):
        item = by_id.get(c["id"])
        name = item.name if item else c["name"]
        why = f" — {item.why}" if item and item.why else ""
        nut = c.get("nutrition") or {}
        wait = pres.long_wait_label.strip()
        facts = [f"~{c['minutes']} min" + (f" ({wait})" if c["minutes"] > 180 and wait else "")]
        if nut:
            facts += [f"{nut['calories']:.0f} kcal", f"{nut['carbs_g']:.0f} g {pres.carbs_label}",
                      f"{nut['protein_g']:.0f} g {pres.protein_label}"]
        lines.append(f"{n}. **{name}**{why}")
        lines.append(f"   {' · '.join(facts)}")
    if pres.relaxed_note:
        lines += ["", pres.relaxed_note]
    lines += ["", pres.question]
    return "\n".join(lines)
