from tastyai.agents.state import Constraints
from tastyai.data.schemas import Nutrition
from tastyai.memory.profiles import ProfileStore, add_liked, merge_preferences
from tastyai.tools.formatting import Labels, LocalizedRecipe, render_recipe_markdown


def test_constraints_merge_overrides_scalars_and_accumulates_lists():
    base = Constraints(cuisine="italian", max_carb_level="low", exclude_ingredients=["peanuts"])
    refined = base.merge(Constraints(max_minutes=30, exclude_ingredients=["mushrooms"]))
    assert refined.cuisine == "italian"
    assert refined.max_minutes == 30
    assert refined.max_carb_level == "low"
    assert refined.exclude_ingredients == ["mushrooms", "peanuts"]


def test_profile_store_roundtrip(tmp_path):
    store = ProfileStore(tmp_path / "p.sqlite")
    profile = store.load("u1")
    assert profile.sessions == 0
    merge_preferences(profile, ["Vegetarian"], ["Peanuts"], ["likes spicy food"])
    add_liked(profile, 7, "Greek Salad")
    store.save(profile)
    loaded = store.load("u1")
    assert loaded.diet_tags == ["vegetarian"]
    assert loaded.exclude_ingredients == ["peanuts"]
    assert loaded.liked_recipes == [{"id": 7, "name": "Greek Salad"}]
    assert "vegetarian" in loaded.prompt_summary()


def test_render_keeps_numbers_out_of_the_llm():
    loc = LocalizedRecipe(
        intro="¡Buena elección!", title="Pollo a la Parmesana", ingredients=["2 pechugas"], steps=["Cocinar."],
        tip="Sirve caliente.", labels=Labels(ingredients="Ingredientes", steps="Pasos"),
    )
    nutrition = Nutrition(servings=2, calories=420, protein_g=38, carbs_g=9, fat_g=24, fiber_g=2)
    md = render_recipe_markdown(loc, 28, nutrition)
    assert "## Pollo a la Parmesana" in md
    assert "~28 min" in md and "420 kcal" in md and "### Ingredientes" in md


def test_time_constraint_needs_a_real_quote():
    from tastyai.agents.orchestrator import ground_time_constraint
    from tastyai.agents.state import TurnAnalysis

    def analysis(quote):
        return TurnAnalysis(language="es", intent="new_search", reasoning="",
                            constraints=Constraints(cuisine="italian", max_minutes=30), time_evidence=quote)

    msg = "Hola, busco una cena italiana baja en carbohidratos"
    assert ground_time_constraint(analysis(None), msg).constraints.max_minutes is None
    assert ground_time_constraint(analysis("rápida"), msg).constraints.max_minutes is None
    kept = ground_time_constraint(analysis("no tengo mucho tiempo"), "Me gusta, pero no tengo mucho tiempo")
    assert kept.constraints.max_minutes == 30


def test_render_candidates_drops_invented_items_and_keeps_real_numbers():
    from tastyai.tools.formatting import CandidateLine, CandidatePresentation, render_candidates

    candidates = [
        {"id": 1, "name": "Simple Peruvian Ceviche", "minutes": 40,
         "nutrition": {"calories": 220, "carbs_g": 10, "protein_g": 30}},
        {"id": 2, "name": "El Pollo Roasted Chicken", "minutes": 1440, "nutrition": None},
    ]
    pres = CandidatePresentation(
        intro="Opciones:", question="¿Cuál?", carbs_label="carbohidratos", protein_label="proteína",
        long_wait_label="incluye marinado",
        items=[CandidateLine(id=1, name="Ceviche peruano", why="fresco"),
               CandidateLine(id=77, name="Lomo Saltado", why="inventado")],
    )
    out = render_candidates(pres, candidates)
    assert "Lomo Saltado" not in out
    assert "**Ceviche peruano** — fresco" in out and "220 kcal" in out and "10 g carbohidratos" in out
    assert "El Pollo Roasted Chicken" in out and "incluye marinado" in out


def test_nutrition_limits_filter_or_fall_back_honestly():
    from tastyai.agents.orchestrator import apply_nutrition_limits

    cands = [{"id": i, "nutrition": {"carbs_g": g, "calories": 400}} for i, g in [(1, 45), (2, 12), (3, 50), (4, 20)]]
    kept, relaxed = apply_nutrition_limits(cands, Constraints(max_carbs_g=25), k=3)
    assert [c["id"] for c in kept] == [2, 4] and relaxed == []
    kept, relaxed = apply_nutrition_limits(cands, Constraints(max_carbs_g=5), k=2)
    assert [c["id"] for c in kept] == [2, 4] and "lowest" in relaxed[0]
    assert apply_nutrition_limits(cands, Constraints(), k=3)[0] == cands[:3]


def test_allergen_expansion_and_name_dedupe():
    from tastyai.agents.orchestrator import dedupe_by_name, expand_allergens

    expanded = expand_allergens(["Peanuts", "mushrooms"])
    assert {"peanut", "peanuts", "peanut butter", "almonds", "walnuts", "mushrooms"} <= set(expanded)
    assert "shrimp" in expand_allergens(["shellfish"])
    names = dedupe_by_name([{"id": 1, "name": "Ramen Noodle Salad"}, {"id": 2, "name": "ramen noodle salad!"},
                            {"id": 3, "name": "Chinese Noodle Casserole"}])
    assert [n["id"] for n in names] == [1, 3]
