from pathlib import Path

from tastyai.data.clean import (
    clean_rows,
    derive_carb_level,
    derive_cuisine,
    derive_diet_tags,
    estimate_minutes,
    is_valid_title,
    normalize_title,
    parse_list,
)
from tastyai.data.ingest import iter_rows

FIXTURE = Path(__file__).parent / "fixtures" / "recipenlg_sample.csv"


def test_parse_list_handles_json_python_and_garbage():
    assert parse_list('["a", "b"]') == ["a", "b"]
    assert parse_list("['a', 'b']") == ["a", "b"]
    assert parse_list("not a list") == []
    assert parse_list(None) == []


def test_title_normalisation_and_validation():
    assert normalize_title("  chicken   cacciatore ") == "Chicken Cacciatore"
    assert normalize_title("BEEF STEW") == "Beef Stew"
    assert not is_valid_title("X")
    assert not is_valid_title("1234")


def test_estimate_minutes_reads_durations_and_ranges():
    steps = ["Brown the chicken 8 minutes.", "Simmer 1 1/2 hours.", "Bake 12 to 15 minutes."]
    minutes = estimate_minutes(steps, n_ingredients=5)
    explicit = 8 + 90 + 15
    assert explicit < minutes < explicit + 20


def test_estimate_minutes_overnight():
    assert estimate_minutes(["Mix.", "Refrigerate overnight."], 3) >= 8 * 60


def test_cuisine_detection():
    assert derive_cuisine("Chicken Cacciatore", ["chicken", "tomatoes", "oregano"]) == "italian"
    assert derive_cuisine("Beef Tacos", ["ground beef", "taco seasoning", "salsa"]) == "mexican"
    assert derive_cuisine("Plain Toast", ["bread", "butter"]) is None


def test_carb_level_and_diets():
    assert derive_carb_level(["chicken", "zucchini noodles", "garlic"], ["main"]) == "low"
    assert derive_carb_level(["spaghetti", "bacon"], ["main"]) == "high"
    assert derive_carb_level(["chicken", "green beans"], ["main"]) == "low"
    tags = derive_diet_tags(["almond flour", "eggs", "sugar substitute"], "low")
    assert "gluten-free" in tags and "vegetarian" in tags and "vegan" not in tags
    assert "vegan" not in derive_diet_tags(["cucumbers", "feta"], "low")


def test_clean_rows_on_fixture_drops_duplicates_and_garbage():
    recipes, report = clean_rows(iter_rows(FIXTURE), max_recipes=100)
    assert report["dropped"].get("duplicate") == 1
    assert report["dropped"].get("invalid_title") == 1
    names = {r.name for r in recipes}
    assert {"Chicken Cacciatore", "Zucchini Lasagna", "Quick Skillet Chicken Parmesan"} <= names
    parm = next(r for r in recipes if r.name == "Quick Skillet Chicken Parmesan")
    cacc = next(r for r in recipes if r.name == "Chicken Cacciatore")
    assert parm.minutes < cacc.minutes
    assert parm.cuisine == "italian" and parm.carb_level == "low"


def test_subset_respects_max_and_keeps_cuisine_diversity():
    recipes, _ = clean_rows(iter_rows(FIXTURE), max_recipes=6)
    assert len(recipes) == 6
    assert len({r.cuisine for r in recipes}) >= 4


def test_byte_range_shards_cover_every_row_once_or_twice():
    from tastyai.data.ingest import iter_csv_byte_range

    size = FIXTURE.stat().st_size
    full = list(iter_rows(FIXTURE))
    seen = []
    for i in range(3):
        seen += [r["title"] for r in iter_csv_byte_range(FIXTURE, size * i // 3, size * (i + 1) // 3)]
    assert set(seen) == {r["title"] for r in full}
    assert len(seen) <= len(full) + 3


def test_detection_uses_raw_lines_when_ner_is_incomplete():
    from tastyai.data.clean import clean_row

    row = {
        "title": "Spicy Sriracha Meatballs",
        "ingredients": '["1/2 pound rib-eye steak", "1 egg", "1/4 cup panko bread crumbs", "2 Tbsp. peanut butter"]',
        "directions": '["Grind the steak.", "Mix and form balls.", "Bake 20 minutes."]',
        "NER": '["egg", "bread crumbs", "soy sauce", "peanut butter"]',
        "source": "Gathered", "link": "",
    }
    recipe, _ = clean_row(row, 1)
    assert "vegetarian" not in recipe.diet_tags
    pasta = dict(row, title="Chicken & Spaghetti Casserole",
                 ingredients='["1 box spaghetti", "2 chicken breasts", "1 onion"]',
                 NER='["chicken breasts", "onion", "celery"]')
    recipe, _ = clean_row(pasta, 2)
    assert recipe.carb_level == "high"


def test_vegetable_broth_stays_vegetarian():
    assert "vegetarian" in derive_diet_tags(["black beans", "vegetable broth", "onion"], "medium")
    assert "vegetarian" not in derive_diet_tags(["black beans", "chicken broth", "onion"], "medium")


def test_carb_dishes_detected_from_title_even_without_dough_in_ingredients():
    from tastyai.data.clean import clean_row

    row = {"title": "Empanadas De Carne", "source": "Gathered", "link": "",
           "ingredients": '["1 lb. ground beef", "1 onion", "2 eggs", "olives"]',
           "directions": '["Brown the beef 10 minutes.", "Fill and bake 20 minutes."]',
           "NER": '["ground beef", "onion", "eggs", "olives"]'}
    recipe, _ = clean_row(row, 1)
    assert recipe.carb_level == "high" and "gluten-free" not in recipe.diet_tags
    crescent = dict(row, title="Italian Crescent Meat Casserole",
                    ingredients='["1 can crescent rolls", "1 lb. ground chuck", "mozzarella"]',
                    NER='["ground chuck", "mozzarella", "oregano"]')
    assert clean_row(crescent, 2)[0].carb_level == "high"


def test_generic_titles_and_plural_sweets():
    from tastyai.data.clean import derive_meal_types, is_generic_title

    assert is_generic_title("Mexican Dish") and is_generic_title("Italian Delight")
    assert not is_generic_title("Chicken Cacciatore") and not is_generic_title("Mexican Chicken Casserole")
    assert "dessert" in derive_meal_types("Cuban Lunch Candies", ["peanuts", "chocolate chips"])
    assert "main" not in derive_meal_types("Cuban Lunch Candies", ["peanuts", "chocolate chips"])
