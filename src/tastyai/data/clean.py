"""Cleaning and enrichment of the RecipeNLG dataset (~2.2M rows).

Source: https://huggingface.co/datasets/Mahimas/recipenlg
Columns: <index>, title, ingredients, directions, link, source, NER
- `ingredients`, `directions` and `NER` are lists stored as text.
- There is NO cooking time, nutrition, cuisine or meal type -> we derive them here with
  deterministic, zero-cost heuristics. Nutrition is estimated later, lazily, only for the
  recipes a user actually sees (see agents/enrichment.py).

Every rule is a small pure function so it can be unit-tested and reported on.
"""

from __future__ import annotations

import ast
import hashlib
import html
import json
import random
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from fractions import Fraction
from typing import Any

from tastyai.data.schemas import Recipe

MIN_STEPS = 2
MAX_STEPS = 25
MIN_INGREDIENTS = 3
MAX_INGREDIENTS = 30
MAX_MINUTES = 24 * 60

_WS = re.compile(r"\s+")
_NON_ASCII = re.compile(r"[^\x00-\x7f]")

# ---------------------------------------------------------------------------
# Keyword dictionaries (matched against lowercase title / NER ingredient names)
# ---------------------------------------------------------------------------

MEAT_FISH = {
    "chicken", "beef", "pork", "bacon", "ham", "sausage", "turkey", "lamb", "veal", "steak",
    "ground round", "hamburger", "pepperoni", "salami", "prosciutto", "chorizo", "meat", "ribs",
    "duck", "venison", "anchovies", "anchovy", "fish", "salmon", "tuna", "shrimp", "crab",
    "lobster", "clams", "oysters", "scallops", "cod", "tilapia", "halibut", "gelatin", "roast",
    "brisket", "meatballs", "hot dogs", "frankfurters", "chuck", "sirloin", "tenderloin",
    "rib-eye", "ribeye", "goat", "mutton", "jerky", "quail", "rabbit", "octopus", "squid",
    "mussels", "sardines", "pancetta", "bratwurst", "kielbasa", "hot dog", "bologna", "spam",
    "pastrami", "corned beef", "liver", "meatloaf", "burger", "burgers", "wings", "drumsticks",
    "pulled pork", "carnitas", "broth", "stock", "bouillon", "fish sauce", "lard",
    "snapper", "mahi", "mahi-mahi", "trout", "catfish", "swordfish", "sole", "flounder", "haddock",
    "bass", "perch", "grouper", "prawns", "crawfish", "crayfish", "seafood", "eel", "roe", "caviar",
    "calamari", "pollock", "mackerel", "herring", "monkfish", "albacore", "whitefish", "lox",
    "pheasant", "bison", "elk", "boar", "oxtail", "short ribs", "sushi",
}
DAIRY = {
    "milk", "cheese", "butter", "cream", "yogurt", "buttermilk", "sour cream", "ghee",
    "parmesan", "mozzarella", "cheddar", "ricotta", "whipping cream", "cream cheese",
    "evaporated milk", "condensed milk", "half-and-half", "feta", "provolone", "swiss cheese",
}
ANIMAL_PRODUCTS = MEAT_FISH | DAIRY | {
    "milk", "cheese", "butter", "cream", "egg", "eggs", "yogurt", "honey", "mayonnaise",
    "buttermilk", "sour cream", "ghee", "parmesan", "mozzarella", "cheddar", "ricotta",
    "whipping cream", "cream cheese", "evaporated milk", "condensed milk", "egg whites",
    "egg yolks", "half-and-half", "margarine",
}
GLUTEN = {
    "flour", "bread", "pasta", "spaghetti", "noodles", "macaroni", "lasagna", "couscous",
    "barley", "rye", "crackers", "biscuits", "bread crumbs", "breadcrumbs", "tortillas",
    "flour tortillas", "pie crust", "cake mix", "bisquick", "croutons", "penne", "rotini",
    "fettuccine", "linguine", "egg noodles", "wheat", "graham crackers", "beer", "shells",
    "orzo", "ziti", "rigatoni", "tortellini", "ravioli", "gnocchi", "pizza", "pizza dough",
    "fettucine", "fettucini", "linguini", "spagetti", "vermicelli", "manicotti", "cannelloni",
    "crescent rolls", "crescent", "biscuit dough", "puff pastry", "phyllo", "wonton wrappers",
}
GLUTEN_SAFE = {"almond flour", "coconut flour", "rice flour", "corn tortillas", "cornmeal",
               "gluten-free flour", "cornstarch", "rice noodles", "gluten-free", "gluten free"}
HIGH_CARB = {
    "sugar", "brown sugar", "flour", "pasta", "spaghetti", "noodles", "rice", "bread", "potato",
    "potatoes", "tortillas", "macaroni", "corn", "oats", "oatmeal", "honey", "syrup",
    "maple syrup", "corn syrup", "crackers", "cereal", "biscuits", "cake mix", "molasses",
    "lasagna", "couscous", "quinoa", "chips", "pie crust", "dough", "powdered sugar",
    "sweet potatoes", "bread crumbs", "breadcrumbs", "marshmallows", "chocolate chips",
    "dates", "raisins", "penne", "fettuccine", "linguine", "egg noodles", "bisquick",
    "graham crackers", "jam", "jelly", "condensed milk", "beans", "lentils", "shells", "orzo",
    "ziti", "rigatoni", "tortellini", "ravioli", "gnocchi", "pizza", "pizza dough", "pastry",
    "fettucine", "fettucini", "linguini", "spagetti", "vermicelli", "manicotti", "cannelloni",
    "crescent rolls", "crescent", "biscuit dough", "puff pastry", "phyllo", "wonton wrappers",
}
# Count double: a dish built on these is clearly carb-heavy
STRONG_CARBS = {"pasta", "spaghetti", "noodles", "rice", "bread", "potatoes", "potato", "flour",
                "tortillas", "macaroni", "penne", "fettuccine", "linguine", "egg noodles",
                "couscous", "lasagna", "dough", "pie crust", "cake mix", "bisquick", "shells",
                "orzo", "ziti", "rigatoni", "tortellini", "ravioli", "gnocchi", "pizza",
                "fettucine", "fettucini", "linguini", "spagetti", "vermicelli", "manicotti",
                "cannelloni", "crescent rolls", "crescent", "puff pastry"}
# Dishes that are carb-based by definition; matched on the title and ingredient lines because the
# dough/bread/tortilla is often missing from the ingredient list (e.g. "Empanadas", "Cuban Sandwich")
CARB_DISHES = {"empanada", "empanadas", "sandwich", "sandwiches", "sub", "subs", "hoagie", "hoagies",
               "burrito", "burritos", "quesadilla", "quesadillas", "calzone", "calzones", "pot pie", "pie",
               "dumplings", "risotto", "paella", "arroz", "tamales", "enchiladas", "cubanos", "buns",
               "rolls", "pancakes", "waffles", "toast", "stromboli", "pierogi", "samosa", "samosas",
               "pizzas", "pita", "pitas", "zita", "flatbread", "naan"}
HIGH_CARB |= CARB_DISHES
STRONG_CARBS |= CARB_DISHES
GLUTEN |= CARB_DISHES - {"risotto", "paella", "arroz", "tamales", "enchiladas"}

# Phrases that contain a carb keyword but are not carb sources
LOW_CARB_SWAPS = {"spaghetti sauce", "pasta sauce", "pizza sauce", "rice vinegar", "rice wine",
                  "corn starch", "cornstarch", "spaghetti squash", "lasagna sauce",
                  "green beans", "cauliflower rice", "zucchini noodles", "sugar substitute", "splenda",
                  "stevia", "sugar-free", "almond flour", "coconut flour", "erythritol"}

CUISINE_KEYWORDS: dict[str, set[str]] = {
    "italian": {"lasagna", "spaghetti", "parmesan", "mozzarella", "ricotta", "pesto", "risotto",
                "marinara", "cacciatore", "piccata", "alfredo", "bruschetta", "basil",
                "prosciutto", "gnocchi", "tiramisu", "minestrone", "carbonara", "italian", "ziti",
                "penne", "focaccia", "polenta", "provolone", "parmigiana", "parmesan cheese",
                "italian seasoning", "fettuccine", "linguine", "manicotti", "calzone", "pizza",
                "scampi", "osso buco", "biscotti", "panna cotta", "frittata", "oregano"},
    "mexican": {"taco", "tacos", "tortilla", "tortillas", "salsa", "enchilada", "enchiladas",
                "burrito", "quesadilla", "jalapeno", "jalapenos", "chipotle", "cilantro",
                "guacamole", "fajita", "fajitas", "mexican", "tamale", "tamales", "refried beans",
                "queso", "pico de gallo", "chile", "green chiles", "taco seasoning", "cumin",
                "tex-mex", "nachos", "chimichanga", "pozole", "mole", "carnitas", "elote"},
    "chinese": {"soy sauce", "stir fry", "stir-fry", "chow mein", "lo mein", "wonton", "hoisin",
                "sesame oil", "chinese", "kung pao", "sweet and sour", "oyster sauce", "egg roll",
                "fried rice", "five-spice", "szechuan", "bok choy", "water chestnuts", "dim sum",
                "general tso", "moo shu", "chop suey"},
    "japanese": {"teriyaki", "miso", "sushi", "wasabi", "mirin", "sake", "japanese", "tempura",
                 "udon", "ramen", "nori", "dashi", "katsu", "yakitori", "edamame", "panko"},
    "indian": {"curry", "garam masala", "turmeric", "tikka", "masala", "dal", "naan",
               "cardamom", "indian", "tandoori", "chutney", "paneer", "biryani", "samosa",
               "korma", "vindaloo", "ghee", "curry powder", "lentils"},
    "thai": {"thai", "fish sauce", "lemongrass", "coconut milk", "pad thai", "peanut sauce",
             "red curry paste", "green curry paste", "satay", "lime leaves", "sriracha"},
    "french": {"french", "quiche", "souffle", "crepe", "crepes", "ratatouille", "bourguignon",
               "gratin", "dijon", "provencal", "bechamel", "brie", "croissant", "coq au vin",
               "bouillabaisse", "nicoise", "cassoulet", "herbes de provence", "tarragon"},
    "greek": {"greek", "feta", "tzatziki", "gyro", "gyros", "spanakopita", "kalamata",
              "moussaka", "phyllo", "souvlaki", "baklava", "orzo"},
    "middle eastern": {"hummus", "tahini", "falafel", "za'atar", "pita", "shawarma", "harissa",
                       "tabbouleh", "kebab", "kabob", "baba ghanoush", "sumac", "couscous"},
    "spanish": {"paella", "chorizo", "gazpacho", "saffron", "spanish", "sangria", "tapas",
                "manchego", "romesco"},
    "korean": {"kimchi", "gochujang", "bulgogi", "korean", "bibimbap", "gochugaru"},
    "latin american": {"ceviche", "aji", "peruvian", "empanada", "empanadas", "chimichurri",
                       "arepa", "arepas", "plantain", "plantains", "cuban", "brazilian",
                       "argentinian", "yuca", "dulce de leche"},
    "cajun": {"cajun", "gumbo", "jambalaya", "creole", "etouffee", "andouille", "okra",
              "cajun seasoning", "po boy"},
}

MEAL_KEYWORDS: dict[str, set[str]] = {
    "dessert": {"cake", "cookie", "cookies", "pie", "brownie", "brownies", "fudge", "candy",
                "pudding", "cheesecake", "cobbler", "tart", "frosting", "icing", "ice cream",
                "sorbet", "bars", "crisp", "truffles", "dessert", "cupcakes", "torte",
                "meringue", "custard", "brittle", "toffee", "macaroons", "squares", "tiramisu",
                "candies", "treats", "bonbons", "clusters", "chews", "truffle", "caramels", "cookie bars",
                "pralines", "divinity", "turtles", "haystacks"},
    "breakfast": {"pancake", "pancakes", "waffle", "waffles", "omelet", "omelette", "muffin",
                  "muffins", "granola", "breakfast", "french toast", "scrambled", "oatmeal",
                  "quiche", "hash browns", "crepes", "scones", "coffee cake", "oats"},
    "salad": {"salad", "slaw", "coleslaw"},
    "soup": {"soup", "stew", "chowder", "bisque", "gumbo", "gazpacho", "minestrone"},
    "drink": {"punch", "lemonade", "smoothie", "cocktail", "tea", "coffee", "shake", "sangria",
              "margarita", "eggnog", "cider", "milkshake", "daiquiri"},
    "appetizer": {"dip", "spread", "appetizer", "appetizers", "cheese ball", "bites", "nachos",
                  "salsa", "deviled eggs", "crostini", "bruschetta", "wings", "pinwheels"},
    "condiment": {"sauce", "dressing", "marinade", "gravy", "seasoning", "rub", "relish",
                  "jam", "jelly", "pickles", "butter", "syrup", "glaze", "vinaigrette",
                  "chutney", "pesto", "aioli", "compote", "preserves"},
    "bread": {"bread", "rolls", "biscuits", "buns", "loaf", "cornbread", "focaccia"},
}

# ---------------------------------------------------------------------------
# Time estimation
# ---------------------------------------------------------------------------

_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
              "seven": 7, "eight": 8, "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20,
              "thirty": 30, "forty": 40, "forty-five": 45, "sixty": 60, "half": 0.5}
_NUM = r"(\d+\s+\d+/\d+|\d+/\d+|\d+(?:\.\d+)?|" + "|".join(sorted(_NUM_WORDS, key=len, reverse=True)) + r")"
_DURATION = re.compile(
    _NUM + r"(?:\s*(?:to|-|or)\s*" + _NUM + r")?\s*(hours?|hrs?\.?|minutes?|mins?\.?)\b",
    re.IGNORECASE,
)
_OVERNIGHT = re.compile(r"\bovernight\b", re.IGNORECASE)


def _to_number(token: str) -> float:
    token = token.strip().lower()
    if token in _NUM_WORDS:
        return float(_NUM_WORDS[token])
    try:
        return float(sum(Fraction(part) for part in token.split()))
    except (ValueError, ZeroDivisionError):
        return 0.0


def estimate_minutes(steps: list[str], n_ingredients: int) -> int:
    """Total time = explicit durations in the directions + a prep allowance.

    Ranges ("20 to 25 minutes") use the upper bound. "Overnight" counts as 8 hours.
    Prep allowance: 5 min base + ~1 min per ingredient + ~1.5 min per step.
    """
    explicit = 0.0
    for step in steps:
        for m in _DURATION.finditer(step):
            low, high, unit = m.group(1), m.group(2), m.group(3).lower()
            value = _to_number(high or low)
            explicit += value * 60 if unit.startswith("h") else value
        if _OVERNIGHT.search(step):
            explicit += 8 * 60
    prep = 5 + n_ingredients * 1.0 + len(steps) * 1.5
    total = int(round(prep + explicit))
    return max(5, min(total, MAX_MINUTES))


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------

def parse_list(value: Any) -> list[str]:
    """Parse a list stored as text (JSON or Python literal). Returns [] when malformed."""
    if isinstance(value, list):
        return [str(v) for v in value]
    if hasattr(value, "tolist"):  # numpy array from parquet
        return [str(v) for v in value.tolist()]
    if not isinstance(value, str) or not value.strip().startswith("["):
        return []
    for loader in (json.loads, ast.literal_eval):
        try:
            parsed = loader(value)
            if isinstance(parsed, list):
                return [str(v) for v in parsed]
        except (ValueError, SyntaxError, TypeError):
            continue
    return []


def clean_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    text = html.unescape(value).replace("\u00a0", " ")
    return _WS.sub(" ", text).strip()


def normalize_title(value: Any) -> str:
    text = clean_text(value).replace('"', "").strip(" .,-{}[]'")
    if not text:
        return ""
    title = " ".join(w.capitalize() if w.islower() or w.isupper() else w for w in text.split(" "))
    return re.sub(r"'S\b", "'s", title)  # "Jewell Ball'S" -> "Jewell Ball's"


def is_valid_title(title: str) -> bool:
    if not (3 <= len(title) <= 80):
        return False
    if len(_NON_ASCII.findall(title)) / len(title) > 0.1:
        return False
    return bool(re.search(r"[a-zA-Z]{3,}", title))


def clean_step(step: Any) -> str:
    text = clean_text(step)
    if len(text) < 3:
        return ""
    return text[0].upper() + text[1:]


def dedupe_key(title: str, names: list[str]) -> str:
    base = re.sub(r"[^a-z0-9]", "", title.lower()) + "|" + ",".join(sorted(names)[:6])
    return hashlib.md5(base.encode()).hexdigest()


def ngrams(items: Iterable[str], n_max: int = 3) -> set[str]:
    """All 1..n_max word n-grams of the items. Set intersection with the keyword
    vocabularies is far faster than substring scans over 2.2M rows."""
    grams: set[str] = set()
    for item in items:
        words = re.findall(r"[a-z0-9'\-]+", item.lower())
        for n in range(1, n_max + 1):
            for i in range(len(words) - n + 1):
                grams.add(" ".join(words[i : i + n]))
    return grams


def _hits(items: Iterable[str], vocabulary: set[str], safe: set[str] | None = None) -> set[str]:
    """Keywords present in the items, ignoring items that match a 'safe' phrase
    (e.g. 'almond flour' must not count as gluten)."""
    items = list(items)
    if safe:
        items = [i for i in items if not (ngrams([i]) & safe)]
    return ngrams(items) & vocabulary


def derive_cuisine(title: str, names: list[str]) -> str | None:
    title_grams = ngrams([title])
    name_grams = ngrams(names)
    scores: Counter = Counter()
    for cuisine, words in CUISINE_KEYWORDS.items():
        score = 3 * len(title_grams & words) + len(name_grams & words)
        if score:
            scores[cuisine] = score
    if not scores:
        return None
    cuisine, score = scores.most_common(1)[0]
    return cuisine if score >= 3 else None


def derive_meal_types(title: str, names: list[str]) -> list[str]:
    title_grams = ngrams([title])
    types = {meal for meal, words in MEAL_KEYWORDS.items() if title_grams & words}
    if title.lower().rstrip().endswith("chili"):  # "Texas Chili" is a soup, "Chili Chicken Wings" is not
        types.add("soup")
    if not types & {"dessert", "drink", "condiment", "breakfast", "appetizer", "bread"}:
        if not types or _hits(names, MEAT_FISH | {"tofu", "beans", "lentils", "chickpeas", "eggs"}):
            types.add("main")  # most uncategorised RecipeNLG dishes are entrees
    return sorted(types)


def derive_carb_level(names: list[str], meal_types: list[str]) -> str:
    if "dessert" in meal_types:
        return "high"
    carbs = _hits(names, HIGH_CARB, safe=LOW_CARB_SWAPS)
    if not carbs:
        return "low"
    weight = sum(2 if c in STRONG_CARBS else 1 for c in carbs)
    return "medium" if weight == 1 else "high"


def derive_diet_tags(names: list[str], carb_level: str) -> list[str]:
    tags = set()
    veg_safe = {"vegetable broth", "vegetable stock", "veggie broth", "mushroom broth",
                "vegetarian", "vegan", "meatless", "beyond meat", "veggie burger", "chicken of the woods"}
    if not _hits(names, MEAT_FISH, safe=veg_safe):
        tags.add("vegetarian")
        if not _hits(names, ANIMAL_PRODUCTS, safe={"peanut butter", "almond milk", "coconut milk",
                                                     "soy milk", "cocoa butter", "almond butter"}):
            tags.add("vegan")
    if not _hits(names, GLUTEN, safe=GLUTEN_SAFE):
        tags.add("gluten-free")
    if not _hits(names, DAIRY, safe={"peanut butter", "almond milk", "coconut milk", "soy milk",
                                     "almond butter", "cocoa butter", "coconut cream"}):
        tags.add("dairy-free")
    if carb_level == "low":
        tags.add("low-carb")
    return sorted(tags)


# ---------------------------------------------------------------------------
# Row-level pipeline
# ---------------------------------------------------------------------------

def clean_row(row: dict, row_id: int) -> tuple[Recipe | None, str | None]:
    """Return (recipe, None) or (None, reason_dropped)."""
    title = normalize_title(row.get("title"))
    if not is_valid_title(title):
        return None, "invalid_title"

    steps = [s for s in (clean_step(x) for x in parse_list(row.get("directions"))) if s]
    if not (MIN_STEPS <= len(steps) <= MAX_STEPS):
        return None, "step_count_out_of_range"

    ingredients = [i for i in (clean_text(x) for x in parse_list(row.get("ingredients"))) if i]
    names = list(dict.fromkeys(n for n in (clean_text(x).lower() for x in parse_list(row.get("NER"))) if n))
    if not (MIN_INGREDIENTS <= len(ingredients) <= MAX_INGREDIENTS) or len(names) < MIN_INGREDIENTS:
        return None, "ingredient_count_out_of_range"

    # RecipeNLG's NER column often misses key ingredients (e.g. the pasta in a pasta dish, the
    # steak in meatballs), so detection runs on NER + the raw ingredient lines + the title.
    evidence = names + [i.lower() for i in ingredients] + [title.lower()]
    meal_types = derive_meal_types(title, names)
    carb_level = derive_carb_level(evidence, meal_types)
    recipe = Recipe(
        id=row_id,
        name=title,
        ingredients=ingredients,
        ingredient_names=names,
        steps=steps,
        minutes=estimate_minutes(steps, len(ingredients)),
        cuisine=derive_cuisine(title, names),
        meal_types=meal_types,
        diet_tags=derive_diet_tags(evidence, carb_level),
        carb_level=carb_level,
        source=clean_text(row.get("source")),
        link=clean_text(row.get("link")),
    )
    return recipe, None


GENERIC_TITLE_WORDS = {"dish", "dinner", "supper", "lunch", "delight", "special", "supreme", "recipe",
                       "casserole", "meal", "easy", "quick", "favorite", "best", "my", "mom's", "the", "a",
                       "style", "food", "surprise", "deluxe", "combo", "plate"}


def is_generic_title(title: str) -> bool:
    """'Mexican Dish', 'Italian Delight': no dish named, so it makes a vague recommendation."""
    words = re.findall(r"[a-z']+", title.lower())
    cuisine_words = {w for c in CUISINE_KEYWORDS for w in c.split()}
    return 0 < len(words) <= 4 and all(w in GENERIC_TITLE_WORDS | cuisine_words for w in words)


def quality_score(recipe: Recipe) -> float:
    """Prefer recipes that make good answers: categorised, complete, specific, not tiny, not huge."""
    score = -2.0 if is_generic_title(recipe.name) else 0.0
    score += 2.0 if recipe.cuisine else 0.0
    score += 1.5 if recipe.meal_types and "condiment" not in recipe.meal_types else 0.0
    score += 1.0 if 4 <= len(recipe.steps) <= 12 else 0.0
    score += 1.0 if 5 <= len(recipe.ingredients) <= 18 else 0.0
    score += 0.5 if recipe.source == "Gathered" else 0.0
    score += 0.5 if sum(len(s) for s in recipe.steps) >= 250 else 0.0
    return score


class _Reservoir:
    """Fixed-size uniform sample (Algorithm R) so memory stays bounded on 2.2M rows."""

    def __init__(self, capacity: int, rng: random.Random):
        self.capacity, self.rng, self.items, self.seen = capacity, rng, [], 0

    def add(self, item: Recipe) -> None:
        self.seen += 1
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            j = self.rng.randrange(self.seen)
            if j < self.capacity:
                self.items[j] = item


def clean_rows(rows: Iterable[dict], max_recipes: int, seed: int = 42) -> tuple[list[Recipe], dict]:
    """Stream rows, clean + dedupe, keep a bounded per-cuisine sample, then pick a diverse subset."""
    rng = random.Random(seed)
    drops: Counter = Counter()
    seen_keys: set[str] = set()
    pool_cap = max(500, max_recipes // 2)
    buckets: dict[str, _Reservoir] = defaultdict(lambda: _Reservoir(pool_cap, rng))
    total = valid = 0

    for idx, row in enumerate(rows):
        total += 1
        row_id = _row_id(row, idx)
        recipe, reason = clean_row(row, row_id)
        if recipe is None:
            drops[reason] += 1
            continue
        key = dedupe_key(recipe.name, recipe.ingredient_names)
        if key in seen_keys:
            drops["duplicate"] += 1
            continue
        seen_keys.add(key)
        valid += 1
        buckets[recipe.cuisine or "unknown"].add(recipe)

    pool = {cuisine: b.items for cuisine, b in buckets.items()}
    selected = select_subset(pool, max_recipes)
    report = {
        "rows_read": total,
        "rows_valid_unique": valid,
        "rows_selected": len(selected),
        "dropped": dict(drops.most_common()),
        "valid_by_cuisine": {c: b.seen for c, b in sorted(buckets.items(), key=lambda kv: -kv[1].seen)},
        "selected_cuisines": dict(Counter(r.cuisine or "unknown" for r in selected).most_common()),
        "selected_meal_types": dict(Counter(m for r in selected for m in r.meal_types).most_common()),
        "selected_diet_tags": dict(Counter(d for r in selected for d in r.diet_tags).most_common()),
        "selected_carb_levels": dict(Counter(r.carb_level for r in selected).most_common()),
    }
    return selected, report


def select_subset(pool: dict[str, list[Recipe]], max_recipes: int) -> list[Recipe]:
    """Round-robin across cuisines, best quality first, so minority cuisines survive the cut.

    'unknown' (no detected cuisine) is capped at 40% so the index stays useful for cuisine queries.
    """
    ranked = {c: sorted(items, key=quality_score, reverse=True) for c, items in pool.items()}
    unknown_cap = int(max_recipes * 0.4)
    selected: list[Recipe] = []
    taken = Counter()
    while len(selected) < max_recipes:
        progressed = False
        for cuisine, items in ranked.items():
            if taken[cuisine] >= len(items):
                continue
            if cuisine == "unknown" and taken[cuisine] >= unknown_cap:
                continue
            selected.append(items[taken[cuisine]])
            taken[cuisine] += 1
            progressed = True
            if len(selected) >= max_recipes:
                break
        if not progressed:
            break
    return selected


def _row_id(row: dict, fallback: int) -> int:
    for key in ("Unnamed: 0", "", "id", "index"):
        value = row.get(key)
        if value is not None and str(value).strip().isdigit():
            return int(value)
    return fallback
