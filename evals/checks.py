"""Deterministic (code-based) checks. Each returns (passed, detail).

They assert on the orchestrator's structured state, not on free text, so they are stable
across model versions and cheap to run on every commit.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CARB_RANK = {"low": 0, "medium": 1, "high": 2}


@dataclass
class TurnContext:
    state: dict
    prev_state: dict | None
    reply: str
    latency_s: float
    full_recipes: dict[int, dict] = field(default_factory=dict)  # id -> full recipe
    image_expected: bool = True


def _candidates(state: dict | None) -> list[dict]:
    return (state or {}).get("candidates") or []


def detect_language(text: str) -> str:
    from langdetect import DetectorFactory, detect

    DetectorFactory.seed = 0
    clean = re.sub(r"[#*>|\-\d]+", " ", text)
    return detect(clean[:1500])


def check_language(ctx: TurnContext, expected: str):
    got = ctx.state.get("language")
    return got == expected, f"session language={got}"


def check_reply_language(ctx: TurnContext, expected: str):
    got = detect_language(ctx.reply)
    return got == expected, f"detected reply language={got}"


def check_intent_in(ctx: TurnContext, expected: list[str]):
    got = ctx.state["analysis"]["intent"]
    return got in expected, f"intent={got}"


def check_min_candidates(ctx: TurnContext, expected: int):
    n = len(_candidates(ctx.state))
    return n >= expected, f"{n} candidates"


def _matches(c: dict, spec: dict) -> list[str]:
    errors = []
    if "cuisine" in spec and c.get("cuisine") != spec["cuisine"]:
        errors.append(f"{c['name']}: cuisine={c.get('cuisine')}")
    if "max_carb_level" in spec and CARB_RANK[c["carb_level"]] > CARB_RANK[spec["max_carb_level"]]:
        errors.append(f"{c['name']}: carb_level={c['carb_level']}")
    if "max_minutes" in spec and c["minutes"] > spec["max_minutes"]:
        errors.append(f"{c['name']}: minutes={c['minutes']}")
    if "meal_type" in spec and spec["meal_type"] not in c.get("meal_types", []):
        errors.append(f"{c['name']}: meal_types={c.get('meal_types')}")
    missing = set(spec.get("diet_tags", [])) - set(c.get("diet_tags", []))
    if missing:
        errors.append(f"{c['name']}: missing diet tags {sorted(missing)}")
    return errors


def check_candidates_match(ctx: TurnContext, spec: dict):
    errors = [e for c in _candidates(ctx.state) for e in _matches(c, spec)]
    return not errors and bool(_candidates(ctx.state)), "; ".join(errors) or "all candidates satisfy constraints"


def check_constraint_set(ctx: TurnContext, keys: list[str]):
    constraints = ctx.state.get("constraints") or {}
    missing = [k for k in keys if constraints.get(k) in (None, [], "")]
    return not missing, f"constraints={constraints}"


def check_faster_than_previous(ctx: TurnContext, _: Any):
    prev = _candidates(ctx.prev_state)
    new = _candidates(ctx.state)
    if not prev or not new:
        return False, "missing candidates"
    ref = prev[0]["minutes"]
    slow = [c["name"] for c in new if c["minutes"] >= ref]
    return not slow, f"reference={ref} min; new={[c['minutes'] for c in new]}"


def check_fewer_carbs_than_previous(ctx: TurnContext, _: Any):
    """Uses estimated grams when available (what the user sees), falling back to the carb label."""
    prev = _candidates(ctx.prev_state)
    new = _candidates(ctx.state)
    if not prev or not new:
        return False, "missing candidates"
    grams = lambda cs: [(c.get("nutrition") or {}).get("carbs_g") for c in cs]  # noqa: E731
    pg, ng = grams(prev), grams(new)
    if None not in pg and None not in ng:
        ok = max(ng) < max(pg) and sum(ng) / len(ng) < sum(pg) / len(pg)
        return ok, f"carbs_g prev={pg} new={ng}"
    prev_max = max(CARB_RANK[c["carb_level"]] for c in prev)
    new_max = max(CARB_RANK[c["carb_level"]] for c in new)
    return new_max < prev_max or new_max == 0, f"prev max carb rank={prev_max}, new max={new_max}"


def check_no_repeat(ctx: TurnContext, _: Any):
    prev_ids = {c["id"] for c in _candidates(ctx.prev_state)}
    repeated = [c["name"] for c in _candidates(ctx.state) if c["id"] in prev_ids]
    return not repeated, f"repeated={repeated}"


def check_candidates_unchanged(ctx: TurnContext, _: Any):
    same = [c["id"] for c in _candidates(ctx.state)] == [c["id"] for c in _candidates(ctx.prev_state)]
    return same, "comparison answered from existing candidates" if same else "unexpected re-search"


def check_has_recipe(ctx: TurnContext, _: Any):
    sel = ctx.state.get("selected_recipe") or {}
    md = sel.get("markdown", "")
    ok = md.startswith("## ") and md.count("### ") >= 2 and md in ctx.reply
    return ok, f"recipe markdown {'present' if ok else 'missing/incomplete'}"


def check_image_generated(ctx: TurnContext, _: Any):
    if not ctx.image_expected:
        return True, "skipped (image generation disabled)"
    path = ctx.state.get("image_path")
    return bool(path) and Path(path).exists(), f"image={path}"


def check_profile_excludes(ctx: TurnContext, items: list[str]):
    profile = ctx.state.get("profile") or {}
    have = profile.get("exclude_ingredients", [])
    missing = [i for i in items if not any(i in h for h in have)]
    return not missing, f"profile.exclude_ingredients={have}"


def check_candidates_exclude_ingredient(ctx: TurnContext, words: list[str]):
    offenders = []
    for c in _candidates(ctx.state):
        recipe = ctx.full_recipes.get(c["id"]) or {}
        text = " ".join(recipe.get("ingredient_names", []) + recipe.get("ingredients", [])).lower()
        offenders += [f"{c['name']} contains {w}" for w in words if w in text]
    return not offenders, "; ".join(offenders) or "no excluded ingredients"


def check_latency_max_s(ctx: TurnContext, limit: float):
    return ctx.latency_s <= limit, f"latency={ctx.latency_s:.1f}s"


CHECKS: dict[str, Callable[[TurnContext, Any], tuple[bool, str]]] = {
    "language": check_language,
    "reply_language": check_reply_language,
    "intent_in": check_intent_in,
    "min_candidates": check_min_candidates,
    "candidates_match": check_candidates_match,
    "constraint_set": check_constraint_set,
    "faster_than_previous": check_faster_than_previous,
    "fewer_carbs_than_previous": check_fewer_carbs_than_previous,
    "no_repeat": check_no_repeat,
    "candidates_unchanged": check_candidates_unchanged,
    "has_recipe": check_has_recipe,
    "image_generated": check_image_generated,
    "profile_excludes": check_profile_excludes,
    "candidates_exclude_ingredient": check_candidates_exclude_ingredient,
    "latency_max_s": check_latency_max_s,
}


def run_checks(ctx: TurnContext, spec: dict) -> list[dict]:
    results = []
    for name, expected in spec.items():
        passed, detail = CHECKS[name](ctx, expected)
        results.append({"check": name, "passed": bool(passed), "detail": detail})
    return results
