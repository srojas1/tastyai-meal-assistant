from evals.checks import TurnContext, run_checks


def _c(id, minutes, carb="low", cuisine="italian", diets=("low-carb",)):
    return {"id": id, "name": f"r{id}", "minutes": minutes, "carb_level": carb, "cuisine": cuisine,
            "diet_tags": list(diets), "meal_types": ["main"]}


def test_refinement_checks():
    prev = {"candidates": [_c(1, 80), _c(2, 70)]}
    state = {"candidates": [_c(3, 28)], "constraints": {"max_minutes": 30},
             "analysis": {"intent": "refine"}, "language": "es"}
    ctx = TurnContext(state=state, prev_state=prev, reply="Aquí tienes una opción más rápida.", latency_s=3.0)
    results = run_checks(ctx, {
        "intent_in": ["refine"], "faster_than_previous": True, "no_repeat": True,
        "constraint_set": ["max_minutes"], "candidates_match": {"cuisine": "italian", "max_carb_level": "low"},
        "language": "es", "latency_max_s": 10,
    })
    assert all(r["passed"] for r in results), results


def test_candidates_match_reports_violations():
    state = {"candidates": [_c(1, 50, carb="high")], "analysis": {"intent": "new_search"}}
    ctx = TurnContext(state=state, prev_state=None, reply="", latency_s=1)
    [result] = run_checks(ctx, {"candidates_match": {"max_carb_level": "low", "max_minutes": 30}})
    assert not result["passed"] and "carb_level=high" in result["detail"] and "minutes=50" in result["detail"]
