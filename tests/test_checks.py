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


def test_hidden_carbs_in_steps_are_dropped():
    from tastyai.agents.orchestrator import drop_hidden_carbs
    stew = {"id": 1, "steps": ["Boil.", "Add 8 oz dry spaghetti, broken."]}
    salad = {"id": 2, "steps": ["Toss the greens with oil."]}
    kept, notes = drop_hidden_carbs([stew, salad])
    assert [r["id"] for r in kept] == [2] and not notes
    kept, notes = drop_hidden_carbs([stew])  # nothing left: keep it, but say so
    assert [r["id"] for r in kept] == [1] and notes


def test_empty_long_wait_label_adds_no_parentheses():
    from tastyai.tools.formatting import CandidatePresentation, render_candidates
    pres = CandidatePresentation(intro="x", items=[], question="?", carbs_label="c",
                                 protein_label="p", long_wait_label="")
    out = render_candidates(pres, [{"id": 1, "name": "Roast", "minutes": 445}])
    assert "~445 min" in out and "()" not in out
