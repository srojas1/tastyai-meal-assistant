"""Orchestrator: the coordinating agent that owns the conversation.

Graph (one invocation = one user turn):

    START -> load_context -> understand --+--> search ---------> respond -> save_memory -> END
                                          +--> present_recipe -> respond
                                          +--------------------> respond

- understand      LLM, structured output: language, intent, constraint delta, selection.
- search          delegates to the Recipe Search Agent (agentic, tool-using loop over MCP),
                  then enriches the candidates with estimated nutrition (batched + cached).
- present_recipe  deterministic pipeline: MCP get_recipe -> translate (LLM) -> render (code)
                  -> image (tool), translation and image run concurrently.
- respond         LLM writes the reply in the session language from structured state.
- save_memory     updates the long-term profile from fields already extracted (no LLM).

Short-term memory: the whole OrchestratorState (messages + constraints + candidates) is
checkpointed per thread_id, so every turn resumes exactly where the last one ended. Prompts
see only the structured state plus the last few messages, which keeps tokens flat as the
conversation grows.
"""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, StateGraph

from tastyai.agents.enrichment import NutritionCache, estimate_nutrition
from tastyai.agents.mcp_client import RecipesGateway
from tastyai.agents.search_agent import build_search_agent, format_brief, run_search_agent
from tastyai.agents.state import Constraints, DurablePreferences, OrchestratorState, TurnAnalysis
from tastyai.config import get_settings
from tastyai.data.clean import CUISINE_KEYWORDS
from tastyai.llm import orchestrator_llm, responder_llm
from tastyai.memory.profiles import ProfileStore, UserProfile, add_liked, merge_preferences
from tastyai.observability import flush, get_callback_handler, run_config
from tastyai.tools.formatting import (
    CandidatePresentation,
    LocalizedRecipe,
    english_recipe,
    render_candidates,
    render_recipe_markdown,
)
from tastyai.tools.image import ImageResult, generate_dish_image

HISTORY_WINDOW = 8

UNDERSTAND_PROMPT = """You are the coordinator of TastyAI, a conversational meal recommendation assistant.
Analyse the user's LATEST message in the context of the conversation.

Current constraints: {constraints}
Current candidates: {candidates}
User profile (long-term memory): {profile}

Rules:
- Fill ONLY the constraint fields the user explicitly expressed in the latest message. Leave every \
other field null/empty. Never add a time limit, diet or ingredient the user did not mention.
- Constraint values must be in English and use the catalogue vocabulary: cuisine must be one of \
{cuisines} (map nationalities to the closest one, e.g. peruvian -> 'latin american', and keep the \
nationality in dish_description, e.g. 'peruvian dinner'), meal_type ('main' for lunch or dinner), max_carb_level ('low'|'medium'|'high'), \
diet_tags (vegetarian, vegan, gluten-free, dairy-free, low-carb).
- dish_description: a short English phrase with the dish idea (e.g. 'italian dinner'). Wishes the \
filters cannot express (fatty, spicy, comforting, light...) go ONLY here (e.g. 'rich hearty peruvian \
dinner'); never map them onto an unrelated filter such as carb level.
- "low carb" => max_carb_level='low'. Only if the user asks for something quick/fast/short on time: \
max_minutes = their number, or 30 if they give none and there are no candidates yet, \
and copy their exact words into time_evidence.
- Turn relative requests into absolute values using the candidates' data, e.g. "something faster than \
the Cacciatore" (75 min) => max_minutes around 40; "fewer carbs" => max_carbs_g = about 75% of the \
LOWEST carbs_g among the current candidates (and max_carb_level='low'); "lighter"/"fewer calories" \
=> max_calories = about 80% of the lowest candidate calories.
- If the user picks a candidate (by name, position like "the second one", or description) => \
intent='select' and set selected_recipe_id. Asking about a candidate without choosing => 'question'.
- durable_preferences: only permanent facts about the user ("I'm vegetarian", "I'm allergic to \
peanuts"), never one-off wishes like "tonight I want pasta".
"""

RESPOND_PROMPT = """You are TastyAI, a warm and concise meal recommendation assistant.
ALWAYS reply in the language with ISO 639-1 code '{language}', whatever language the data is in.

Turn intent: {intent}
Active constraints: {constraints}
Candidates (only recipes you may recommend; numbers are estimates): {candidates}
Search notes: {notes}
Relaxed constraints: {relaxed}
Chosen recipe: {selected}

Guidelines:
- Recommend ONLY the candidates above, translating their names naturally. Never invent recipes, \
dishes or numbers, even well-known ones; if no candidate fits, say so and offer to search again.
- A time above 180 minutes includes marinating/resting: say so when you mention it.
- When presenting candidates: a numbered list, one line each with the key facts that matter for the \
request (time, carbs, calories, protein), then ask which one they like.
- When comparing: compare using the numbers, and say which option wins on the criterion asked.
- If constraints were relaxed, say so briefly and honestly.
- Keep it short; no markdown headings."""

LOCALIZE_PROMPT = """Translate this recipe into the language with ISO 639-1 code '{language}'.
Keep the order and every quantity of ingredients and steps; use natural culinary terms for that locale.
Translate the dish name naturally. Add one short practical tip. Also translate the labels.
The dish takes about {minutes} minutes. The user's message was: "{message}".
If that message mentions time, say in the intro that it takes about {minutes} minutes. Use no other facts.

{recipe}"""


@dataclass
class Deps:
    gateway: RecipesGateway
    profiles: ProfileStore
    nutrition: NutritionCache


def _compact_candidates(candidates: list[dict]) -> str:
    rows = []
    for i, c in enumerate(candidates, 1):
        n = c.get("nutrition") or {}
        rows.append({
            "option": i, "id": c["id"], "name": c["name"], "minutes": c["minutes"],
            "cuisine": c.get("cuisine"), "carb_level": c.get("carb_level"),
            "diet_tags": c.get("diet_tags"),
            "calories": n.get("calories"), "carbs_g": n.get("carbs_g"),
            "protein_g": n.get("protein_g"), "fat_g": n.get("fat_g"),
            "main_ingredients": c.get("main_ingredients", [])[:6],
        })
    return json.dumps(rows, ensure_ascii=False) if rows else "none"


def ground_time_constraint(analysis: TurnAnalysis, user_message: str) -> TurnAnalysis:
    """Guardrail: small models invent time limits ("dinner" -> 30 min). Keep max_minutes only if the
    model quoted words that really appear in the user's message."""
    quote = (analysis.time_evidence or "").strip().lower()
    if analysis.constraints.max_minutes is not None and (not quote or quote not in user_message.lower()):
        analysis.constraints.max_minutes = None
        analysis.reasoning += " [max_minutes dropped: no time request found in the message]"
    return analysis


TREE_NUTS = ["nuts", "almond", "almonds", "walnut", "walnuts", "cashew", "cashews", "pecan", "pecans",
             "hazelnut", "hazelnuts", "pistachio", "pistachios", "macadamia", "brazil nuts", "pine nuts", "praline"]
ALLERGEN_GROUPS = {
    "peanut": ["peanut", "peanuts", "peanut butter", "peanut oil", "groundnut", "satay", *TREE_NUTS],
    "nut": TREE_NUTS,
    "shellfish": ["shellfish", "shrimp", "prawn", "prawns", "crab", "lobster", "crawfish", "crayfish",
                  "scallop", "scallops", "clam", "clams", "mussel", "mussels", "oyster", "oysters", "seafood"],
    "fish": ["fish", "salmon", "tuna", "cod", "tilapia", "anchovy", "anchovies", "sardines", "fish sauce"],
    "egg": ["egg", "eggs", "mayonnaise", "meringue"],
    "dairy": ["milk", "cheese", "butter", "cream", "yogurt", "buttermilk", "ghee", "whey"],
    "soy": ["soy", "soy sauce", "tofu", "edamame", "miso", "tempeh"],
    "sesame": ["sesame", "sesame oil", "tahini"],
}
_ALLERGEN_ALIASES = {"peanuts": "peanut", "nuts": "nut", "tree nuts": "nut", "tree nut": "nut",
                     "eggs": "egg", "milk": "dairy", "lactose": "dairy", "seafood": "shellfish",
                     "shrimp": "shellfish", "soya": "soy"}


def expand_allergens(excluded: list[str]) -> list[str]:
    """Deterministic allergen expansion: the profile stores what the user said ("peanuts"), the
    search enforces the whole family. Conservative by design: a peanut allergy also excludes tree
    nuts (frequent co-allergy and cross-contact), which is safer than a false 'safe' suggestion."""
    out: list[str] = []
    for item in excluded:
        key = item.strip().lower()
        group = ALLERGEN_GROUPS.get(_ALLERGEN_ALIASES.get(key, key))
        out += group if group else [key]
    return sorted(set(out))


def dedupe_by_name(summaries: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique = []
    for s in summaries:
        key = re.sub(r"[^a-z0-9]", "", s["name"].lower())
        if key not in seen:
            seen.add(key)
            unique.append(s)
    return unique


def apply_nutrition_limits(candidates: list[dict], constraints: Constraints, k: int) -> tuple[list[dict], list[str]]:
    """Enforce per-serving limits on the (estimated) nutrition, which the vector DB cannot filter.
    If nothing passes, return the k lowest on the requested metric and say so honestly."""
    limits = [(key, limit) for key, limit in (("carbs_g", constraints.max_carbs_g),
                                               ("calories", constraints.max_calories)) if limit is not None]
    if not limits:
        return candidates[:k], []
    def value(c: dict, key: str) -> float:
        return (c.get("nutrition") or {}).get(key, float("inf"))
    passing = [c for c in candidates if all(value(c, key) <= limit for key, limit in limits)]
    if passing:
        return passing[:k], []
    key = limits[0][0]
    closest = sorted(candidates, key=lambda c: value(c, key))[:k]
    return closest, [f"no option under {limits[0][1]:.0f} {key.replace('_g', ' g')}; showing the lowest found"]


# Starches that a step can add even when the ingredient list does not show them
# (e.g. "add 8 oz of dry spaghetti"). Checked on the steps of low-carb candidates.
STEP_CARBS = re.compile(
    r"\b(pasta|spaghetti|spagetti|noodles?|macaroni|penne|fettuc+ine|fettucini|linguine|linguini|rice|"
    r"bread|buns?|rolls|potato(es)?|tortillas?|couscous|lasagna|orzo|ziti|rigatoni|tortellini|ravioli|"
    r"gnocchi|vermicelli|crackers)\b", re.I)


def drop_hidden_carbs(recipes: list[dict]) -> tuple[list[dict], list[str]]:
    """For low-carb searches: remove recipes whose steps add pasta, rice, bread, etc.
    If that removes everything, keep the originals and say so."""
    kept = [r for r in recipes if not STEP_CARBS.search(" ".join(r.get("steps") or []))]
    if kept or not recipes:
        return kept, []
    return recipes, ["every low-carb match adds a starch in its steps; showing them anyway"]


def _recent(messages: list) -> list:
    return list(messages[-HISTORY_WINDOW:])


def build_graph(deps: Deps, checkpointer=None):
    # run_name makes each step readable in the Langfuse tree
    understand_llm = orchestrator_llm().with_structured_output(TurnAnalysis).with_config(run_name="analyze_turn")
    localize_llm = orchestrator_llm().with_structured_output(LocalizedRecipe).with_config(run_name="localize_recipe")
    responder = responder_llm().with_config(run_name="write_reply")
    presenter = responder_llm().with_structured_output(CandidatePresentation).with_config(
        run_name="present_candidates"
    )

    async def _image_step(inp: dict) -> dict:
        result = await generate_dish_image(inp["recipe_id"], inp["name"], inp["ingredient_names"])
        return {"path": result.path, "status": result.status, "reason": result.reason}

    # Wrapped as a runnable so the image call shows up inside present_recipe in the trace
    image_tool = RunnableLambda(_image_step, name="generate_dish_image")
    search_agent = build_search_agent(deps.gateway.tools_named("search_recipes", "list_filter_values"))

    # ---------------- nodes ----------------

    async def load_context(state: OrchestratorState, config) -> dict:
        updates: dict = {"turn": state.get("turn", 0) + 1}
        if not state.get("profile"):  # first turn of this thread
            user_id = config["configurable"].get("user_id", "anonymous")
            profile = deps.profiles.load(user_id)
            profile.sessions += 1
            deps.profiles.save(profile)
            updates.update(user_id=user_id, profile=profile.model_dump(), shown_ids=[], candidates=[])
        return updates

    async def understand(state: OrchestratorState, config) -> dict:
        profile = UserProfile(**state["profile"])
        system = SystemMessage(UNDERSTAND_PROMPT.format(
            constraints=json.dumps(state.get("constraints") or {}),
            candidates=_compact_candidates(state.get("candidates") or []),
            profile=profile.prompt_summary(),
            cuisines=", ".join(sorted(CUISINE_KEYWORDS)),
        ))
        analysis: TurnAnalysis = await understand_llm.ainvoke([system, *_recent(state["messages"])], config)
        last_user = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
        analysis = ground_time_constraint(analysis, last_user)

        current = Constraints(**(state.get("constraints") or {}))
        if analysis.intent == "new_search":
            constraints = analysis.constraints
        elif analysis.intent == "refine":
            constraints = current.merge(analysis.constraints)
        else:
            constraints = current
        return {
            "analysis": analysis.model_dump(),
            # The session language is fixed by the first message, as the brief requires
            "language": state.get("language") or analysis.language,
            "constraints": constraints.model_dump(),
        }

    def route(state: OrchestratorState) -> str:
        analysis = state["analysis"]
        intent = analysis["intent"]
        candidate_ids = {c["id"] for c in state.get("candidates") or []}
        if intent in ("new_search", "refine"):
            return "search"
        if intent == "select" and analysis.get("selected_recipe_id") in candidate_ids:
            return "present_recipe"
        return "respond"

    async def search(state: OrchestratorState, config) -> dict:
        analysis = state["analysis"]
        constraints = Constraints(**state["constraints"])
        profile = state["profile"]
        # Enforce long-term restrictions as hard constraints
        constraints = constraints.merge(Constraints(
            diet_tags=profile.get("diet_tags", []),
            exclude_ingredients=profile.get("exclude_ingredients", []),
        ))
        # Conservative allergen policy, in code: "peanuts" also blocks peanut products and tree nuts
        constraints.exclude_ingredients = expand_allergens(constraints.exclude_ingredients)
        is_refine = analysis["intent"] == "refine"
        exclude_ids = [c["id"] for c in state.get("candidates") or []] if is_refine else []
        last_user = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")

        k = get_settings().candidates_per_turn
        numeric = constraints.max_carbs_g is not None or constraints.max_calories is not None
        low_carb = "low-carb" in constraints.diet_tags or constraints.max_carbs_g is not None
        # Over-fetch: duplicates, hidden starches and nutrition limits are removed below
        fetch = k * 3 if (numeric or low_carb) else k + 2
        brief = format_brief(constraints, last_user, exclude_ids, profile, mode=analysis["intent"], k=fetch)
        outcome = await run_search_agent(search_agent, brief, config, k=fetch)

        summaries = (await deps.gateway.call("get_recipe_summaries", {"recipe_ids": outcome.recipe_ids}))["results"]
        summaries = dedupe_by_name(summaries)
        if not (numeric or low_carb):
            summaries = summaries[:k]  # only pay nutrition estimation for what will be shown
        recipes = [
            (await deps.gateway.call("get_recipe", {"recipe_id": s["id"]})).get("recipe")
            for s in summaries
        ]
        recipes = [r for r in recipes if r]
        carb_notes: list[str] = []
        if low_carb:
            recipes, carb_notes = drop_hidden_carbs(recipes)
            keep = {r["id"] for r in recipes}
            summaries = [s for s in summaries if s["id"] in keep]
            if not numeric:
                summaries, recipes = summaries[:k], [r for r in recipes if r["id"] in {s["id"] for s in summaries[:k]}]
        nutrition = await estimate_nutrition(recipes, deps.nutrition, config) if recipes else {}
        candidates = []
        for s in summaries:
            n = nutrition.get(s["id"])
            candidates.append({**s, "nutrition": n.model_dump() if n else None})
        candidates, relaxed = apply_nutrition_limits(candidates, constraints, k)

        return {
            "candidates": candidates,
            "shown_ids": list(dict.fromkeys((state.get("shown_ids") or []) + [c["id"] for c in candidates])),
            "search_notes": outcome.notes,
            "relaxed_constraints": outcome.relaxed_constraints + relaxed + carb_notes,
            "selected_recipe": None,
            "image_path": None,
            "image_status": None,
        }

    async def present_recipe(state: OrchestratorState, config) -> dict:
        rid = state["analysis"]["selected_recipe_id"]
        language = state["language"]
        recipe = (await deps.gateway.call("get_recipe", {"recipe_id": rid}))["recipe"]
        nutrition = (await estimate_nutrition([recipe], deps.nutrition, config)).get(rid)
        shown_name = next((c.get("display_name") for c in state.get("candidates") or [] if c["id"] == rid), None)
        last_user = next((m.content for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")

        async def localize() -> LocalizedRecipe:
            if language == "en":
                return english_recipe(recipe)
            payload = {k: recipe[k] for k in ("name", "ingredients", "steps")}
            try:
                return await localize_llm.ainvoke(
                    LOCALIZE_PROMPT.format(language=language, minutes=recipe["minutes"], message=last_user,
                                           recipe=json.dumps(payload, ensure_ascii=False)),
                    config,
                )
            except Exception:  # never lose the recipe over a translation failure
                return english_recipe(recipe)

        localized, image_out = await asyncio.gather(
            localize(),
            image_tool.ainvoke(
                {"recipe_id": rid, "name": recipe["name"], "ingredient_names": recipe["ingredient_names"]}, config
            ),
        )
        image = ImageResult(**image_out)
        if shown_name:  # same name as in the list the user chose from
            localized.title = shown_name
        markdown = render_recipe_markdown(localized, recipe["minutes"], nutrition)
        return {
            "selected_recipe": {"id": rid, "name": recipe["name"], "title": localized.title, "markdown": markdown,
                                "image_notice": localized.labels.image_unavailable, "intro": localized.intro},
            "image_path": image.path,
            "image_status": image.status,
        }

    async def respond(state: OrchestratorState, config) -> dict:
        intent = state["analysis"]["intent"]
        selected = state.get("selected_recipe")
        just_selected = intent == "select" and selected and selected["id"] == state["analysis"].get("selected_recipe_id")
        system = SystemMessage(RESPOND_PROMPT.format(
            language=state["language"],
            intent=intent,
            constraints=json.dumps(state.get("constraints") or {}),
            candidates=_compact_candidates(state.get("candidates") or []),
            notes=state.get("search_notes") or "-",
            relaxed=", ".join(state.get("relaxed_constraints") or []) or "none",
            selected=(selected or {}).get("markdown", "none") if intent == "question" else (selected or {}).get("title", "none"),
        ))
        candidates = state.get("candidates") or []
        if just_selected:
            # Deterministic: intro (written with the translation) + rendered recipe + image.
            # No free-form LLM call here, so the model cannot write its own competing recipe.
            content = f"{selected['intro']}\n\n{selected['markdown']}"
            if state.get("image_path"):
                content += f"\n\n![{selected['title']}]({state['image_path']})"
            elif state.get("image_status") == "failed":
                content += f"\n\n_{selected['image_notice']}_"
            return {"messages": [AIMessage(content)]}
        if intent in ("new_search", "refine") and candidates:
            # Faithfulness by construction: the model only phrases; names/numbers come from data
            pres = await presenter.ainvoke([system, *_recent(state["messages"])], config)
            names = {item.id: item.name for item in pres.items}
            shown = [{**c, "display_name": names.get(c["id"], c["name"])} for c in candidates]
            return {"messages": [AIMessage(render_candidates(pres, candidates))], "candidates": shown}
        reply = await responder.ainvoke([system, *_recent(state["messages"])], config)
        content = reply.content if isinstance(reply.content, str) else str(reply.content)
        return {"messages": [AIMessage(content)]}

    async def save_memory(state: OrchestratorState, config) -> dict:
        analysis = state["analysis"]
        profile = UserProfile(**state["profile"])
        before = profile.model_dump_json()
        prefs = DurablePreferences(**analysis.get("durable_preferences") or {})
        if not prefs.is_empty():
            merge_preferences(profile, prefs.diet_tags, prefs.exclude_ingredients, prefs.notes)
        profile.language = state.get("language") or profile.language
        selected = state.get("selected_recipe")
        if analysis["intent"] == "select" and selected:
            add_liked(profile, selected["id"], selected["name"])
        if profile.model_dump_json() == before:
            return {}
        deps.profiles.save(profile)
        return {"profile": profile.model_dump()}

    # ---------------- wiring ----------------

    graph = StateGraph(OrchestratorState)
    graph.add_node("load_context", load_context)
    graph.add_node("understand", understand)
    graph.add_node("search", search)
    graph.add_node("present_recipe", present_recipe)
    graph.add_node("respond", respond)
    graph.add_node("save_memory", save_memory)

    graph.add_edge(START, "load_context")
    graph.add_edge("load_context", "understand")
    graph.add_conditional_edges(
        "understand", route, {"search": "search", "present_recipe": "present_recipe", "respond": "respond"}
    )
    graph.add_edge("search", "respond")
    graph.add_edge("present_recipe", "respond")
    graph.add_edge("respond", "save_memory")
    graph.add_edge("save_memory", END)
    return graph.compile(checkpointer=checkpointer, name="tastyai_orchestrator")


class TastyAIApp:
    """Owns the long-lived resources: MCP session, checkpointer, stores, compiled graph."""

    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self.graph = None

    async def __aenter__(self) -> TastyAIApp:
        settings = get_settings()
        settings.state_dir.mkdir(parents=True, exist_ok=True)
        gateway = await self._stack.enter_async_context(RecipesGateway())
        checkpointer = await self._stack.enter_async_context(
            AsyncSqliteSaver.from_conn_string(str(settings.checkpoints_db))
        )
        self.deps = Deps(gateway=gateway, profiles=ProfileStore(), nutrition=NutritionCache())
        self.graph = build_graph(self.deps, checkpointer)
        return self

    async def __aexit__(self, *exc) -> None:
        flush()
        await self._stack.aclose()

    async def chat(self, text: str, thread_id: str, user_id: str, tags: list[str] | None = None) -> dict:
        handler = get_callback_handler()
        config = run_config(thread_id, user_id, handler, tags)
        state = await self.graph.ainvoke({"messages": [HumanMessage(text)]}, config=config)
        return {
            "reply": state["messages"][-1].content,
            "image_path": state.get("image_path") if state["analysis"]["intent"] == "select" else None,
            "state": state,
            "trace_id": getattr(handler, "last_trace_id", None) if handler else None,
        }
