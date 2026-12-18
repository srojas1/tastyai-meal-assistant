"""Recipe Search Agent - the genuinely agentic component.

It receives a brief (constraints + context) and decides by itself how to query the
catalogue: which filters to apply, how to phrase the semantic query, whether results are
good enough, and which constraints to relax (and in what order) when they are not.
It loops LLM -> MCP tools -> LLM until satisfied or the iteration budget runs out, then
emits a structured SearchOutcome.

Guardrail: ids in the outcome are checked against ids actually returned by the tools,
so the agent cannot hallucinate recipes.
"""

from __future__ import annotations

import json
from typing import Annotated, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from tastyai.agents.state import Constraints, SearchOutcome
from tastyai.config import get_settings
from tastyai.llm import search_agent_llm

SYSTEM_PROMPT = """You are the Recipe Search Agent of TastyAI. You find recipes in a catalogue \
of ~15k English recipes using the tools provided.

How to work:
1. Translate the brief into ONE `search_recipes` call: put hard constraints in filters \
(max_minutes, max_carb_level, cuisine, meal_type, diet_tags, exclude_ingredients, exclude_ids) \
and the flavour/dish idea in a short English `query`.
2. Inspect the results. Good results clearly match the dish idea and satisfy every hard constraint.
3. If a result has a `hint`, it tells you how many matches each filter is blocking: relax that \
filter next instead of only rephrasing. If you have fewer good results than requested, try again: rephrase the query (synonyms, a related \
dish), or relax ONE soft constraint at a time in this order: cuisine -> meal_type -> \
max_minutes (+50%) -> max_carb_level. NEVER relax exclude_ingredients, diet_tags or exclude_ids.
4. Judge relevance, not only filters: drop results that do not fit the meal asked for (e.g. candy for \
a lunch request) and prefer specifically named dishes over generic titles like "Mexican Dish". \
Stop as soon as you have the requested number of good, varied recipes (avoid near-duplicates). \
You have at most {budget} search calls.

Notes about the data: `minutes` is an estimate; `carb_level` is a heuristic \
(low = no starchy/sugary ingredients). When done, reply with a one-line summary of your choice."""

FINAL_PROMPT = """Now give your final answer: the {k} best recipe ids, best first (only ids that appeared \
in tool results), the constraints you relaxed (if any) and a short note."""


class SearchAgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    k: int
    outcome: dict | None


def format_brief(
    constraints: Constraints,
    user_message: str,
    exclude_ids: list[int],
    profile: dict,
    mode: str,
    k: int = 3,
) -> str:
    hard = constraints.model_dump(exclude_none=True)
    hard = {k: v for k, v in hard.items() if v not in ([], None)}
    profile_excl = profile.get("exclude_ingredients") or []
    profile_diets = profile.get("diet_tags") or []
    lines = [
        f"Mode: {mode}",
        f"Return {k} recipe ids.",
        f"User's latest message (may not be English): {user_message!r}",
        f"Constraints: {json.dumps(hard, ensure_ascii=False)}",
    ]
    if profile_excl or profile_diets:
        lines.append(
            "Long-term profile (always enforce): "
            + json.dumps({"exclude_ingredients": profile_excl, "diet_tags": profile_diets})
        )
    if exclude_ids:
        lines.append(f"Already shown, do not repeat: exclude_ids={exclude_ids}")
    return "\n".join(lines)


def _ids_from_tool_messages(messages: list[AnyMessage]) -> list[int]:
    ids: list[int] = []
    for m in messages:
        if not isinstance(m, ToolMessage):
            continue
        content = m.content
        if isinstance(content, list):
            content = "".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
        try:
            data = json.loads(content)
        except (TypeError, json.JSONDecodeError):
            continue
        for r in data.get("results", []):
            if isinstance(r, dict) and "id" in r:
                ids.append(int(r["id"]))
    return ids


def build_search_agent(tools: list[BaseTool]):
    settings = get_settings()
    budget = settings.search_agent_max_iterations
    k = settings.candidates_per_turn
    llm = search_agent_llm()
    llm_with_tools = llm.bind_tools(tools).with_config(run_name="search_agent_think")
    finalizer = llm.with_structured_output(SearchOutcome).with_config(run_name="search_agent_final_answer")
    system = SystemMessage(SYSTEM_PROMPT.format(k=k, budget=budget))

    async def think(state: SearchAgentState) -> dict:
        response = await llm_with_tools.ainvoke([system, *state["messages"]])
        return {"messages": [response], "iterations": state["iterations"] + 1}

    def should_continue(state: SearchAgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls and state["iterations"] <= budget:
            return "tools"
        return "finalize"

    async def finalize(state: SearchAgentState) -> dict:
        history = list(state["messages"])
        if isinstance(history[-1], AIMessage) and history[-1].tool_calls:
            history = history[:-1]  # budget exhausted: drop the unanswered tool call
        outcome: SearchOutcome = await finalizer.ainvoke(
            [system, *history, HumanMessage(FINAL_PROMPT.format(k=state.get("k") or k))]
        )
        seen = _ids_from_tool_messages(state["messages"])
        valid = [i for i in dict.fromkeys(outcome.recipe_ids) if i in set(seen)]
        if not valid:  # model failed to pick: fall back to the first tool results
            valid = list(dict.fromkeys(seen))
        outcome.recipe_ids = valid[: state.get("k") or k]
        return {"outcome": outcome.model_dump()}

    graph = StateGraph(SearchAgentState)
    graph.add_node("think", think)
    graph.add_node("tools", ToolNode(tools))
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "think")
    graph.add_conditional_edges("think", should_continue, {"tools": "tools", "finalize": "finalize"})
    graph.add_edge("tools", "think")
    graph.add_edge("finalize", END)
    return graph.compile(name="recipe_search_agent")


async def run_search_agent(agent, brief: str, config: dict | None = None, k: int | None = None) -> SearchOutcome:
    result = await agent.ainvoke(
        {"messages": [HumanMessage(brief)], "iterations": 0, "outcome": None,
         "k": k or get_settings().candidates_per_turn},
        config=config,
    )
    return SearchOutcome(**result["outcome"])
