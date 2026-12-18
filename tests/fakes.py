"""Scripted fake LLM so the full graph (MCP, checkpointer, memory) runs offline in CI."""

from __future__ import annotations

import json
import re
from collections import deque

from langchain_core.messages import AIMessage, ToolMessage

from tastyai.agents.state import SearchOutcome, TurnAnalysis

SEARCH_ARGS = {"cuisine", "meal_type", "max_minutes", "max_carb_level", "diet_tags",
               "include_ingredients", "exclude_ingredients"}


class FakeLLM:
    def __init__(self, analyses: list[TurnAnalysis]):
        self.analyses = deque(analyses)
        self.search_calls: list[dict] = []

    # --- LangChain-like surface used by the app ---
    def with_structured_output(self, schema):
        return _Structured(self, schema)

    def bind_tools(self, tools):
        return _WithTools(self)

    def with_config(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None):
        system = messages[0].content if messages else ""
        lang = re.search(r"code '(\w+)'", system)
        return AIMessage(f"[{lang.group(1) if lang else '?'}] fake reply")


class _WithTools:
    def __init__(self, parent: FakeLLM):
        self.parent = parent

    def with_config(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None):
        if any(isinstance(m, ToolMessage) for m in messages):
            return AIMessage("Found good candidates.")
        brief = messages[-1].content
        constraints = json.loads(re.search(r"Constraints: (\{.*\})", brief).group(1))
        args = {k: v for k, v in constraints.items() if k in SEARCH_ARGS}
        profile = re.search(r"Long-term profile \(always enforce\): (\{.*\})", brief)
        if profile:
            p = json.loads(profile.group(1))
            args["exclude_ingredients"] = sorted(set(args.get("exclude_ingredients", [])) | set(p["exclude_ingredients"]))
        excl = re.search(r"exclude_ids=(\[.*\])", brief)
        if excl:
            args["exclude_ids"] = json.loads(excl.group(1))
        args["query"] = constraints.get("dish_description") or "recipe"
        self.parent.search_calls.append(args)
        return AIMessage("", tool_calls=[{"name": "search_recipes", "args": args, "id": f"call_{len(self.parent.search_calls)}"}])


class _Structured:
    def __init__(self, parent: FakeLLM, schema):
        self.parent, self.schema = parent, schema

    def with_config(self, **kwargs):
        return self

    async def ainvoke(self, messages, config=None):
        name = self.schema.__name__
        if self.schema is TurnAnalysis:
            return self.parent.analyses.popleft()
        if self.schema is SearchOutcome:
            ids = []
            for m in messages:
                if isinstance(m, ToolMessage):
                    content = m.content if isinstance(m.content, str) else "".join(
                        c.get("text", "") for c in m.content if isinstance(c, dict))
                    ids += [r["id"] for r in json.loads(content)["results"]]
            return SearchOutcome(recipe_ids=ids, notes="fake")
        if name == "_Batch":
            ids = [int(i) for i in re.findall(r"recipe_id=(\d+)", messages)]
            return self.schema(estimates=[
                {"recipe_id": i, "servings": 4, "calories": 400 + i, "protein_g": 30, "carbs_g": 10,
                 "fat_g": 20, "fiber_g": 3} for i in ids])
        if name == "CandidatePresentation":
            lang = re.search(r"code '(\w+)'", messages[0].content).group(1)
            return self.schema(intro=f"[{lang}] fake intro", items=[{"id": 999999, "name": "Invented", "why": "x"}],
                               question="?", carbs_label="carbs", protein_label="protein",
                               long_wait_label="includes resting")
        if name == "LocalizedRecipe":
            payload = json.loads(messages.split("\n\n", 1)[1])
            return self.schema(intro="¡Buena elección!", title=f"ES {payload['name']}", ingredients=payload["ingredients"],
                               steps=payload["steps"], tip="Consejo", labels={"ingredients": "Ingredientes"})  # partial labels -> defaults
        raise AssertionError(f"Unexpected schema {name}")
