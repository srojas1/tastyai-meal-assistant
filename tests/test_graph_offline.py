"""End-to-end run of the real graph, MCP server, Qdrant (embedded) and memory with a fake LLM."""

from pathlib import Path

import pytest

from tastyai.agents.state import Constraints, DurablePreferences, TurnAnalysis
from tests.fakes import FakeLLM

FIXTURE = Path(__file__).parent / "fixtures" / "recipenlg_sample.csv"


def _analysis(intent, constraints=None, selected=None, prefs=None, language="es", time_evidence=None):
    return TurnAnalysis(
        language=language, intent=intent, constraints=constraints or Constraints(), time_evidence=time_evidence,
        selected_recipe_id=selected, durable_preferences=prefs or DurablePreferences(), reasoning="test",
    )


@pytest.fixture
def app_env(tmp_path, monkeypatch):
    monkeypatch.setenv("QDRANT_URL", f"path:{tmp_path / 'qdrant'}")
    monkeypatch.setenv("EMBEDDING_MODEL", "hash")
    monkeypatch.setenv("STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("IMAGES_DIR", str(tmp_path / "images"))
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "")
    from tastyai.config import get_settings
    from tastyai.data import vectorstore
    from tastyai.data.clean import clean_rows
    from tastyai.data.ingest import iter_rows, run_load

    get_settings.cache_clear()
    vectorstore.get_client.cache_clear()
    vectorstore.get_embedder.cache_clear()
    recipes, _ = clean_rows(iter_rows(FIXTURE), max_recipes=100)
    run_load(recipes)
    vectorstore.get_client().close()  # release the embedded DB lock for the MCP subprocess
    vectorstore.get_client.cache_clear()
    yield
    get_settings.cache_clear()


def _patch_llms(monkeypatch, fake):
    import tastyai.agents.enrichment as enrichment
    import tastyai.agents.orchestrator as orchestrator
    import tastyai.agents.search_agent as search_agent

    for module, names in [(orchestrator, ["orchestrator_llm", "responder_llm"]),
                          (search_agent, ["search_agent_llm"]), (enrichment, ["orchestrator_llm"])]:
        for name in names:
            monkeypatch.setattr(module, name, lambda fake=fake: fake)


async def test_full_conversation_and_long_term_memory(app_env, monkeypatch):
    from tastyai.agents.orchestrator import TastyAIApp

    fake = FakeLLM([
        _analysis("new_search", Constraints(dish_description="italian dinner", cuisine="italian", meal_type="main",
                                            max_carb_level="low", include_ingredients=["tomatoes"]),
                  prefs=DurablePreferences(exclude_ingredients=["peanuts"])),
        _analysis("refine", Constraints(max_minutes=30, include_ingredients=["chicken"]),
                  time_evidence="no tengo tiempo"),
        _analysis("compare"),
        _analysis("select", selected=2),
        # second session, same user
        _analysis("new_search", Constraints(dish_description="quick dinner", meal_type="main")),
    ])
    _patch_llms(monkeypatch, fake)

    async with TastyAIApp() as app:
        r1 = await app.chat("Hola, busco una cena italiana baja en carbohidratos", "t1", "u1")
        s1 = r1["state"]
        assert s1["language"] == "es"
        assert r1["reply"].startswith("[es]")
        assert "Invented" not in r1["reply"]  # unknown ids from the model are dropped
        assert all(c["name"] in r1["reply"] for c in s1["candidates"])  # names come from data
        assert s1["candidates"], "expected candidates"
        assert all(c["cuisine"] == "italian" and c["carb_level"] == "low" for c in s1["candidates"])
        first_ids = [c["id"] for c in s1["candidates"]]

        r2 = await app.chat("Me gusta el Cacciatore pero no tengo tiempo", "t1", "u1")
        s2 = r2["state"]
        assert s2["constraints"]["max_minutes"] == 30
        assert s2["constraints"]["cuisine"] == "italian"  # merged from turn 1
        assert all(c["minutes"] <= 30 for c in s2["candidates"])
        assert not set(first_ids) & {c["id"] for c in s2["candidates"]}
        assert all(c["nutrition"] for c in s2["candidates"])

        r3 = await app.chat("¿Cuál tiene menos carbohidratos?", "t1", "u1")
        assert r3["state"]["candidates"] == s2["candidates"]  # comparison does not re-search

        r4 = await app.chat("Quiero el pollo a la parmesana", "t1", "u1")
        # the title is the name the user saw in the list they chose from
        assert r4["reply"].startswith("¡Buena elección!\n\n## Quick Skillet Chicken Parmesan")
        assert "kcal" in r4["reply"]
        profile = r4["state"]["profile"]
        assert profile["exclude_ingredients"] == ["peanuts"]
        assert profile["liked_recipes"][-1]["id"] == 2

        # New thread: short-term state is fresh, long-term profile is enforced in the search
        r5 = await app.chat("Quick dinner please", "t2", "u1")
        assert r5["state"]["turn"] == 1
        assert "peanuts" in fake.search_calls[-1]["exclude_ingredients"]
