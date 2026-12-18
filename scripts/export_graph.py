"""Export the orchestration graph (with the search agent subgraph) as Mermaid, plus PNG if online.

    uv run python scripts/export_graph.py            # writes docs/graph.md (+ docs/graph.png)

No services are needed: the graph is compiled with placeholder dependencies.
"""

from pathlib import Path
from types import SimpleNamespace

from tastyai.agents.orchestrator import Deps, build_graph
from tastyai.agents.search_agent import build_search_agent

OUT = Path("docs")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    gateway = SimpleNamespace(tools_named=lambda *names: [])
    graph = build_graph(Deps(gateway=gateway, profiles=None, nutrition=None))
    agent = build_search_agent([])

    orchestrator_md = graph.get_graph().draw_mermaid()
    agent_md = agent.get_graph().draw_mermaid()
    (OUT / "graph.md").write_text(
        "# Orchestration graph\n\n## Orchestrator (one invocation = one user turn)\n\n"
        f"```mermaid\n{orchestrator_md}\n```\n\n"
        "## Recipe Search Agent (subgraph called from `search`)\n\n"
        f"```mermaid\n{agent_md}\n```\n"
    )
    print(f"Wrote {OUT / 'graph.md'}")
    for name, g in (("graph.png", graph), ("search_agent.png", agent)):
        try:
            (OUT / name).write_bytes(g.get_graph().draw_mermaid_png())
            print(f"Wrote {OUT / name}")
        except Exception as exc:  # PNG rendering uses an online service
            print(f"Skipped {name} ({type(exc).__name__}); the Mermaid in graph.md renders on GitHub")


if __name__ == "__main__":
    main()
