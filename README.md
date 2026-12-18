# TastyAI – Agentic Meal Recommendation Assistant

Conversational, multilingual meal recommender built on LangGraph, an MCP recipe server over
Qdrant, OpenRouter models and Langfuse tracing.

- Architecture and design decisions: [`ARCHITECTURE.md`](ARCHITECTURE.md)
- Build specs (hand-written, by stage): [`specs/`](specs/)
- Evaluation suite: [`evals/`](evals/)

## Quick start

```bash
cp .env.example .env                 # add OPENROUTER_API_KEY and Langfuse keys
docker compose up -d qdrant
uv sync --extra dev
uv run python scripts/download_dataset.py   # RecipeNLG -> data/raw/
uv run tastyai-ingest --input data/raw/<file>.csv
uv run tastyai-chat --user samuel
```

Run tests and evals:

```bash
uv run pytest                        # offline unit tests
uv run python -m evals.run_evals     # end-to-end evals (needs Qdrant + API keys)
```
