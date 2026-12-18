# Specs

Specs that describe how TastyAI was built, stage by stage, in an OpenSpec-like format.

> **How these were produced:** the specs were written after a first implementation pass,
> reconstructing the build from the project's real history: live chat tests, the data-quality
> findings, and the three eval runs in `evals/baselines/`. Each change records what was asked
> for, the decisions taken, and an **Outcome** section with what broke in testing and how the
> spec changed as a result. They document the process rather than claim to precede it.

- [`project.md`](project.md): vision, scope, constraints, deliverables and the list of stages.
- [`changes/`](changes/): one file per change, in build order.

| # | Change |
|---|---|
| 001 | [Data pipeline](changes/001-data-pipeline.md) |
| 002 | [Recipe catalogue MCP server](changes/002-recipe-catalogue-mcp.md) |
| 003 | [Recipe search agent](changes/003-search-agent.md) |
| 004 | [Orchestrator and conversation flow](changes/004-orchestrator.md) |
| 005 | [Memory](changes/005-memory.md) |
| 006 | [Presentation and faithfulness](changes/006-presentation-and-faithfulness.md) |
| 007 | [Image generation](changes/007-image-generation.md) |
| 008 | [Observability](changes/008-observability.md) |
| 009 | [Evals and CI](changes/009-evals-and-ci.md) |
| 010 | [Nutrition constraints](changes/010-nutrition-constraints.md) |

Each change follows the same template:

```markdown
# <NNN> <title>
## Why
## Requirements   (GIVEN / WHEN / THEN)
## Design decisions   (and alternatives rejected)
## Tasks
## Outcome   (what testing revealed and what changed)
```
