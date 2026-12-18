# Specs

The brief asks for specs that are **written by hand** and that show the **building process**,
not only the final state. Write them here, one stage at a time, and commit each stage before
the code for it so the git history shows spec → implementation → revised spec.

Suggested layout (OpenSpec-style: a living `specs/` for current truth, and `changes/` for
each step):

```
specs/
  project.md                 # vision, scope, constraints (budget, models, deliverables)
  capabilities/              # current truth, updated as changes land
    data-pipeline.md
    recipe-catalogue-mcp.md
    search-agent.md
    orchestrator.md
    memory.md
    observability-evals.md
  changes/
    001-data-pipeline/       proposal.md, tasks.md, decisions.md
    002-catalogue-mcp/
    003-search-agent/
    004-orchestrator/
    005-memory/
    006-image-and-formatting/
    007-observability-evals/
    008-<things you changed after testing>/
```

Template for each change:

```markdown
# <NNN> <title>

## Why
## What changes (requirements, with acceptance scenarios)
- GIVEN ... WHEN ... THEN ...
## Design notes / decisions (and alternatives rejected)
## Tasks
- [ ] ...
## Outcome (filled after implementing: what worked, what you had to revise)
```
