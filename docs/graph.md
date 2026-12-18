# Orchestration graph

## Orchestrator (one invocation = one user turn)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	load_context(load_context)
	understand(understand)
	search(search)
	present_recipe(present_recipe)
	respond(respond)
	save_memory(save_memory)
	__end__([<p>__end__</p>]):::last
	__start__ --> load_context;
	load_context --> understand;
	present_recipe --> respond;
	respond --> save_memory;
	search --> respond;
	understand -.-> present_recipe;
	understand -.-> respond;
	understand -.-> search;
	save_memory --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```

## Recipe Search Agent (subgraph called from `search`)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	think(think)
	tools(tools)
	finalize(finalize)
	__end__([<p>__end__</p>]):::last
	__start__ --> think;
	think -.-> finalize;
	think -.-> tools;
	tools --> think;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc

```
