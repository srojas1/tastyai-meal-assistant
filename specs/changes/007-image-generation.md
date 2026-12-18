# 007 – Image generation

## Why
The brief requires a representative AI-generated image for each final recipe choice.

## Requirements
- GIVEN a selected recipe WHEN presenting it THEN an image of the dish is generated through
  OpenRouter and saved locally.
- GIVEN a recipe already illustrated THEN the cached image is reused, so a dish is never paid for twice.
- GIVEN a failure WHEN generating THEN the conversation continues and the user gets a short notice
  in their language. The reason is recorded in the trace, not dumped in the terminal.
- GIVEN CI WHEN running evals THEN images can be turned off (`--no-images`) to save budget.

## Design decisions
- A tool, not an agent: one input, one output, no decisions. It is invoked deterministically and
  runs concurrently with the translation.
- It is wrapped as a runnable so it appears inside `present_recipe` in the trace.

## Tasks
- [x] OpenRouter image call, cache by recipe id
- [x] Failure statuses (`ok`, `cached`, `disabled`, `failed` with a short reason)
- [x] Localised notice when generation fails

## Outcome
- **Silent failure at first:** the chat-completions `modalities` approach returned no image, and the
  error was swallowed. OpenRouter now serves image models through `POST /api/v1/images`, and the
  model id had changed (`google/gemini-2.5-flash-image`). The tool now uses the images endpoint,
  with the old route as a fallback.
- **HTTP 402:** image output requires a minimum account balance. Credits were added. Before that,
  the failure surfaced as a localised notice instead of a stack trace.
