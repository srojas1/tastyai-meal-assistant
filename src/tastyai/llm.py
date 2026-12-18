"""LLM factory. Every model goes through OpenRouter's OpenAI-compatible API."""

from langchain_openai import ChatOpenAI

from tastyai.config import get_settings


def make_llm(model: str, temperature: float = 0.0, **kwargs) -> ChatOpenAI:
    settings = get_settings()
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=settings.openrouter_api_key or "missing-key",
        base_url=settings.openrouter_base_url,
        # Ask OpenRouter to return real usage + cost in each response
        extra_body={"usage": {"include": True}},
        default_headers={"X-Title": "TastyAI"},
        timeout=60,
        max_retries=2,
        **kwargs,
    )


def orchestrator_llm() -> ChatOpenAI:
    return make_llm(get_settings().model_orchestrator)


def search_agent_llm() -> ChatOpenAI:
    return make_llm(get_settings().model_search_agent)


def responder_llm() -> ChatOpenAI:
    return make_llm(get_settings().model_responder, temperature=0.4)


def judge_llm() -> ChatOpenAI:
    return make_llm(get_settings().model_judge)
