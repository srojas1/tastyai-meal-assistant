"""Langfuse tracing helpers. Everything degrades to a no-op when Langfuse is not configured."""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import Any

from tastyai.config import get_settings


def _export_env() -> None:
    """The Langfuse SDK reads its credentials from the environment."""
    s = get_settings()
    os.environ.setdefault("LANGFUSE_PUBLIC_KEY", s.langfuse_public_key)
    os.environ.setdefault("LANGFUSE_SECRET_KEY", s.langfuse_secret_key)
    os.environ.setdefault("LANGFUSE_HOST", s.langfuse_host)


def get_callback_handler():
    """LangChain/LangGraph callback that turns every run into a Langfuse trace."""
    if not get_settings().langfuse_enabled:
        return None
    _export_env()
    from langfuse.langchain import CallbackHandler

    return CallbackHandler()


def get_client():
    if not get_settings().langfuse_enabled:
        return None
    _export_env()
    from langfuse import get_client as _get_client

    return _get_client()


def run_config(thread_id: str, user_id: str, handler=None, tags: list[str] | None = None) -> dict:
    """Build the RunnableConfig for one graph invocation (one conversational turn)."""
    config: dict[str, Any] = {
        "configurable": {"thread_id": thread_id, "user_id": user_id},
        "metadata": {
            "langfuse_session_id": thread_id,
            "langfuse_user_id": user_id,
            "langfuse_tags": tags or ["tastyai"],
        },
        "recursion_limit": 40,
    }
    if handler is not None:
        config["callbacks"] = [handler]
    return config


def observe(name: str | None = None, as_type: str | None = None) -> Callable:
    """Wrap non-LangChain calls (e.g. image generation over raw HTTP) as Langfuse spans."""

    def decorator(fn: Callable) -> Callable:
        if not get_settings().langfuse_enabled:
            return fn
        _export_env()
        from langfuse import observe as _observe

        kwargs: dict[str, Any] = {"name": name or fn.__name__}
        if as_type:
            kwargs["as_type"] = as_type
        return functools.wraps(fn)(_observe(**kwargs)(fn))

    return decorator


def flush() -> None:
    client = get_client()
    if client is not None:
        client.flush()
