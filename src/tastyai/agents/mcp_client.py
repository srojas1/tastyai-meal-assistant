"""Long-lived MCP client session to the recipes server.

One stdio session is kept open for the whole app lifetime: spawning the server per call
would reload the embedding model every time.
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from tastyai.config import get_settings


class RecipesGateway:
    def __init__(self) -> None:
        self._stack = AsyncExitStack()
        self.session: ClientSession | None = None
        self.tools: list[BaseTool] = []

    async def __aenter__(self) -> RecipesGateway:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "tastyai.mcp_server"],
            env={**os.environ, "HF_HUB_DISABLE_PROGRESS_BARS": "1", "HF_HUB_VERBOSITY": "error",
                 "TQDM_DISABLE": "1"},
            cwd=os.getcwd(),
        )
        # The server's stderr (download messages, logs) goes to a file so it never mixes with the chat
        log_path = get_settings().state_dir / "mcp_server.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        errlog = self._stack.enter_context(open(log_path, "a", encoding="utf-8"))
        read, write = await self._stack.enter_async_context(stdio_client(params, errlog=errlog))
        self.session = await self._stack.enter_async_context(ClientSession(read, write))
        await self.session.initialize()
        self.tools = await load_mcp_tools(self.session)
        return self

    async def __aexit__(self, *exc) -> None:
        await self._stack.aclose()

    def tools_named(self, *names: str) -> list[BaseTool]:
        return [t for t in self.tools if t.name in names]

    async def call(self, name: str, arguments: dict[str, Any]) -> dict:
        """Deterministic tool call (no LLM in the loop) returning the tool's JSON object."""
        assert self.session is not None, "Gateway not started"
        result = await self.session.call_tool(name, arguments)
        if result.isError:
            raise RuntimeError(f"MCP tool {name} failed: {result.content}")
        structured = getattr(result, "structuredContent", None)
        if isinstance(structured, dict):
            return structured.get("result", structured) if set(structured) == {"result"} else structured
        for block in result.content:
            text = getattr(block, "text", None)
            if text:
                return json.loads(text)
        return {}
