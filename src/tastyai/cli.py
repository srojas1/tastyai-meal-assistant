"""Terminal chat for demos.

    uv run tastyai-chat --user samuel            # new session
    uv run tastyai-chat --user samuel --session demo-1   # resume a session
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import sys
import uuid

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.theme import Theme

from tastyai.agents.orchestrator import TastyAIApp

# Explicit colours: some terminal themes render plain bold as invisible
console = Console(theme=Theme({
    "markdown.strong": "bold bright_yellow",
    "markdown.em": "italic bright_cyan",
    "markdown.h2": "bold bright_magenta",
    "markdown.h3": "bold bright_cyan",
    "markdown.item.number": "bright_cyan",
}))


async def run(user: str, session: str, open_images: bool) -> None:
    async with TastyAIApp() as app:
        console.print(Panel(f"TastyAI  ·  user=[bold]{user}[/]  session=[bold]{session}[/]\n"
                            "Type your request in any language. Ctrl+C or 'exit' to quit.",
                            style="cyan"))
        while True:
            try:
                text = console.input("[bold green]you › [/]").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text.lower() in {"exit", "quit"}:
                break
            if not text:
                continue
            try:
                with console.status("thinking..."):
                    result = await app.chat(text, thread_id=session, user_id=user, tags=["cli"])
            except Exception as exc:  # keep the session alive; details are in the Langfuse trace
                console.print(f"[red]Error: {type(exc).__name__}: {str(exc)[:300]}[/]")
                continue
            console.print(Panel(Markdown(result["reply"]), title="TastyAI", border_style="magenta"))
            if result["image_path"]:
                console.print(f"[dim]image: {result['image_path']}[/]")
                if open_images and sys.platform == "darwin":
                    subprocess.run(["open", result["image_path"]], check=False)
            if result["trace_id"]:
                console.print(f"[dim]trace: {result['trace_id']}[/]")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="demo-user")
    parser.add_argument("--session", default=None)
    parser.add_argument("--no-open", action="store_true", help="don't open generated images")
    args = parser.parse_args()
    asyncio.run(run(args.user, args.session or f"session-{uuid.uuid4().hex[:8]}", not args.no_open))


if __name__ == "__main__":
    main()
