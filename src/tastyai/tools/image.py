"""Dish image generation through an image-capable model on OpenRouter.

A tool, not an agent: one input (the recipe), one output (an image), no decisions.
Called deterministically by the orchestrator only for the final chosen recipe, and cached
per recipe id so a dish is never paid for twice.
"""

from __future__ import annotations

import base64
import logging
from dataclasses import dataclass
from pathlib import Path

import httpx

from tastyai.config import get_settings

logger = logging.getLogger("tastyai.image")

PROMPT = (
    "Appetising overhead food photograph of '{name}', plated on a rustic table, natural light. "
    "Key ingredients visible: {ingredients}. No text, no watermark."
)


async def _via_images_endpoint(client: httpx.AsyncClient, settings, prompt: str) -> tuple[bytes, str]:
    resp = await client.post(
        f"{settings.openrouter_base_url}/images",
        json={"model": settings.model_image, "prompt": prompt, "response_format": "b64_json"},
        headers=_headers(settings),
    )
    resp.raise_for_status()
    item = resp.json()["data"][0]
    ext = "jpg" if "jpeg" in (item.get("media_type") or "") else "png"
    if item.get("b64_json"):
        return base64.b64decode(item["b64_json"]), ext
    img = await client.get(item["url"])
    img.raise_for_status()
    return img.content, ext


async def _via_chat_modalities(client: httpx.AsyncClient, settings, prompt: str) -> tuple[bytes, str]:
    resp = await client.post(
        f"{settings.openrouter_base_url}/chat/completions",
        json={"model": settings.model_image, "messages": [{"role": "user", "content": prompt}],
              "modalities": ["image", "text"]},
        headers=_headers(settings),
    )
    resp.raise_for_status()
    url: str = resp.json()["choices"][0]["message"]["images"][0]["image_url"]["url"]
    header, b64 = url.split(",", 1)
    return base64.b64decode(b64), ("jpg" if "jpeg" in header else "png")


@dataclass
class ImageResult:
    path: str | None
    status: str  # "ok" | "cached" | "disabled" | "failed"
    reason: str = ""


def _short_reason(exc: Exception) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return {402: "insufficient credits", 401: "invalid API key", 429: "rate limited"}.get(code, f"HTTP {code}")
    return type(exc).__name__


def _headers(settings) -> dict:
    return {"Authorization": f"Bearer {settings.openrouter_api_key}", "X-Title": "TastyAI"}


async def generate_dish_image(recipe_id: int, name: str, ingredient_names: list[str]) -> ImageResult:
    settings = get_settings()
    out_dir = settings.images_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cached = next(out_dir.glob(f"{recipe_id}.*"), None)
    if cached:
        return ImageResult(str(cached), "cached")
    if not settings.openrouter_api_key or not settings.generate_images:
        return ImageResult(None, "disabled")

    prompt = PROMPT.format(name=name, ingredients=", ".join(ingredient_names[:6]))
    errors = []
    async with httpx.AsyncClient(timeout=120) as client:
        for strategy in (_via_images_endpoint, _via_chat_modalities):
            try:
                data, ext = await strategy(client, settings, prompt)
                path = out_dir / f"{recipe_id}.{ext}"
                path.write_bytes(data)
                return ImageResult(str(path), "ok")
            except (httpx.HTTPError, KeyError, IndexError, ValueError, TypeError) as exc:
                errors.append(_short_reason(exc))
    # Image is a nice-to-have: never break the conversation. The user gets a short notice in the
    # reply; the reason is logged here and recorded in the Langfuse span output.
    reason = errors[0] if len(set(errors)) == 1 else " / ".join(errors)
    logger.info("Image generation failed for recipe %s: %s", recipe_id, reason)
    return ImageResult(None, "failed", reason)


def image_exists(path: str | None) -> bool:
    return bool(path) and Path(path).exists()
