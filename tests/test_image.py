import base64

import httpx

from tastyai.tools.image import _via_chat_modalities, _via_images_endpoint

PNG = base64.b64encode(b"\x89PNG fake").decode()


class _S:
    openrouter_base_url = "https://openrouter.test/api/v1"
    openrouter_api_key = "k"
    model_image = "google/gemini-2.5-flash-image"


async def test_images_endpoint_b64():
    def handler(request: httpx.Request):
        assert request.url.path.endswith("/images")
        return httpx.Response(200, json={"data": [{"b64_json": PNG, "media_type": "image/png"}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        data, ext = await _via_images_endpoint(client, _S, "a dish")
    assert data.startswith(b"\x89PNG") and ext == "png"


async def test_chat_modalities_fallback():
    def handler(request: httpx.Request):
        url = f"data:image/jpeg;base64,{PNG}"
        return httpx.Response(200, json={"choices": [{"message": {"images": [{"image_url": {"url": url}}]}}]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        data, ext = await _via_chat_modalities(client, _S, "a dish")
    assert ext == "jpg" and data.startswith(b"\x89PNG")


async def test_failed_generation_returns_short_reason(tmp_path, monkeypatch):
    import tastyai.tools.image as image
    from tastyai.config import get_settings

    settings = get_settings()
    monkeypatch.setattr(settings, "images_dir", tmp_path)
    monkeypatch.setattr(settings, "openrouter_api_key", "k")
    monkeypatch.setattr(settings, "generate_images", True)

    async def no_credits(client, s, prompt):
        request = httpx.Request("POST", "https://openrouter.test/api/v1/images")
        raise httpx.HTTPStatusError("402", request=request, response=httpx.Response(402, request=request))

    monkeypatch.setattr(image, "_via_images_endpoint", no_credits)
    monkeypatch.setattr(image, "_via_chat_modalities", no_credits)
    result = await image.generate_dish_image(1, "Ceviche", ["fish", "lime"])
    assert result.path is None and result.status == "failed" and result.reason == "insufficient credits"
