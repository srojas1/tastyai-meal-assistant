"""Qdrant access layer: collection setup, embeddings and filtered semantic search.

Embeddings run locally with FastEmbed (ONNX, no GPU, no API cost). The recipe corpus is
English, and the search agent always writes its queries in English, so an English model
(bge-small, 384 dims) is enough and cheaper than a multilingual one.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

from qdrant_client import QdrantClient, models

from tastyai.config import get_settings
from tastyai.data.schemas import Recipe

CARB_ORDER = {"low": 0, "medium": 1, "high": 2}


@lru_cache
def get_client() -> QdrantClient:
    url = get_settings().qdrant_url
    if url.startswith("path:"):  # embedded local mode, used by tests/CI (no server needed)
        return QdrantClient(path=url.removeprefix("path:"))
    return QdrantClient(url=url, timeout=30)


class HashEmbedder:
    """Deterministic bag-of-words hashing embedder for offline tests only (EMBEDDING_MODEL=hash)."""

    dim = 256

    def _vec(self, text: str) -> list[float]:
        import hashlib
        import math
        import re

        v = [0.0] * self.dim
        for tok in re.findall(r"[a-z]+", text.lower()):
            h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
            v[h % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed(self, texts, batch_size: int = 64):
        return [self._vec(t) for t in texts]

    def query_embed(self, text: str):
        return [self._vec(text)]


@lru_cache
def get_embedder():
    name = get_settings().embedding_model
    if name == "hash":
        return HashEmbedder()
    from fastembed import TextEmbedding

    # A fixed cache folder: the default is a temp folder, so the model was downloaded again later
    return TextEmbedding(model_name=name, cache_dir=str(get_settings().models_dir))


def _as_list(vec) -> list[float]:
    return vec.tolist() if hasattr(vec, "tolist") else list(vec)


def embed(texts: list[str]) -> list[list[float]]:
    return [_as_list(vec) for vec in get_embedder().embed(texts, batch_size=64)]


def embed_query(text: str) -> list[float]:
    return _as_list(next(iter(get_embedder().query_embed(text))))


def ensure_collection(recreate: bool = False) -> None:
    client = get_client()
    name = get_settings().qdrant_collection
    dim = len(embed(["probe"])[0])
    if recreate and client.collection_exists(name):
        client.delete_collection(name)
    if not client.collection_exists(name):
        client.create_collection(
            name,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
    # Payload indexes make the structured filters fast
    indexes = {
        "minutes": models.PayloadSchemaType.INTEGER,
        "carb_rank": models.PayloadSchemaType.INTEGER,
        "cuisine": models.PayloadSchemaType.KEYWORD,
        "meal_types": models.PayloadSchemaType.KEYWORD,
        "diet_tags": models.PayloadSchemaType.KEYWORD,
    }
    for field, schema in indexes.items():
        client.create_payload_index(name, field_name=field, field_schema=schema)
    client.create_payload_index(
        name,
        field_name="ingredients_text",
        field_schema=models.TextIndexParams(
            type=models.TextIndexType.TEXT, tokenizer=models.TokenizerType.WORD, lowercase=True
        ),
    )


def to_payload(recipe: Recipe) -> dict:
    payload = recipe.model_dump()
    payload["carb_rank"] = CARB_ORDER[recipe.carb_level]
    # Raw lines included: NER is incomplete and exclusion filters (allergies) must not miss anything
    payload["ingredients_text"] = " ".join(recipe.ingredient_names + recipe.ingredients).lower()
    return payload


def upsert(recipes: list[Recipe]) -> None:
    vectors = embed([r.embedding_text() for r in recipes])
    get_client().upsert(
        get_settings().qdrant_collection,
        points=[
            models.PointStruct(id=r.id, vector=v, payload=to_payload(r))
            for r, v in zip(recipes, vectors, strict=True)
        ],
        wait=True,
    )


def build_filter(
    max_minutes: int | None = None,
    max_carb_level: str | None = None,
    cuisine: str | None = None,
    meal_type: str | None = None,
    diet_tags: Iterable[str] | None = None,
    include_ingredients: Iterable[str] | None = None,
    exclude_ingredients: Iterable[str] | None = None,
    exclude_ids: Iterable[int] | None = None,
) -> models.Filter | None:
    must: list = []
    must_not: list = []
    if max_minutes:
        must.append(models.FieldCondition(key="minutes", range=models.Range(lte=max_minutes)))
    if max_carb_level in CARB_ORDER:
        must.append(
            models.FieldCondition(key="carb_rank", range=models.Range(lte=CARB_ORDER[max_carb_level]))
        )
    if cuisine:
        must.append(models.FieldCondition(key="cuisine", match=models.MatchValue(value=cuisine.lower())))
    if meal_type:
        must.append(models.FieldCondition(key="meal_types", match=models.MatchValue(value=meal_type.lower())))
    for tag in diet_tags or []:
        must.append(models.FieldCondition(key="diet_tags", match=models.MatchValue(value=tag.lower())))
    for ing in include_ingredients or []:
        must.append(models.FieldCondition(key="ingredients_text", match=models.MatchText(text=ing.lower())))
    for ing in exclude_ingredients or []:
        must_not.append(models.FieldCondition(key="ingredients_text", match=models.MatchText(text=ing.lower())))
    if exclude_ids:
        must_not.append(models.HasIdCondition(has_id=list(exclude_ids)))
    if not must and not must_not:
        return None
    return models.Filter(must=must or None, must_not=must_not or None)


def search(query: str, limit: int = 5, **filters) -> list[Recipe]:
    result = get_client().query_points(
        get_settings().qdrant_collection,
        query=embed_query(query),
        query_filter=build_filter(**filters),
        limit=limit,
        with_payload=True,
    )
    return [_from_payload(p.payload) for p in result.points]


def count(**filters) -> int:
    return get_client().count(
        get_settings().qdrant_collection, count_filter=build_filter(**filters), exact=True
    ).count


def get_many(ids: list[int]) -> list[Recipe]:
    if not ids:
        return []
    points = get_client().retrieve(get_settings().qdrant_collection, ids=ids, with_payload=True)
    by_id = {p.id: _from_payload(p.payload) for p in points}
    return [by_id[i] for i in ids if i in by_id]


def _from_payload(payload: dict) -> Recipe:
    data = {k: v for k, v in payload.items() if k in Recipe.model_fields}
    return Recipe(**data)
