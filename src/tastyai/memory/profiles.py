"""Long-term memory: one small JSON profile per user, persisted across sessions.

Short-term memory (the conversation itself) lives in the LangGraph checkpointer, keyed by
thread_id. Long-term memory is deliberately tiny and structured: we only keep facts that
change future recommendations (language, diets, exclusions, liked dishes). It is updated
from fields the orchestrator already extracts each turn, so it costs no extra LLM calls.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from tastyai.config import get_settings

MAX_LIKED = 20
MAX_NOTES = 15


class UserProfile(BaseModel):
    user_id: str
    language: str | None = None
    diet_tags: list[str] = Field(default_factory=list)
    exclude_ingredients: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    liked_recipes: list[dict] = Field(default_factory=list)  # [{id, name}]
    sessions: int = 0

    def prompt_summary(self) -> str:
        parts = []
        if self.diet_tags:
            parts.append(f"diets: {', '.join(self.diet_tags)}")
        if self.exclude_ingredients:
            parts.append(f"avoid: {', '.join(self.exclude_ingredients)}")
        if self.notes:
            parts.append(f"notes: {'; '.join(self.notes[-5:])}")
        if self.liked_recipes:
            parts.append(f"previously chose: {', '.join(r['name'] for r in self.liked_recipes[-5:])}")
        return " | ".join(parts) or "no known preferences"


class ProfileStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or get_settings().profiles_db
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                "CREATE TABLE IF NOT EXISTS profiles (user_id TEXT PRIMARY KEY, data TEXT, updated_at TEXT)"
            )

    def load(self, user_id: str) -> UserProfile:
        with sqlite3.connect(self.path) as conn:
            row = conn.execute("SELECT data FROM profiles WHERE user_id = ?", (user_id,)).fetchone()
        return UserProfile(**json.loads(row[0])) if row else UserProfile(user_id=user_id)

    def save(self, profile: UserProfile) -> None:
        profile.liked_recipes = profile.liked_recipes[-MAX_LIKED:]
        profile.notes = profile.notes[-MAX_NOTES:]
        with sqlite3.connect(self.path) as conn:
            conn.execute(
                "INSERT OR REPLACE INTO profiles VALUES (?, ?, ?)",
                (profile.user_id, profile.model_dump_json(), datetime.now(UTC).isoformat()),
            )

    def delete(self, user_id: str) -> None:
        with sqlite3.connect(self.path) as conn:
            conn.execute("DELETE FROM profiles WHERE user_id = ?", (user_id,))


def merge_preferences(profile: UserProfile, diet_tags: list[str], exclude: list[str], notes: list[str]) -> UserProfile:
    profile.diet_tags = sorted(set(profile.diet_tags) | {d.lower() for d in diet_tags})
    profile.exclude_ingredients = sorted(set(profile.exclude_ingredients) | {e.lower() for e in exclude})
    for note in notes:
        if note not in profile.notes:
            profile.notes.append(note)
    return profile


def add_liked(profile: UserProfile, recipe_id: int, name: str) -> UserProfile:
    profile.liked_recipes = [r for r in profile.liked_recipes if r["id"] != recipe_id]
    profile.liked_recipes.append({"id": recipe_id, "name": name})
    return profile
