"""LLM-as-a-judge. Scores a whole conversation against a rubric.

The judge model comes from a different family than the app models (MODEL_JUDGE) to reduce
self-preference bias. It sees the transcript plus the structured candidate data, so it can
spot invented numbers.
"""

from __future__ import annotations

import json

from pydantic import BaseModel, Field

from tastyai.llm import judge_llm

PASS_MEAN = 3.5
PASS_MIN = 3


class JudgeVerdict(BaseModel):
    relevance: int = Field(ge=1, le=5, description="Suggestions fit what the user asked for")
    refinement: int = Field(ge=1, le=5, description="Follow-ups (faster, fewer carbs, compare...) handled correctly")
    language: int = Field(ge=1, le=5, description="Whole conversation in the user's language, natural phrasing")
    faithfulness: int = Field(ge=1, le=5, description="No invented recipes or numbers vs the candidate data")
    helpfulness: int = Field(ge=1, le=5, description="Concise, clear, moves the user toward a decision")
    rationale: str

    def scores(self) -> dict[str, int]:
        return {k: getattr(self, k) for k in ("relevance", "refinement", "language", "faithfulness", "helpfulness")}

    @property
    def mean(self) -> float:
        s = self.scores()
        return sum(s.values()) / len(s)

    @property
    def passed(self) -> bool:
        return self.mean >= PASS_MEAN and min(self.scores().values()) >= PASS_MIN


PROMPT = """You are a strict evaluator of a meal recommendation assistant.
Score the conversation from 1 (bad) to 5 (excellent) on each criterion. Judge only what is shown.

The full recipe text (ingredients, steps) shown after a selection comes verbatim from the recipe \
catalogue, and the image path is the generated dish image: both are expected, not hallucinations.

Scenario: {description}

Conversation (each assistant turn is followed by the structured candidate data it had access to):
{transcript}
"""


def format_transcript(turns: list[dict]) -> str:
    out = []
    for t in turns:
        out.append(f"USER: {t['message']}")
        out.append(f"ASSISTANT: {t['reply'][:2500]}")
        data = [
            {k: c.get(k) for k in ("name", "minutes", "cuisine", "carb_level", "diet_tags", "main_ingredients")}
            | {"nutrition": c.get("nutrition")}
            for c in t.get("candidates", [])
        ]
        out.append(f"[candidate data: {json.dumps(data, ensure_ascii=False)}]")
    return "\n".join(out)


async def judge_conversation(description: str, turns: list[dict]) -> JudgeVerdict:
    llm = judge_llm().with_structured_output(JudgeVerdict)
    return await llm.ainvoke(PROMPT.format(description=description, transcript=format_transcript(turns)))
