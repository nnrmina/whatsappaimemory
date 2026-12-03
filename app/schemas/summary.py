"""Structured summary LLM output schemas."""
from typing import Literal

from pydantic import BaseModel, Field


class SummaryPoint(BaseModel):
    kind: Literal["topic", "decision", "task", "open_question"] = "topic"
    text: str = Field(min_length=1)
    refs: list[int] = Field(default_factory=list)


class SummaryLLMOutput(BaseModel):
    overview: str = Field(min_length=1)
    points: list[SummaryPoint] = Field(default_factory=list)
