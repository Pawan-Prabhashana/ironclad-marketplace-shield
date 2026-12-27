"""The event contract. Everything on the stream has this shape."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    type: Literal["view", "click", "purchase", "review"]
    account: str = Field(min_length=1, max_length=80)
    session: str = Field(default="", max_length=80)
    product: str = Field(min_length=1, max_length=40)
    rating: int | None = Field(default=None, ge=1, le=5)
    device: str = Field(default="", max_length=80)
    network: str = Field(default="", max_length=80)
    age_days: float = Field(default=0, ge=0, le=100_000)

    @model_validator(mode="after")
    def reviews_have_ratings(self) -> Event:
        if (self.type == "review") != (self.rating is not None):
            raise ValueError("a review needs a rating, and nothing else may carry one")
        return self
