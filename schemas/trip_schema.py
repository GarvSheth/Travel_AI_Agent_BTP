"""Pydantic schemas for trip extraction and orchestrator input.

TripExtraction  — raw fields extracted from the user's natural-language prompt.
OrchestratorInput — validated envelope passed to the LangGraph orchestration layer.
"""
from __future__ import annotations

import re
import uuid
from datetime import datetime, timezone
from typing import Optional

from pydantic import BaseModel, Field, field_validator


VALID_STARS = {x / 2 for x in range(2, 11)}          # 1.0, 1.5, ... 5.0
_STAR_WORDS = {"one": "1", "two": "2", "three": "3", "four": "4", "five": "5"}


def parse_star_categories(text: Optional[str]) -> list[float]:
    """Star values in a hotel-category text: "4 or 5 star" -> [4.0, 5.0]; none -> []."""
    if not text:
        return []
    lowered = str(text).lower()
    for word, digit in _STAR_WORDS.items():
        lowered = re.sub(rf"\b{word}\b", digit, lowered)
    stars = {float(n) for n in re.findall(r"\d+(?:\.5)?", lowered)}
    return sorted(s for s in stars if s in VALID_STARS)


def format_star_categories(stars: list[float]) -> str:
    """[4.0, 5.0] -> "4-star, 5-star"."""
    return ", ".join(f"{s:g}-star" for s in sorted(set(stars)))


# What the traveller asks the agent to do; chosen at the end of the trip chat and
# saved in requested_tasks. The trip orchestrator starts one agent per task.
TRIP_TASKS: dict[str, str] = {
    "flights": "Flight booking",
    "accommodation": "Accommodation planning & booking",
    "itinerary": "Itinerary planning",
}


def clean_tasks(values) -> list[str]:
    """Known task keys, de-duplicated, in TRIP_TASKS order."""
    chosen = {str(v).strip().lower() for v in values or []}
    return [t for t in TRIP_TASKS if t in chosen]


class TripExtraction(BaseModel):
    """Trip details extracted from the user's natural-language prompt."""
    destination: Optional[str] = None
    origin: Optional[str] = None
    departure_date: Optional[str] = None        # YYYY-MM-DD
    return_date: Optional[str] = None           # YYYY-MM-DD
    duration_min_days: Optional[int] = None     # lower bound when user says "3-4 days"
    duration_max_days: Optional[int] = None
    num_travelers: Optional[int] = None
    budget: Optional[float] = None              # amount in the stated currency
    currency: Optional[str] = None              # None = not stated (never default to USD)
    trip_style: Optional[str] = None
    accommodation_type: Optional[str] = None    # hotel star category only, e.g. "4-star, 5-star"
    interests: list[str] = Field(default_factory=list)
    traveler_details: list[str] = Field(default_factory=list)  # e.g. ["couple", "with kids"]
    requested_tasks: list[str] = Field(default_factory=list)

    @field_validator("num_travelers")
    @classmethod
    def check_travelers(cls, v):
        if v is not None and not (1 <= v <= 20):
            raise ValueError(f"num_travelers must be 1–20, got {v}")
        return v

    @field_validator("budget")
    @classmethod
    def check_budget(cls, v):
        if v is not None and v <= 0:
            raise ValueError(f"budget must be positive, got {v}")
        return v

    @field_validator("accommodation_type")
    @classmethod
    def check_accommodation_type(cls, v):
        """Only hotel star categories are kept, stored as "4-star, 5-star"."""
        if v is None:
            return v
        stars = parse_star_categories(v)
        if not stars:
            raise ValueError(f"accommodation_type must be a hotel star category, got '{v}'")
        return format_star_categories(stars)

    @field_validator("departure_date", "return_date")
    @classmethod
    def check_date(cls, v):
        if v is None:
            return v
        try:
            datetime.strptime(v, "%Y-%m-%d")
        except ValueError:
            raise ValueError(f"Date must be YYYY-MM-DD, got '{v}'")
        return v


class OrchestratorInput(BaseModel):
    """Validated input envelope passed to the LangGraph orchestration layer."""
    invocation_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )
    original_prompt: str
    trip_extraction: TripExtraction
    missing_information: list[str] = Field(default_factory=list)
    clarification_required: bool = False
    requested_tasks: list[str] = Field(default_factory=list)
    orchestrator_prompt: str = ""                       # rendered from trip_extraction
    user_profile: dict = Field(default_factory=dict)    # learned profile (background only)
