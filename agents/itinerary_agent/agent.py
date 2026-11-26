"""Itinerary agent data: the request it receives and the itinerary it returns.

Everything is plain data with to_dict / from_dict so it can live in LangGraph
state (checkpointed to MongoDB) and be rendered by the frontends.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from typing import Any, Optional

from config.settings import ITINERARY_MAX_DAYS


@dataclass
class ItineraryRequest:
    destination: str
    start_date: Optional[str]                # YYYY-MM-DD (arrival)
    end_date: Optional[str]                  # YYYY-MM-DD (departure)
    travellers: int = 1
    budget: Optional[float] = None           # total trip budget
    currency: Optional[str] = None
    origin: Optional[str] = None
    trip_style: Optional[str] = None
    interests: list[str] = field(default_factory=list)
    traveller_details: list[str] = field(default_factory=list)
    accommodation: Optional[str] = None      # hotel star category, if stated
    mandatory_requirements: list[str] = field(default_factory=list)
    original_prompt: str = ""
    duration_days: Optional[int] = None      # used when dates are missing
    traveller_profile: dict = field(default_factory=dict)   # learned from earlier chats
    spending_budget: Optional[float] = None  # left for food, activities, local transport
                                             # (total minus hotel / flight allocations)

    def dates(self) -> list[str]:
        """Each day of the trip (arrival to departure inclusive), capped at ITINERARY_MAX_DAYS."""
        try:
            start = date.fromisoformat(self.start_date or "")
        except ValueError:
            start = None
        if start is not None:
            try:
                end = date.fromisoformat(self.end_date or "")
            except ValueError:
                end = start + timedelta(days=max(1, self.duration_days or 1) - 1)
            n = max(1, (end - start).days + 1)
            return [(start + timedelta(days=i)).isoformat()
                    for i in range(min(n, ITINERARY_MAX_DAYS))]
        return [""] * min(max(1, self.duration_days or 1), ITINERARY_MAX_DAYS)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ItineraryRequest":
        return cls(**d)


def itinerary_request_from_trip(oi) -> ItineraryRequest:
    """Map the input pipeline's OrchestratorInput onto an ItineraryRequest (no API calls)."""
    ex = oi.trip_extraction
    destination = (ex.destination or "").strip()
    if not destination:
        raise ValueError("No destination was collected, so no itinerary can be planned.")
    return ItineraryRequest(
        destination=destination,
        start_date=ex.departure_date,
        end_date=ex.return_date,
        travellers=max(1, int(ex.num_travelers or 1)),
        budget=ex.budget,
        currency=(ex.currency or None),
        origin=ex.origin,
        trip_style=ex.trip_style,
        interests=list(ex.interests),
        traveller_details=list(ex.traveler_details),
        accommodation=ex.accommodation_type,
        original_prompt=oi.original_prompt,
        duration_days=ex.duration_max_days or ex.duration_min_days,
        traveller_profile=_profile_for_planning(getattr(oi, "user_profile", None) or {}),
    )


def _profile_for_planning(profile: dict) -> dict:
    """What shapes the days (not the departure point: the trip has its own origin)."""
    keep = {k: profile[k] for k in ("food", "interests", "pace", "accessibility")
            if profile.get(k)}
    if profile.get("companions"):
        keep["usual_companions"] = [c.get("summary") or c["label"]
                                    for c in profile["companions"]]
    return keep


@dataclass
class WeatherDay:
    """One day of forecast from the weather tool (values exactly as the provider gave them)."""
    date: str
    condition: str                           # from the WMO weather code
    weather_code: Optional[int] = None
    temp_max_c: Optional[float] = None
    temp_min_c: Optional[float] = None
    precipitation_probability: Optional[int] = None   # %, daily max
    precipitation_mm: Optional[float] = None
    wind_max_kmh: Optional[float] = None
    uv_index_max: Optional[float] = None
    sunrise: Optional[str] = None
    sunset: Optional[str] = None

    def summary(self) -> str:
        parts = [self.condition]
        if self.temp_min_c is not None and self.temp_max_c is not None:
            parts.append(f"{self.temp_min_c:.0f}–{self.temp_max_c:.0f}°C")
        if self.precipitation_probability is not None:
            parts.append(f"{self.precipitation_probability}% chance of rain")
        return ", ".join(parts)


@dataclass
class Activity:
    name: str
    location: str
    description: str
    estimated_cost: Optional[float] = None   # per person, trip currency, approximate (LLM)
    indoor: Optional[bool] = None
    weather_alternative: Optional[str] = None
    # Filled in by location verification (geocoder), never by the LLM:
    verified: bool = False
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    distance_from_previous_km: Optional[float] = None   # straight line, not travel time


@dataclass
class ItineraryDay:
    day: int
    date: str                                # "" when the trip has no dates
    theme: str = ""
    weather: Optional[WeatherDay] = None     # None = no forecast for this date
    weather_note: str = ""
    morning: list[Activity] = field(default_factory=list)
    afternoon: list[Activity] = field(default_factory=list)
    evening: list[Activity] = field(default_factory=list)
    tips: list[str] = field(default_factory=list)

    def activities(self) -> list[Activity]:
        return self.morning + self.afternoon + self.evening


@dataclass
class Itinerary:
    destination: str
    location_label: Optional[str]            # geocoded destination, None if not found
    country_code: Optional[str]
    currency: Optional[str]
    days: list[ItineraryDay]
    overview: str = ""
    general_tips: list[str] = field(default_factory=list)
    weather_status: str = "unavailable"      # "available" | "partial" | "unavailable"
    weather_source: str = "Open-Meteo"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Itinerary":
        def acts(items):
            return [Activity(**a) for a in items or []]
        days = []
        for day in d.get("days") or []:
            w = day.get("weather")
            days.append(ItineraryDay(
                **{**day, "weather": WeatherDay(**w) if w else None,
                   "morning": acts(day.get("morning")), "afternoon": acts(day.get("afternoon")),
                   "evening": acts(day.get("evening"))}))
        return cls(**{**d, "days": days})
