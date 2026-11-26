"""LangGraph state for the itinerary workflow (plain data, so it can be checkpointed)."""
from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict


class ItineraryState(TypedDict, total=False):
    request: dict[str, Any]                  # ItineraryRequest.to_dict()

    # destination (geocoder)
    latitude: Optional[float]
    longitude: Optional[float]
    location_label: Optional[str]
    country_code: Optional[str]

    # weather tool
    weather: list[dict[str, Any]]            # WeatherDay dicts, only dates with a forecast
    weather_status: str                      # "available" | "partial" | "unavailable"

    # LLM output, then the verified itinerary
    plan: Optional[dict[str, Any]]
    itinerary: Optional[dict[str, Any]]      # Itinerary.to_dict()

    warnings: Annotated[list[str], operator.add]
    error: Optional[str]                     # set only when no itinerary could be produced
