"""Map the input pipeline's OrchestratorInput onto a FlightSearchRequest.

Pure field mapping, no API calls. Origin and destination come from the trip
extraction (city names are resolved to IATA codes by the search node). The flight
budget is not the total trip budget: the orchestrator sets it from the shared
budget state (flight allocation); see workflows/trip_orchestrator/state.flight_view.
The currency is the trip's own, never a default.
"""
from __future__ import annotations

from .agent import FlightSearchRequest


def _preferences(ex) -> str:
    parts: list[str] = []
    if ex.num_travelers:
        parts.append(f"{ex.num_travelers} traveler(s)")
    if ex.traveler_details:
        parts.append(", ".join(ex.traveler_details))
    if ex.trip_style:
        parts.append(f"trip style: {ex.trip_style}")
    # no budget here: the flight budget (not the total trip budget) is passed separately
    if ex.interests:
        parts.append("interests: " + ", ".join(ex.interests))
    return "; ".join(parts)


def flight_request_from_trip(oi) -> FlightSearchRequest:
    """origin <- origin, destination <- destination, dates and pax from trip."""
    ex = oi.trip_extraction

    origin = (ex.origin or "").strip()
    if not origin:
        raise ValueError("No origin was collected, so flights cannot be searched.")

    destination = (ex.destination or "").strip()
    if not destination:
        raise ValueError("No destination was collected, so flights cannot be searched.")

    return FlightSearchRequest(
        origin=origin,
        destination=destination,
        departure_date=ex.departure_date or "",
        return_date=ex.return_date or None,
        num_passengers=ex.num_travelers or 1,
        budget=None,                          # set by the orchestrator (flight allocation)
        currency=(ex.currency or "").upper() or None,
        preferences=_preferences(ex),
    )
