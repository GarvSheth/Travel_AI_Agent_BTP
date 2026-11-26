"""Flight agent data types.

The recommendation workflow itself (clarify preferences → search LiteAPI →
LLM rank → output) is a LangGraph graph: see ``graph.py`` / ``nodes.py``
and the public ``search_flights_for_trip(request)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class FlightSearchRequest:
    origin: str                              # IATA code, e.g. "BOM"
    destination: str                         # IATA code, e.g. "LHR"
    departure_date: str                      # "YYYY-MM-DD"
    return_date: Optional[str] = None        # "YYYY-MM-DD" or None for one-way
    num_passengers: int = 1
    budget: Optional[float] = None           # flight budget: all travellers, whole journey
                                             # (the orchestrator's flight allocation)
    currency: Optional[str] = None           # trip currency; never assumed
    cabin_class: Optional[str] = None        # None → graph asks the user
    max_stops: Optional[int] = None          # None → graph asks; 0=direct, 1, 2=any
    preferred_departure_period: Optional[str] = None  # "morning"|"afternoon"|"evening"|"any"
    preferences: str = ""                    # the traveller's own words


@dataclass
class RecommendedFlight:
    flight_id: str
    airline: str
    flight_number: str
    origin: str
    destination: str
    departure_time: str
    arrival_time: str
    duration: str
    price: float                              # whole journey, all passengers
    currency: Optional[str]
    stops: int
    departure_period: str
    cabin_class: str
    rank: int
    match_score: int          # 0-100
    explanation: str
    source: str = "liteapi"
    trip_type: str = "one_way"                # "round_trip": the return_* fields are set
    fare_family: str = ""
    expiration: str = ""                      # offer valid until (verify again before booking)
    # return leg of a round-trip offer (same offer, one price for both directions)
    return_airline: Optional[str] = None
    return_flight_number: Optional[str] = None
    return_departure_time: Optional[str] = None
    return_arrival_time: Optional[str] = None
    return_duration: Optional[str] = None
    return_stops: Optional[int] = None
    # services.budget.BudgetFit as a dict (price vs the flight budget); None without a budget
    budget_fit: Optional[dict] = None
    # more stops than the traveller asked for: added because no flight within their
    # stop limit fits the budget; ``suggested`` marks the better-value pick
    extra_stops: bool = False
    suggested: bool = False


@dataclass
class FlightRecommendationResult:
    flights: list[RecommendedFlight]          # complete options (round trip when returning)
    candidates_found: int
    warnings: list[str] = field(default_factory=list)
    budget: Optional[float] = None            # flight budget (whole journey, all travellers)
    currency: Optional[str] = None
    num_passengers: int = 1
