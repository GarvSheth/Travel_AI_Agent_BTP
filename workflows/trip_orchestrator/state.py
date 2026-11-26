"""Central shared trip state (the orchestrator's parent state) and what each agent sees.

Two levels of state:

* ``TripState`` (this module): the single source of truth for the trip, owned by the
  orchestrator and checkpointed in ``workflow:orchestrator``. It holds only small,
  structured data: the validated trip, the shared budget, each agent's *result* and
  the trip's execution status.
* Each specialist keeps its own private state, which never enters ``TripState``:
  ``agents.hotel_agent.state.HotelState`` (search parameters, resolved location, the
  raw search list, facilities, ranking, verified prices, clarification history) and
  ``agents.itinerary_agent.state.ItineraryState`` (destination location, weather,
  the raw plan, geocoded activities, distances) and
  ``agents.flight_agent.state.FlightState`` (search parameters, cabin / stops /
  timing preferences and their clarification history, raw offers, ranking).

Data flow: an agent reads the shared state only through its *view* below
(``hotel_view`` / ``itinerary_view`` / ``flight_view``), runs on its private state,
and writes back only the fields it owns (``OWNERS``). Agents never read one another's
private state; anything one agent should know about another goes through
``TripState`` (and, because branches run in the same superstep, is only visible to
nodes that run after the fan-in, e.g. ``aggregate``).

Ownership (who may write each field):

    payload            input pipeline (written once, at the start; never rewritten)
    initial_budget     orchestrator: plan_budget (the first allocation; never rewritten)
    budget             orchestrator: plan_budget / aggregate / record_hotel_cost
    hotel              hotel_agent
    itinerary,         itinerary_agent
      itinerary_error
    flights            flight_agent
    selected_hotel     user action (prebook), recorded by the orchestrator
    selected_flight    user action (prebook), recorded by the orchestrator
    completed_tasks    every agent branch (reducer: parallel appends are merged)
    status             orchestrator

Only ``completed_tasks`` is written by several parallel branches, so only it has a
reducer. Every other field has exactly one writer per superstep; LangGraph rejects a
second concurrent write to a field without a reducer, and ``owned`` rejects a node
writing a field it doesn't own.
"""
from __future__ import annotations

from typing import Annotated, Any, Callable, Optional, TypedDict

from agents.flight_agent import FlightSearchRequest, flight_request_from_trip
from agents.hotel_agent import HotelSearchRequest, hotel_request_from_trip
from agents.itinerary_agent import ItineraryRequest, itinerary_request_from_trip
from schemas.trip_schema import OrchestratorInput, clean_tasks

# Payloads built without a task choice (older chats, tests) keep the original behaviour.
DEFAULT_TASKS = ["accommodation", "itinerary"]

# Statuses written by the orchestrator. While the hotel agent waits for the user the
# checkpoint still says "running"; outcomes report that case as "awaiting_input".
RUNNING, AWAITING_INPUT, COMPLETE = "running", "awaiting_input", "complete"

# The hotel subgraph's result as seen by the parent: the ranked shortlist and what the
# UI needs to show / book it. Not the raw search list (up to 1000 hotels), facilities,
# ranking intermediates or the clarification history; those stay in HotelState.
HOTEL_RESULT_KEYS = ("recommended_hotels", "candidates_found", "latitude", "longitude",
                     "location_label", "location_source", "warnings", "stay", "adults",
                     "error", "star_rating", "budget")

# The flight subgraph's result as seen by the parent: the ranked recommendations (round
# trips when returning) and the search they came from. Not the raw offers (up to
# FLIGHT_SEARCH_LIMIT), the ranking intermediates or the clarification
# history; those stay in FlightState.
FLIGHT_RESULT_KEYS = ("recommended_flights", "candidates_found", "origin",
                      "destination", "departure_date", "return_date", "num_passengers",
                      "cabin_class", "max_stops", "preferred_departure_period", "budget",
                      "currency", "warnings", "error")


def merge_tasks(left: Optional[list[str]], right: Optional[list[str]]) -> list[str]:
    """Reducer for ``completed_tasks``: ordered union, so parallel branches (and a
    resumed branch) can each add their task without overwriting the others."""
    out = list(left or [])
    out += [t for t in right or [] if t not in out]
    return out


class TripState(TypedDict, total=False):
    # A. Trip information (input pipeline): OrchestratorInput.model_dump(); destination,
    #    origin, dates, duration, travellers, preferences, mandatory requirements, the
    #    requested tasks and the learned profile all live here, once.
    payload: dict[str, Any]
    # B. Shared budget (orchestrator, services/budget.py plan_budget/replan dicts):
    #    total, allocations by category, verified costs, remaining.
    initial_budget: Optional[dict]
    budget: Optional[dict]
    # C. Specialist results (each written only by its agent)
    hotel: Optional[dict[str, Any]]      # HOTEL_RESULT_KEYS, or {"error": ...}
    itinerary: Optional[dict[str, Any]]  # Itinerary.to_dict()
    itinerary_error: Optional[str]
    flights: Optional[dict[str, Any]]    # FLIGHT_RESULT_KEYS, or {"error": ...}
    # D. Execution
    selected_hotel: Optional[dict]       # {hotel_id, hotel_name, stars, prebook_id, price, currency}
    selected_flight: Optional[dict]      # {offer_id, prebook_id, flight_number, route, price, currency}
    completed_tasks: Annotated[list[str], merge_tasks]   # finished (ok or failed)
    status: str                          # running | complete


# node -> the TripState fields it may write
OWNERS: dict[str, frozenset[str]] = {
    "plan_budget": frozenset({"initial_budget", "budget", "status"}),
    "hotel_agent": frozenset({"hotel", "completed_tasks"}),
    "itinerary_agent": frozenset({"itinerary", "itinerary_error", "completed_tasks"}),
    "flight_agent": frozenset({"flights", "completed_tasks"}),
    "aggregate": frozenset({"budget", "status"}),
}
# Written outside the graph run by a user action (graph.record_hotel_cost).
USER_ACTION_FIELDS = frozenset({"budget", "selected_hotel", "selected_flight"})


class OwnershipError(RuntimeError):
    """A node tried to write a TripState field it doesn't own."""


def owned(name: str, fn: Callable[[TripState], dict]) -> Callable[[TripState], dict]:
    """Wrap a node so it can only update the fields ``OWNERS[name]`` allows."""
    allowed = OWNERS[name]

    def node(state: TripState) -> dict:
        update = fn(state) or {}
        extra = set(update) - allowed
        if extra:
            raise OwnershipError(f"{name} may not write {sorted(extra)} "
                                 f"(it owns {sorted(allowed)}).")
        return update

    node.__name__ = f"{name}_node"
    return node


# ── Reading the shared state ─────────────────────────────────────────────────

def requested_tasks(payload: dict) -> list[str]:
    return clean_tasks(payload.get("requested_tasks")) or list(DEFAULT_TASKS)


def pending_tasks(state: dict) -> list[str]:
    done = state.get("completed_tasks") or []
    return [t for t in requested_tasks(state.get("payload") or {}) if t not in done]


def trip(state: TripState) -> OrchestratorInput:
    """The validated trip request (A)."""
    return OrchestratorInput.model_validate(state["payload"])


def hotel_view(state: TripState) -> HotelSearchRequest:
    """What the hotel agent receives: trip details, accommodation preferences and
    constraints, the learned profile, and the budget from the shared budget state
    (the hotel agent derives each star category's allocation from its total with
    the same services/budget rules)."""
    request = hotel_request_from_trip(trip(state))
    plan = state.get("budget")
    request.trip_budget = plan["total"] if plan else None
    request.budget_currency = plan["currency"] if plan else None
    return request


def itinerary_view(state: TripState) -> ItineraryRequest:
    """What the itinerary agent receives: trip details, interests, the learned
    profile, and what the shared budget leaves for food, activities and transport."""
    request = itinerary_request_from_trip(trip(state))
    plan = state.get("budget") or {}
    if plan.get("remaining") is not None:
        request.spending_budget = max(0.0, plan["remaining"])
    return request


def flight_view(state: TripState) -> FlightSearchRequest:
    """What the flight agent receives: route, dates, travellers, preferences, and the
    flight allocation from the shared budget (whole journey, all travellers; not the
    total trip budget), in the budget's currency (else the trip's; never assumed)."""
    request = flight_request_from_trip(trip(state))
    plan = state.get("budget")
    request.budget = plan.get("flight_allocation") if plan else None
    if plan and plan.get("currency"):
        request.currency = plan["currency"]
    return request
