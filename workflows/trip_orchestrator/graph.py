"""Trip orchestrator: runs the agents for the tasks the user chose, in parallel.

    START ── plan_budget ──┬── hotel_agent ──────┐   accommodation (hotel subgraph; may
                           │                     │       pause for the user's answers)
                           ├── itinerary_agent ──┼── aggregate ── END   itinerary
                           │                     │
                           └── flight_agent ─────┘   flights (flight subgraph; may pause
                                                         for the user's answers)

Budget (services/budget.py): plan_budget sets the shared budget state from the total
trip budget: hotel allocation by star category, flight allocation, and what remains
for food, activities and local transport (given to the itinerary agent). aggregate
recalculates it with the hotel star category the user chose and the itinerary's
estimated spending; ``record_hotel_cost`` recalculates it again with a verified
(prebook) hotel price.

Only the branches for payload.requested_tasks start (chosen at the end of the trip
chat); they all start in the same step from the validated trip payload. The itinerary
never waits for the user: if the hotel and/or flight branch pauses on a question, the
other branches still finish and their results are checkpointed. Pending questions are
answered one at a time (hotel first, then flights); each answer resumes exactly that
agent's interrupt (``Command(resume={interrupt_id: answer})``) and only the paused
branches re-run. ``aggregate`` runs once, after every started branch is done. Each
branch catches its own failures, so one failing never discards another's result.

Persistence: the conversation's single thread id; this graph checkpoints in the
``workflow:orchestrator`` namespace and LangGraph gives each subgraph its own nested
namespace (``workflow:orchestrator|hotel_agent:<task>``, ``...|itinerary_agent:<task>``,
``...|flight_agent:<task>``).

Shared state (state.py): ``TripState`` is the central trip state; every agent reads
it through its view (hotel_view / itinerary_view / flight_view), works on its own
private state (HotelState / ItineraryState / FlightState subgraph), and writes back
only the fields
it owns (``owned`` enforces state.OWNERS). Branches in the same superstep never see
each other's updates; the consolidated state is available from ``aggregate`` on.

Flights: the flight agent searches and ranks offers (LiteAPI; one round-trip offer
covers both directions); it never books. Its budget is the flight allocation from the
shared budget state. Booking is a user action (agents/flight_agent/booking.py); the
fare the user holds is recorded with ``record_flight_cost``.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Optional, TypedDict

from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from agents.flight_agent import FlightWorkflowOutcome, build_flight_graph
from agents.flight_agent.graph import initial_state as flight_initial_state
from agents.flight_agent.graph import outcome_from_values as flight_outcome_from_values
from agents.hotel_agent import HotelWorkflowOutcome, build_hotel_graph
from agents.hotel_agent.graph import initial_state, outcome_from_values
from agents.hotel_agent.trace import print_outcome
from agents.itinerary_agent import Itinerary, build_itinerary_graph, run_itinerary
from schemas.trip_schema import OrchestratorInput, parse_star_categories
from services import budget as budgeting
from services.checkpointing import CheckpointNotFound, thread_config
from workflows.trip_orchestrator.state import (
    AWAITING_INPUT,
    COMPLETE,
    DEFAULT_TASKS,
    FLIGHT_RESULT_KEYS,
    HOTEL_RESULT_KEYS,
    RUNNING,
    TripState,
    flight_view,
    hotel_view,
    itinerary_view,
    owned,
    requested_tasks,
    trip,
)

logger = logging.getLogger(__name__)

# requested task -> branch node
_AGENT_FOR_TASK = {"accommodation": "hotel_agent", "itinerary": "itinerary_agent",
                   "flights": "flight_agent"}
# agents that can pause for the user, in the order their questions are asked
_ASKING_AGENTS = ("hotel_agent", "flight_agent")


class TripAgentNodes:
    def __init__(self, hotel_graph, itinerary_graph, flight_graph):
        self.hotel_graph = hotel_graph
        self.itinerary_graph = itinerary_graph
        self.flight_graph = flight_graph

    def plan_budget_node(self, state: TripState) -> dict:
        """Allocations from the total budget (before the agents start)."""
        ex = trip(state).trip_extraction
        stars = budgeting.planning_stars(parse_star_categories(ex.accommodation_type))
        plan = budgeting.plan_budget(ex.budget, ex.currency,
                                     tasks=requested_tasks(state["payload"]), hotel_stars=stars)
        if plan:
            print(f"[orchestrator] ▶ plan_budget: total {budgeting.money(plan['total'], plan['currency'])}"
                  f", hotel {budgeting.money(plan['hotel_allocation'], plan['currency'])}"
                  f", flights {budgeting.money(plan['flight_allocation'], plan['currency'])}"
                  f", remaining {budgeting.money(plan['remaining'], plan['currency'])}", flush=True)
        # initial_budget keeps the first allocation; budget is the current one
        return {"initial_budget": plan, "budget": plan, "status": RUNNING}

    def hotel_agent_node(self, state: TripState) -> dict:
        try:
            values = self.hotel_graph.invoke(initial_state(hotel_view(state)))
        except GraphBubbleUp:                      # interrupt: the hotel agent asks the user
            raise
        except Exception as exc:
            logger.exception("Hotel agent failed.")
            return {"hotel": {"error": f"Hotel search failed: {exc}"},
                    "completed_tasks": ["accommodation"]}
        # only the structured result goes up; the rest of HotelState stays private
        return {"hotel": {k: values.get(k) for k in HOTEL_RESULT_KEYS},
                "completed_tasks": ["accommodation"]}

    def itinerary_agent_node(self, state: TripState) -> dict:
        try:
            itinerary, error = run_itinerary(itinerary_view(state), self.itinerary_graph)
        except GraphBubbleUp:
            raise
        except Exception as exc:
            logger.exception("Itinerary agent failed.")
            return {"itinerary": None, "itinerary_error": f"Itinerary planning failed: {exc}",
                    "completed_tasks": ["itinerary"]}
        return {"itinerary": itinerary.to_dict() if itinerary else None,
                "itinerary_error": error, "completed_tasks": ["itinerary"]}

    def flight_agent_node(self, state: TripState) -> dict:
        try:
            values = self.flight_graph.invoke(flight_initial_state(flight_view(state)))
        except GraphBubbleUp:                      # interrupt: the flight agent asks the user
            raise
        except Exception as exc:
            logger.exception("Flight agent failed.")
            return {"flights": {"error": f"Flight search failed: {exc}"},
                    "completed_tasks": ["flights"]}
        # only the structured result goes up; the raw offers stay in FlightState
        return {"flights": {k: values.get(k) for k in FLIGHT_RESULT_KEYS},
                "completed_tasks": ["flights"]}

    def aggregate_node(self, state: TripState) -> dict:
        parts = []
        for task in requested_tasks(state["payload"]):
            if task == "accommodation":
                hotel = state.get("hotel") or {}
                parts.append(f"hotel {'error' if hotel.get('error') else 'ok'} "
                             f"({len(hotel.get('recommended_hotels') or [])} hotels)")
            elif task == "itinerary":
                parts.append(f"itinerary {'ok' if state.get('itinerary') else 'error'}")
            elif task == "flights":
                flights = state.get("flights") or {}
                parts.append(f"flights {'error' if flights.get('error') else 'ok'} "
                             f"({len(flights.get('recommended_flights') or [])} options)")
        print(f"[orchestrator] ▶ aggregate: {', '.join(parts)}", flush=True)
        update: dict = {"status": COMPLETE}
        plan = state.get("budget")
        if plan:
            changes = {}
            stars = (state.get("hotel") or {}).get("star_rating")
            if stars is not None and plan.get("hotel_stars") is None:
                changes["hotel_stars"] = budgeting.planning_stars(stars)
            if state.get("itinerary"):
                changes["estimated_other"] = estimated_spending(
                    Itinerary.from_dict(state["itinerary"]), state["payload"])
            update["budget"] = budgeting.replan(plan, **changes)
        return update


def estimated_spending(itinerary: Itinerary, payload: dict) -> Optional[float]:
    """Sum of the itinerary's per-person cost estimates x travellers (None if none)."""
    costs = [a.estimated_cost for d in itinerary.days for a in d.activities()
             if isinstance(a.estimated_cost, (int, float))]
    if not costs:
        return None
    travellers = (payload.get("trip_extraction") or {}).get("num_travelers") or 1
    return round(sum(costs) * travellers, 2)


def route_tasks(state: TripState) -> list[str]:
    """Fan-out: one branch per requested task (all start in the same step)."""
    return [_AGENT_FOR_TASK[t] for t in requested_tasks(state["payload"])] or ["aggregate"]


def build_trip_graph(hotel_graph=None, itinerary_graph=None, checkpointer=None,
                     flight_graph=None):
    """Compile the orchestrator. Subgraphs are compiled without checkpointers so they
    inherit this graph's (one thread, nested namespaces)."""
    n = TripAgentNodes(hotel_graph or build_hotel_graph(as_subgraph=True),
                       itinerary_graph or build_itinerary_graph(),
                       flight_graph or build_flight_graph(as_subgraph=True))
    g = StateGraph(TripState)
    for name in ("plan_budget", "hotel_agent", "itinerary_agent", "flight_agent", "aggregate"):
        g.add_node(name, owned(name, getattr(n, f"{name}_node")))
    g.add_edge(START, "plan_budget")
    # fan-out: only the requested agents start, together in the same step
    g.add_conditional_edges("plan_budget", route_tasks,
                            ["hotel_agent", "itinerary_agent", "flight_agent", "aggregate"])
    for agent in ("hotel_agent", "itinerary_agent", "flight_agent"):
        g.add_edge(agent, "aggregate")      # fan-in: aggregate runs once, after all of them
    g.add_edge("aggregate", END)
    return g.compile(checkpointer=checkpointer)


_default_graph = None
_lock = threading.Lock()


def get_trip_graph():
    """Process-wide orchestrator checkpointed to MongoDB (raises CheckpointerUnavailable)."""
    global _default_graph
    with _lock:
        if _default_graph is None:
            from services.checkpointing import workflow_checkpointer
            _default_graph = build_trip_graph(checkpointer=workflow_checkpointer("orchestrator"))
        return _default_graph


# ── Public interface ─────────────────────────────────────────────────────────

@dataclass
class TripAgentsOutcome:
    thread_id: str
    hotel: Optional[HotelWorkflowOutcome]        # None when accommodation wasn't requested
    itinerary: Optional[Itinerary] = None
    itinerary_error: Optional[str] = None
    flights: Optional[dict] = None               # TripState.flights (FLIGHT_RESULT_KEYS)
    requested_tasks: list = field(default_factory=lambda: list(DEFAULT_TASKS))
    budget: Optional[dict] = None                # shared budget state (None: no budget)
    initial_budget: Optional[dict] = None        # the first allocation (plan_budget)
    selected_hotel: Optional[dict] = None        # recorded at prebook (record_hotel_cost)
    completed_tasks: list = field(default_factory=list)
    trip_status: Optional[str] = None            # TripState.status as checkpointed
    flight: Optional[FlightWorkflowOutcome] = None   # None when flights weren't requested
    interrupt_ids: dict = field(default_factory=dict)   # agent node -> pending interrupt id
    selected_flight: Optional[dict] = None       # recorded at prebook (record_flight_cost)

    def _asking(self) -> list:
        return [o for o in (self.hotel, self.flight) if o is not None and o.needs_input]

    @property
    def needs_input(self) -> bool:
        """An agent (hotel or flight) is waiting for the user's answer."""
        return bool(self._asking())

    @property
    def pending(self):
        """The agent outcome whose question to show now (hotel first, then flight)."""
        asking = self._asking()
        return asking[0] if asking else None

    @property
    def status(self) -> str:
        """running | awaiting_input | complete (an agent question pauses the trip)."""
        return AWAITING_INPUT if self.needs_input else (self.trip_status or RUNNING)

    @property
    def pending_tasks(self) -> list:
        return [t for t in self.requested_tasks if t not in self.completed_tasks]

    @property
    def complete(self) -> bool:
        return not self.needs_input


_STOPPED = "The {} was interrupted before it finished. Please start a new chat."


def get_trip_agents_outcome(thread_id: str, *, graph=None) -> Optional[TripAgentsOutcome]:
    """Current outcome from the saved checkpoint, or None if the agents never started."""
    graph = graph or get_trip_graph()
    snap = graph.get_state(thread_config(thread_id), subgraphs=True)
    if not snap.values:
        return None
    values = snap.values
    tasks = requested_tasks(values.get("payload") or {})
    itinerary = Itinerary.from_dict(values["itinerary"]) if values.get("itinerary") else None
    # pending questions, by the agent node that asked them
    asked = {t.name: t.interrupts[0] for t in snap.tasks if t.interrupts}
    stopped = bool(snap.next) and not asked  # stopped mid-run (process died): not resumable

    hotel = None
    if "hotel_agent" in asked:
        hotel = outcome_from_values(thread_id, {"__interrupt__": [asked["hotel_agent"]]})
    elif "accommodation" in tasks:
        if stopped:
            hotel = HotelWorkflowOutcome(thread_id, "error", error=_STOPPED.format("hotel search"))
        else:
            hotel = outcome_from_values(thread_id, values.get("hotel") or {
                "error": "The hotel search returned no result."})

    flight = None
    if "flight_agent" in asked:
        flight = flight_outcome_from_values(thread_id, {"__interrupt__": [asked["flight_agent"]]})
    elif "flights" in tasks:
        if stopped:
            flight = FlightWorkflowOutcome(thread_id, "error",
                                           error=_STOPPED.format("flight search"))
        elif values.get("flights"):
            flight = flight_outcome_from_values(thread_id, values["flights"])
        elif not snap.next:
            flight = FlightWorkflowOutcome(thread_id, "error",
                                           error="The flight search returned no result.")

    return TripAgentsOutcome(thread_id, hotel, itinerary, values.get("itinerary_error"),
                             values.get("flights"), tasks, values.get("budget"),
                             initial_budget=values.get("initial_budget"),
                             selected_hotel=values.get("selected_hotel"),
                             completed_tasks=list(values.get("completed_tasks") or []),
                             trip_status=values.get("status"), flight=flight,
                             selected_flight=values.get("selected_flight"),
                             interrupt_ids={name: i.id for name, i in asked.items()})


def _report(outcome: TripAgentsOutcome) -> TripAgentsOutcome:
    if outcome.hotel is not None:
        print_outcome(outcome.hotel)
    if outcome.flight is not None:
        f = outcome.flight
        if f.needs_input:
            print(f"[orchestrator] flight agent asks: {f.question}", flush=True)
        elif f.status == "error":
            print(f"[orchestrator] flight error: {f.error}", flush=True)
        else:
            print(f"[orchestrator] flights: {len(f.result.flights)} option(s)", flush=True)
    if outcome.complete and "itinerary" in outcome.requested_tasks:
        if outcome.itinerary:
            it = outcome.itinerary
            print(f"[orchestrator] itinerary: {len(it.days)} day(s) for {it.destination}, "
                  f"weather {it.weather_status}", flush=True)
        else:
            print(f"[orchestrator] itinerary error: {outcome.itinerary_error}", flush=True)
    return outcome


def start_trip_agents(payload: OrchestratorInput, thread_id: str, *,
                      graph=None) -> TripAgentsOutcome:
    """Run the requested agents in parallel on the conversation's thread.

    If this thread already ran them, the saved outcome is returned (safe on reruns).
    """
    graph = graph or get_trip_graph()
    existing = get_trip_agents_outcome(thread_id, graph=graph)
    if existing is not None:
        logger.info("Trip agents already ran on thread %s; not restarting.", thread_id)
        return existing
    agents = " ‖ ".join(_AGENT_FOR_TASK[t] for t in requested_tasks(payload.model_dump()))
    print(f"\n[orchestrator] START thread={thread_id}: {agents} (parallel)", flush=True)
    graph.invoke({"payload": payload.model_dump(mode="json")}, thread_config(thread_id))
    return _report(get_trip_agents_outcome(thread_id, graph=graph))


def resume_trip_agents(thread_id: str, answer, *, graph=None) -> TripAgentsOutcome:
    """Answer the pending question shown to the user (``outcome.pending``: the hotel
    agent's first, then the flight agent's). Only that agent's interrupt is resumed;
    another agent still waiting asks its question again afterwards."""
    graph = graph or get_trip_graph()
    current = get_trip_agents_outcome(thread_id, graph=graph)
    if current is None:
        raise CheckpointNotFound(f"No saved trip agents for thread {thread_id}.")
    if not current.needs_input:              # duplicate submit: nothing to resume
        return current
    agent = "hotel_agent" if current.pending is current.hotel else "flight_agent"
    print(f"\n[orchestrator] RESUME thread={thread_id} ({agent}): answer {answer!r}",
          flush=True)
    graph.invoke(Command(resume={current.interrupt_ids[agent]: answer}),
                 thread_config(thread_id))
    return _report(get_trip_agents_outcome(thread_id, graph=graph))


def record_hotel_cost(thread_id: str, amount: float, currency: str,
                      stars: Optional[float] = None, *, hotel_id: Optional[str] = None,
                      hotel_name: Optional[str] = None, prebook_id: Optional[str] = None,
                      graph=None) -> Optional[dict]:
    """The user held a room (prebook): save the selected hotel and recalculate the
    shared budget state with its verified price.

    Returns the new budget state (None when the trip has no budget). Only a verified
    price should be recorded; a prebook is not a booking.
    """
    graph = graph or get_trip_graph()
    config = thread_config(thread_id)
    snap = graph.get_state(config)
    values = snap.values or {}
    plan = values.get("budget")
    if not values or snap.next:              # never ran, or the agents are still running
        return plan
    update: dict = {}
    if hotel_id or prebook_id:
        update["selected_hotel"] = {"hotel_id": hotel_id, "hotel_name": hotel_name,
                                    "stars": stars, "prebook_id": prebook_id,
                                    "price": amount, "currency": currency}
    new = plan
    if plan:
        changes = {"hotel_cost": amount, "hotel_cost_currency": currency}
        if stars is not None:
            changes["hotel_stars"] = stars
        new = update["budget"] = budgeting.replan(plan, **changes)
        print(f"[orchestrator] budget: hotel {budgeting.money(amount, currency)} verified, "
              f"remaining {budgeting.money(new['remaining'], new['currency'])}", flush=True)
    if update:
        graph.update_state(config, update, as_node="aggregate")
    return new


def record_flight_cost(thread_id: str, amount: float, currency: str, *,
                       offer_id: Optional[str] = None, prebook_id: Optional[str] = None,
                       flight_number: Optional[str] = None, route: Optional[str] = None,
                       graph=None) -> Optional[dict]:
    """The user held a flight fare (prebook): save the selected flight and recalculate
    the shared budget state with its verified price (whole journey, all travellers).

    Returns the new budget state (None when the trip has no budget). A prebook is not
    a booking.
    """
    graph = graph or get_trip_graph()
    config = thread_config(thread_id)
    snap = graph.get_state(config)
    values = snap.values or {}
    plan = values.get("budget")
    if not values or snap.next:              # never ran, or the agents are still running
        return plan
    update: dict = {"selected_flight": {"offer_id": offer_id, "prebook_id": prebook_id,
                                        "flight_number": flight_number, "route": route,
                                        "price": amount, "currency": currency}}
    new = plan
    if plan:
        new = update["budget"] = budgeting.replan(plan, flight_cost=amount,
                                                  flight_cost_currency=currency)
        print(f"[orchestrator] budget: flights {budgeting.money(amount, currency)} verified, "
              f"remaining {budgeting.money(new['remaining'], new['currency'])}", flush=True)
    graph.update_state(config, update, as_node="aggregate")
    return new
