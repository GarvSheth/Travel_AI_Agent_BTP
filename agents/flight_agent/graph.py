"""Compiled LangGraph flight workflow and its public entry points.

    search_flights_for_trip(request)          start a run (new thread id)
    resume_flight_search(thread_id, answer)   answer the pending question, continue

Inside the trip orchestrator the graph is compiled with ``as_subgraph=True`` and runs
on the conversation's thread in its own nested namespace
(``workflow:orchestrator|flight_agent:<task>``); standalone runs checkpoint to
MongoDB in ``workflow:flight``.

Both return a FlightWorkflowOutcome: either a question to show the user
(status "needs_input") or the finished result / error. Nothing blocks waiting
for the user: the graph pauses at an interrupt, its state lives in the
checkpointer under the thread id, and a later call resumes it.
"""
from __future__ import annotations

import logging
import threading
import uuid
from dataclasses import dataclass, field

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from .agent import (
    FlightRecommendationResult,
    FlightSearchRequest,
    RecommendedFlight,
)
from .nodes import FlightWorkflowNodes
from .state import FlightState

logger = logging.getLogger(__name__)


# ── Routing ──────────────────────────────────────────────────────────────────

def route_after_clarify(state: FlightState) -> str:
    return "collect_preference_answer" if state.get("clarification_required") else "search_flights"


def route_after_search(state: FlightState) -> str:
    ok = not state.get("error") and bool(state.get("raw_offers"))
    return "rank_flights" if ok else "prepare_output"


def build_flight_graph(client=None, llm=None, checkpointer=None, as_subgraph: bool = False):
    """Compile the workflow. A checkpointer is required for the clarification interrupt.

    ``as_subgraph=True`` compiles without one so that, inside the trip orchestrator,
    the graph inherits the parent's checkpointer (same thread, own namespace).
    """
    n = FlightWorkflowNodes(client=client, llm=llm)
    g = StateGraph(FlightState)

    g.add_node("clarify_flight_preferences", n.clarify_flight_preferences_node)
    g.add_node("collect_preference_answer", n.collect_preference_answer_node)
    g.add_node("search_flights", n.search_flights_node)
    g.add_node("rank_flights", n.rank_flights_node)
    g.add_node("prepare_output", n.prepare_output_node)

    g.add_edge(START, "clarify_flight_preferences")
    g.add_conditional_edges(
        "clarify_flight_preferences", route_after_clarify,
        ["collect_preference_answer", "search_flights"],
    )
    g.add_edge("collect_preference_answer", "clarify_flight_preferences")
    g.add_conditional_edges(
        "search_flights", route_after_search,
        ["rank_flights", "prepare_output"],
    )
    g.add_edge("rank_flights", "prepare_output")
    g.add_edge("prepare_output", END)

    if as_subgraph:
        return g.compile()
    return g.compile(checkpointer=checkpointer or MemorySaver())


_default_graph = None
_lock = threading.Lock()


def get_flight_graph():
    """Process-wide graph checkpointed to MongoDB (raises CheckpointerUnavailable)."""
    global _default_graph
    with _lock:
        if _default_graph is None:
            from services.checkpointing import workflow_checkpointer
            _default_graph = build_flight_graph(checkpointer=workflow_checkpointer("flight"))
        return _default_graph


# ── Public interface ─────────────────────────────────────────────────────────

@dataclass
class FlightWorkflowOutcome:
    thread_id: str
    status: str                                    # "needs_input" | "complete" | "error"
    question: str | None = None
    result: FlightRecommendationResult | None = None
    error: str | None = None
    input_kind: str = "text"                       # free-text answer (same shape as the
    options: list = field(default_factory=list)    # hotel outcome, for the frontends)

    @property
    def needs_input(self) -> bool:
        return self.status == "needs_input"


def initial_state(request: FlightSearchRequest) -> FlightState:
    # names are kept as written: only an uppercase 3-letter input is taken as an IATA
    # code, so "Goa" is looked up instead of becoming GOA (Genoa)
    return {
        "origin": request.origin.strip(),
        "destination": request.destination.strip(),
        "departure_date": request.departure_date,
        "return_date": request.return_date,
        "num_passengers": max(request.num_passengers, 1),
        "budget": request.budget,
        "currency": (request.currency or "").upper() or None,
        "preferences": request.preferences,
        "cabin_class": request.cabin_class,
        "max_stops": request.max_stops,
        "preferred_departure_period": request.preferred_departure_period,
        "clarification_attempts": 0,
        "clarification_history": [],
        "warnings": [],
        "error": None,
    }


_initial_state = initial_state


def outcome_from_values(thread_id: str, values: dict) -> FlightWorkflowOutcome:
    interrupts = values.get("__interrupt__")
    if interrupts:
        return FlightWorkflowOutcome(
            thread_id, "needs_input",
            question=interrupts[0].value["question"],
        )
    if values.get("error"):
        return FlightWorkflowOutcome(thread_id, "error", error=values["error"])

    result = FlightRecommendationResult(
        flights=[RecommendedFlight(**f) for f in (values.get("recommended_flights") or [])],
        candidates_found=values.get("candidates_found") or 0,
        warnings=list(values.get("warnings") or []),
        budget=values.get("budget"),
        currency=values.get("currency"),
        num_passengers=values.get("num_passengers") or 1,
    )
    return FlightWorkflowOutcome(thread_id, "complete", result=result)


def search_flights_for_trip(
    request: FlightSearchRequest,
    *,
    thread_id: str | None = None,
    graph=None,
) -> FlightWorkflowOutcome:
    """Start the flight workflow; may stop early with a preference question."""
    graph = graph or get_flight_graph()
    thread_id = thread_id or uuid.uuid4().hex
    logger.info("Flight workflow start (thread %s): %s → %s", thread_id, request.origin, request.destination)
    values = graph.invoke(initial_state(request), _config(thread_id))
    return outcome_from_values(thread_id, values)


def resume_flight_search(
    thread_id: str,
    answer: str,
    *,
    graph=None,
) -> FlightWorkflowOutcome:
    """Resume a paused workflow on the same thread with the user's answer."""
    graph = graph or get_flight_graph()
    logger.info("Flight workflow resume (thread %s): %r", thread_id, answer)
    values = graph.invoke(Command(resume=answer), _config(thread_id))
    return outcome_from_values(thread_id, values)


def _config(thread_id: str) -> dict:
    from services.checkpointing import thread_config
    return thread_config(thread_id)
