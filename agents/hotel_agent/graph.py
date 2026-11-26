"""Compiled LangGraph hotel workflow and its public entry points.

    search_hotels(request, thread_id=)  start a run on the conversation's thread
    resume_hotel_search(thread_id, a)   answer the pending question, continue
    get_hotel_outcome(thread_id)        current outcome from the saved checkpoint

Both return a HotelWorkflowOutcome: either a question to show the user
(status "needs_input") or the finished result / error. Nothing blocks waiting
for the user: the graph pauses at an interrupt, its state lives in the
checkpointer under the thread id, and a later call resumes it.

The app-wide graph (``get_hotel_graph``) checkpoints to MongoDB under the
conversation's shared thread id, in the ``workflow:hotel`` namespace
(services/checkpointing.py), so a paused search survives restarts.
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
    HotelRecommendationResult,
    HotelSearchRequest,
    RecommendedHotel,
    ResolvedLocation,
    StayDetails,
    rooms_for_adults,
    stay_from_state,
)
from .nodes import HotelWorkflowNodes
from .state import HotelState
from .trace import print_input, print_outcome, print_resume, traced

logger = logging.getLogger(__name__)


# ── Routing ──────────────────────────────────────────────────────────────────

def route_after_clarify(state: HotelState) -> str:
    return "collect_location_answer" if state.get("clarification_required") else "confirm_usual_stars"


def route_after_resolve(state: HotelState) -> str:
    ok = not state.get("error") and state.get("latitude") is not None
    return "search_hotels" if ok else "prepare_output"


def route_after_search(state: HotelState) -> str:
    return "load_facilities" if state.get("hotels") and not state.get("error") else "prepare_output"


def route_after_rank(state: HotelState) -> str:
    return "verify_prices" if state.get("ranked_hotels") and not state.get("error") else "prepare_output"


def route_after_verify(state: HotelState) -> str:
    return "get_hotel_details" if state.get("ranked_hotels") else "prepare_output"


def build_hotel_graph(client=None, llm=None, checkpointer=None, as_subgraph: bool = False):
    """Compile the workflow. A checkpointer is required for the clarification interrupt.

    ``as_subgraph=True`` compiles without one so that, inside the trip orchestrator,
    the graph inherits the parent's checkpointer (same thread, own namespace).
    """
    n = HotelWorkflowNodes(client=client, llm=llm)
    g = StateGraph(HotelState)
    g.add_node("clarify_accommodation_location", traced("clarify_accommodation_location", n.clarify_accommodation_location_node))
    g.add_node("collect_location_answer", traced("collect_location_answer", n.collect_location_answer_node))
    g.add_node("confirm_usual_stars", traced("confirm_usual_stars", n.confirm_usual_stars_node))
    g.add_node("clarify_star_rating", traced("clarify_star_rating", n.clarify_star_rating_node))
    g.add_node("resolve_location", traced("resolve_location", n.resolve_location_node))
    g.add_node("search_hotels", traced("search_hotels", n.search_hotels_node))
    g.add_node("load_facilities", traced("load_facilities", n.load_facilities_node))
    g.add_node("rank_hotels", traced("rank_hotels", n.rank_hotels_node))
    g.add_node("verify_prices", traced("verify_prices", n.verify_prices_node))
    g.add_node("get_hotel_details", traced("get_hotel_details", n.get_hotel_details_node))
    g.add_node("prepare_output", traced("prepare_output", n.prepare_output_node))

    g.add_edge(START, "clarify_accommodation_location")
    g.add_conditional_edges("clarify_accommodation_location", route_after_clarify,
                            ["collect_location_answer", "confirm_usual_stars"])
    g.add_edge("confirm_usual_stars", "clarify_star_rating")
    g.add_edge("collect_location_answer", "clarify_accommodation_location")
    g.add_edge("clarify_star_rating", "resolve_location")
    g.add_conditional_edges("resolve_location", route_after_resolve,
                            ["search_hotels", "prepare_output"])
    g.add_conditional_edges("search_hotels", route_after_search,
                            ["load_facilities", "prepare_output"])
    g.add_edge("load_facilities", "rank_hotels")
    g.add_conditional_edges("rank_hotels", route_after_rank,
                            ["verify_prices", "prepare_output"])
    g.add_conditional_edges("verify_prices", route_after_verify,
                            ["get_hotel_details", "prepare_output"])
    g.add_edge("get_hotel_details", "prepare_output")
    g.add_edge("prepare_output", END)
    if as_subgraph:
        return g.compile()
    return g.compile(checkpointer=checkpointer or MemorySaver())


_default_graph = None
_lock = threading.Lock()


def get_hotel_graph():
    """Process-wide graph checkpointed to MongoDB (raises CheckpointerUnavailable)."""
    global _default_graph
    with _lock:
        if _default_graph is None:
            from services.checkpointing import workflow_checkpointer
            _default_graph = build_hotel_graph(checkpointer=workflow_checkpointer("hotel"))
        return _default_graph


# ── Public interface ─────────────────────────────────────────────────────────

@dataclass
class HotelWorkflowOutcome:
    thread_id: str
    status: str                                   # "needs_input" | "complete" | "error"
    question: str | None = None
    input_kind: str = "text"      # "text" | "star_rating" (pick from options)
                                  # | "star_confirm" (yes/no to the usual stars in options)
    options: list[float] = field(default_factory=list)
    result: HotelRecommendationResult | None = None
    error: str | None = None

    @property
    def needs_input(self) -> bool:
        return self.status == "needs_input"


def _initial_state(request: HotelSearchRequest) -> HotelState:
    return {
        "city": request.city.strip(),
        "country_code": (request.country_code or "").strip().upper(),
        "location": (request.location or "").strip() or None,
        "preferences": request.preferences,
        "mandatory_requirements": list(request.mandatory_requirements),
        "vibe": request.vibe,
        "star_rating": request.star_rating or None,   # None -> graph asks
        "usual_stars": list(request.usual_stars or []) or None,
        "min_rating": request.min_rating,
        "radius": request.radius,
        "adults": request.adults or (request.stay.adults if request.stay else None),
        "stay": ({"check_in": request.stay.check_in, "check_out": request.stay.check_out,
                  "currency": request.stay.currency} if request.stay else None),
        "budget": ({"total": request.trip_budget,
                    "currency": (request.budget_currency or "").upper() or None}
                   if request.trip_budget else None),
        "clarification_attempts": 0,
        "clarification_history": [],
        "warnings": [],
        "error": None,
    }


_stay = stay_from_state


def hotel_budget(values: dict) -> dict | None:
    """The hotel budget shown with the results: allocation per allowed star category."""
    from services import budget as budgeting
    trip = values.get("budget") or {}
    total = trip.get("total")
    if not total:
        return None
    stars = values.get("star_rating") or []
    categories = sorted(set(stars)) or [None]
    return {"total": total, "currency": trip.get("currency"),
            "allocations": [{"stars": s, "share": budgeting.hotel_share(s),
                             "amount": budgeting.hotel_allocation(total, s)}
                            for s in categories]}


def _outcome(thread_id: str, values: dict) -> HotelWorkflowOutcome:
    interrupts = values.get("__interrupt__")
    if interrupts:
        value = interrupts[0].value
        return HotelWorkflowOutcome(thread_id, "needs_input", question=value["question"],
                                    input_kind=value.get("kind", "text"),
                                    options=list(value.get("options") or []))
    if values.get("error"):
        return HotelWorkflowOutcome(thread_id, "error", error=values["error"])

    location = None
    if values.get("latitude") is not None:
        location = ResolvedLocation(values["latitude"], values["longitude"],
                                    values.get("location_label") or "",
                                    values.get("location_source") or "")
    result = HotelRecommendationResult(
        hotels=[RecommendedHotel(**h) for h in values.get("recommended_hotels") or []],
        candidates_found=values.get("candidates_found", 0),
        location=location,
        warnings=list(values.get("warnings") or []),
        stay=_stay(values),
        budget=hotel_budget(values),
    )
    return HotelWorkflowOutcome(thread_id, "complete", result=result)


def _config(thread_id: str) -> dict:
    from services.checkpointing import thread_config
    return thread_config(thread_id)


def search_hotels(request: HotelSearchRequest, *, thread_id: str | None = None,
                  graph=None) -> HotelWorkflowOutcome:
    """Start the hotel workflow; may stop early with a location question.

    Pass the conversation's thread id. If that thread already has a hotel run, its
    current outcome is returned instead of restarting it (safe on reruns).
    """
    graph = graph or get_hotel_graph()
    thread_id = thread_id or uuid.uuid4().hex     # standalone use only; the app passes its own
    existing = get_hotel_outcome(thread_id, graph=graph)
    if existing is not None:
        logger.info("Hotel workflow already exists on thread %s; not restarting.", thread_id)
        return existing
    logger.info("Hotel workflow start (thread %s): %s", thread_id, request)
    initial = _initial_state(request)
    print_input(thread_id, initial)
    outcome = _outcome(thread_id, graph.invoke(initial, _config(thread_id)))
    print_outcome(outcome)
    return outcome


def get_hotel_outcome(thread_id: str, *, graph=None) -> HotelWorkflowOutcome | None:
    """Outcome of the saved hotel run on this thread, or None if it never started."""
    graph = graph or get_hotel_graph()
    snap = graph.get_state(_config(thread_id))
    if not snap.values:
        return None
    interrupts = [i for task in snap.tasks for i in task.interrupts]
    if interrupts:
        return _outcome(thread_id, {**snap.values, "__interrupt__": interrupts})
    if snap.next:          # stopped mid-run (e.g. the process died): not resumable here
        return HotelWorkflowOutcome(
            thread_id, "error",
            error="The hotel search was interrupted before it finished. Please start a new chat.")
    return _outcome(thread_id, snap.values)


def resume_hotel_search(thread_id: str, answer: str | list[float], *,
                        graph=None) -> HotelWorkflowOutcome:
    """Resume a paused workflow on the same thread with the user's answer
    (text, or a list of star values for the star-category question)."""
    graph = graph or get_hotel_graph()
    logger.info("Hotel workflow resume (thread %s): %r", thread_id, answer)
    current = get_hotel_outcome(thread_id, graph=graph)
    if current is None:
        from services.checkpointing import CheckpointNotFound
        raise CheckpointNotFound(f"No saved hotel search for thread {thread_id}.")
    if not current.needs_input:      # already answered (e.g. duplicate submit): don't re-run
        logger.info("Hotel workflow on thread %s is not waiting for input.", thread_id)
        return current
    print_resume(thread_id, answer)
    outcome = _outcome(thread_id, graph.invoke(Command(resume=answer), _config(thread_id)))
    print_outcome(outcome)
    return outcome


# Public names for the trip orchestrator (workflows/trip_orchestrator), which runs this
# graph as a parallel subgraph and builds the same outcome from its final state.
initial_state = _initial_state
outcome_from_values = _outcome
