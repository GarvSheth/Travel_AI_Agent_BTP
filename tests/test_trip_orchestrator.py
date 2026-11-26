"""Trip orchestrator: hotel + itinerary agents in parallel on one thread.

Real hotel and itinerary graphs; Nuitee, the geocoder, the weather tool and both
LLMs are faked. A Barrier proves the two branches run at the same time.
"""
import threading

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agents.flight_agent import build_flight_graph
from agents.hotel_agent import build_hotel_graph
from agents.itinerary_agent import WeatherDay, WeatherError, build_itinerary_graph
from schemas.trip_schema import OrchestratorInput, TripExtraction
from services.checkpointing import CheckpointNotFound, NamespacedCheckpointSaver
from services.geocoding import GeoLocation
from tests.test_hotel_pipeline import MUMBAI as _M, FakeRankingLLM, client, geo, make_hotel  # noqa: F401
from tests.test_flight_agent import FakeFlightClient, FakeFlightLLM
from tests.test_itinerary_agent import FakeLLM, plan
from workflows.trip_orchestrator import (
    build_trip_graph,
    get_trip_agents_outcome,
    resume_trip_agents,
    start_trip_agents,
)

# the trip payload has no country, so the hotel agent takes it from the geocoder
MUMBAI = GeoLocation(_M.latitude, _M.longitude, _M.display_name, "IN")

PAYLOAD = OrchestratorInput(original_prompt="Mumbai trip", trip_extraction=TripExtraction(
    destination="Mumbai", origin="Pune", departure_date="2026-11-14", return_date="2026-11-16",
    duration_min_days=3, duration_max_days=3, num_travelers=2, budget=40000, currency="INR",
    interests=["food"]))


class Weather:
    def __init__(self, error=None, barrier=None):
        self.error, self.barrier, self.calls = error, barrier, 0

    def __call__(self, lat, lon, dates):
        self.calls += 1
        if self.barrier:
            self.barrier.wait()          # only passes if the hotel agent is running too
        if self.error:
            raise self.error
        return [WeatherDay(d, "Clear sky", 0, 31.0, 22.0, 5, 0.0) for d in dates]


class BarrierHotelLLM(FakeRankingLLM):
    def __init__(self, barrier, **kw):
        super().__init__(**kw)
        self.barrier = barrier

    def structured_output(self, messages, system="", schema=None):
        if self.barrier is not None:
            barrier, self.barrier = self.barrier, None
            barrier.wait()               # only passes if the itinerary agent is running too
        return super().structured_output(messages, system, schema)


def mumbai(query, country_code=None):
    return MUMBAI if query.startswith("Mumbai") or query == "Mumbai" else None


class Setup:
    def __init__(self, client, geo, *, hotels=3, geo_map=None, hotel_llm=None,
                 itin_llm=None, weather=None, base=None, flight_client=None,
                 flight_llm=None):
        self.c, self.session = client(hotels=[make_hotel(i) for i in range(1, hotels + 1)])
        geo({"Mumbai": MUMBAI} if geo_map is None else geo_map)
        self.hotel_llm = hotel_llm or FakeRankingLLM()
        self.itin_llm = itin_llm or FakeLLM(plan(days=3))
        self.weather = weather or Weather()
        self.base = base or InMemorySaver()
        self.flight_client = flight_client or FakeFlightClient()
        self.flight_llm = flight_llm or FakeFlightLLM()

    def graph(self):
        """A fresh 'process': new compiled graphs over the same checkpoint storage."""
        return build_trip_graph(
            hotel_graph=build_hotel_graph(client=self.c, llm=self.hotel_llm, as_subgraph=True),
            itinerary_graph=build_itinerary_graph(llm=self.itin_llm, weather_fn=self.weather,
                                                  locate_fn=mumbai),
            flight_graph=build_flight_graph(client=self.flight_client, llm=self.flight_llm,
                                            as_subgraph=True),
            checkpointer=NamespacedCheckpointSaver(self.base, "workflow:orchestrator"))


def answer_for(pending):
    if pending.input_kind == "star_rating":
        return []
    return "economy, any stops" if pending.question.startswith("Economy") else "anywhere central"


def finish_hotel(thread, graph):
    """Answer every pending question (hotel and/or flight) until all agents are done."""
    out = get_trip_agents_outcome(thread, graph=graph)
    while out.needs_input:
        out = resume_trip_agents(thread, answer_for(out.pending), graph=graph)
    return out


def test_both_agents_run_in_parallel_and_itinerary_does_not_wait_for_the_user(client, geo):
    barrier = threading.Barrier(2, timeout=5)
    s = Setup(client, geo, hotel_llm=BarrierHotelLLM(barrier), weather=Weather(barrier=barrier))
    out = start_trip_agents(PAYLOAD, "conv-1", graph=s.graph())

    assert not barrier.broken                         # both reached it at the same time
    assert out.needs_input and out.hotel.input_kind == "star_rating"   # hotel asks the user
    assert out.itinerary is not None                  # ... itinerary already finished
    assert s.weather.calls == 1 and len(s.itin_llm.calls) == 1   # weather tool used by the agent


def test_resume_continues_only_the_hotel_branch(client, geo):
    s = Setup(client, geo)
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-2", graph=graph)
    out = finish_hotel("conv-2", graph)

    assert out.complete and out.hotel.status == "complete"
    assert [h.name for h in out.hotel.result.hotels][:2] == ["Hotel 1", "Hotel 2"]
    assert len(out.itinerary.days) == 3 and out.itinerary.weather_status == "available"
    assert len(s.itin_llm.calls) == 1 and s.weather.calls == 1   # itinerary not re-run


def test_hotel_failure_keeps_the_itinerary(client, geo):
    s = Setup(client, geo, geo_map={})                # city can't be geocoded -> hotel error
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-3", graph=graph)
    out = finish_hotel("conv-3", graph)
    assert out.hotel.status == "error" and "Could not find coordinates" in out.hotel.error
    assert out.itinerary is not None and out.itinerary_error is None


def test_itinerary_failure_keeps_the_hotels(client, geo):
    s = Setup(client, geo, itin_llm=FakeLLM(error=RuntimeError("quota exceeded")))
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-4", graph=graph)
    out = finish_hotel("conv-4", graph)
    assert out.hotel.status == "complete" and out.hotel.result.hotels
    assert out.itinerary is None and "quota exceeded" in out.itinerary_error


def test_weather_failure_still_gives_itinerary(client, geo):
    s = Setup(client, geo, weather=Weather(error=WeatherError("down")))
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-5", graph=graph)
    out = finish_hotel("conv-5", graph)
    assert out.itinerary is not None and out.itinerary.weather_status == "unavailable"
    assert s.itin_llm.calls[0]["payload"]["weather_available"] is False


def test_one_thread_with_nested_namespaces_and_restart(client, geo):
    s = Setup(client, geo)
    start_trip_agents(PAYLOAD, "conv-6", graph=s.graph())
    stored = sorted(s.base.storage["conv-6"].keys())
    assert stored[0] == "workflow:orchestrator"
    assert any(ns.startswith("workflow:orchestrator|hotel_agent:") for ns in stored)
    assert any(ns.startswith("workflow:orchestrator|itinerary_agent:") for ns in stored)
    assert set(s.base.storage) == {"conv-6"}          # no extra thread for the agents

    restarted = s.graph()                              # new process, same storage
    pending = get_trip_agents_outcome("conv-6", graph=restarted)
    assert pending.needs_input and pending.itinerary is not None
    out = finish_hotel("conv-6", restarted)
    assert out.complete and len(s.itin_llm.calls) == 1


def test_start_is_idempotent_and_missing_thread_is_reported(client, geo):
    s = Setup(client, geo)
    graph = s.graph()
    first = start_trip_agents(PAYLOAD, "conv-7", graph=graph)
    again = start_trip_agents(PAYLOAD, "conv-7", graph=graph)   # rerun / duplicate
    assert again.hotel.question == first.hotel.question
    assert len(s.itin_llm.calls) == 1
    with pytest.raises(CheckpointNotFound):
        resume_trip_agents("never-started", "x", graph=graph)
    assert get_trip_agents_outcome("never-started", graph=graph) is None


# ── Only the requested agents start ─────────────────────────────────────────────

def payload(*tasks):
    return PAYLOAD.model_copy(update={"requested_tasks": list(tasks)})


def test_only_itinerary_requested_runs_only_the_itinerary_agent(client, geo):
    s = Setup(client, geo)
    out = start_trip_agents(payload("itinerary"), "conv-t1", graph=s.graph())
    assert out.complete and out.hotel is None and out.flights is None
    assert out.itinerary is not None and out.requested_tasks == ["itinerary"]
    assert s.hotel_llm.clarify_calls == [] and s.session.calls == []      # hotel agent idle


def test_only_accommodation_requested_runs_only_the_hotel_agent(client, geo):
    s = Setup(client, geo)
    graph = s.graph()
    first = start_trip_agents(payload("accommodation"), "conv-t2", graph=graph)
    assert first.needs_input and first.itinerary is None
    out = finish_hotel("conv-t2", graph)
    assert out.hotel.status == "complete" and out.itinerary is None
    assert s.itin_llm.calls == [] and s.weather.calls == 0                 # itinerary idle


def test_flights_with_itinerary(client, geo):
    s = Setup(client, geo)
    graph = s.graph()
    first = start_trip_agents(payload("flights", "itinerary"), "conv-t3", graph=graph)
    assert first.hotel is None and first.itinerary is not None     # itinerary already done
    assert first.needs_input and first.pending is first.flight      # the flight agent asks
    assert first.flights is None and s.flight_client.searches == []

    out = finish_hotel("conv-t3", graph)
    assert out.complete and out.flight.status == "complete"
    r = out.flight.result
    assert [f.flight_number for f in r.flights] == ["AI101", "AI102", "AI103"]
    assert r.flights[0].trip_type == "round_trip" and r.flights[0].return_flight_number == "AI201"
    assert s.session.calls == [] and len(s.itin_llm.calls) == 1   # no hotel API; itinerary once


def test_all_three_tasks_run_together_and_questions_are_answered_one_at_a_time(client, geo):
    barrier = threading.Barrier(2, timeout=5)
    s = Setup(client, geo, hotel_llm=BarrierHotelLLM(barrier), weather=Weather(barrier=barrier))
    graph = s.graph()
    first = start_trip_agents(payload("flights", "accommodation", "itinerary"), "conv-t4",
                              graph=graph)
    assert not barrier.broken and first.itinerary is not None
    # both the hotel and the flight agent wait; the hotel question is shown first
    assert first.hotel.needs_input and first.flight.needs_input
    assert first.pending is first.hotel and set(first.interrupt_ids) == {"hotel_agent",
                                                                       "flight_agent"}

    # answering the hotel question doesn't touch the flight agent's question
    second = resume_trip_agents("conv-t4", answer_for(first.pending), graph=graph)
    assert second.flight.needs_input and second.flight.question == first.flight.question
    assert s.flight_client.searches == []

    out = finish_hotel("conv-t4", graph)
    assert out.hotel.status == "complete" and out.flight.status == "complete"
    assert set(out.completed_tasks) == {"flights", "accommodation", "itinerary"}
    assert len(s.itin_llm.calls) == 1 and len(s.flight_llm.rank_calls) == 1


def test_flight_agent_gets_the_flight_allocation_not_the_total_budget(client, geo):
    s = Setup(client, geo, flight_llm=FakeFlightLLM(clear=True))
    out = start_trip_agents(payload("flights"), "conv-flights-budget", graph=s.graph())
    assert out.complete and out.flight.status == "complete"
    assert out.budget["flight_allocation"] == 12000 and out.budget["remaining"] == 28000
    assert (out.flights["budget"], out.flights["currency"]) == (12000, "INR")
    # round-trip offers are ranked against the whole-journey allocation, in INR
    assert [(c["budget"], c["budget_currency"]) for c in s.flight_llm.rank_calls] == [
        (12000.0, "INR")]
    assert all(c["currency"] == "INR" for c in s.flight_client.searches)


def test_flight_failure_keeps_the_other_results(client, geo):
    s = Setup(client, geo, flight_llm=FakeFlightLLM(clear=True),
              flight_client=FakeFlightClient())
    s.flight_client.CODES = {}                       # cities can't be resolved
    out = start_trip_agents(payload("flights", "itinerary"), "conv-t5", graph=s.graph())
    assert out.flight.status == "error" and "Pune" in out.flight.error
    assert out.itinerary is not None and "flights" in out.completed_tasks


def test_shared_budget_state_guides_the_itinerary_and_takes_the_verified_hotel_cost(client, geo):
    from workflows.trip_orchestrator import record_hotel_cost

    s = Setup(client, geo)                       # 40,000 INR, accommodation + itinerary
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-budget", graph=graph)
    # star category not known yet -> default 40% reserved for the hotel
    assert s.itin_llm.calls[0]["payload"]["trip"]["spending_budget"] == 24000

    out = finish_hotel("conv-budget", graph)     # "no preference" stars
    plan = out.budget
    assert (plan["total"], plan["hotel_allocation"], plan["flight_allocation"]) == (40000, 16000, None)
    assert plan["estimated_other"] == (600 + 50 + 300) * 3 * 2    # itinerary estimates x 2 people
    assert all(h.price_verified and h.budget["status"] == "within" for h in out.hotel.result.hotels)

    new = record_hotel_cost("conv-budget", 17500, "INR", 4.0, graph=graph)
    assert new["hotel_cost"] == 17500 and new["remaining"] == 22500
    assert get_trip_agents_outcome("conv-budget", graph=graph).budget == new   # saved


# ── Central shared TripState ─────────────────────────────────────────────────

from services.checkpointing import thread_config  # noqa: E402
from workflows.trip_orchestrator.state import (  # noqa: E402
    HOTEL_RESULT_KEYS,
    OwnershipError,
    flight_view,
    hotel_view,
    itinerary_view,
    merge_tasks,
    owned,
)


def parent_values(graph, thread):
    return graph.get_state(thread_config(thread)).values


def private_values(s, thread, agent):
    """An agent's own (subgraph) state, from its nested checkpoint namespace."""
    ns = next(n for n in s.base.storage[thread] if n.startswith(f"workflow:orchestrator|{agent}:"))
    saved = s.base.get_tuple({"configurable": {"thread_id": thread, "checkpoint_ns": ns}})
    return saved.checkpoint["channel_values"]


def test_agents_read_their_view_of_the_shared_state():
    payload = PAYLOAD.model_copy(update={"requested_tasks": ["flights", "accommodation",
                                                            "itinerary"]}).model_dump(mode="json")
    budget = {"total": 40000.0, "currency": "INR", "flight_allocation": 12000.0,
              "remaining": 12000.0}
    state = {"payload": payload, "budget": budget}

    hotel = hotel_view(state)
    assert (hotel.city, hotel.adults, hotel.trip_budget, hotel.budget_currency) == (
        "Mumbai", 2, 40000.0, "INR")
    assert (hotel.stay.check_in, hotel.stay.check_out) == ("2026-11-14", "2026-11-16")

    itin = itinerary_view(state)
    assert (itin.destination, itin.travellers, itin.interests) == ("Mumbai", 2, ["food"])
    assert itin.spending_budget == 12000.0               # what the shared budget leaves

    flight = flight_view(state)
    assert (flight.origin, flight.destination, flight.num_passengers) == ("Pune", "Mumbai", 2)
    assert (flight.budget, flight.currency) == (12000.0, "INR")      # allocation, not 40,000

    no_budget = {"payload": payload, "budget": None}
    assert hotel_view(no_budget).trip_budget is None and itinerary_view(no_budget).spending_budget is None
    assert flight_view(no_budget).budget is None and flight_view(no_budget).currency == "INR"


def test_each_agent_keeps_its_private_state_and_the_parent_only_gets_results(client, geo):
    s = Setup(client, geo)
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-s1", graph=graph)

    hotel_private = private_values(s, "conv-s1", "hotel_agent")
    assert hotel_private["city"] == "Mumbai" and "clarification_history" in hotel_private
    assert hotel_private["budget"] == {"total": 40000.0, "currency": "INR"}   # from TripState
    itin_private = private_values(s, "conv-s1", "itinerary_agent")
    assert itin_private["request"]["spending_budget"] == 24000      # from TripState's budget
    assert itin_private["weather"] and itin_private["plan"]           # tool data, raw LLM plan

    finish_hotel("conv-s1", graph)
    parent = parent_values(graph, "conv-s1")
    assert set(parent["hotel"]) <= set(HOTEL_RESULT_KEYS)           # no raw search list
    private_only = {"hotels", "ranked_hotels", "clarification_history", "facilities", "city",
                    "request", "weather", "plan"}
    assert not private_only & set(parent) and not private_only & set(parent["hotel"])


def test_parallel_branches_record_completion_through_the_reducer(client, geo):
    s = Setup(client, geo)
    graph = s.graph()
    first = start_trip_agents(payload("flights", "accommodation", "itinerary"), "conv-s2",
                              graph=graph)
    # the itinerary wrote in the same superstep the hotel and flight agents paused in
    assert first.completed_tasks == ["itinerary"]
    assert set(first.pending_tasks) == {"accommodation", "flights"}
    assert first.status == "awaiting_input"
    assert first.initial_budget == first.budget

    out = finish_hotel("conv-s2", graph)
    assert set(out.completed_tasks) == {"flights", "accommodation", "itinerary"}
    assert out.pending_tasks == [] and out.status == "complete"
    # aggregate saw every branch's result: the budget now has the itinerary's estimate
    assert out.budget["estimated_other"] is not None and out.initial_budget["estimated_other"] is None


def test_failed_agent_is_still_completed_and_others_keep_their_results(client, geo):
    s = Setup(client, geo, geo_map={})                # hotel fails
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-s3", graph=graph)
    out = finish_hotel("conv-s3", graph)
    assert out.hotel.status == "error" and out.itinerary is not None
    assert set(out.completed_tasks) == {"accommodation", "itinerary"} and out.status == "complete"


def test_merge_tasks_is_an_ordered_union():
    assert merge_tasks(None, ["itinerary"]) == ["itinerary"]
    assert merge_tasks(["itinerary"], ["flights", "itinerary"]) == ["itinerary", "flights"]


def test_nodes_may_only_write_the_fields_they_own():
    assert owned("flight_agent", lambda s: {"flights": {}})({}) == {"flights": {}}
    with pytest.raises(OwnershipError):
        owned("flight_agent", lambda s: {"hotel": {}})({})
    with pytest.raises(OwnershipError):
        owned("itinerary_agent", lambda s: {"budget": {}})({})


def test_selected_hotel_is_recorded_in_the_shared_state(client, geo):
    from workflows.trip_orchestrator import record_hotel_cost

    s = Setup(client, geo)
    graph = s.graph()
    start_trip_agents(PAYLOAD, "conv-s4", graph=graph)
    finish_hotel("conv-s4", graph)
    record_hotel_cost("conv-s4", 17500, "INR", 4.0, hotel_id="h1", hotel_name="Hotel 1",
                      prebook_id="pb-1", graph=graph)

    out = get_trip_agents_outcome("conv-s4", graph=s.graph())       # after a restart
    assert out.selected_hotel == {"hotel_id": "h1", "hotel_name": "Hotel 1", "stars": 4.0,
                                  "prebook_id": "pb-1", "price": 17500, "currency": "INR"}
    assert out.budget["hotel_cost"] == 17500 and out.initial_budget["hotel_cost"] is None


def test_selected_hotel_is_recorded_without_a_trip_budget(client, geo):
    from workflows.trip_orchestrator import record_hotel_cost

    s = Setup(client, geo)
    graph = s.graph()
    no_budget = PAYLOAD.model_copy(update={"trip_extraction": PAYLOAD.trip_extraction.model_copy(
        update={"budget": None})})
    start_trip_agents(no_budget, "conv-s5", graph=graph)
    finish_hotel("conv-s5", graph)
    assert record_hotel_cost("conv-s5", 9000, "INR", hotel_id="h2", graph=graph) is None
    out = get_trip_agents_outcome("conv-s5", graph=graph)
    assert out.budget is None and out.selected_hotel["hotel_id"] == "h2"


def test_held_flight_fare_is_recorded_in_the_shared_state(client, geo):
    from workflows.trip_orchestrator import record_flight_cost

    s = Setup(client, geo, flight_llm=FakeFlightLLM(clear=True))
    graph = s.graph()
    start_trip_agents(payload("flights", "itinerary"), "conv-s6", graph=graph)
    new = record_flight_cost("conv-s6", 11000.0, "INR", offer_id="PNQ-BOM-1", prebook_id="pb-9",
                             flight_number="AI101", route="PNQ → BOM", graph=graph)
    assert new["flight_cost"] == 11000.0 and new["remaining"] == 29000.0   # 40,000 - 11,000

    out = get_trip_agents_outcome("conv-s6", graph=s.graph())       # after a restart
    assert out.selected_flight == {"offer_id": "PNQ-BOM-1", "prebook_id": "pb-9",
                                   "flight_number": "AI101", "route": "PNQ → BOM",
                                   "price": 11000.0, "currency": "INR"}
    assert out.budget == new and out.initial_budget["flight_cost"] is None
