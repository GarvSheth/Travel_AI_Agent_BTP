"""LangGraph persistence against MongoDB (throwaway database; skipped if unreachable).

Real MongoDBSaver + the real input-pipeline and hotel graphs; only the LLM, Nuitee
and the geocoder are faked. "Restart" = brand-new saver and graph objects over the
same database, which is what a new process sees.
"""
import os
import uuid

import pytest
from dotenv import dotenv_values
from langgraph.checkpoint.memory import InMemorySaver
from pymongo.errors import PyMongoError

from agents.hotel_agent import build_hotel_graph, get_hotel_outcome, resume_hotel_search, search_hotels
from services import checkpointing
from services.checkpointing import (
    CheckpointerUnavailable,
    CheckpointNotFound,
    InvalidThreadId,
    NamespacedCheckpointSaver,
    thread_config,
    workflow_checkpointer,
)
from services.database import get_db
from tests.test_hotel_pipeline import (  # noqa: F401  (fixtures)
    GATEWAY,
    MUMBAI,
    FakeRankingLLM,
    client,
    geo,
    make_hotel,
    request,
)
from workflows.input_pipeline import build_input_graph, handle_user_message, restore_turn

APP_COLLECTIONS = {"users", "conversations", "messages", "bookings"}
_REQUIRED = {
    "destination": "Mumbai", "origin": "Chennai", "departure_date": "2027-01-10",
    "duration_min_days": 3, "duration_max_days": 3, "num_travelers": 2,
    "budget": 50000, "currency": "INR",
}


@pytest.fixture
def db():
    uri = os.getenv("MONGODB_URI") or dotenv_values(".env").get("MONGODB_URI") or ""
    try:
        database = get_db(uri, f"travel_agent_ckpt_test_{uuid.uuid4().hex[:8]}")
    except PyMongoError:
        database = None
    if database is None:
        pytest.skip("MongoDB not reachable")
    yield database
    database.client.drop_database(database.name)


class App:
    """One 'process': its own MongoDBSaver and compiled graphs over the shared database."""

    def __init__(self, db, nuitee=None, hotel_llm=None):
        from langgraph.checkpoint.mongodb import MongoDBSaver

        checkpointing.reset_for_tests(MongoDBSaver(db.client, db_name=db.name))
        self.input = build_input_graph(checkpointer=workflow_checkpointer("input"))
        self.hotel = (build_hotel_graph(client=nuitee, llm=hotel_llm,
                                        checkpointer=workflow_checkpointer("hotel"))
                      if nuitee is not None else None)


@pytest.fixture(autouse=True)
def _reset_savers():
    yield
    checkpointing.reset_for_tests(None)


def _hotel_setup(client, geo):
    c, _ = client(hotels=[make_hotel(1), make_hotel(2)])
    geo({"Gateway of India, Mumbai": GATEWAY, "Mumbai": MUMBAI})
    llm = FakeRankingLLM(clarify=[
        {"status": "unclear", "question": "Where in Mumbai would you like to stay?"},
        {"status": "specific", "location_query": "Gateway of India"},
    ])
    return c, llm


def _namespaces(db, thread):
    return sorted(db.checkpoints.distinct("checkpoint_ns", {"thread_id": thread}))


# 1-3: input pipeline checkpoints, stored in MongoDB, restored on the next message

def test_conversation_turns_are_checkpointed_and_restored(db, fake_llm):
    fake_llm(extractions=[{"destination": "Mumbai"}, _REQUIRED, {}],
             questions=["Where from, when, budget?", "Any preferences?"])
    thread = "conv-a"

    turn = handle_user_message(App(db).input, thread, "Trip to Mumbai", 0)
    assert turn.question == "Where from, when, budget?"
    assert _namespaces(db, thread) == ["workflow:input"]
    assert db.checkpoints.count_documents({"thread_id": thread}) > 0
    assert db.checkpoint_writes.count_documents({"thread_id": thread}) > 0
    # only the saver's own collections; no application collection was touched
    assert set(db.list_collection_names()) == {"checkpoints", "checkpoint_writes"}
    assert not APP_COLLECTIONS & set(db.list_collection_names())

    restarted = App(db).input                       # new process, same thread
    state = restarted.get_state(thread_config(thread)).values
    assert state["trip_extraction"]["destination"] == "Mumbai"
    assert restore_turn(restarted, thread).question == "Where from, when, budget?"

    turn = handle_user_message(restarted, thread, "Chennai, Jan 10 2027, 2 of us, 50000", 1)
    assert turn.question == "Any preferences?"
    state = restarted.get_state(thread_config(thread)).values
    assert state["trip_extraction"]["origin"] == "Chennai"            # merged with turn 1
    assert state["trip_extraction"]["destination"] == "Mumbai"


def test_rerun_of_a_consumed_turn_does_not_reprocess(db, fake_llm):
    llm = fake_llm(extractions=[{"destination": "Mumbai"}], questions=["When?"])
    app = App(db)
    handle_user_message(app.input, "conv-r", "Trip to Mumbai", 0)
    calls = len(llm.extraction_calls)
    again = handle_user_message(App(db).input, "conv-r", "Trip to Mumbai", 0)   # replayed
    assert again.question == "When?"
    assert len(llm.extraction_calls) == calls


# 4-7: hotel workflow on the same thread, isolated, interrupt + restart + resume

def test_hotel_workflow_shares_thread_but_not_state(db, fake_llm, client, geo):
    fake_llm(extractions=[{"destination": "Mumbai"}], questions=["When?"])
    c, llm = _hotel_setup(client, geo)
    thread = "conv-h"
    app = App(db, c, llm)
    handle_user_message(app.input, thread, "Trip to Mumbai", 0)
    input_before = app.input.get_state(thread_config(thread)).values

    outcome = search_hotels(request(), thread_id=thread, graph=app.hotel)
    assert outcome.needs_input and outcome.thread_id == thread
    assert _namespaces(db, thread) == ["workflow:hotel", "workflow:input"]

    # isolation: neither workflow sees the other's state
    assert app.input.get_state(thread_config(thread)).values == input_before
    hotel_state = app.hotel.get_state(thread_config(thread)).values
    assert "trip_extraction" not in hotel_state and hotel_state["city"] == "Mumbai"
    assert "city" not in input_before


def test_interrupted_hotel_search_survives_rerun_and_restart(db, client, geo):
    c, llm = _hotel_setup(client, geo)
    thread = "conv-i"
    first = App(db, c, llm)
    outcome = search_hotels(request(), thread_id=thread, graph=first.hotel)
    assert outcome.question == "Where in Mumbai would you like to stay?"

    # rerun: starting again on the same thread returns the pending question, no restart
    again = search_hotels(request(), thread_id=thread, graph=first.hotel)
    assert again.needs_input and again.question == outcome.question
    assert len(llm.clarify_calls) == 1

    # restart: new saver + graph; the saved interrupt is restored and resumed
    second = App(db, c, llm)
    restored = get_hotel_outcome(thread, graph=second.hotel)
    assert restored.needs_input and restored.question == outcome.question
    done = resume_hotel_search(thread, "near the Gateway", graph=second.hotel)
    if done.needs_input and done.input_kind == "star_rating":
        done = resume_hotel_search(thread, [], graph=second.hotel)
    assert done.status == "complete" and done.result.location.source == "landmark"

    # duplicate submit after completion: no re-run, same result
    assert resume_hotel_search(thread, "again", graph=second.hotel).status == "complete"
    third = App(db, c, llm)
    final = get_hotel_outcome(thread, graph=third.hotel)
    assert [h.hotel_id for h in final.result.hotels] == [h.hotel_id for h in done.result.hotels]


# 8: two conversations stay separate

def test_two_conversations_are_isolated(db, fake_llm):
    fake_llm(extractions=[{"destination": "Goa"}, {"destination": "Delhi"}],
             questions=["Goa: when?", "Delhi: when?"])
    app = App(db)
    handle_user_message(app.input, "conv-1", "Trip to Goa", 0)
    handle_user_message(app.input, "conv-2", "Trip to Delhi", 0)
    one = app.input.get_state(thread_config("conv-1")).values
    two = app.input.get_state(thread_config("conv-2")).values
    assert one["trip_extraction"]["destination"] == "Goa"
    assert two["trip_extraction"]["destination"] == "Delhi"
    assert restore_turn(app.input, "conv-1").question == "Goa: when?"


# error handling

def test_missing_checkpoint_is_reported_not_restarted(db):
    app = App(db)
    with pytest.raises(CheckpointNotFound):
        restore_turn(app.input, "never-saved")
    with pytest.raises(CheckpointNotFound):
        resume_hotel_search("never-saved", "x", graph=build_hotel_graph(
            client=object(), llm=object(), checkpointer=workflow_checkpointer("hotel")))
    assert db.checkpoints.count_documents({"thread_id": "never-saved"}) == 0


@pytest.mark.parametrize("bad", ["", "   ", None, 42, "a|b", "x" * 201])
def test_invalid_thread_ids_are_rejected(bad):
    with pytest.raises(InvalidThreadId):
        thread_config(bad)


def test_unreachable_mongodb_raises_checkpointer_unavailable(monkeypatch):
    checkpointing.reset_for_tests(None)
    monkeypatch.setattr("services.database.init_chat_db", lambda: None)
    with pytest.raises(CheckpointerUnavailable, match="MONGODB_URI"):
        workflow_checkpointer("input")


def test_workflow_savers_are_created_once_per_process():
    checkpointing.reset_for_tests(InMemorySaver())
    assert workflow_checkpointer("hotel") is workflow_checkpointer("hotel")
    assert workflow_checkpointer("hotel") is not workflow_checkpointer("input")
    with pytest.raises(ValueError):
        workflow_checkpointer("Hotel Flow")


def test_adapter_list_without_namespace_returns_only_its_workflow():
    base = InMemorySaver()
    a = NamespacedCheckpointSaver(base, "workflow:a")
    b = NamespacedCheckpointSaver(base, "workflow:b")
    from langgraph.checkpoint.base import empty_checkpoint
    for saver in (a, b):
        saver.put({"configurable": {"thread_id": "t", "checkpoint_ns": ""}},
                  empty_checkpoint(), {}, {})
    listed = list(a.list({"configurable": {"thread_id": "t"}}))
    assert len(listed) == 1 and listed[0].config["configurable"]["checkpoint_ns"] == ""


# models/checkpoint.py describes the real documents

def test_checkpoint_models_match_stored_documents(db, fake_llm):
    from models.checkpoint import CheckpointDoc, CheckpointWriteDoc
    from services.database import CHAT_MODELS

    fake_llm(extractions=[{"destination": "Mumbai"}], questions=["When?"])
    handle_user_message(App(db).input, "conv-m", "Trip to Mumbai", 0)

    docs = [CheckpointDoc.model_validate(d)
            for d in db[CheckpointDoc.collection_name].find({"thread_id": "conv-m"})]
    assert docs and {d.workflow for d in docs} == {"input"}
    latest = max(docs, key=lambda d: d.checkpoint_id)
    state = latest.state()["channel_values"]
    assert state["trip_extraction"]["destination"] == "Mumbai"

    writes = [CheckpointWriteDoc.model_validate(d)
              for d in db[CheckpointWriteDoc.collection_name].find({"thread_id": "conv-m"})]
    interrupt = [w for w in writes if w.channel == "__interrupt__"]
    assert interrupt and interrupt[0].decoded_value()[0].value == {"question": "When?"}

    assert CheckpointDoc not in CHAT_MODELS                 # never managed by the app
    assert set(db.list_collection_names()) == {"checkpoints", "checkpoint_writes"}


# Trip orchestrator (hotel ‖ itinerary) on MongoDB: one thread, nested namespaces

def test_parallel_agents_checkpoint_and_resume_after_restart(db, client, geo, monkeypatch):
    from langgraph.checkpoint.mongodb import MongoDBSaver

    from tests.test_trip_orchestrator import PAYLOAD, Setup, finish_hotel
    from workflows.trip_orchestrator import get_trip_agents_outcome, start_trip_agents

    monkeypatch.setenv("NUITEE_API_KEY", "test-key")
    s = Setup(client, geo, base=MongoDBSaver(db.client, db_name=db.name))
    first = start_trip_agents(PAYLOAD, "conv-p", graph=s.graph())
    assert first.needs_input and first.itinerary is not None

    namespaces = _namespaces(db, "conv-p")
    assert namespaces[0] == "workflow:orchestrator"
    assert any(n.startswith("workflow:orchestrator|hotel_agent:") for n in namespaces)
    assert any(n.startswith("workflow:orchestrator|itinerary_agent:") for n in namespaces)
    assert db.checkpoints.distinct("thread_id") == ["conv-p"]        # no per-agent threads

    s.base = MongoDBSaver(db.client, db_name=db.name)                  # app restart
    restarted = s.graph()
    pending = get_trip_agents_outcome("conv-p", graph=restarted)
    assert pending.needs_input and pending.hotel.question == first.hotel.question
    # the shared TripState is restored too
    assert (pending.completed_tasks, pending.status) == (["itinerary"], "awaiting_input")
    assert pending.budget == pending.initial_budget == first.budget
    done = finish_hotel("conv-p", restarted)
    assert done.hotel.status == "complete" and done.hotel.result.hotels
    assert set(done.completed_tasks) == {"accommodation", "itinerary"} and done.status == "complete"
    assert len(done.itinerary.days) == 3
    assert len(s.itin_llm.calls) == 1                                  # not re-planned


def test_hotel_and_flight_questions_survive_a_restart(db, client, geo, monkeypatch):
    """Both agents pause at once; after a restart each answer resumes the right one."""
    from langgraph.checkpoint.mongodb import MongoDBSaver

    from tests.test_trip_orchestrator import PAYLOAD, Setup, answer_for, finish_hotel
    from workflows.trip_orchestrator import (
        get_trip_agents_outcome,
        resume_trip_agents,
        start_trip_agents,
    )

    monkeypatch.setenv("NUITEE_API_KEY", "test-key")
    payload = PAYLOAD.model_copy(update={"requested_tasks": ["flights", "accommodation"]})
    s = Setup(client, geo, base=MongoDBSaver(db.client, db_name=db.name))
    first = start_trip_agents(payload, "conv-f", graph=s.graph())
    assert first.hotel.needs_input and first.flight.needs_input
    assert any(n.startswith("workflow:orchestrator|flight_agent:")
               for n in _namespaces(db, "conv-f"))

    s.base = MongoDBSaver(db.client, db_name=db.name)                  # app restart
    restarted = s.graph()
    pending = get_trip_agents_outcome("conv-f", graph=restarted)
    assert pending.pending is pending.hotel and pending.flight.question == first.flight.question
    after_hotel = resume_trip_agents("conv-f", answer_for(pending.pending), graph=restarted)
    assert after_hotel.flight.needs_input and s.flight_client.searches == []

    s.base = MongoDBSaver(db.client, db_name=db.name)                  # restart again
    done = finish_hotel("conv-f", s.graph())
    assert done.hotel.status == "complete" and done.flight.status == "complete"
    assert len(done.flight.result.flights) == 3
    assert done.flight.result.flights[0].trip_type == "round_trip"
    assert "raw_offers" not in done.flights                            # stays in FlightState
    assert set(done.completed_tasks) == {"flights", "accommodation"}
