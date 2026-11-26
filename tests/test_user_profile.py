"""Learned user profile + companions (users collection) and how the agents use it.

No LLM calls; the MongoDB tests use a throwaway database and are skipped if it's down.
"""
import json
import os
import uuid
from datetime import date, datetime, timezone

import pytest
from bson import ObjectId
from dotenv import dotenv_values
from pymongo.errors import PyMongoError

from models.user import Companion, User, UserProfile
from services import user_profile as up

NOW = datetime(2026, 11, 8, tzinfo=timezone.utc)
CHAT = [
    {"role": "user", "content": "Plan a trip from Ahmedabad to Jodhpur for me and my wife "
                                "Priya, she is 28. We are vegetarian and love forts."},
    {"role": "assistant", "content": "What's your budget? Do you prefer a relaxed pace?"},
    {"role": "user", "content": "40000 rupees"},
]
USER_SAID = [m["content"] for m in CHAT if m["role"] == "user"]


def fact(category, value, quote, explicit=False):
    return {"category": category, "value": value, "explicit": explicit, "quote": quote}


def person(name, relation, age, quote, notes=()):
    return {"name": name, "relation": relation, "age": age, "quote": quote,
            "notes": [{"text": t, "quote": q} for t, q in notes]}


LLM_REPLY = {
    "facts": [fact("usual_departure_point", "Ahmedabad", "from Ahmedabad"),
              fact("food", "vegetarian", "We are vegetarian"),
              fact("interest", "forts", "love forts"),
              fact("pace", "relaxed", "Do you prefer a relaxed pace?"),     # assistant's words
              fact("budget", "40000", "40000 rupees")],                      # not a category
    "companions": [person("Priya", "wife", "28", "my wife Priya, she is 28"),
                   person("", "me", "", "for me")],                           # the user
}


# ── parsing: quotes must be the user's own words ─────────────────────────────

def test_parse_keeps_only_quoted_lasting_facts():
    facts, people = up.parse_learned(LLM_REPLY, USER_SAID)
    assert [(f["category"], f["value"]) for f in facts] == [
        ("usual_departure_point", "Ahmedabad"), ("food", "vegetarian"), ("interest", "forts")]
    assert people == [{"name": "Priya", "relation": "wife", "age": 28,
                       "quote": "my wife Priya, she is 28", "notes": []}]


def test_parse_drops_bad_ages_and_unquoted_people():
    _, people = up.parse_learned({"companions": [
        person("Rahul", "friend", "two hundred", "for me"),
        person("Ghost", "friend", "30", "never said this")]}, USER_SAID)
    assert people == [{"name": "Rahul", "relation": "friend", "age": None, "quote": "for me",
                       "notes": []}]


def test_a_companions_needs_are_theirs_not_the_users():
    said = ["with my mom, she can't walk far"]
    profile, companions, changes = up.merge_learned(UserProfile(), [], *up.parse_learned(
        {"companions": [person("", "mother", "", "with my mom", notes=[
            ("can't walk far", "she can't walk far"), ("diabetic", "never said")])]}, said), "c1",
        now=NOW)
    assert profile.facts == []
    assert companions[0].notes == ["can't walk far"]               # unquoted note dropped
    ctx = up.profile_context(profile, companions, NOW.date())
    assert ctx["companions"][0]["summary"] == "Mother: can't walk far"
    assert changes == ["new companion: Mother", "mother: can't walk far"]


# ── merging ──────────────────────────────────────────────────────────────────

def learn(profile, companions, reply, conv, now=NOW, said=USER_SAID):
    facts, people = up.parse_learned(reply, said)
    return up.merge_learned(profile, companions, facts, people, conv, now=now)


def test_needs_count_at_once_habits_need_a_second_chat():
    profile, companions, _ = learn(UserProfile(), [], LLM_REPLY, "c1")
    ctx = up.profile_context(profile, companions, NOW.date())
    assert ctx["food"] == ["vegetarian"]
    assert "usual_departure_point" not in ctx and "interests" not in ctx    # seen once
    assert ctx["companions"][0]["label"] == "Priya (wife, 28)"

    profile, companions, changes = learn(profile, companions, LLM_REPLY, "c2")
    ctx = up.profile_context(profile, companions, NOW.date())
    assert ctx["usual_departure_point"] == "Ahmedabad" and ctx["interests"] == ["forts"]
    assert "confirmed usual_departure_point: Ahmedabad" in changes
    assert len(companions) == 1                                          # same Priya


def test_explicit_habit_counts_at_once_and_latest_departure_point_wins():
    said = ["I live in Pune now"]
    profile, companions, _ = learn(UserProfile(), [], LLM_REPLY, "c1")
    profile, companions, _ = learn(profile, companions, LLM_REPLY, "c2")
    profile, companions, _ = learn(profile, companions, {"facts": [
        fact("usual_departure_point", "Pune", "I live in Pune", explicit=True)]},
        "c3", now=NOW.replace(day=9), said=said)
    assert up.profile_context(profile, companions)["usual_departure_point"] == "Pune"


def test_same_chat_twice_changes_nothing():
    profile, companions, _ = learn(UserProfile(), [], LLM_REPLY, "c1")
    again, companions2, changes = learn(profile, companions, LLM_REPLY, "c1")
    assert [f.conversation_ids for f in again.facts] == [["c1"]] * 3
    assert len(companions2) == 1 and changes == []
    assert again.learned_from == ["c1"]


def test_companion_named_later_and_age_moves_with_time():
    said = ["with my mother", "my mom Sunita is 60"]      # "mom" is the same relation
    profile, companions, _ = learn(UserProfile(), [], {"companions": [
        person("", "mother", "", "with my mother")]}, "c1", said=said)
    assert companions[0].label(NOW.date()) == "Mother"
    _, companions, changes = learn(profile, companions, {"companions": [
        person("Sunita", "Mom", "60", "my mom Sunita is 60")]}, "c2", said=said)
    assert len(companions) == 1 and "named companion: Sunita (mother)" in changes
    assert companions[0].label(date(2027, 11, 8)) == "Sunita (mother, 61)"


def test_ambiguous_unnamed_companion_is_not_added():
    said = ["with Rahul my friend", "and Neha my friend", "with my friend"]
    reply = {"companions": [person("Rahul", "friend", "", "with Rahul my friend"),
                            person("Neha", "friend", "", "and Neha my friend")]}
    profile, companions, _ = learn(UserProfile(), [], reply, "c1", said=said)
    _, companions, _ = learn(profile, companions, {"companions": [
        person("", "friend", "25", "with my friend")]}, "c2", said=said)
    assert [c.name for c in companions] == ["Rahul", "Neha"]
    assert all(c.age is None for c in companions)


# ── MongoDB: stored inside the user's document ───────────────────────────────

@pytest.fixture
def db():
    from services.database import ensure_indexes, get_db
    uri = os.getenv("MONGODB_URI") or dotenv_values(".env").get("MONGODB_URI") or ""
    try:
        database = get_db(uri, f"travel_agent_profile_test_{uuid.uuid4().hex[:8]}")
    except PyMongoError:
        database = None
    if database is None:
        pytest.skip("MongoDB not reachable")
    ensure_indexes(database)
    yield database
    database.client.drop_database(database.name)


class ReplyLLM:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def structured_output(self, messages, system="", schema=None):
        assert schema is up.LEARN_SCHEMA
        self.calls.append({"transcript": messages[-1]["content"], "system": system})
        return json.dumps(self.reply)


def test_learning_updates_the_users_document_once_per_chat(db):
    user = User(username="asha", name="Asha", email="asha@example.com", password_hash="h")
    db.users.insert_one(user.to_document())
    conv = ObjectId()
    llm = ReplyLLM(LLM_REPLY)

    up.learn_from_conversation(db, user.id, conv, CHAT, llm=llm, today=NOW.date())
    doc = db.users.find_one({"_id": user.id})
    assert {f["value"] for f in doc["profile"]["facts"]} == {"Ahmedabad", "vegetarian", "forts"}
    assert doc["companions"][0]["name"] == "Priya" and doc["companions"][0]["age"] == 28
    assert doc["profile"]["learned_from"] == [str(conv)]
    assert db.list_collection_names().count("user_profiles") == 0      # no extra collection
    assert "user: 40000 rupees" in llm.calls[0]["transcript"]

    assert up.learn_from_conversation(db, user.id, conv, CHAT, llm=llm) == []
    assert len(llm.calls) == 1                                          # read once

    assert up.load_context(db, user.id)["food"] == ["vegetarian"]
    up.forget_fact(db, user.id, "food", "vegetarian")
    up.forget_companion(db, user.id, doc["companions"][0]["id"])
    assert up.load_context(db, user.id) == {}
    assert User.model_validate(db.users.find_one({"_id": user.id})).username == "asha"


def test_old_user_documents_without_a_profile_still_load(db):
    user = User(username="ravi", name="Ravi", email="ravi@example.com", password_hash="h")
    doc = user.to_document()
    doc.pop("profile"), doc.pop("companions")
    db.users.insert_one(doc)
    profile, companions = up.load_user_profile(db, user.id)
    assert profile.facts == [] and companions == []
    assert up.load_context(db, user.id) == {}


# ── the agents get it at the start of a chat ─────────────────────────────────

PROFILE = {"usual_departure_point": "Ahmedabad", "food": ["vegetarian"],
           "interests": ["forts"], "hotel": ["pool"], "accessibility": ["no long walks"],
           "companions": [{"name": "Priya", "relation": "wife", "age": 28,
                           "label": "Priya (wife, 28)"}]}
_NO_ORIGIN = {"destination": "Udaipur", "departure_date": "2027-01-10",
              "duration_min_days": 3, "duration_max_days": 3, "num_travelers": 2,
              "budget": 50000, "currency": "INR"}


def test_input_pipeline_fills_origin_from_profile_and_says_so(fake_llm):
    from workflows.input_pipeline import build_input_graph, start_conversation, submit_answer
    llm = fake_llm(extractions=[_NO_ORIGIN, {}])
    graph, thread = build_input_graph(), uuid.uuid4().hex

    turn = start_conversation(graph, thread, "Udaipur trip", user_profile=PROFILE)
    assert "Priya (wife, 28)" in llm.extraction_calls[0]["system"]
    assert "From your profile, I'll plan this trip from Ahmedabad" in turn.question
    turn = submit_answer(graph, thread, "skip")
    assert turn.kind == "tasks" and "From your profile" not in turn.question   # said once
    payload = submit_answer(graph, thread, ["itinerary"]).payload
    assert payload.trip_extraction.origin == "Ahmedabad"
    assert payload.user_profile == PROFILE


def test_chat_overrides_profile_and_no_profile_means_no_origin(fake_llm):
    from workflows.input_pipeline import build_input_graph, start_conversation
    fake_llm(extractions=[{**_NO_ORIGIN, "origin": "Mumbai"}, {}])
    graph, thread = build_input_graph(), uuid.uuid4().hex
    turn = start_conversation(graph, thread, "from Mumbai", user_profile=PROFILE)
    assert "From your profile" not in turn.question
    values = graph.get_state({"configurable": {"thread_id": thread}}).values
    assert values["trip_extraction"]["origin"] == "Mumbai"

    fake_llm(extractions=[_NO_ORIGIN])
    thread = uuid.uuid4().hex
    start_conversation(graph, thread, "Udaipur trip")
    values = graph.get_state({"configurable": {"thread_id": thread}}).values
    assert values["trip_extraction"]["origin"] is None and values["user_profile"] == {}


def test_hotel_and_itinerary_agents_receive_the_profile():
    from agents.hotel_agent import hotel_request_from_trip
    from agents.itinerary_agent import itinerary_request_from_trip
    from schemas.trip_schema import OrchestratorInput, TripExtraction

    oi = OrchestratorInput(original_prompt="x", user_profile=PROFILE, trip_extraction=TripExtraction(
        destination="Udaipur", origin="Ahmedabad", departure_date="2027-01-10",
        return_date="2027-01-12", num_travelers=2, budget=50000, currency="INR"))
    prefs = hotel_request_from_trip(oi).preferences
    assert "usually likes: pool" in prefs and "food: vegetarian" in prefs
    profile = itinerary_request_from_trip(oi).traveller_profile
    assert profile == {"food": ["vegetarian"], "interests": ["forts"],
                       "accessibility": ["no long walks"],
                       "usual_companions": ["Priya (wife, 28)"]}

    oi.user_profile = {}
    assert "profile" not in hotel_request_from_trip(oi).preferences
    assert itinerary_request_from_trip(oi).traveller_profile == {}



# ── usual hotel star category ────────────────────────────────────────────────

def test_star_choices_become_usual_stars_after_a_second_chat(db):
    user = User(username="meena", name="Meena", email="meena@example.com", password_hash="h")
    db.users.insert_one(user.to_document())
    up.record_star_choice(db, user.id, "chat-1", [4.0])
    assert "hotel_stars" not in up.load_context(db, user.id)          # once: not yet
    up.record_star_choice(db, user.id, "chat-1", [4.0])               # same chat again
    assert "hotel_stars" not in up.load_context(db, user.id)
    up.record_star_choice(db, user.id, "chat-2", [4.0])
    assert up.load_context(db, user.id)["hotel_stars"] == "4-star"
    assert up.record_star_choice(db, user.id, "chat-3", []) == []     # no preference
    profile, _ = up.load_user_profile(db, user.id)
    assert profile.learned_from == []           # the learner still reads those chats


def test_profile_stars_are_confirmed_not_silently_used():
    from agents.hotel_agent import hotel_request_from_trip
    from schemas.trip_schema import OrchestratorInput, TripExtraction

    trip = TripExtraction(destination="Udaipur", departure_date="2027-01-10",
                          return_date="2027-01-12", num_travelers=2)
    oi = OrchestratorInput(original_prompt="x", trip_extraction=trip,
                           user_profile={"hotel_stars": "4-star", "hotel": ["pool", "5 star"]})
    req = hotel_request_from_trip(oi)
    assert req.usual_stars == [4.0] and req.star_rating is None
    assert "usually likes: pool" in req.preferences and "star" not in req.preferences

    oi.trip_extraction = trip.model_copy(update={"accommodation_type": "5-star"})
    assert hotel_request_from_trip(oi).star_rating == [5.0]          # this chat wins



def test_usual_departure_is_the_most_used_city_unless_stated_as_home():
    from datetime import timedelta

    def chat(profile, conv, city, day, explicit=False):
        quote = f"I live in {city}" if explicit else f"from {city}"
        p, _, _ = up.merge_learned(profile, [], [fact("usual_departure_point", city, quote,
                                                      explicit)], [], conv,
                                   now=NOW + timedelta(days=day))
        return p, up.profile_context(p, []).get("usual_departure_point")

    p, usual = chat(UserProfile(), "c1", "Jaipur", 0)
    assert usual is None                                            # once: not yet
    p, _ = chat(p, "c2", "Jodhpur", 1)
    p, usual = chat(p, "c3", "Jodhpur", 2)
    assert usual == "Jodhpur"
    p, _ = chat(p, "c4", "Jodhpur", 3)
    p, usual = chat(p, "c5", "Jaipur", 4)                           # Jaipur 2 chats, Jodhpur 3
    assert usual == "Jodhpur"
    p, usual = chat(p, "c6", "Jaipur", 5)                           # 3-3 tie: newest
    assert usual == "Jaipur"
    p, usual = chat(p, "c7", "Udaipur", 6, explicit=True)           # "I live in Udaipur"
    assert usual == "Udaipur"
    p, usual = chat(p, "c8", "Jaipur", 7)                           # trips don't override home
    assert usual == "Udaipur"
