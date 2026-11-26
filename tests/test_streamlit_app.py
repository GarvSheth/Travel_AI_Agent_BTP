"""Streamlit integration: login, chat sidebar, and reruns must not lose state or reprocess answers."""
from types import SimpleNamespace

import pytest
from pymongo.errors import DuplicateKeyError

from models.user import User

pytest.importorskip("streamlit.testing.v1")
from streamlit.testing.v1 import AppTest  # noqa: E402

_STATUS: dict = {}       # lets a test change the stubbed booking status
ITINERARY: dict = {"value": None, "error": None}   # itinerary agent result for the stub
STARTED_TASKS: list = []                            # requested_tasks the orchestrator got
FLIGHT_ASKS: dict = {"ask": False, "answers": {}}   # flight agent asks once per thread

_REQUIRED = {
    "destination": "Udaipur", "origin": "Chennai", "departure_date": "2027-01-10",
    "duration_min_days": 3, "duration_max_days": 3, "num_travelers": 2,
    "budget": 50000, "currency": "INR",
}


@pytest.fixture(autouse=True)
def checkpoints():
    """In-memory stand-in for the MongoDB checkpointer (fresh per test)."""
    import streamlit as st
    from langgraph.checkpoint.memory import InMemorySaver

    import agents.hotel_agent.graph as hotel_graph
    from services import checkpointing

    saver = InMemorySaver()
    checkpointing.reset_for_tests(saver)
    hotel_graph._default_graph = None
    st.cache_resource.clear()
    yield saver
    checkpointing.reset_for_tests(None)
    hotel_graph._default_graph = None
    st.cache_resource.clear()


@pytest.fixture(autouse=True)
def chat_db(monkeypatch):
    """Never touch the real MongoDB: an in-memory fake of the auth and chat repositories.

    Users: asha (id "user-1") and ravi (id "user-2"), both with password "secret".
    """
    saved = {"conversations": [], "messages": []}
    users = {"asha": ("user-1", "secret"), "ravi": ("user-2", "secret")}
    monkeypatch.setattr("services.database.init_chat_db", lambda: "fake-db")

    def authenticate(db, username, password):
        username = username.strip().lower()
        if username in users and users[username][1] == password:
            return SimpleNamespace(id=users[username][0], username=username)
        return None

    def create_user(db, username, email, password):
        if not password:
            raise ValueError("Password must not be empty.")
        user = User(username=username, name=username, email=email, password_hash="h")
        if user.username in users:
            raise DuplicateKeyError("taken")
        users[user.username] = (f"user-{len(users) + 1}", password)

    def create_conversation(db, user_id, thread_id, title):
        saved["conversations"].append((user_id, thread_id, title))
        return f"conv-{len(saved['conversations'])}"

    def add_message(db, conversation_id, role, content):
        saved["messages"].append((conversation_id, role, content))

    def list_conversations(db, user_id):
        return [SimpleNamespace(id=f"conv-{i}", thread_id=thread_id, title=title)
                for i, (owner, thread_id, title) in enumerate(saved["conversations"], 1)
                if owner == user_id][::-1]

    def list_messages(db, conversation_id):
        return [SimpleNamespace(role=role, content=content)
                for cid, role, content in saved["messages"] if cid == conversation_id]

    monkeypatch.setattr("services.auth.authenticate", authenticate)
    monkeypatch.setattr("services.auth.create_user", create_user)
    monkeypatch.setattr("services.chat_repository.create_conversation", create_conversation)
    monkeypatch.setattr("services.chat_repository.add_message", add_message)
    monkeypatch.setattr("services.chat_repository.list_conversations", list_conversations)
    monkeypatch.setattr("services.chat_repository.list_messages", list_messages)

    # booking repository (hotel_selections / bookings / GridFS PDFs)
    saved.update(selections=[], rooms=[], bookings=[], pdfs=[])

    def record_hotel_selection(db, *, user_id, conversation_id, thread_id, hotel, stay=None):
        saved["selections"].append((user_id, conversation_id, thread_id, hotel.hotel_id))

    def record_selected_room(db, *, conversation_id, prebook, offer_id=None):
        saved["rooms"].append((conversation_id, prebook.hotel_id, offer_id))

    def save_confirmed_booking(db, *, user_id, conversation_id, thread_id, details, hotel_id=None):
        if not details.is_confirmed:
            raise ValueError("not confirmed")
        rec = SimpleNamespace(id=f"b-{details.booking_id}", user_id=user_id,
                              conversation_id=conversation_id, details=details,
                              provider_booking_id=details.booking_id)
        if all(b.provider_booking_id != details.booking_id for b in saved["bookings"]):
            saved["bookings"].append(rec)
        return rec

    def save_confirmed_flight_booking(db, *, user_id, conversation_id, thread_id, details):
        if not details.is_confirmed:
            raise ValueError("not confirmed")
        rec = SimpleNamespace(id=f"f-{details.booking_id}", user_id=user_id,
                              conversation_id=conversation_id, details=details,
                              provider_booking_id=details.booking_id, booking_type="flight")
        if all(b.provider_booking_id != details.booking_id for b in saved["bookings"]):
            saved["bookings"].append(rec)
        return rec

    def store_booking_pdf(db, booking, pdf, **kw):
        if all(b is not booking for b, _ in saved["pdfs"]):
            saved["pdfs"].append((booking, pdf))

    def get_selected_hotel(db, *, user_id, conversation_id):
        picks = [s for s in saved["selections"] if s[0] == user_id and s[1] == conversation_id]
        return SimpleNamespace(hotel_id=picks[-1][3]) if picks else None

    def list_bookings(db, *, user_id, conversation_id=None):
        return [b for b in saved["bookings"] if b.user_id == user_id
                and (conversation_id is None or b.conversation_id == conversation_id)]

    def get_booking_pdf(db, *, user_id, booking_id):
        return next((pdf for b, pdf in saved["pdfs"]
                     if b.id == booking_id and b.user_id == user_id), None)

    for name, fn in [("record_hotel_selection", record_hotel_selection),
                     ("record_selected_room", record_selected_room),
                     ("save_confirmed_booking", save_confirmed_booking),
                     ("save_confirmed_flight_booking", save_confirmed_flight_booking),
                     ("store_booking_pdf", store_booking_pdf),
                     ("get_selected_hotel", get_selected_hotel),
                     ("list_bookings", list_bookings), ("get_booking_pdf", get_booking_pdf),
                     ("booking_details", lambda b: b.details)]:
        monkeypatch.setattr(f"services.booking_repository.{name}", fn)

    # learned profile (users.profile / users.companions): user_id -> (UserProfile, [Companion])
    from models.user import UserProfile
    saved.update(profiles={}, learned=[], star_choices=[])

    def record_star_choice(db, user_id, conversation_id, stars):
        saved["star_choices"].append((user_id, conversation_id, list(stars)))

    def load_user_profile(db, user_id):
        return saved["profiles"].get(user_id, (UserProfile(), []))

    def learn_in_background(db, user_id, conversation_id, history):
        saved["learned"].append((user_id, conversation_id, history))

    def forget_fact(db, user_id, category, value):
        profile, _ = load_user_profile(db, user_id)
        profile.facts = [f for f in profile.facts
                         if (f.category, f.value) != (category, value)]

    def forget_companion(db, user_id, companion_id):
        _, companions = load_user_profile(db, user_id)
        companions[:] = [c for c in companions if c.id != companion_id]

    for name, fn in [("load_user_profile", load_user_profile),
                     ("learn_in_background", learn_in_background),
                     ("forget_fact", forget_fact), ("forget_companion", forget_companion),
                     ("record_star_choice", record_star_choice)]:
        monkeypatch.setattr(f"services.user_profile.{name}", fn)
    return saved


def _login(at, username="asha", password="secret"):
    at.text_input(key="login_username").set_value(username)
    at.text_input(key="login_password").set_value(password)
    [b for b in at.button if b.label == "Log in"][0].click().run()


def _signup(at, username="meera", email="meera@example.com", password="long-enough", repeat=None):
    at.text_input(key="signup_username").set_value(username)
    at.text_input(key="signup_email").set_value(email)
    at.text_input(key="signup_password").set_value(password)
    at.text_input(key="signup_repeat").set_value(password if repeat is None else repeat)
    [b for b in at.button if b.label == "Sign up"][0].click().run()


def _click(at, label):
    [b for b in at.button if b.label == label][0].click().run()
    assert not at.exception


@pytest.fixture
def hotel_calls(monkeypatch):
    """Stub the hotel workflow and live-rates call; record every call."""
    from agents.hotel_agent import (
        BookingResult,
        HotelRates,
        HotelRecommendationResult,
        HotelWorkflowOutcome,
        PrebookResult,
        RecommendedHotel,
        RoomOffer,
    )

    calls = []
    calls_thread: dict = {}

    def hotel(hid, name, rank):
        return RecommendedHotel(
            hotel_id=hid, name=name, rank=rank, match_score=92 - rank, explanation="Lakeside",
            stars=5, guest_rating=9.1, review_count=800, address="Pichola", city="Udaipur",
            image_url=None, distance_km=1.4, description="Iconic hotel")

    def fake_search(request, **kw):
        calls.append(("start", request))
        calls_thread["start"] = kw.get("thread_id")
        return HotelWorkflowOutcome(kw.get("thread_id"), "needs_input",
                                    question="Where in Udaipur would you like to stay?")

    def fake_resume(thread_id, answer, **kw):
        calls.append(("resume", thread_id, answer))
        stay = calls[0][1].stay                   # the graph passes the trip's stay through
        result = HotelRecommendationResult(
            hotels=[hotel("lp1", "Lake Palace", 1), hotel("lp2", "Oberoi Udaivilas", 2)],
            candidates_found=7, location=None, stay=stay)
        return HotelWorkflowOutcome(thread_id, "complete", result=result)

    def fake_rates(self, hotel_id, stay):
        calls.append(("rates", hotel_id, stay))
        return HotelRates(hotel_id, stay, sandbox=True, offers=[
            RoomOffer("offer-lv", "Lake View Room", "Breakfast Included", True, 2, 40000.0, "INR", True)])

    monkeypatch.setattr("agents.hotel_agent.search_hotels", fake_search)
    monkeypatch.setattr("agents.hotel_agent.resume_hotel_search", fake_resume)

    # The app runs hotel + itinerary through the trip orchestrator; stub it around
    # the fake hotel outcomes above. ITINERARY["value"/"error"] sets the itinerary result.
    import agents.hotel_agent as ha
    from agents.hotel_agent import hotel_request_from_trip
    from workflows.trip_orchestrator import TripAgentsOutcome

    from tests.test_flight_agent import flight_result
    from workflows.trip_orchestrator.graph import requested_tasks
    tasks_by_thread: dict = {}
    HOTEL_NOW: dict = {}                      # thread -> latest fake hotel outcome

    def as_trip(thread_id, hotel_outcome):
        """Like the orchestrator: only the requested agents produce results."""
        tasks, ex = tasks_by_thread[thread_id]
        held = ITINERARY.get("pending")           # still generating: no result yet
        wants_itinerary = "itinerary" in tasks and not held
        flights, flight = (flight_result(ex.origin, ex.destination, ex.departure_date,
                                         ex.return_date, ex.num_travelers)
                           if "flights" in tasks else (None, None))
        if flight is not None and FLIGHT_ASKS["ask"] and thread_id not in FLIGHT_ASKS["answers"]:
            from agents.flight_agent import FlightWorkflowOutcome
            flights, flight = None, FlightWorkflowOutcome(
                thread_id, "needs_input", question="Economy or business, and direct only?")
        return TripAgentsOutcome(thread_id, hotel_outcome,
                                 ITINERARY["value"] if wants_itinerary else None,
                                 ITINERARY["error"] if wants_itinerary else None,
                                 flights, tasks, flight=flight)

    def fake_start_trip(payload, thread_id, **kw):
        tasks = requested_tasks(payload.model_dump())
        tasks_by_thread[thread_id] = (tasks, payload.trip_extraction)
        STARTED_TASKS.append(tasks)
        hotel = (ha.search_hotels(hotel_request_from_trip(payload), thread_id=thread_id)
                 if "accommodation" in tasks else None)
        HOTEL_NOW[thread_id] = hotel
        return as_trip(thread_id, hotel)

    def fake_resume_trip(thread_id, answer, **kw):
        tasks, _ = tasks_by_thread[thread_id]
        current = HOTEL_NOW.get(thread_id)
        if current is not None and current.needs_input:      # hotel question first
            HOTEL_NOW[thread_id] = ha.resume_hotel_search(thread_id, answer)
        else:
            FLIGHT_ASKS["answers"][thread_id] = answer
        return as_trip(thread_id, HOTEL_NOW.get(thread_id))

    monkeypatch.setattr("workflows.trip_orchestrator.start_trip_agents", fake_start_trip)
    monkeypatch.setattr("workflows.trip_orchestrator.resume_trip_agents", fake_resume_trip)
    monkeypatch.setitem(ITINERARY, "value", None)
    monkeypatch.setitem(ITINERARY, "error", None)
    monkeypatch.setitem(ITINERARY, "pending", False)
    STARTED_TASKS.clear()
    monkeypatch.setitem(FLIGHT_ASKS, "ask", False)
    monkeypatch.setitem(FLIGHT_ASKS, "answers", {})
    monkeypatch.setattr("agents.hotel_agent.HotelAgent.__init__", lambda self, *a, **k: None)
    def fake_prebook(self, offer_id, hotel_name):
        calls.append(("prebook", offer_id, hotel_name))
        return PrebookResult("pb-1", "lp1", hotel_name, "Lake View Room", "Breakfast Included",
                             "2027-01-10", "2027-01-12", 40000.0, "INR", True, 1,
                             False, False, sandbox=True)

    def fake_book(self, prebook, guest):
        calls.append(("book", prebook.prebook_id, guest))
        return BookingResult("bk-1", "CONFIRMED", prebook.hotel_name, prebook.check_in,
                             prebook.check_out, prebook.price, prebook.currency, "test",
                             True, None, sandbox=True)

    monkeypatch.setattr("agents.hotel_agent.HotelAgent.get_room_offers", fake_rates)
    monkeypatch.setattr("agents.hotel_agent.HotelAgent.prebook", fake_prebook)
    def fake_details(booking_id, client=None):
        from agents.hotel_agent.booking import parse_booking_details
        calls.append(("details", booking_id))
        return parse_booking_details({"data": {
            "bookingId": booking_id, "status": booking_status["status"], "sandbox": 1,
            "paymentStatus": "succeeded", "hotelConfirmationCode": "test",
            "checkin": "2027-01-10", "checkout": "2027-01-12", "price": 40000.0,
            "currency": "INR", "adults": 2, "tag": "RFN",
            "hotel": {"name": "Lake Palace", "address": "Lake Pichola", "city": "Udaipur"},
            "holder": {"firstName": "Asha", "lastName": "Patel"},
            "bookedRooms": [{"roomType": {"name": "Lake View Room"}, "boardName": "Breakfast Included",
                             "adults": 2, "guests": [{"firstName": "Asha", "lastName": "Patel"}]}],
            "hotelRemarks": "Photo ID required at check-in.",
        }})

    booking_status = {"status": "CONFIRMED"}
    monkeypatch.setattr("agents.hotel_agent.HotelAgent.book", fake_book)
    monkeypatch.setattr("agents.hotel_agent.get_booking_details", fake_details)
    monkeypatch.setitem(_STATUS, "value", booking_status)
    return calls


@pytest.fixture
def app(fake_llm, monkeypatch, hotel_calls):
    llm = fake_llm(
        extractions=[{"destination": "Udaipur", "duration_min_days": 3, "duration_max_days": 3},
                     _REQUIRED, {}],
        questions=["Where are you departing from, when, and what's your budget?",
                   "Any preferences for style or stay? Feel free to skip."],
    )
    monkeypatch.setattr("services.llm_client.initialize_client", lambda key="": None)
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30)
    at.run()
    _login(at)
    return at, llm


def _task_pills(at):
    return [w for w in at.get("button_group") if str(w.key).startswith("tasks_")]


def _pick_tasks(at, tasks=("accommodation", "itinerary")):
    """Answer the final task question with the multi-select picker, then Continue."""
    assert _chat(at)[-1].startswith("What would you like me to take care of"), _chat(at)[-1:]
    _task_pills(at)[0].set_value(list(tasks)).run()
    [b for b in at.button if b.label == "Continue"][0].click().run()
    assert not at.exception


def _chat(at):
    """Text of each chat message (the itinerary notice is a success box, not markdown)."""
    return [m.markdown[0].value if m.markdown else (m.success[0].value if m.success else "")
            for m in at.chat_message]


def test_reruns_do_not_reprocess_or_lose_state(app):
    at, llm = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    assert _chat(at)[-1] == "Where are you departing from, when, and what's your budget?"
    calls = (len(llm.extraction_calls), len(llm.question_calls))

    at.run()
    at.run()
    assert (len(llm.extraction_calls), len(llm.question_calls)) == calls
    assert len(_chat(at)) == 2

    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    assert _chat(at)[-1] == "Any preferences for style or stay? Feel free to skip."
    assert llm.extraction_calls[1]["message"] == "Chennai, Jan 10 2027, 2 of us, 50000 rupees"

    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    assert at.session_state["done"] is True
    # the pipeline's payload goes straight to the hotel workflow; nothing else is stored
    assert "orchestrator_input" not in at.session_state
    assert "langraph_state" not in at.session_state

    at.run()
    assert len(llm.extraction_calls) == 3


def test_payload_flows_to_hotel_workflow_in_same_chat(app, hotel_calls):
    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)

    assert not at.exception
    kind, req = hotel_calls[0]
    assert kind == "start"
    assert (req.city, req.country_code, req.location) == ("Udaipur", "", None)
    assert "2 traveler(s)" in req.preferences and "50,000 INR" in req.preferences

    # the hotel graph's question is the very next reply in the same chat
    chat = _chat(at)
    assert chat[:5] == [
        "Plan a trip to Udaipur for 3 days",
        "Where are you departing from, when, and what's your budget?",
        "Chennai, Jan 10 2027, 2 of us, 50000 rupees",
        "Any preferences for style or stay? Feel free to skip.",
        "skip",
    ]
    assert chat[5:] == ["What would you like me to take care of for this trip? Pick one or more.", "Accommodation planning & booking, Itinerary planning", "Where in Udaipur would you like to stay?"]
    assert not any("Trip details" in e.label for e in at.expander)
    assert len(at.chat_input) == 1

    at.run()                                       # rerun: workflow not restarted
    assert len(hotel_calls) == 1

    at.chat_input[0].set_value("near Lake Pichola").run()
    # one thread per conversation: the hotel workflow starts and resumes on the chat's thread
    thread = at.session_state["thread_id"]
    assert hotel_calls[1] == ("resume", thread, "near Lake Pichola")
    assert len(at.chat_message) == 10              # ... answer + hotels message
    assert at.chat_message[-1].name == "assistant"
    assert [s.value for s in at.chat_message[-1].subheader] == [
        "#1 · Lake Palace", "#2 · Oberoi Udaivilas"]
    assert len(at.chat_input) == 0

    # selecting a hotel fetches live prices once and adds them to the same chat
    [b for b in at.button if b.label == "Select this hotel"][0].click().run()
    assert not at.exception
    kind, hid, stay = hotel_calls[2]
    assert (kind, hid) == ("rates", "lp1")
    assert (stay.check_in, stay.check_out, stay.adults, stay.rooms) == ("2027-01-10", "2027-01-12", 2, 1)
    assert len(at.chat_message) == 11
    prices = at.chat_message[-1]
    assert prices.markdown[0].value == "#### 💰 Prices at Lake Palace"
    assert [b.label for b in at.button if b.label == "Prebook"] == ["Prebook"]   # one per offer
    assert any("Sandbox prices" in c.value for c in prices.caption)
    assert at.session_state["hotel_selected"] == "lp1"
    assert _chat(at)[:9] == chat + ["near Lake Pichola"]       # earlier chat intact

    at.run()                                       # rerun: no new API calls
    assert len(hotel_calls) == 3

    [b for b in at.button if b.label == "Select this hotel"][0].click().run()   # second hotel
    assert hotel_calls[3][:2] == ("rates", "lp2")
    assert len(at.chat_message) == 12
    assert at.chat_message[-1].markdown[0].value == "#### 💰 Prices at Oberoi Udaivilas"


def _to_prices(at):
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    at.chat_input[0].set_value("near Lake Pichola").run()
    [b for b in at.button if b.label == "Select this hotel"][0].click().run()


def test_prebook_then_book_at_end_of_chat(app, hotel_calls):
    at, _ = app
    _to_prices(at)
    n = len(at.chat_message)

    [b for b in at.button if b.label == "Prebook"][0].click().run()
    assert not at.exception
    assert hotel_calls[-1] == ("prebook", "offer-lv", "Lake Palace")
    assert len(at.chat_message) == n + 1                     # held room is the last message
    held = at.chat_message[-1]
    assert held.markdown[0].value == "#### 🛎️ Room held at Lake Palace"

    # Book with missing details: error, nothing sent
    [b for b in at.button if b.label == "Book"][0].click().run()
    assert any("Please fill in" in e.value for e in at.error)
    assert hotel_calls[-1][0] == "prebook"

    inputs = {t.label: t for t in at.text_input}
    inputs["First name"].set_value("Asha")
    inputs["Last name"].set_value("Patel")
    inputs["Email"].set_value("asha@example.com")
    inputs["Phone"].set_value("+919999999999")
    [b for b in at.button if b.label == "Book"][0].click().run()

    assert not at.exception
    kind, pid, guest = next(c for c in hotel_calls if c[0] == "book")
    assert (kind, pid) == ("book", "pb-1")
    assert (guest.first_name, guest.email) == ("Asha", "asha@example.com")
    assert len(at.chat_message) == n + 2                     # confirmation after the held room
    confirmation = at.chat_message[-1]
    assert any("Booking confirmed" in s.value for s in confirmation.success)
    assert any("TEST BOOKING" in w.value for w in confirmation.warning)
    assert hotel_calls[-1] == ("details", "bk-1")         # GET /bookings/{id} once
    assert not [b for b in at.button if b.label == "Book"]   # can't book twice

    at.run()
    assert sum(1 for c in hotel_calls if c[0] == "book") == 1
    assert sum(1 for c in hotel_calls if c[0] == "details") == 1   # not re-fetched on rerun

    pdf = at.session_state["booking_pdfs"]["bk-1"]
    assert pdf.startswith(b"%PDF-")
    buttons = at.get("download_button")
    assert len(buttons) == 1
    assert buttons[0].proto.label == "⬇️ Download confirmation (PDF)"


def test_unconfirmed_booking_shows_no_success_or_pdf(app, hotel_calls):
    at, _ = app
    _STATUS["value"]["status"] = "CANCELED"
    _to_prices(at)
    [b for b in at.button if b.label == "Prebook"][0].click().run()
    inputs = {t.label: t for t in at.text_input}
    for label, value in (("First name", "Asha"), ("Last name", "Patel"),
                         ("Email", "asha@example.com"), ("Phone", "+91999")):
        inputs[label].set_value(value)
    [b for b in at.button if b.label == "Book"][0].click().run()

    confirmation = at.chat_message[-1]
    assert not confirmation.success
    assert any("not confirmed" in e.value for e in confirmation.error)
    assert len(at.get("download_button")) == 0
    assert "bk-1" not in at.session_state["booking_pdfs"]


def test_star_question_shows_options_instead_of_typing(app, hotel_calls, monkeypatch):
    from agents.hotel_agent import HotelWorkflowOutcome

    real_resume = __import__("agents.hotel_agent", fromlist=["x"]).resume_hotel_search

    def resume(thread_id, answer, **kw):
        if isinstance(answer, str):                       # location answer -> star question
            hotel_calls.append(("resume", thread_id, answer))
            return HotelWorkflowOutcome(thread_id, "needs_input",
                                        question="Which star category in Udaipur?",
                                        input_kind="star_rating", options=[3.0, 4.0, 5.0])
        hotel_calls.append(("stars", thread_id, answer))
        return real_resume(thread_id, "done", **kw)       # stubbed: completes with hotels

    monkeypatch.setattr("agents.hotel_agent.resume_hotel_search", resume)
    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    at.chat_input[0].set_value("near Lake Pichola").run()

    assert _chat(at)[-1] == "Which star category in Udaipur?"
    assert len(at.chat_input) == 0                         # no typing for this question
    pills = at.get("button_group")
    assert len(pills) == 1
    continue_btn = [b for b in at.button if b.label == "Continue"][0]
    assert continue_btn.disabled                           # nothing picked yet

    pills[0].set_value(["No preference", "4★"]).run()      # conflicting choice
    assert any("not both" in e.value for e in at.error)
    assert [b for b in at.button if b.label == "Continue"][0].disabled

    at.get("button_group")[0].set_value(["4★", "5★"]).run()
    [b for b in at.button if b.label == "Continue"][0].click().run()

    assert not at.exception
    assert ("stars", at.session_state["thread_id"], [4.0, 5.0]) in hotel_calls
    assert _chat(at)[-1] != "Which star category in Udaipur?"
    assert "4★, 5★" in _chat(at)                           # choice recorded in the chat
    assert [s.value for s in at.chat_message[-1].subheader][:1] == ["#1 · Lake Palace"]


def test_chat_turns_are_saved_to_one_conversation(app, chat_db):
    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    at.chat_input[0].set_value("near Lake Pichola").run()
    at.run()                                               # reruns save nothing new

    assert chat_db["conversations"] == [
        ("user-1", at.session_state["thread_id"], "Plan a trip to Udaipur for 3 days")]
    assert all(m[0] == "conv-1" for m in chat_db["messages"])
    assert [(r, c) for _, r, c in chat_db["messages"]] == [
        ("user", "Plan a trip to Udaipur for 3 days"),
        ("assistant", "Where are you departing from, when, and what's your budget?"),
        ("user", "Chennai, Jan 10 2027, 2 of us, 50000 rupees"),
        ("assistant", "Any preferences for style or stay? Feel free to skip."),
        ("user", "skip"),
        ("assistant", "What would you like me to take care of for this trip? Pick one or more."),
        ("user", "Accommodation planning & booking, Itinerary planning"),
        ("assistant", "Where in Udaipur would you like to stay?"),
        ("user", "near Lake Pichola"),
        ("assistant", "Recommended hotels: Lake Palace, Oberoi Udaivilas"),
    ]


@pytest.fixture
def login_page(fake_llm, monkeypatch, hotel_calls):
    fake_llm()
    monkeypatch.setattr("services.llm_client.initialize_client", lambda key="": None)
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30)
    at.run()
    return at


def test_chat_is_hidden_until_login(login_page):
    at = login_page
    assert not at.exception
    assert len(at.chat_input) == 0
    assert not at.sidebar.button
    assert at.session_state["user_id"] is None


def test_wrong_password_does_not_log_in(login_page):
    at = login_page
    _login(at, password="nope")
    assert any("Incorrect username or password" in e.value for e in at.error)
    assert at.session_state["user_id"] is None
    assert len(at.chat_input) == 0


def test_signup_creates_account_and_logs_in(login_page):
    at = login_page
    _signup(at, username="Meera")
    assert not at.exception
    assert at.session_state["username"] == "meera"
    assert at.session_state["user_id"] == "user-3"
    assert len(at.chat_input) == 1

    _click(at, "Log out")                                  # the new account works for login
    _login(at, "meera", "long-enough")
    assert at.session_state["user_id"] == "user-3"


@pytest.mark.parametrize("fields, message", [
    ({"repeat": "different-pass"}, "don't match"),
    ({"password": ""}, "must not be empty"),
    ({"username": "asha"}, "already taken"),
    ({"username": "a b"}, "Username must be"),
    ({"email": "not-an-email"}, "Invalid email"),
])
def test_invalid_signup_shows_error_and_stays_logged_out(login_page, fields, message):
    at = login_page
    _signup(at, **fields)
    assert not at.exception
    assert any(message in e.value for e in at.error)
    assert at.session_state["user_id"] is None
    assert len(at.chat_input) == 0


def test_login_opens_empty_chat_and_sidebar(login_page):
    at = login_page
    _login(at)
    assert not at.exception
    assert at.session_state["user_id"] == "user-1"
    assert len(at.chat_input) == 1
    assert any("asha" in m.value for m in at.sidebar.markdown)
    assert any("No saved chats" in c.value for c in at.sidebar.caption)


def test_login_is_blocked_without_mongodb(login_page, monkeypatch):
    monkeypatch.setattr("services.database.init_chat_db", lambda: None)
    at = login_page
    at.run()
    assert any("Login needs MongoDB" in e.value for e in at.error)
    assert not at.text_input
    assert len(at.chat_input) == 0


def test_sidebar_lists_only_this_users_chats(login_page, chat_db):
    chat_db["conversations"] += [("user-1", "t-1", "Goa trip"), ("user-2", "t-2", "Ravi's trip")]
    at = login_page
    _login(at)
    labels = [b.label for b in at.sidebar.button]
    assert "Goa trip" in labels and "Ravi's trip" not in labels


def test_saved_chat_opens_by_conversation_id_read_only(login_page, chat_db):
    chat_db["conversations"] += [("user-1", "t-1", "Goa trip"), ("user-1", "t-2", "Delhi trip")]
    chat_db["messages"] += [("conv-1", "user", "Plan Goa"), ("conv-1", "assistant", "When?"),
                            ("conv-2", "user", "Plan Delhi")]
    at = login_page
    _login(at)

    _click(at, "Goa trip")
    assert _chat(at) == ["Plan Goa", "When?"]
    assert at.session_state["conversation_id"] == "conv-1"
    assert at.session_state["thread_id"] == "t-1"
    assert len(at.chat_input) == 0                         # can't continue: no checkpoint
    assert any("can only be viewed" in i.value for i in at.info)

    _click(at, "Delhi trip")
    assert _chat(at) == ["Plan Delhi"]

    _click(at, "➕ New chat")
    assert _chat(at) == []
    assert at.session_state["conversation_id"] is None
    assert at.session_state["read_only"] is False
    assert len(at.chat_input) == 1


def test_new_chat_appears_in_sidebar_and_stays_live_after_switching(app, chat_db):
    at, llm = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    assert "Plan a trip to Udaipur for 3 days" in [b.label for b in at.sidebar.button]
    thread_id = at.session_state["thread_id"]
    chat = _chat(at)

    _click(at, "➕ New chat")
    assert _chat(at) == []
    assert at.session_state["thread_id"] != thread_id

    _click(at, "Plan a trip to Udaipur for 3 days")        # back: live, not read-only
    assert _chat(at) == chat
    assert at.session_state["thread_id"] == thread_id
    assert len(at.chat_input) == 1

    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    assert not at.exception
    assert _chat(at)[-1] == "Any preferences for style or stay? Feel free to skip."
    assert len(chat_db["conversations"]) == 1              # continued the same conversation
    assert {m[0] for m in chat_db["messages"]} == {"conv-1"}


def test_hotel_results_survive_switching_chats(app):
    at, _ = app
    _to_prices(at)
    n = len(at.chat_message)
    _click(at, "➕ New chat")
    _click(at, "Plan a trip to Udaipur for 3 days")
    assert len(at.chat_message) == n
    assert [b.label for b in at.button if b.label == "Prebook"] == ["Prebook"]


def test_logout_clears_chats_and_returns_to_login(app, chat_db):
    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    _click(at, "Log out")
    assert at.session_state["user_id"] is None
    assert at.session_state["live_chats"] == {}
    assert _chat(at) == []
    assert len(at.chat_input) == 0

    _login(at, "ravi")
    assert at.session_state["user_id"] == "user-2"
    assert "Plan a trip to Udaipur for 3 days" not in [b.label for b in at.sidebar.button]


def _new_browser_session(username="asha"):
    """A refresh / new tab / restarted app: fresh session state, same storage."""
    at = AppTest.from_file("../streamlit_app.py", default_timeout=30)
    at.run()
    _login(at, username)
    return at


def test_refresh_restores_conversation_and_continues_same_thread(app, chat_db):
    at, llm = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    thread = at.session_state["thread_id"]

    fresh = _new_browser_session()                         # session state is gone
    assert _chat(fresh) == []
    _click(fresh, "Plan a trip to Udaipur for 3 days")
    assert fresh.session_state["thread_id"] == thread       # original thread reused
    assert fresh.session_state["read_only"] is False
    assert _chat(fresh) == ["Plan a trip to Udaipur for 3 days",
                            "Where are you departing from, when, and what's your budget?"]
    assert len(fresh.chat_input) == 1

    fresh.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    assert not fresh.exception
    assert _chat(fresh)[-1] == "Any preferences for style or stay? Feel free to skip."
    # the restored graph state was used: turn 1's destination is still known
    assert llm.extraction_calls[-1]["message"] == "Chennai, Jan 10 2027, 2 of us, 50000 rupees"
    assert len(chat_db["conversations"]) == 1               # no new conversation / thread
    assert {m[0] for m in chat_db["messages"]} == {"conv-1"}


def test_refresh_returns_to_chat_named_in_url(app, chat_db):
    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    assert at.query_params["chat"] in ("conv-1", ["conv-1"])

    fresh = AppTest.from_file("../streamlit_app.py", default_timeout=30)
    fresh.query_params["chat"] = "conv-1"
    fresh.run()
    _login(fresh)
    assert fresh.session_state["conversation_id"] == "conv-1"
    assert fresh.session_state["thread_id"] == at.session_state["thread_id"]
    assert len(fresh.chat_input) == 1


def test_restored_hotel_question_resumes_on_same_thread(app, chat_db, hotel_calls, monkeypatch):
    """Paused hotel workflow (real graph state in the checkpointer) after a refresh."""
    from agents.hotel_agent import HotelWorkflowOutcome

    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    thread = at.session_state["thread_id"]

    pending = HotelWorkflowOutcome(thread, "needs_input",
                                   question="Where in Udaipur would you like to stay?")
    from workflows.trip_orchestrator import TripAgentsOutcome
    monkeypatch.setattr("ui.trip_view.restore_trip",
                        lambda t: TripAgentsOutcome(t, pending) if t == thread else None)
    monkeypatch.setattr("ui.hotel_view.restore_hotel_workflow",
                        lambda t: pending if t == thread else None)
    fresh = _new_browser_session()
    _click(fresh, "Plan a trip to Udaipur for 3 days")
    assert fresh.session_state["done"] is True
    assert fresh.session_state["hotel_outcome"].question == pending.question
    assert len(fresh.chat_input) == 1

    fresh.chat_input[0].set_value("near Lake Pichola").run()
    assert not fresh.exception
    assert hotel_calls[-1] == ("resume", thread, "near Lake Pichola")
    assert [s.value for s in fresh.chat_message[-1].subheader][:1] == ["#1 · Lake Palace"]


# ── Parallel agents: display order, failures, selections, bookings ──────────────

def _itinerary():
    from agents.itinerary_agent import Activity, Itinerary, ItineraryDay, WeatherDay
    day = ItineraryDay(1, "2027-01-10", "Lakes", WeatherDay("2027-01-10", "Clear sky", 0, 26.0, 12.0, 0),
                       "Clear: lake boat ride at sunset.",
                       morning=[Activity("City Palace", "City Palace", "Royal palace.", 300, True,
                                         verified=True)])
    return Itinerary("Udaipur", "Udaipur, Rajasthan", "IN", "INR", [day],
                     overview="Palaces and lakes.", weather_status="available")


def _through_hotels(at):
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    at.chat_input[0].set_value("near Lake Pichola").run()


def _nav(at):
    """The Chat / Trip Workspace switcher, or None while the workspace is locked."""
    found = [w for w in at.get("button_group") if str(w.key).startswith("nav_")]
    return found[0] if found else None


def _to_workspace(at):
    _nav(at).set_value("🗺️ Trip Workspace").run()
    assert not at.exception


def test_new_conversation_shows_only_chat(app):
    at, _ = app
    assert _nav(at) is None and at.session_state["page"] == "chat"
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    assert _nav(at) is None                                 # trip details still being collected


def test_workspace_unlocks_when_itinerary_is_ready(app, chat_db):
    ITINERARY["value"] = _itinerary()
    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    # the agents ran in parallel: itinerary ready while the hotel agent asks its question
    assert _chat(at)[-1] == "Where in Udaipur would you like to stay?"
    notice = at.chat_message[-2]
    assert any("Your trip itinerary is ready" in m.value for m in notice.success)
    assert _nav(at) is not None and _nav(at).options == ["Chat", "Trip Workspace"]  # emoji -> icon
    assert [c for _, r, c in chat_db["messages"] if r == "assistant"][-2] == \
        "Itinerary: 1-day plan for Udaipur"                 # saved once, as a summary
    at.run()                                                # rerun: still unlocked, no repeat
    assert _nav(at) is not None
    assert sum("Itinerary:" in c for _, _, c in chat_db["messages"]) == 1


def test_itinerary_still_generating_keeps_workspace_hidden(app):
    ITINERARY["pending"] = True
    ITINERARY["value"] = _itinerary()
    at, _ = app
    _through_hotels(at)                                     # hotel results already shown
    assert [s.value for s in at.chat_message[-1].subheader][:1] == ["#1 · Lake Palace"]
    assert _nav(at) is None and at.session_state["itinerary"] is None


def test_itinerary_failure_keeps_workspace_hidden_and_shows_hotels(app):
    ITINERARY["error"] = "Could not generate the itinerary: quota"
    at, _ = app
    _through_hotels(at)
    assert "Sorry, I couldn't plan the itinerary: Could not generate the itinerary: quota" in _chat(at)
    assert [s.value for s in at.chat_message[-1].subheader][:1] == ["#1 · Lake Palace"]
    assert _nav(at) is None


def test_empty_itinerary_does_not_unlock(app):
    from agents.itinerary_agent import Itinerary, ItineraryDay
    ITINERARY["value"] = Itinerary("Udaipur", None, "IN", "INR", [ItineraryDay(1, "2027-01-10")])
    at, _ = app
    _through_hotels(at)
    assert _nav(at) is None
    assert "Sorry, I couldn't plan the itinerary: the plan came back empty." in _chat(at)


def test_switching_pages_keeps_both_and_runs_nothing_again(app, hotel_calls):
    ITINERARY["value"] = _itinerary()
    at, llm = app
    _through_hotels(at)
    chat_before, calls_before = _chat(at), (len(hotel_calls), len(llm.extraction_calls))

    _to_workspace(at)
    assert at.session_state["page"] == "workspace"
    assert [h.value for h in at.header] == ["🗺️ Udaipur"]
    assert len(at.chat_message) == 0 and len(at.chat_input) == 0   # chat hidden, not lost
    assert any(t.label == "📅 Day by day" for t in at.tabs)
    assert any(e.label.startswith("Day 1 · Sun 10 Jan") for e in at.expander)
    at.run()                                                      # rerun: still on workspace
    assert at.session_state["page"] == "workspace" and at.header

    _nav(at).set_value("💬 Chat").run()
    assert _chat(at) == chat_before
    assert (len(hotel_calls), len(llm.extraction_calls)) == calls_before   # no agent re-run


def test_notice_button_opens_workspace(app):
    ITINERARY["value"] = _itinerary()
    at, _ = app
    _through_hotels(at)
    [b for b in at.button if b.label == "Open Trip Workspace"][0].click().run()
    assert at.session_state["page"] == "workspace" and [h.value for h in at.header] == ["🗺️ Udaipur"]
    assert _nav(at).value == "🗺️ Trip Workspace"


def test_new_chat_does_not_inherit_the_workspace(app):
    ITINERARY["value"] = _itinerary()
    at, _ = app
    _through_hotels(at)
    _to_workspace(at)
    _click(at, "➕ New chat")
    assert at.session_state["itinerary"] is None and at.session_state["page"] == "chat"
    assert _nav(at) is None and len(at.chat_input) == 1

    _click(at, "Plan a trip to Udaipur for 3 days")          # back to the first chat
    assert _nav(at) is not None and at.session_state["page"] == "workspace"


def test_hotel_failure_still_unlocks_workspace(app, monkeypatch):
    from agents.hotel_agent import HotelWorkflowOutcome
    ITINERARY["value"] = _itinerary()
    monkeypatch.setattr("agents.hotel_agent.resume_hotel_search",
                        lambda t, a, **k: HotelWorkflowOutcome(t, "error", error="Nuitee down"))
    at, _ = app
    _through_hotels(at)
    assert _chat(at)[-1] == "Sorry, I couldn't find hotels: Nuitee down"
    assert _nav(at) is not None


def test_selecting_a_hotel_is_saved_but_creates_no_booking_or_pdf(app, chat_db):
    at, _ = app
    _to_prices(at)
    assert chat_db["selections"] == [("user-1", "conv-1", at.session_state["thread_id"], "lp1")]
    assert chat_db["bookings"] == [] and chat_db["pdfs"] == []
    [b for b in at.button if b.label == "Prebook"][0].click().run()
    assert chat_db["rooms"] == [("conv-1", "lp1", "offer-lv")]
    assert chat_db["bookings"] == [] and chat_db["pdfs"] == []


def _book(at):
    [b for b in at.button if b.label == "Prebook"][0].click().run()
    inputs = {t.label: t for t in at.text_input}
    for label, value in (("First name", "Asha"), ("Last name", "Patel"),
                         ("Email", "asha@example.com"), ("Phone", "+91999")):
        inputs[label].set_value(value)
    [b for b in at.button if b.label == "Book"][0].click().run()


def test_confirmed_booking_is_saved_with_its_pdf_once(app, chat_db):
    at, _ = app
    _to_prices(at)
    _book(at)
    at.run()                                             # rerun: nothing saved twice
    assert [b.provider_booking_id for b in chat_db["bookings"]] == ["bk-1"]
    assert chat_db["bookings"][0].user_id == "user-1"
    assert len(chat_db["pdfs"]) == 1 and chat_db["pdfs"][0][1].startswith(b"%PDF-")


def test_unconfirmed_booking_is_not_saved(app, chat_db):
    _STATUS["value"]["status"] = "CANCELED"
    at, _ = app
    _to_prices(at)
    _book(at)
    assert chat_db["bookings"] == [] and chat_db["pdfs"] == []


def test_refresh_restores_itinerary_selection_and_saved_booking(app, chat_db, monkeypatch):
    from agents.hotel_agent import HotelRecommendationResult, HotelWorkflowOutcome
    from workflows.trip_orchestrator import TripAgentsOutcome

    ITINERARY["value"] = _itinerary()
    at, _ = app
    _to_prices(at)
    _book(at)
    thread = at.session_state["thread_id"]
    hotels = at.session_state["hotel_outcome"].result
    done = TripAgentsOutcome(thread, HotelWorkflowOutcome(thread, "complete", result=hotels),
                             _itinerary(), None)
    monkeypatch.setattr("ui.trip_view.restore_trip", lambda t: done if t == thread else None)

    fresh = _new_browser_session()
    _click(fresh, "Plan a trip to Udaipur for 3 days")
    assert fresh.session_state["thread_id"] == thread and fresh.session_state["read_only"] is False
    assert fresh.session_state["hotel_selected"] == "lp1"           # selection restored
    assert any("Your trip itinerary is ready" in m.value          # notice + workspace back
               for c in fresh.chat_message for m in c.success)
    assert _nav(fresh) is not None
    restored = fresh.chat_message[-1]                               # saved booking + PDF
    assert any("Booking confirmed" in s.value for s in restored.success)
    assert any("Restored from your saved bookings" in c.value for c in restored.caption)
    assert len(fresh.get("download_button")) == 1


def test_restored_workspace_after_refresh_shows_the_same_itinerary(app, monkeypatch):
    from workflows.trip_orchestrator import TripAgentsOutcome
    ITINERARY["value"] = _itinerary()
    at, _ = app
    _through_hotels(at)
    thread = at.session_state["thread_id"]
    saved = TripAgentsOutcome(thread, at.session_state["hotel_outcome"], _itinerary(), None)
    monkeypatch.setattr("ui.trip_view.restore_trip", lambda t: saved if t == thread else None)

    fresh = _new_browser_session()
    assert _nav(fresh) is None                              # nothing open yet: new chat
    _click(fresh, "Plan a trip to Udaipur for 3 days")
    assert fresh.session_state["thread_id"] == thread
    _to_workspace(fresh)
    assert [h.value for h in fresh.header] == ["🗺️ Udaipur"]



# ── Task choice: flights / accommodation / itinerary ────────────────────────────

def _to_task_question(at):
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()


def test_task_picker_replaces_typing_and_needs_a_choice(app):
    at, _ = app
    _to_task_question(at)
    assert _chat(at)[-1].startswith("What would you like me to take care of")
    assert len(at.chat_input) == 0                       # pick, don't type
    assert _task_pills(at)[0].options == ["Flight booking", "Accommodation planning & booking",
                                          "Itinerary planning"]
    assert [b for b in at.button if b.label == "Continue"][0].disabled
    at.run()                                             # rerun keeps the question
    assert _task_pills(at) and STARTED_TASKS == []


def test_only_itinerary_starts_only_the_itinerary_agent(app, hotel_calls):
    ITINERARY["value"] = _itinerary()
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["itinerary"])
    assert STARTED_TASKS == [["itinerary"]]
    assert not any(c[0] == "start" for c in hotel_calls)          # hotel agent not started
    assert _chat(at)[-2:] == ["Itinerary planning",
                              "**Your trip itinerary is ready**: 1 day(s) in Udaipur."]  # emoji -> icon
    assert _nav(at).options == ["Chat", "Trip Workspace"]
    assert len(at.chat_input) == 0                                # nothing left to ask


def test_only_accommodation_starts_only_the_hotel_agent(app, hotel_calls):
    ITINERARY["value"] = _itinerary()                             # would unlock if it ran
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["accommodation"])
    assert STARTED_TASKS == [["accommodation"]]
    assert _chat(at)[-1] == "Where in Udaipur would you like to stay?"
    assert _nav(at) is None and at.session_state["itinerary"] is None


def _flight_booker(monkeypatch, **kw):
    """The Flights page books through a FlightBooker on a fake LiteAPI client
    (real sandbox responses); returns the client to inspect its calls."""
    from agents.flight_agent.booking import FlightBooker
    from tests.test_flight_agent import FakeBookingClient

    client = FakeBookingClient(**kw)
    monkeypatch.setattr("ui.flight_view._booker",
                        lambda: FlightBooker(client, sleep=lambda s: None, polls=3, sandbox=True))
    recorded = []
    monkeypatch.setattr("workflows.trip_orchestrator.record_flight_cost",
                        lambda thread, amount, currency, **k: recorded.append(
                            (thread, amount, currency, k["flight_number"])) or {"total": 50000.0,
                            "currency": "INR", "flight_allocation": 15000.0, "remaining": 1.0})
    return client, recorded


def _fill_passengers(at, thread, n=2):
    from datetime import date
    for i in range(n):
        at.text_input(key=f"pax_{thread}_f{i}").set_value(["Arjun", "Meera"][i])
        at.text_input(key=f"pax_{thread}_l{i}").set_value("Mehta")
        at.date_input(key=f"pax_{thread}_b{i}").set_value(date(1990, 1, 1 + i))
    at.text_input(key=f"pax_{thread}_email").set_value("arjun@example.com")
    at.text_input(key=f"pax_{thread}_phone").set_value("9999999999")


def test_flight_options_show_on_their_own_page(app, chat_db):
    ITINERARY["value"] = _itinerary()
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["flights", "itinerary"])
    assert STARTED_TASKS == [["flights", "itinerary"]]
    assert any("Flight options are ready" in m.value
               for c in at.chat_message for m in c.success)
    assert _nav(at).options == ["Chat", "Trip Workspace", "Flights"]
    assert any(c.startswith("Flights: 2 option(s) Chennai → Udaipur")
               for _, _, c in chat_db["messages"])
    assert chat_db["bookings"] == []                     # nothing is booked

    [b for b in at.button if b.label == "Open Flights"][0].click().run()
    assert at.session_state["page"] == "flights"
    assert [h.value for h in at.header] == ["✈️ Flights"]
    assert any("AI101" in m.value and "AI201" in m.value for m in at.markdown)   # both ways
    assert len([b for b in at.button if b.label == "Select this flight"]) == 2
    _nav(at).set_value("💬 Chat").run()
    assert _chat(at)[-1].startswith("**Your trip itinerary is ready**")


def test_flight_select_hold_and_book_saves_the_confirmed_booking(app, chat_db, monkeypatch):
    client, recorded = _flight_booker(monkeypatch, polls_until_confirmed=2)
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["flights"])
    [b for b in at.button if b.label == "Open Flights"][0].click().run()
    thread = at.session_state["thread_id"]

    [b for b in at.button if b.label == "Select this flight"][0].click().run()
    assert not at.exception and client.calls[0] == ("verify", "offer-1")
    assert any("Selected" in m.value for m in at.success)

    # incomplete details are refused before anything reaches the API
    [b for b in at.button if b.label == "Hold this fare"][0].click().run()
    assert any("first and last name" in e.value for e in at.error)
    assert [c[0] for c in client.calls] == ["verify"]

    _fill_passengers(at, thread)
    [b for b in at.button if b.label == "Hold this fare"][0].click().run()
    assert not at.exception and [c[0] for c in client.calls] == ["verify", "prebook"]
    pax = client.calls[1][2]
    assert [(p["firstName"], p["birthday"]) for p in pax] == [("Arjun", "1990-01-01"),
                                                            ("Meera", "1990-01-02")]
    assert recorded == [(thread, 11157.82, "INR", "AI101")]          # shared trip state
    assert chat_db["bookings"] == []                                 # held, not booked

    [b for b in at.button if b.label == "Book this flight"][0].click().run()
    assert not at.exception
    assert [c[0] for c in client.calls][2:] == ["book", "get_booking", "get_booking"]
    assert any("Flight booked" in m.value for m in at.success)
    assert [b.provider_booking_id for b in chat_db["bookings"]] == [
        "01a1ccc6-4dc9-75cb-bfe5-d9ebe3342d64"]
    assert chat_db["pdfs"] and chat_db["pdfs"][0][1].startswith(b"%PDF")
    assert any(c.startswith("Flight booking FH-26B-CJ9AORMQ - CONFIRMED")
               for _, _, c in chat_db["messages"])
    assert not [b for b in at.button if b.label == "Book this flight"]   # never twice

    from tests.test_flight_agent import flight_result
    from workflows.trip_orchestrator import TripAgentsOutcome
    flights, flight = flight_result()
    monkeypatch.setattr("ui.trip_view.restore_trip", lambda t: TripAgentsOutcome(
        t, None, None, None, flights, ["flights"], flight=flight) if t == thread else None)
    fresh = _new_browser_session()                                      # refresh: restored
    _click(fresh, "Plan a trip to Udaipur for 3 days")
    assert fresh.session_state["flight_booking"].booking_ref == "FH-26B-CJ9AORMQ"
    assert fresh.session_state["flight_pdf"].startswith(b"%PDF")
    assert any("Flight booked" in m.value for c in fresh.chat_message for m in c.success)


def test_flight_still_pending_is_not_saved_until_confirmed(app, chat_db, monkeypatch):
    client, _ = _flight_booker(monkeypatch, polls_until_confirmed=99)
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["flights"])
    [b for b in at.button if b.label == "Open Flights"][0].click().run()
    [b for b in at.button if b.label == "Select this flight"][0].click().run()
    _fill_passengers(at, at.session_state["thread_id"])
    [b for b in at.button if b.label == "Hold this fare"][0].click().run()
    [b for b in at.button if b.label == "Book this flight"][0].click().run()
    assert any("Status: Pending Confirmation" in m.value for m in at.info)
    assert chat_db["bookings"] == [] and chat_db["pdfs"] == []
    # a PDF is offered right away; it shows the status, with no confirmation wording
    from tests.test_hotel_pipeline import pdf_text
    pending_pdf = pdf_text(at.session_state["flight_pdf"])
    assert "PENDING_CONFIRMATION" in pending_pdf
    assert "Awaiting" not in pending_pdf and "not confirmed" not in pending_pdf
    assert "Flight Booking Confirmation" not in pending_pdf
    [button] = at.get("download_button")
    assert button.proto.label == "Download booking (PDF)"
    assert not any("airline" in w.value.lower() for w in [*at.warning, *at.info])

    client.left = 0                                                   # the airline confirms
    [b for b in at.button if b.label == "Check booking status"][0].click().run()
    assert any("Flight booked" in m.value for m in at.success)
    assert len(chat_db["bookings"]) == 1
    confirmed_pdf = at.session_state["flight_pdf"]                    # rebuilt, then saved
    assert "Flight Booking Confirmation" in pdf_text(confirmed_pdf)
    assert chat_db["pdfs"][0][1] == confirmed_pdf


def test_expired_fare_shows_an_error_and_nothing_is_held(app, monkeypatch):
    from services.flight_provider.liteapi_client import LiteAPIError
    client, _ = _flight_booker(monkeypatch, verify_error=LiteAPIError("LiteAPI 404: gone"))
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["flights"])
    [b for b in at.button if b.label == "Open Flights"][0].click().run()
    [b for b in at.button if b.label == "Select this flight"][0].click().run()
    assert any("no longer available" in e.value for e in at.error)
    assert at.session_state["flight_verify"] is None
    assert not [b for b in at.button if b.label == "Hold this fare"]


def test_flight_question_is_answered_in_the_chat_then_options_unlock(app, chat_db):
    FLIGHT_ASKS["ask"] = True
    ITINERARY["value"] = _itinerary()
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["flights", "itinerary"])
    assert _chat(at)[-1] == "Economy or business, and direct only?"   # flight agent asks
    assert len(at.chat_input) == 1 and _nav(at).options == ["Chat", "Trip Workspace"]

    at.chat_input[0].set_value("economy, any stops").run()
    assert not at.exception
    assert any("Flight options are ready" in m.value
               for c in at.chat_message for m in c.success)
    assert _nav(at).options == ["Chat", "Trip Workspace", "Flights"]
    assert len(at.chat_input) == 0                                     # nothing left to ask


def test_hotel_then_flight_questions_are_asked_one_after_the_other(app):
    FLIGHT_ASKS["ask"] = True
    at, _ = app
    _to_task_question(at)
    _pick_tasks(at, ["flights", "accommodation"])
    assert "Economy or business" not in _chat(at)[-1]                  # hotel question first
    for _ in range(4):                                                 # answer the hotel agent
        if _chat(at)[-1] == "Economy or business, and direct only?":
            break
        if len(at.chat_input):
            at.chat_input[0].set_value("near Lake Pichola").run()
        else:
            break
    assert _chat(at)[-1] == "Economy or business, and direct only?"
    assert any(m.get("kind") == "hotels" for m in at.session_state["messages"])
    at.chat_input[0].set_value("economy").run()
    assert sum(m.get("kind") == "hotels" for m in at.session_state["messages"]) == 1  # once
    assert any(m.get("kind") == "flights_ready" for m in at.session_state["messages"])


def test_task_question_survives_refresh(app):
    at, _ = app
    _to_task_question(at)
    fresh = _new_browser_session()
    _click(fresh, "Plan a trip to Udaipur for 3 days")
    assert _task_pills(fresh) and len(fresh.chat_input) == 0
    _pick_tasks(fresh, ["itinerary"])
    assert STARTED_TASKS == [["itinerary"]]


# ── learned profile ──────────────────────────────────────────────────────────

def test_profile_is_used_at_chat_start_and_learned_when_trip_is_complete(app, chat_db):
    from models.user import Companion, ProfileFact, UserProfile
    profile = UserProfile(facts=[
        ProfileFact(category="food", value="vegetarian", quotes=["we are vegetarian"],
                    conversation_ids=["old"]),
        ProfileFact(category="usual_departure_point", value="Chennai", explicit=True,
                    conversation_ids=["old"])])
    priya = Companion(name="Priya", relation="wife", age=28, age_stated_on="2026-11-01")
    chat_db["profiles"]["user-1"] = (profile, [priya])

    at, llm = app
    at.run()
    sidebar = " ".join(m.value for m in at.sidebar.markdown)
    assert "vegetarian" in sidebar and "Priya (wife, 28)" in sidebar

    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    system = llm.extraction_calls[0]["system"]
    assert "vegetarian" in system and "Priya (wife, 28)" in system
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    assert chat_db["learned"] == []                       # not before the trip is complete
    _pick_tasks(at)

    [(user_id, conversation_id, history)] = chat_db["learned"]
    assert (user_id, conversation_id) == ("user-1", "conv-1")
    assert history[0] == {"role": "user", "content": "Plan a trip to Udaipur for 3 days"}

    [b for b in at.sidebar.button if b.key == f"forget_companion_{priya.id}"][0].click().run()
    assert chat_db["profiles"]["user-1"][1] == []
    assert "Priya" not in " ".join(m.value for m in at.sidebar.markdown)



def _usual_stars_flow(app, hotel_calls, monkeypatch):
    """Location answer -> "You usually stay in 4★ hotels. Continue?" (from the profile)."""
    from agents.hotel_agent import HotelWorkflowOutcome

    real_resume = __import__("agents.hotel_agent", fromlist=["x"]).resume_hotel_search

    def resume(thread_id, answer, **kw):
        hotel_calls.append(("answer", answer))
        if isinstance(answer, str):
            return HotelWorkflowOutcome(
                thread_id, "needs_input", input_kind="star_confirm", options=[4.0],
                question="You usually stay in 4★ hotels. Do you want to continue with 4★ "
                         "this time?")
        if answer is False:
            return HotelWorkflowOutcome(thread_id, "needs_input", input_kind="star_rating",
                                        question="Which star category?", options=[3.0, 4.0, 5.0])
        return real_resume(thread_id, "done", **kw)

    monkeypatch.setattr("agents.hotel_agent.resume_hotel_search", resume)
    at, _ = app
    at.chat_input[0].set_value("Plan a trip to Udaipur for 3 days").run()
    at.chat_input[0].set_value("Chennai, Jan 10 2027, 2 of us, 50000 rupees").run()
    at.chat_input[0].set_value("skip").run()
    _pick_tasks(at)
    at.chat_input[0].set_value("near Lake Pichola").run()
    assert _chat(at)[-1].startswith("You usually stay in 4★ hotels")
    assert len(at.chat_input) == 0
    return at


def test_usual_stars_yes_continues_with_them(app, hotel_calls, monkeypatch, chat_db):
    at = _usual_stars_flow(app, hotel_calls, monkeypatch)
    _click(at, "Yes, continue with 4★")
    assert ("answer", True) in hotel_calls
    assert chat_db["star_choices"] == [("user-1", "conv-1", [4.0])]
    assert at.session_state["hotel_outcome"].status == "complete"


def test_usual_stars_no_shows_the_options(app, hotel_calls, monkeypatch, chat_db):
    at = _usual_stars_flow(app, hotel_calls, monkeypatch)
    _click(at, "No, show me the options")
    assert ("answer", False) in hotel_calls and chat_db["star_choices"] == []
    assert _chat(at)[-1] == "Which star category?"
    at.get("button_group")[0].set_value(["5★"]).run()
    _click(at, "Continue")
    assert ("answer", [5.0]) in hotel_calls
    assert chat_db["star_choices"] == [("user-1", "conv-1", [5.0])]
