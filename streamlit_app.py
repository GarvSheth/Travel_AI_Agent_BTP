"""Streamlit conversational frontend for the Travel AI Agent.

One chat session drives the LangGraph workflows:
  1. input pipeline (workflows/input_pipeline) collects the trip details;
     It ends by asking which tasks to handle (flights / accommodation / itinerary,
     a multi-select picker); the choice is saved in requested_tasks.
  2. the trip orchestrator (workflows/trip_orchestrator) then starts only the agents
     for those tasks, in parallel. The hotel agent's questions and results appear in
     the chat; flight results are shown on their own page.

Two pages share one conversation (same conversation_id / thread_id / state):
  - Chat: everything conversational (trip details, hotels, prebook, booking);
  - Flights (ui/trip_view.render_flights): shown only when flights were requested;
  - Trip Workspace (ui/trip_view.render_trip_workspace): the itinerary. Its tab in
    the page switcher appears only once the itinerary agent has produced a valid
    itinerary (``_workspace_unlocked``); the chat then says "Your trip itinerary is
    ready". The itinerary itself lives in the orchestrator's LangGraph checkpoint and
    is cached in session_state for rendering, so it is restored on reopen.
Selecting a hotel is saved (hotel_selections); a provider-confirmed booking is saved
(bookings) with its confirmation PDF in GridFS (booking_documents / booking_pdfs).

Persistence: one conversation = one thread id (conversations.thread_id), shared by
both workflows. Their LangGraph state is checkpointed to MongoDB, each workflow in
its own namespace (services/checkpointing.py), so a conversation can be reopened
after a browser refresh or an app restart and continued where it stopped:
messages come from the messages collection, workflow state from the checkpoints.
Live prices, prebooks and bookings are API results, not graph state; after a
restore they appear as their saved text summaries.

Users log in or sign up first (users collection). The sidebar lists their
conversations; the open one is kept in the URL (?chat=<id>) so a refresh returns
to it after logging in again. Chats saved before checkpointing existed, or whose
state can't be restored, open read-only with the reason shown.

Run:
    streamlit run streamlit_app.py
"""
from __future__ import annotations

import logging
import os
import uuid

import streamlit as st
from dotenv import load_dotenv
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError, PyMongoError

load_dotenv()

st.set_page_config(page_title="AI Travel Agent", page_icon="✈️", layout="wide")

from services.llm_client import provider_api_key

api_key = provider_api_key()
_model = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
if _model:
    os.environ["GEMINI_MODEL"] = _model


@st.cache_resource(show_spinner=False)
def _get_llm(key: str):
    from services.llm_client import initialize_client, get_client
    initialize_client(key)
    return get_client()


@st.cache_resource(show_spinner=False)
def _get_input_graph():
    """One compiled graph per process, checkpointed to MongoDB (workflow:input)."""
    from services.checkpointing import workflow_checkpointer
    from workflows.input_pipeline import build_input_graph
    return build_input_graph(checkpointer=workflow_checkpointer("input"))


log = logging.getLogger("streamlit_app")


def _chat_db():
    """MongoDB for chat history (connects + creates indexes once per process), or None."""
    from services.database import init_chat_db
    return init_chat_db()


def _fresh_chat() -> dict:
    """Session state belonging to one chat."""
    return {
        "messages": [],             # chat log: {"role", "content"} | {"role", "kind": "hotels"}
                                    # | {"role", "kind": "rates", "hotel_id", "hotel_name"}
                                    # | {"role", "kind": "prebook" | "booking", "prebook_id"}
                                    # | {"role", "kind": "itinerary_ready"}  (workspace notice)
                                    # | {"role", "kind": "flights_ready"}    (flights notice)
                                    # | {"role", "kind": "saved_booking", "ref"}
        "thread_id": uuid.uuid4().hex,  # the conversation's thread, shared by every workflow
        "done": False,              # input pipeline finished
        "hotel_outcome": None,      # latest HotelWorkflowOutcome of the hotel agent
        "flight_outcome": None,     # latest FlightWorkflowOutcome of the flight agent
        "flight_error": None,       # why the flight search failed (said once)
        "itinerary": None,          # Itinerary (valid ones only) -> unlocks the Trip Workspace
        "itinerary_error": None,
        "page": "chat",             # "chat" | "workspace" | "flights" (once unlocked)
        "flights": None,            # flight agent result (TripState.flights) -> Flights page
        "flight_selected": None,    # chosen option (RecommendedFlight dict)
        "flight_verify": None,      # FlightVerifyResult of the chosen option (fresh price)
        "flight_prebook": None,     # FlightPrebookResult (fare held with passenger details)
        "flight_booking": None,     # FlightBookingDetails (provider status)
        "flight_pdf": None,         # confirmation PDF bytes (CONFIRMED only)
        "flight_notice": None,      # last flight booking error, shown on the Flights page
        "budget": None,             # shared trip budget state (services/budget.py)
        "tasks_prompt": None,       # pending task question: {question, options, labels, default}
        "saved_bookings": {},       # ref -> (BookingDetails, pdf bytes) restored from MongoDB
        "hotel_selected": None,
        "hotel_rates": {},          # hotel_id -> HotelRates (live prices, fetched once)
        "prebooks": {},             # prebook_id -> PrebookResult (held room)
        "bookings": {},             # prebook_id -> BookingResult (incl. full /rates/book response)
        "booking_details": {},      # booking_id -> (BookingDetails, note) from GET /bookings/{id}
        "booking_pdfs": {},         # booking_id -> confirmation PDF bytes
        "conversation_id": None,    # MongoDB conversations._id, created with the first message
        "read_only": False,         # saved chat whose state can't be restored: history only
        "notice": None,             # why a chat is read-only
    }


def _init_state():
    defaults = {**_fresh_chat(),
                "user_id": None,    # logged-in users._id
                "username": None,
                "url_checked": False,  # ?chat=<id> reopened once after login
                "live_chats": {}}   # conversation_id -> its _fresh_chat() state, for switching back
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_state()


def _set_chat(chat: dict) -> None:
    """Make `chat` the current one, keeping the current chat live if it can resume."""
    ss = st.session_state
    if ss.conversation_id is not None and not ss.read_only:
        ss.live_chats[ss.conversation_id] = {k: ss[k] for k in _fresh_chat()}
    for k, v in chat.items():
        ss[k] = v
    _remember_chat_in_url(ss.conversation_id)


def _remember_chat_in_url(conversation_id) -> None:
    """Keep the open conversation in the URL so a browser refresh can return to it."""
    try:
        if conversation_id is None:
            st.query_params.pop("chat", None)
        else:
            st.query_params["chat"] = str(conversation_id)
    except Exception:          # query params are a convenience only
        log.debug("Could not update query params.", exc_info=True)


_HOTELS_SUMMARY = "Recommended hotels: "
_ITINERARY_SUMMARY = "Itinerary: "
_FLIGHTS_SUMMARY = "Flights: "
_FLIGHT_BOOKING_SUMMARY = "Flight booking "


def _tasks_prompt(turn) -> dict:
    return {"question": turn.question, "options": turn.options, "labels": turn.labels,
            "default": turn.default}


def _replace_last(messages: list, prefix: str, widget: dict) -> None:
    """Swap the last assistant text starting with ``prefix`` for its widget message."""
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m["role"] == "assistant" and str(m.get("content", "")).startswith(prefix):
            messages[i] = widget
            return


def _restore_saved_items(chat: dict, conv) -> None:
    """Selected hotel and confirmed bookings (with PDFs) from MongoDB, for this user."""
    from services import booking_repository as repo

    db, user_id = _chat_db(), st.session_state.user_id
    try:
        selection = repo.get_selected_hotel(db, user_id=user_id, conversation_id=conv.id)
        if selection is not None:
            chat["hotel_selected"] = selection.hotel_id
        for booking in repo.list_bookings(db, user_id=user_id, conversation_id=conv.id):
            ref = str(booking.id)
            pdf = repo.get_booking_pdf(db, user_id=user_id, booking_id=booking.id)
            if getattr(booking, "booking_type", "hotel") == "flight":
                chat["flight_booking"], chat["flight_pdf"] = repo.booking_details(booking), pdf
                _replace_last(chat["messages"], _FLIGHT_BOOKING_SUMMARY,
                              {"role": "assistant", "kind": "flight_booking"})
                continue
            chat["saved_bookings"][ref] = (repo.booking_details(booking), pdf)
            _replace_last(chat["messages"], f"Booking {booking.provider_booking_id} - ",
                          {"role": "assistant", "kind": "saved_booking", "ref": ref})
    except Exception:
        log.warning("Could not restore selections/bookings for %s.", conv.id, exc_info=True)


def _restore_chat(conv, messages) -> dict:
    """Rebuild a saved conversation: messages from MongoDB, workflow state from checkpoints.

    Uses the conversation's own thread id (never a new one). If its state can't be
    restored the chat opens read-only with the reason, instead of starting over.
    """
    from services.checkpointing import CheckpointNotFound
    from ui.hotel_view import restore_hotel_workflow
    from ui.trip_view import restore_trip
    from workflows.input_pipeline import restore_turn

    chat = {**_fresh_chat(), "conversation_id": conv.id, "thread_id": conv.thread_id,
            "messages": [{"role": m.role, "content": m.content} for m in messages]}
    try:
        turn = restore_turn(_get_input_graph(), conv.thread_id)
        if not turn.complete:                 # the saved question is the last message
            if turn.kind == "tasks":
                chat["tasks_prompt"] = _tasks_prompt(turn)
            return chat
        chat["done"] = True
        trip = restore_trip(conv.thread_id)
        if trip is not None:
            outcome = trip.hotel                # None when accommodation wasn't requested
            if _valid_itinerary(trip.itinerary):
                chat["itinerary"] = trip.itinerary
            chat["itinerary_error"] = trip.itinerary_error
            flight = getattr(trip, "flight", None)
            chat["flight_outcome"] = flight
            if flight is not None and flight.status == "complete":
                chat["flights"] = trip.flights
            elif flight is not None and flight.status == "error":
                chat["flight_error"] = flight.error
            chat["budget"] = trip.budget
        else:                                  # chats from before the orchestrator existed
            outcome = restore_hotel_workflow(conv.thread_id)
        if trip is None and outcome is None:
            return {**chat, "read_only": True, "notice": (
                "Your trip details were saved, but the hotel search never started in this "
                "chat. Use **New chat** to search again.")}
        chat["hotel_outcome"] = outcome
        # show the hotel cards / notices again in place of their text summaries
        if outcome is not None and outcome.status == "complete" and outcome.result \
                and outcome.result.hotels:
            _replace_last(chat["messages"], _HOTELS_SUMMARY, {"role": "assistant", "kind": "hotels"})
        if chat["itinerary"] is not None:
            _replace_last(chat["messages"], _ITINERARY_SUMMARY,
                          {"role": "assistant", "kind": "itinerary_ready"})
        if chat["flights"] is not None:
            _replace_last(chat["messages"], _FLIGHTS_SUMMARY,
                          {"role": "assistant", "kind": "flights_ready"})
        _restore_saved_items(chat, conv)
        return chat
    except CheckpointNotFound:
        log.warning("No checkpoint for conversation %s (thread %s).", conv.id, conv.thread_id)
        return {**chat, "read_only": True, "notice": (
            "This chat was saved before conversation progress was stored, so it can only be "
            "viewed. Use **New chat** in the sidebar to plan another trip.")}
    except Exception:
        log.exception("Could not restore conversation %s (thread %s).", conv.id, conv.thread_id)
        return {**chat, "read_only": True, "notice": (
            "Couldn't restore this chat's progress right now (the saved state couldn't be "
            "loaded). Please try again later.")}


def _open_conversation(conv) -> None:
    """Switch to a saved conversation: live state if we have it, else restore it."""
    from services import chat_repository as repo

    live = st.session_state.live_chats.get(conv.id)
    if live is not None:
        _set_chat(live)
        st.rerun()
    try:
        messages = repo.list_messages(_chat_db(), conv.id)
    except PyMongoError:
        log.warning("Could not load conversation from MongoDB.", exc_info=True)
        st.sidebar.error("Couldn't load that chat. Please try again.")
        return
    with st.spinner("Restoring your conversation…"):
        chat = _restore_chat(conv, messages)
    _set_chat(chat)
    st.rerun()


def _reopen_chat_from_url() -> None:
    """After login, return to the conversation named in ?chat=<id> (e.g. after a refresh)."""
    from services import chat_repository as repo

    ss = st.session_state
    if ss.url_checked:
        return
    ss.url_checked = True
    wanted = st.query_params.get("chat")
    if not wanted or str(ss.conversation_id) == wanted:
        return
    try:
        conv = next((c for c in repo.list_conversations(_chat_db(), ss.user_id)
                     if str(c.id) == wanted), None)
    except PyMongoError:
        log.warning("Could not look up conversation %s.", wanted, exc_info=True)
        return
    if conv is None:                          # not this user's chat, or deleted
        _remember_chat_in_url(None)
        return
    _open_conversation(conv)


def _log_in(user) -> None:
    st.session_state.user_id = user.id
    st.session_state.username = user.username
    st.rerun()


def _login_form(db) -> None:
    with st.form("login"):
        username = st.text_input("Username", key="login_username")
        password = st.text_input("Password", type="password", key="login_password")
        submitted = st.form_submit_button("Log in", type="primary")
    if not submitted:
        return

    from services import auth
    try:
        user = auth.authenticate(db, username, password)
    except PyMongoError:
        log.warning("Could not check login against MongoDB.", exc_info=True)
        st.error("Couldn't reach the user database. Please try again.")
        return
    if user is None:
        st.error("Incorrect username or password.")
        return
    _log_in(user)


def _signup_form(db) -> None:
    """Create an account in the users collection and log straight in."""
    with st.form("signup"):
        username = st.text_input("Username", key="signup_username")
        email = st.text_input("Email", key="signup_email")
        password = st.text_input("Password", type="password", key="signup_password")
        repeat = st.text_input("Repeat password", type="password", key="signup_repeat")
        submitted = st.form_submit_button("Sign up", type="primary")
    if not submitted:
        return
    if password != repeat:
        st.error("Passwords don't match.")
        return

    from services import auth
    try:
        auth.create_user(db, username, email, password)
        user = auth.authenticate(db, username, password)
    except DuplicateKeyError:
        st.error("That username or email is already taken.")
        return
    except ValidationError as exc:
        st.error(exc.errors()[0]["msg"].removeprefix("Value error, "))
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    except PyMongoError:
        log.warning("Could not create user in MongoDB.", exc_info=True)
        st.error("Couldn't reach the user database. Please try again.")
        return
    _log_in(user)


def _login_page() -> None:
    st.title("✈️ AI Travel Agent")
    db = _chat_db()
    if db is None:
        st.error("Login needs MongoDB, which isn't reachable. "
                 "Check MONGODB_URI in .env, then restart the app.")
        return
    tab_login, tab_signup = st.tabs(["Log in", "Sign up"])
    with tab_login:
        _login_form(db)
    with tab_signup:
        _signup_form(db)


def _render_sidebar() -> None:
    """Who's logged in, a New chat button and this user's saved conversations."""
    from services import chat_repository as repo

    ss = st.session_state
    with st.sidebar:
        st.markdown(f"Logged in as **{ss.username}**")
        if st.button("Log out", use_container_width=True):
            for key in list(ss.keys()):
                del ss[key]
            _remember_chat_in_url(None)
            st.rerun()
        st.divider()
        if st.button("➕ New chat", use_container_width=True):
            _set_chat(_fresh_chat())
            st.rerun()

        _render_profile()
        st.subheader("Your chats")
        try:
            conversations = repo.list_conversations(_chat_db(), ss.user_id)
        except PyMongoError:
            log.warning("Could not list conversations from MongoDB.", exc_info=True)
            st.warning("Couldn't load your chats.")
            return
        if not conversations:
            st.caption("No saved chats yet.")
        for conv in conversations:
            current = conv.id == ss.conversation_id
            if st.button(conv.title or "Untitled chat", key=f"conv_{conv.id}",
                         type="primary" if current else "secondary",
                         use_container_width=True) and not current:
                _open_conversation(conv)


_PROFILE_LABELS = {"usual_departure_point": "Usually departs from", "food": "Food",
                   "interest": "Likes", "pace": "Pace", "hotel": "Hotel taste",
                   "hotel_stars": "Usual hotel stars",
                   "accessibility": "Needs"}


def _render_profile() -> None:
    """What the agent has learned about the user (from their chats); each item can be
    removed. Nothing here is typed in by the user."""
    from datetime import date

    from services import user_profile

    ss = st.session_state
    try:
        profile, companions = user_profile.load_user_profile(_chat_db(), ss.user_id)
    except Exception:
        log.warning("Could not load the user's profile.", exc_info=True)
        return
    from models.user import SINGLE_VALUE_CATEGORIES

    in_use = {c: user_profile._pick_single(f for f in profile.facts
                                           if f.confirmed and f.category == c)
              for c in SINGLE_VALUE_CATEGORIES}
    # one-value facts: only the one in use is listed (others count as noticed)
    confirmed = [f for f in profile.facts if f.confirmed
                 and (f.category not in SINGLE_VALUE_CATEGORIES or f is in_use[f.category])]
    noticed = [f for f in profile.facts if f not in confirmed]
    with st.expander("🧠 What I know about you"):
        if not (confirmed or companions or noticed):
            st.caption("Nothing yet. I learn from what you tell me in your trip chats.")
        for i, fact in enumerate(confirmed):
            text, remove = st.columns([5, 1])
            text.markdown(f"**{_PROFILE_LABELS[fact.category]}:** {fact.value}",
                          help="You said: " + " / ".join(f'"{q}"' for q in fact.quotes))
            if remove.button("✕", key=f"forget_fact_{i}", help="Forget this"):
                user_profile.forget_fact(_chat_db(), ss.user_id, fact.category, fact.value)
                st.rerun()
        if companions:
            st.markdown("**Travels with**")
            today = date.today()
            for c in companions:
                text, remove = st.columns([5, 1])
                text.markdown(f"- {c.summary(today)}")
                if remove.button("✕", key=f"forget_companion_{c.id}", help="Forget this person"):
                    user_profile.forget_companion(_chat_db(), ss.user_id, c.id)
                    st.rerun()
        if noticed:
            st.caption("Noticed once (used after another mention): "
                       + ", ".join(f"{_PROFILE_LABELS[f.category].lower()} {f.value}"
                                   for f in noticed))


def _message_text(msg: dict) -> str:
    """Text saved to MongoDB; widget messages get a short factual summary."""
    ss = st.session_state
    kind = msg.get("kind")
    if kind == "hotels":
        hotels = ss.hotel_outcome.result.hotels if ss.hotel_outcome else []
        return "Recommended hotels: " + ", ".join(h.name for h in hotels)
    if kind == "rates":
        rates = ss.hotel_rates.get(msg["hotel_id"])
        return f"Live room prices for {msg['hotel_name']}: {len(rates.offers) if rates else 0} options"
    if kind == "prebook":
        p = ss.prebooks[msg["prebook_id"]]
        return (f"Room held: {p.room_name} at {p.hotel_name}, {p.price:,.2f} {p.currency} "
                f"(prebook {p.prebook_id})")
    if kind == "booking":
        b = ss.bookings[msg["prebook_id"]]
        return f"Booking {b.booking_id} - {b.status}"
    if kind == "flights_ready":
        f = ss.flights
        from ui.flight_view import over_budget_only
        return (f"{_FLIGHTS_SUMMARY}{len(f.get('recommended_flights') or [])} option(s) "
                f"{f.get('origin')} → {f.get('destination')}"
                + (" (all over the flight budget)" if over_budget_only(f) else ""))
    if kind == "flight_booking":
        b = ss.flight_booking
        return (f"{_FLIGHT_BOOKING_SUMMARY}{b.booking_ref or b.booking_id} - {b.status} "
                f"({b.route})")
    if kind == "itinerary_ready":
        it = ss.itinerary
        return f"{_ITINERARY_SUMMARY}{len(it.days)}-day plan for {it.destination}"
    return msg["content"]


def _persist(msg: dict) -> None:
    """Save one chat message; the conversation is created with the first one.

    Failures are logged and ignored so the chat keeps working through a MongoDB outage.
    """
    from services import chat_repository as repo

    db = _chat_db()
    ss = st.session_state
    try:
        if ss.conversation_id is None:
            first_user = next((m["content"] for m in ss.messages if m["role"] == "user"),
                              _message_text(msg))
            ss.conversation_id = repo.create_conversation(
                db, ss.user_id, ss.thread_id, first_user.strip()[:60])
            _remember_chat_in_url(ss.conversation_id)
        repo.add_message(db, ss.conversation_id, msg["role"], _message_text(msg))
    except Exception:
        log.warning("Could not save chat message to MongoDB.", exc_info=True)


def _add_message(msg: dict) -> None:
    st.session_state.messages.append(msg)
    _persist(msg)


def _say(content: str) -> None:
    _add_message({"role": "assistant", "content": content})


def _hotel_waiting() -> bool:
    outcome = st.session_state.hotel_outcome
    return outcome is not None and outcome.needs_input


def _agent_waiting() -> bool:
    """The hotel or the flight agent is waiting for the user's answer."""
    flight = st.session_state.flight_outcome
    return _hotel_waiting() or (flight is not None and flight.needs_input)


def _valid_itinerary(itinerary) -> bool:
    """A real result: at least one day with at least one activity."""
    return itinerary is not None and any(day.activities() for day in itinerary.days)


def _workspace_unlocked() -> bool:
    return _valid_itinerary(st.session_state.itinerary)


def _apply_itinerary(outcome) -> None:
    """Announce the itinerary result once: unlock the workspace, or report the failure.

    The itinerary agent runs in parallel with the hotel agent and is usually done by
    the time the hotel agent asks its first question.
    """
    ss = st.session_state
    if ss.itinerary is not None or ss.itinerary_error:
        return                                     # already announced
    if _valid_itinerary(outcome.itinerary):
        ss.itinerary = outcome.itinerary
        _add_message({"role": "assistant", "kind": "itinerary_ready"})
    elif outcome.itinerary_error or outcome.itinerary is not None:
        ss.itinerary_error = outcome.itinerary_error or "the plan came back empty."
        _say(f"Sorry, I couldn't plan the itinerary: {ss.itinerary_error}")


def _apply_flights(outcome) -> None:
    """Announce the flight result once it's final: unlock the Flights page, or say why
    the search failed. Nothing while the flight agent is still asking."""
    ss = st.session_state
    flight = getattr(outcome, "flight", None)
    if ss.flights is not None or ss.flight_error or flight is None or flight.needs_input:
        return
    if flight.status == "error":
        ss.flight_error = flight.error
        _say(f"Sorry, I couldn't find flights: {flight.error}")
    else:
        ss.flights = outcome.flights
        _add_message({"role": "assistant", "kind": "flights_ready"})


def _apply_trip_outcome(outcome) -> None:
    """Flights / itinerary notices (once ready), the hotel results (once), then the
    pending question (the hotel agent's first, then the flight agent's).

    Only the agents for the requested tasks ran; outcome.hotel is None without
    accommodation and outcome.flight is None without flights.
    """
    ss = st.session_state
    before = ss.hotel_outcome
    ss.hotel_outcome = outcome.hotel
    ss.flight_outcome = getattr(outcome, "flight", None)
    if getattr(outcome, "budget", None) is not None:
        ss.budget = outcome.budget
    _apply_flights(outcome)
    _apply_itinerary(outcome)
    hotel = outcome.hotel
    # hotel results are announced once, when the hotel agent stops asking
    if hotel is not None and not hotel.needs_input and (before is None or before.needs_input):
        if hotel.status == "error":
            _say(f"Sorry, I couldn't find hotels: {hotel.error}")
        else:
            _add_message({"role": "assistant", "kind": "hotels"})
    if outcome.needs_input:
        pending = getattr(outcome, "pending", None) or hotel
        _say(pending.question)


def _start_trip_agents(payload) -> None:
    """Input pipeline output -> hotel + itinerary agents in parallel (same thread)."""
    from ui.trip_view import start_trip

    _apply_trip_outcome(start_trip(payload, st.session_state.thread_id))


def _handle_user_message(text: str, answer=None) -> None:
    """One trip-chat turn. ``text`` is shown; ``answer`` (default: text) goes to the
    graph, e.g. a list of task keys for the task picker."""
    from workflows.input_pipeline import handle_user_message

    ss = st.session_state
    turn_index = sum(1 for m in ss.messages if m["role"] == "user")
    result = handle_user_message(_get_input_graph(), ss.thread_id,
                                 text if answer is None else answer, turn_index,
                                 user_profile=_profile_context() if turn_index == 0 else None)

    _add_message({"role": "user", "content": text})
    ss.tasks_prompt = None
    if not result.complete:
        _say(result.question)
        if result.kind == "tasks":
            ss.tasks_prompt = _tasks_prompt(result)
    elif not st.session_state.done:
        st.session_state.done = True
        _learn_profile()
        _start_trip_agents(result.payload)


def _profile_context() -> dict:
    """What earlier chats taught us about this user ({} if nothing or MongoDB is down)."""
    from services import user_profile

    try:
        return user_profile.load_context(_chat_db(), st.session_state.user_id)
    except Exception:
        log.warning("Could not load the user's profile.", exc_info=True)
        return {}


def _learn_profile() -> None:
    """Trip details complete: learn lasting facts from this chat, in the background."""
    from services import user_profile
    from services.checkpointing import thread_config

    ss = st.session_state
    if ss.conversation_id is None:
        return
    try:
        snap = _get_input_graph().get_state(thread_config(ss.thread_id))
        history = (snap.values or {}).get("conversation_history") or []
        user_profile.learn_in_background(_chat_db(), ss.user_id, ss.conversation_id, history)
    except Exception:
        log.warning("Could not start learning the user's profile.", exc_info=True)


def _save_selection(hotel) -> None:
    """Remember the picked hotel in MongoDB (a selection, not a booking: no PDF)."""
    from services import booking_repository as repo

    ss = st.session_state
    if ss.conversation_id is None:
        return
    try:
        repo.record_hotel_selection(
            _chat_db(), user_id=ss.user_id, conversation_id=ss.conversation_id,
            thread_id=ss.thread_id, hotel=hotel, stay=ss.hotel_outcome.result.stay)
    except Exception:
        log.warning("Could not save the hotel selection to MongoDB.", exc_info=True)


def _on_hotel_selected(hotel) -> None:
    """Select -> saved as the selection, then live room prices added to the chat."""
    from ui.hotel_view import fetch_room_offers

    _save_selection(hotel)
    cache = st.session_state.hotel_rates
    if hotel.hotel_id not in cache:
        stay = st.session_state.hotel_outcome.result.stay
        with st.spinner(f"Checking live prices for {hotel.name}…"):
            rates, error = fetch_room_offers(hotel.hotel_id, stay)
        if error:
            _say(f"Sorry, I couldn't get prices for {hotel.name}: {error}")
            return
        cache[hotel.hotel_id] = rates
    _add_message({"role": "assistant", "kind": "rates",
                                      "hotel_id": hotel.hotel_id, "hotel_name": hotel.name})


def _on_prebook(offer, hotel_name: str) -> None:
    """Prebook -> the held room appears at the end of the chat with a Book button."""
    from ui.hotel_view import prebook_room

    with st.spinner(f"Holding {offer.room_name} at {hotel_name}…"):
        prebook, error = prebook_room(offer, hotel_name)
    if error:
        _say(f"Sorry, I couldn't prebook {offer.room_name}: {error}")
        return
    st.session_state.prebooks[prebook.prebook_id] = prebook
    _save_selected_room(prebook, offer.offer_id)
    _record_hotel_cost(prebook)
    _add_message({"role": "assistant", "kind": "prebook",
                                      "prebook_id": prebook.prebook_id})


def _hotel_stars(hotel_id):
    outcome = st.session_state.hotel_outcome
    hotels = outcome.result.hotels if outcome is not None and outcome.result else []
    return next((h.stars for h in hotels if h.hotel_id == hotel_id), None)


def _record_hotel_cost(prebook) -> None:
    """The prebook price is verified: recalculate the shared trip budget with it."""
    from ui.trip_view import record_hotel_cost

    budget = record_hotel_cost(st.session_state.thread_id, prebook, _hotel_stars(prebook.hotel_id))
    if budget is not None:
        st.session_state.budget = budget


def _save_selected_room(prebook, offer_id) -> None:
    from services import booking_repository as repo

    ss = st.session_state
    if ss.conversation_id is None:
        return
    try:
        repo.record_selected_room(_chat_db(), conversation_id=ss.conversation_id,
                                  prebook=prebook, offer_id=offer_id)
    except Exception:
        log.warning("Could not save the selected room to MongoDB.", exc_info=True)


def _save_booking(prebook, booking) -> None:
    """Store a provider-CONFIRMED booking and its confirmation PDF (GridFS).

    Nothing is stored for an unconfirmed booking. A storage failure never changes what
    the provider confirmed; it only adds a note to the confirmation.
    """
    from services import booking_repository as repo

    ss = st.session_state
    details, note = ss.booking_details.get(booking.booking_id, (None, None))
    if details is None or not details.is_confirmed:
        return

    def add_note(text):
        ss.booking_details[booking.booking_id] = (details, f"{note} {text}" if note else text)

    db = _chat_db()
    try:
        record = repo.save_confirmed_booking(
            db, user_id=ss.user_id, conversation_id=ss.conversation_id,
            thread_id=ss.thread_id, details=details, hotel_id=prebook.hotel_id)
    except Exception:
        log.exception("Could not save booking %s to MongoDB.", booking.booking_id)
        add_note("This booking is confirmed by the provider, but it couldn't be saved to "
                 "your account.")
        return
    pdf = ss.booking_pdfs.get(booking.booking_id)
    if pdf:
        try:
            repo.store_booking_pdf(db, record, pdf)
        except Exception:
            log.exception("Could not store the PDF for booking %s.", booking.booking_id)
            add_note("The confirmation PDF couldn't be saved to your account; download it here.")


def _on_book(prebook, guest) -> None:
    """Book -> final booking via /rates/book; confirmation added to the chat."""
    from ui.hotel_view import book_room

    if prebook.prebook_id in st.session_state.bookings:     # never book twice
        return
    with st.spinner(f"Booking {prebook.room_name} at {prebook.hotel_name}…"):
        booking, error = book_room(prebook, guest)
    if error:
        _say(f"Sorry, the booking didn't go through: {error}")
        return
    st.session_state.bookings[prebook.prebook_id] = booking
    _load_confirmation(booking)
    _save_booking(prebook, booking)
    _add_message({"role": "assistant", "kind": "booking",
                                      "prebook_id": prebook.prebook_id})


# ── Flight booking (Flights page) ────────────────────────────────────────────

def _on_flight_select(flight: dict) -> None:
    """Re-check the chosen option's price (verify); required before holding it."""
    from ui.flight_view import verify_flight

    ss = st.session_state
    with st.spinner("Checking the current price…"):
        verify, error = verify_flight(flight["flight_id"])
    ss.flight_notice = error
    if verify is not None:
        ss.flight_selected, ss.flight_verify, ss.flight_prebook = flight, verify, None


def _on_flight_prebook(passengers, contact) -> None:
    """Hold the verified fare with the passengers' details; record it in the trip state."""
    from ui.flight_view import prebook_flight, record_flight_cost

    ss = st.session_state
    with st.spinner("Holding the fare…"):
        prebook, error = prebook_flight(ss.flight_verify.offer_id, passengers, contact)
    ss.flight_notice = error
    if prebook is None:
        return
    ss.flight_prebook = prebook
    budget = record_flight_cost(ss.thread_id, prebook, ss.flight_selected)
    if budget is not None:
        ss.budget = budget


def _on_flight_book(prebook) -> None:
    """Book the held fare once; wait for the provider's confirmation."""
    from ui.flight_view import book_flight

    ss = st.session_state
    if ss.flight_booking is not None:                      # never book twice
        return
    with st.spinner("Booking the flight…"):
        details, error = book_flight(prebook)
    ss.flight_notice = error
    if details is not None:
        _apply_flight_booking(details)


def _on_flight_refresh(details) -> None:
    from ui.flight_view import refresh_flight_booking

    fresh, error = refresh_flight_booking(details)
    st.session_state.flight_notice = error
    if fresh is not None:
        _apply_flight_booking(fresh)


def _apply_flight_booking(details) -> None:
    """Keep the provider's latest status and a PDF of it (any status; the PDF shows the
    status). Announce the booking in the chat once;
    save it (MongoDB + GridFS) once it is CONFIRMED."""
    from services import booking_repository as repo
    from services.booking_pdf import generate_flight_confirmation_pdf

    ss = st.session_state
    previous = ss.flight_booking
    was_confirmed = previous is not None and previous.is_confirmed
    ss.flight_booking = details
    if previous is None or previous.status != details.status or ss.flight_pdf is None:
        ss.flight_pdf = generate_flight_confirmation_pdf(details)
    if previous is None:
        _add_message({"role": "assistant", "kind": "flight_booking"})
    if not details.is_confirmed or was_confirmed:
        return
    if ss.conversation_id is not None:
        db = _chat_db()
        try:
            record = repo.save_confirmed_flight_booking(
                db, user_id=ss.user_id, conversation_id=ss.conversation_id,
                thread_id=ss.thread_id, details=details)
            repo.store_booking_pdf(db, record, ss.flight_pdf)
        except Exception:
            log.exception("Could not save flight booking %s.", details.booking_id)
            ss.flight_notice = ("The flight is booked, but it couldn't be saved to your "
                                "account. Keep the booking reference.")


def _rerun_after(fn):
    def run(*args):
        fn(*args)
        st.rerun()
    return run


def _render_flights_page() -> None:
    from ui.flight_view import (
        render_flight_booking,
        render_flight_options,
        render_flight_prebook,
        render_passenger_form,
        render_verified_fare,
    )

    ss = st.session_state
    booking, prebook = ss.flight_booking, ss.flight_prebook
    selected = (ss.flight_selected or {}).get("flight_id")
    render_flight_options(ss.flights, selected, on_select=_rerun_after(_on_flight_select),
                          locked=prebook is not None or booking is not None)
    if ss.flight_notice:
        st.error(ss.flight_notice)
    if booking is None and prebook is None and ss.flight_verify is not None:
        st.markdown("#### 🧾 Passenger details")
        render_verified_fare(ss.flight_verify)
        render_passenger_form(ss.flights.get("num_passengers") or 1, key=f"pax_{ss.thread_id}",
                              on_prebook=_rerun_after(_on_flight_prebook))
    if prebook is not None:
        render_flight_prebook(prebook, booked=booking is not None,
                              on_book=_rerun_after(_on_flight_book), budget=ss.budget)
    if booking is not None:
        render_flight_booking(booking, ss.flight_pdf, on_refresh=_rerun_after(_on_flight_refresh))


def _load_confirmation(booking) -> None:
    """Retrieve the booking record and build its PDF once; cached across reruns."""
    from services.booking_pdf import generate_booking_confirmation_pdf
    from ui.hotel_view import load_booking_details

    if booking.booking_id in st.session_state.booking_details:
        return
    with st.spinner("Fetching your booking confirmation…"):
        details, note = load_booking_details(booking)
    st.session_state.booking_details[booking.booking_id] = (details, note)
    if details is not None and details.is_confirmed:
        st.session_state.booking_pdfs[booking.booking_id] = (
            generate_booking_confirmation_pdf(details))


def _answer_hotel_question(text: str, answer=None) -> None:
    """Answer the pending agent question (hotel first, then flight) on the
    conversation's thread; the orchestrator resumes exactly that agent.

    ``text`` is shown in the chat; ``answer`` (default: the text) goes to the graph,
    e.g. [4.0, 5.0] for the star picker.
    """
    from ui.trip_view import resume_trip

    _add_message({"role": "user", "content": text})
    _apply_trip_outcome(resume_trip(st.session_state.thread_id,
                                    text if answer is None else answer))


def _star_question_pending(kind: str = "star_rating") -> bool:
    outcome = st.session_state.hotel_outcome
    return outcome is not None and outcome.needs_input and outcome.input_kind == kind


def _remember_stars(stars) -> None:
    """The user chose a star category: noted in their profile (counts from a 2nd chat)."""
    from services import user_profile

    ss = st.session_state
    if not stars or ss.conversation_id is None:
        return
    try:
        user_profile.record_star_choice(_chat_db(), ss.user_id, ss.conversation_id, stars)
    except Exception:
        log.warning("Could not save the star choice to the profile.", exc_info=True)


# ── Main UI ────────────────────────────────────────────────────────────────────
if st.session_state.user_id is None:
    _login_page()
    st.stop()

try:
    _get_input_graph()               # also initialises the MongoDB checkpointer
except Exception as exc:
    log.exception("Conversation state storage unavailable.")
    st.title("✈️ AI Travel Agent")
    st.error(f"Conversation state storage is unavailable: {exc}")
    st.stop()

_reopen_chat_from_url()
_render_sidebar()
st.title("✈️ AI Travel Agent")

try:
    _get_llm(api_key)
except Exception as exc:
    st.error(f"Could not initialise LLM client: {exc}")
    st.stop()

_PAGES = {"chat": "💬 Chat", "workspace": "🗺️ Trip Workspace", "flights": "✈️ Flights"}


def _unlocked_pages() -> list[str]:
    ss = st.session_state
    return ["chat"] + (["workspace"] if _workspace_unlocked() else []) \
        + (["flights"] if ss.flights else [])


def _open_page(page: str) -> None:
    st.session_state.page = page
    st.session_state[f"nav_{st.session_state.thread_id}"] = _PAGES[page]


def _current_page() -> str:
    """Page switcher, shown once a page besides Chat is unlocked (itinerary / flights)."""
    ss = st.session_state
    pages = _unlocked_pages()
    if ss.page not in pages:
        ss.page = "chat"
    if len(pages) == 1:
        return "chat"
    key = f"nav_{ss.thread_id}"                # per conversation: a new chat starts on Chat
    if ss.get(key) not in [_PAGES[p] for p in pages]:
        ss[key] = _PAGES[ss.page]              # seed (or re-seed after switching chats)
    choice = st.segmented_control("Page", [_PAGES[p] for p in pages], key=key,
                                  label_visibility="collapsed")
    if choice:                                 # None = clicked the selected one again
        ss.page = next(k for k, v in _PAGES.items() if v == choice)
    return ss.page


_page = _current_page()
if _page == "workspace":
    from ui.trip_view import render_trip_workspace, trip_summary
    render_trip_workspace(st.session_state.itinerary,
                          trip_summary(_get_input_graph(), st.session_state.thread_id),
                          st.session_state.budget)
    st.stop()                                  # the chat (and its input box) stay untouched
if _page == "flights":
    _render_flights_page()
    st.stop()

for i, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        if msg.get("kind") == "hotels":
            from ui.hotel_view import render_hotel_results
            render_hotel_results(st.session_state.hotel_outcome.result, "hotel_selected",
                                 on_select=_on_hotel_selected)
        elif msg.get("kind") == "rates":
            from ui.hotel_view import render_room_offers
            render_room_offers(msg["hotel_name"], st.session_state.hotel_rates[msg["hotel_id"]],
                               on_prebook=lambda o, name=msg["hotel_name"]: _on_prebook(o, name),
                               key=f"msg{i}")
        elif msg.get("kind") == "prebook":
            from ui.hotel_view import render_prebook
            from ui.trip_view import hotel_budget_fit
            pid = msg["prebook_id"]
            prebook = st.session_state.prebooks[pid]
            render_prebook(prebook, pid in st.session_state.bookings, on_book=_on_book,
                           budget_fit=hotel_budget_fit(st.session_state.budget, prebook,
                                                       _hotel_stars(prebook.hotel_id)))
        elif msg.get("kind") == "booking":
            from ui.hotel_view import render_booking_confirmation
            booking = st.session_state.bookings[msg["prebook_id"]]
            details, note = st.session_state.booking_details.get(booking.booking_id, (None, None))
            if details is None:
                st.error(f"Booking {booking.booking_id} was made (status {booking.status}), "
                         "but its details couldn't be loaded. " + (note or ""))
            else:
                render_booking_confirmation(details, st.session_state.booking_pdfs.get(
                    booking.booking_id), note)
        elif msg.get("kind") == "itinerary_ready":
            it = st.session_state.itinerary
            if it is None:
                st.markdown("Your trip itinerary was prepared.")
            else:
                st.success(f"🗺️ **Your trip itinerary is ready**: {len(it.days)} day(s) in "
                           f"{it.destination}.")
                st.button("Open Trip Workspace", key=f"open_ws_{i}", on_click=_open_page,
                          args=("workspace",))
        elif msg.get("kind") == "flights_ready":
            f = st.session_state.flights
            st.success(f"✈️ **Flight options are ready**: {f.get('origin')} → "
                       f"{f.get('destination')}")
            from ui.flight_view import over_budget_only
            options = f.get("recommended_flights") or []
            if any(o.get("extra_stops") for o in options):
                st.warning("⚠️ No flight with your preferred number of stops fits your "
                           "budget, so options with one more stop are included too. Each "
                           "option shows how much it overshoots your budget.")
            elif over_budget_only(f):
                st.warning("⚠️ No flight fits your flight budget, so the options shown are "
                           "the cheapest ones and they overshoot your budget.")
            st.caption("Recommendations only: nothing has been booked.")
            st.button("Open Flights", key=f"open_fl_{i}", on_click=_open_page, args=("flights",))
        elif msg.get("kind") == "flight_booking":
            from ui.flight_view import render_flight_booking
            if st.session_state.flight_booking is not None:
                render_flight_booking(st.session_state.flight_booking,
                                      st.session_state.flight_pdf)
        elif msg.get("kind") == "saved_booking":
            from ui.hotel_view import render_booking_confirmation
            details, pdf = st.session_state.saved_bookings[msg["ref"]]
            render_booking_confirmation(details, pdf, "Restored from your saved bookings.")
        else:
            st.markdown(msg["content"])

if st.session_state.read_only:
    st.info(st.session_state.notice or "This saved chat can't be continued. "
            "Use **New chat** in the sidebar to plan another trip.")
elif st.session_state.tasks_prompt:
    from ui.trip_view import render_task_picker

    prompt = st.session_state.tasks_prompt
    tasks = render_task_picker(prompt, key=f"tasks_{st.session_state.thread_id}")
    if tasks is not None:
        with st.spinner("Starting your trip agents…"):
            _handle_user_message(", ".join(prompt["labels"][t] for t in tasks), tasks)
        st.rerun()
elif _star_question_pending("star_confirm"):
    from agents.hotel_agent.nodes import star_label
    from ui.hotel_view import render_star_confirm

    usual = st.session_state.hotel_outcome.options
    keep = render_star_confirm(usual, key=f"star_confirm_{st.session_state.hotel_outcome.thread_id}")
    if keep is True:
        _remember_stars(usual)
        with st.spinner("Locating that area, then searching and ranking hotels…"):
            _answer_hotel_question(f"Yes, {star_label(usual)}", True)
        st.rerun()
    elif keep is False:
        _answer_hotel_question("No, show me the options", False)
        st.rerun()
elif _star_question_pending():
    from agents.hotel_agent.nodes import star_label
    from ui.hotel_view import render_star_picker

    stars = render_star_picker(st.session_state.hotel_outcome,
                               key=f"stars_{st.session_state.hotel_outcome.thread_id}")
    if stars is not None:
        _remember_stars(stars)
        with st.spinner("Locating that area, then searching and ranking hotels…"):
            _answer_hotel_question(star_label(stars), stars)
        st.rerun()
elif not st.session_state.done or _agent_waiting():
    placeholder = (
        "e.g. Plan a trip to Jaipur for 3-4 days"
        if not st.session_state.messages
        else "Type your answer…"
    )
    user_input = st.chat_input(placeholder)
    if user_input:
        with st.chat_message("user"):
            st.markdown(user_input)
        if st.session_state.done:
            busy = ("Locating that area, then searching and ranking hotels…"
                    if _hotel_waiting() else "Searching and ranking flights…")
            with st.spinner(busy):
                _answer_hotel_question(user_input)
        else:
            with st.spinner("Thinking…"):
                try:
                    _handle_user_message(user_input)
                except ValueError as exc:
                    st.error(str(exc))
                    st.stop()
        st.rerun()
