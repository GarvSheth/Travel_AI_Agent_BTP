"""main.py CLI: trip chat -> hotel questions -> prices -> prebook -> book -> PDF (all faked)."""
import pytest

import main
from agents.hotel_agent import (
    BookingResult,
    HotelRates,
    HotelRecommendationResult,
    HotelWorkflowOutcome,
    PrebookResult,
    RecommendedHotel,
    RoomOffer,
)

_REQUIRED = {
    "destination": "Udaipur", "origin": "Chennai", "departure_date": "2027-01-10",
    "duration_min_days": 3, "duration_max_days": 3, "num_travelers": 2,
    "budget": 50000, "currency": "INR",
}


TASKS_LOG: list = []                      # requested_tasks the orchestrator received


def _itinerary():
    from agents.itinerary_agent import Activity, Itinerary, ItineraryDay
    return Itinerary("Udaipur", "Udaipur", "IN", "INR", [ItineraryDay(
        1, "2027-01-10", "Lakes", morning=[Activity("City Palace", "City Palace", "Palace.", 300)])])


@pytest.fixture
def cli(fake_llm, monkeypatch):
    fake_llm(extractions=[_REQUIRED, {}], questions=["Any preferences? Feel free to skip."])
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "o-key")
    monkeypatch.setenv("NUITEE_API_KEY", "n-key")
    monkeypatch.setattr("main.load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr("main.initialize_client", lambda key: None)
    from langgraph.checkpoint.memory import InMemorySaver
    monkeypatch.setattr("main._memory_fallback", InMemorySaver())   # never touch MongoDB

    calls = []
    hotel = RecommendedHotel("lp1", "Lake Palace", 1, 92, "Lakeside", 5, 9.1, 800, "Pichola",
                             "Udaipur", None, 1.4, "Iconic")

    def fake_search(request, **kw):
        calls.append(("start", request.city, request.adults))
        return HotelWorkflowOutcome("t-1", "needs_input", question="Where in Udaipur?")

    def fake_resume(thread_id, answer, **kw):
        calls.append(("resume", thread_id, answer))
        stay = calls_stay["stay"]
        return HotelWorkflowOutcome(thread_id, "complete", result=HotelRecommendationResult(
            [hotel], 7, None, stay=stay))

    calls_stay = {}

    def capture_stay(request, **kw):
        calls_stay["stay"] = request.stay
        return fake_search(request, **kw)

    def fake_rates(self, hotel_id, stay):
        calls.append(("rates", hotel_id))
        return HotelRates(hotel_id, stay, [RoomOffer("offer-1", "Lake View", "Room Only", True,
                                                     2, 40000.0, "INR", True)], sandbox=True)

    def fake_prebook(self, offer_id, hotel_name):
        calls.append(("prebook", offer_id))
        return PrebookResult("pb-1", "lp1", hotel_name, "Lake View", "Room Only", "2027-01-10",
                             "2027-01-12", 40000.0, "INR", True, 1, False, False, sandbox=True)

    def fake_book(self, prebook, guest):
        calls.append(("book", prebook.prebook_id, guest.email))
        return BookingResult("bk-1", "CONFIRMED", prebook.hotel_name, prebook.check_in,
                             prebook.check_out, prebook.price, "INR", "test", True, None,
                             sandbox=True, raw={})

    def fake_details(booking_id, client=None):
        from agents.hotel_agent.booking import parse_booking_details
        calls.append(("details", booking_id))
        return parse_booking_details({"data": {
            "bookingId": booking_id, "status": "CONFIRMED", "sandbox": 1, "price": 40000.0,
            "currency": "INR", "checkin": "2027-01-10", "checkout": "2027-01-12",
            "paymentStatus": "succeeded", "hotel": {"name": "Lake Palace"}, "tag": "RFN"}})

    monkeypatch.setattr("agents.hotel_agent.search_hotels", capture_stay)
    monkeypatch.setattr("agents.hotel_agent.resume_hotel_search", fake_resume)

    # main.plan_trip runs the trip orchestrator; stub it around the fake hotel outcomes
    import agents.hotel_agent as ha
    from agents.hotel_agent import hotel_request_from_trip
    from tests.test_flight_agent import flight_result
    from workflows.trip_orchestrator import TripAgentsOutcome

    tasks_seen = {}
    TASKS_LOG.clear()

    def as_trip(thread, h):
        tasks = tasks_seen[thread]
        flights, flight = flight_result() if "flights" in tasks else (None, None)
        return TripAgentsOutcome(thread, h, _itinerary() if "itinerary" in tasks else None,
                                 None, flights, tasks, flight=flight)

    def start(payload, thread, **kw):
        tasks_seen[thread] = list(payload.requested_tasks)
        TASKS_LOG.append(list(payload.requested_tasks))
        hotel = (ha.search_hotels(hotel_request_from_trip(payload), thread_id=thread)
                 if "accommodation" in payload.requested_tasks else None)
        return as_trip(thread, hotel)

    monkeypatch.setattr("workflows.trip_orchestrator.start_trip_agents", start)
    monkeypatch.setattr("workflows.trip_orchestrator.resume_trip_agents",
                        lambda thread, answer, **kw: as_trip(thread,
                                                             ha.resume_hotel_search(thread, answer)))
    monkeypatch.setattr("agents.hotel_agent.HotelAgent.__init__", lambda self, *a, **k: None)
    monkeypatch.setattr("agents.hotel_agent.HotelAgent.get_room_offers", fake_rates)
    monkeypatch.setattr("agents.hotel_agent.HotelAgent.prebook", fake_prebook)
    monkeypatch.setattr("agents.hotel_agent.HotelAgent.book", fake_book)
    monkeypatch.setattr("agents.hotel_agent.get_booking_details", fake_details)

    def script(answers):
        answers = list(answers)
        monkeypatch.setattr(main.console, "input", lambda prompt="": answers.pop(0))
        return answers
    return calls, script


def test_cli_full_flow_books_and_saves_pdf(cli, tmp_path):
    calls, script = cli
    left = script([
        "Plan a trip to Udaipur from Chennai, Jan 10-12 2027, 2 of us, 50000 rupees",
        "skip",                                   # optional preferences
        "2,3",                                    # tasks: accommodation + itinerary
        "near Lake Pichola",                      # hotel location question
        "1",                                      # hotel
        "1",                                      # room offer -> prebook
        "Asha", "Patel", "asha@example.com", "+91999",
        "y",                                      # confirm sandbox booking
    ])

    main.run(["--pdf-dir", str(tmp_path)])

    assert left == []
    assert calls[0] == ("start", "Udaipur", 2)
    assert [c[0] for c in calls[1:]] == ["resume", "rates", "prebook", "book", "details"]
    assert calls[4] == ("book", "pb-1", "asha@example.com")
    pdf = tmp_path / "booking_confirmation_bk-1.pdf"
    assert pdf.read_bytes().startswith(b"%PDF-")


def test_cli_declining_booking_makes_no_booking(cli, tmp_path):
    calls, script = cli
    script(["Plan a trip to Udaipur from Chennai, Jan 10-12 2027, 2 of us, 50000 rupees",
            "skip", "2,3", "near Lake Pichola", "1", "1",
            "Asha", "Patel", "asha@example.com", "+91999", "n"])

    main.run(["--pdf-dir", str(tmp_path)])

    assert not any(c[0] == "book" for c in calls)
    assert list(tmp_path.iterdir()) == []


def test_cli_missing_nuitee_key_stops_early(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "o-key")
    monkeypatch.delenv("NUITEE_API_KEY", raising=False)
    monkeypatch.setattr("main.load_dotenv", lambda *a, **k: None)
    with pytest.raises(SystemExit, match="NUITEE_API_KEY"):
        main.bootstrap_credentials()


def test_cli_star_question_takes_numbered_choices(cli, tmp_path, monkeypatch):
    from agents.hotel_agent import HotelWorkflowOutcome
    import agents.hotel_agent as ha

    calls, script = cli
    first_resume = ha.resume_hotel_search

    def resume(thread_id, answer, **kw):
        if isinstance(answer, str):
            calls.append(("resume", thread_id, answer))
            return HotelWorkflowOutcome(thread_id, "needs_input", question="Which stars?",
                                        input_kind="star_rating", options=[3.0, 4.0, 5.0])
        calls.append(("stars", answer))
        return first_resume(thread_id, "done", **kw)

    monkeypatch.setattr("agents.hotel_agent.resume_hotel_search", resume)
    script(["Plan a trip to Udaipur from Chennai, Jan 10-12 2027, 2 of us, 50000 rupees",
            "skip", "2,3", "near Lake Pichola",
            "9", "4,2",                 # invalid, then "no preference" mixed with stars
            "2,3",                      # 4★ + 5★
            "q"])                       # quit at hotel choice

    main.run(["--pdf-dir", str(tmp_path)])

    assert ("stars", [4.0, 5.0]) in calls


def test_cli_shows_hotels_before_itinerary(cli, tmp_path, monkeypatch):
    calls, script = cli
    order = []
    real_hotels, real_itinerary = main.show_hotels, main.show_itinerary
    monkeypatch.setattr("main.show_hotels", lambda r: (order.append("hotels"), real_hotels(r)))
    monkeypatch.setattr("main.show_itinerary",
                        lambda o: (order.append("itinerary"), real_itinerary(o)))
    script(["Plan a trip to Udaipur from Chennai, Jan 10-12 2027, 2 of us, 50000 rupees",
            "skip", "2,3", "near Lake Pichola", "q"])
    main.run(["--pdf-dir", str(tmp_path)])
    assert order == ["hotels", "itinerary"]       # then the picker (quit here)


def test_cli_task_choice_runs_only_chosen_agents(cli, tmp_path, monkeypatch):
    calls, script = cli
    shown = []
    monkeypatch.setattr("main.show_flights", lambda f: shown.append(("flights", f.status)))
    monkeypatch.setattr("main.book_flight", lambda result, pdf_dir: None)
    monkeypatch.setattr("main.show_itinerary", lambda o: shown.append(("itinerary",)))
    monkeypatch.setattr("main.show_hotels", lambda r: shown.append(("hotels",)))
    script(["Plan a trip to Udaipur from Chennai, Jan 10-12 2027, 2 of us, 50000 rupees",
            "skip", "0", "1,3"])                # invalid choice, then flights + itinerary
    main.run(["--pdf-dir", str(tmp_path)])
    assert TASKS_LOG == [["flights", "itinerary"]]
    assert not any(c[0] == "start" for c in calls)            # hotel agent not started
    assert shown == [("flights", "complete"), ("itinerary",)]
    assert list(tmp_path.iterdir()) == []                      # no booking, no PDF



def test_cli_books_a_flight_with_passenger_details(cli, tmp_path, monkeypatch):
    """Pick option 1 -> verify -> two passengers (one retried) -> hold -> book -> PDF."""
    from agents.flight_agent.booking import FlightBooker
    from tests.test_flight_agent import FakeBookingClient

    calls, script = cli
    client = FakeBookingClient(polls_until_confirmed=1)
    monkeypatch.setattr("agents.flight_agent.booking.FlightBooker",
                        lambda: FlightBooker(client, sleep=lambda s: None, polls=3, sandbox=True))
    monkeypatch.setattr("main.show_itinerary", lambda o: None)
    script(["Plan a trip to Udaipur from Chennai, Jan 10-12 2027, 2 of us, 50000 rupees",
            "skip", "1",                                          # flights only
            "1",                                                  # book option 1
            "Arjun", "Mehta", "1990-13-01", "M", "", "MR",       # bad date -> asked again
            "Arjun", "Mehta", "1990-01-01", "M", "", "MR",
            "Meera", "Mehta", "1992-05-02", "F", "IN", "MS",
            "arjun@example.com", "", "9999999999",
            "yes"])
    main.run(["--pdf-dir", str(tmp_path)])
    assert [c[0] for c in client.calls] == ["verify", "prebook", "book", "get_booking"]
    pax = client.calls[1][2]
    assert [(p["firstName"], p["birthday"], p["gender"]) for p in pax] == [
        ("Arjun", "1990-01-01", "M"), ("Meera", "1992-05-02", "F")]
    assert client.calls[1][3]["phoneCountryCode"] == "91"
    [pdf] = list(tmp_path.iterdir())
    assert pdf.name == "flight-FH-26B-CJ9AORMQ.pdf" and pdf.read_bytes().startswith(b"%PDF")
