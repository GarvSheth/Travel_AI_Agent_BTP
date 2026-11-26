"""Flight agent: LiteAPI client helpers, the trip adapter, the LangGraph workflow and
the booking steps.

The LiteAPI client and the LLM are faked; no network. Response parsing is checked
against real (trimmed) sandbox responses in tests/fixtures/liteapi_flights/.
"""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from agents.flight_agent import build_flight_graph, flight_request_from_trip
from agents.flight_agent.booking import (
    FlightBooker,
    FlightBookingDetails,
    FlightBookingError,
    FlightContact,
    FlightPassenger,
    parse_booking,
    parse_prebook,
    parse_verify,
)
from agents.flight_agent.clarification import CLARIFY_SCHEMA
from agents.flight_agent.graph import initial_state, resume_flight_search, search_flights_for_trip
from agents.flight_agent.ranking import RANKING_SCHEMA
from schemas.trip_schema import OrchestratorInput, TripExtraction
from services.flight_provider.liteapi_client import (
    LiteAPIClient,
    LiteAPIError,
    _extract_offers,
    normalize_offer,
)

FIXTURES = Path(__file__).parent / "fixtures" / "liteapi_flights"


def fixture(name):
    return json.loads((FIXTURES / f"{name}.json").read_text())


def first(resp):
    data = resp.get("data", resp)
    return data[0] if isinstance(data, list) else data


# ── Fakes ────────────────────────────────────────────────────────────────────

def offer(i, frm="PNQ", to="BOM", price=9000.0, currency="INR", stops=0, round_trip=True):
    o = {"option_id": f"{frm}-{to}-{i}", "airline": f"Air {i}", "airline_iata": "AI",
         "flight_number": f"AI{100 + i}", "origin": frm, "destination": to,
         "departure_time": "2026-11-14T08:00:00", "arrival_time": "2026-11-14T09:00:00",
         "duration": "1h 00m", "price": price, "currency": currency, "stops": stops,
         "departure_period": "morning", "cabin_class": "economy", "fare_family": "Economy",
         "expiration": "2026-11-14T00:00:00Z", "source": "liteapi", "is_cheapest": i == 1,
         "trip_type": "round_trip" if round_trip else "one_way"}
    if round_trip:
        o.update(return_airline=f"Air {i}", return_flight_number=f"AI{200 + i}",
                 return_departure_time="2026-11-16T18:00:00",
                 return_arrival_time="2026-11-16T19:00:00", return_duration="1h 00m",
                 return_stops=0, return_departure_period="evening")
    return o


class FakeFlightClient:
    """Stands in for LiteAPIClient: resolve_iata + search_flights (+ booking calls)."""

    CODES = {"Pune": ("PNQ", "Pune Airport"), "Mumbai": ("BOM", "Mumbai Airport"),
             "Goa": ("GOI", "Goa Dabolim")}

    def __init__(self, n=3, error=None):
        self.n, self.error = n, error
        self.searches: list[dict] = []

    def resolve_iata(self, name):
        if name in self.CODES:
            return self.CODES[name]
        raise ValueError(f"Could not resolve {name!r} to an IATA code.")

    def search_flights(self, **kw):
        self.searches.append(kw)
        if self.error:
            raise self.error
        return [offer(i, kw["origin"], kw["destination"], round_trip=bool(kw.get("return_date")))
                for i in range(1, self.n + 1)]


class FakeFlightLLM:
    """Clarification: asks once (unless ``clear``), then clear. Ranking: input order."""

    def __init__(self, clear=False):
        self.clear = clear
        self.clarify_calls: list[dict] = []
        self.rank_calls: list[dict] = []

    def structured_output(self, messages, system="", schema=None):
        payload = json.loads(messages[0]["content"])
        if schema is CLARIFY_SCHEMA:
            self.clarify_calls.append(payload)
            if self.clear or payload["preference_conversation"]:
                return json.dumps({"status": "clear", "cabin_class": "economy", "max_stops": 2,
                                   "preferred_departure_period": "any", "question": ""})
            return json.dumps({"status": "unclear", "cabin_class": "", "max_stops": 2,
                               "preferred_departure_period": "", "question":
                               "Economy or business, direct only, and what time of day?"})
        assert schema is RANKING_SCHEMA
        self.rank_calls.append(payload)
        return json.dumps({"rankings": [
            {"flight_id": f["flight_id"], "airline": f["airline"],
             "flight_number": f["flight_number"], "rank": i, "match_score": 90 - i,
             "explanation": "Fits."} for i, f in enumerate(payload["flights"], start=1)]})


def flight_result(origin="Chennai", destination="Udaipur", out_date="2027-01-10",
                  back_date="2027-01-12", travellers=2, budget=15000.0, currency="INR"):
    """A finished flight agent run as the orchestrator returns it:
    (TripState.flights dict, FlightWorkflowOutcome)."""
    from dataclasses import asdict

    from agents.flight_agent import RecommendedFlight
    from agents.flight_agent.graph import outcome_from_values

    def rec(i):
        return asdict(RecommendedFlight(
            f"offer-{i}", f"Air {i}", f"AI{100 + i}", "MAA", "UDR", f"{out_date}T08:00:00",
            f"{out_date}T10:00:00", "2h 00m", 10000.0 + i, currency, 0, "morning", "economy",
            i, 90 - i, "Direct and cheap.", trip_type="round_trip",
            return_flight_number=f"AI{200 + i}", return_departure_time=f"{back_date}T18:00:00",
            return_arrival_time=f"{back_date}T20:00:00", return_duration="2h 00m",
            return_stops=0))
    values = {"recommended_flights": [rec(1), rec(2)], "candidates_found": 7,
              "origin": origin, "destination": destination, "departure_date": out_date,
              "return_date": back_date, "num_passengers": travellers, "cabin_class": "economy",
              "max_stops": 2, "preferred_departure_period": "any", "budget": budget,
              "currency": currency, "warnings": [], "error": None}
    return values, outcome_from_values("t", values)


TRIP = OrchestratorInput(original_prompt="Mumbai trip", trip_extraction=TripExtraction(
    destination="Mumbai", origin="Pune", departure_date="2026-11-14", return_date="2026-11-16",
    duration_min_days=3, duration_max_days=3, num_travelers=2, budget=40000, currency="INR"))


# ── LiteAPI client ───────────────────────────────────────────────────────────

def api(airports=None, post=None):
    c = LiteAPIClient(api_key="test-key")
    c._get = MagicMock(return_value={"data": [{"airports": airports or []}]})
    c._post = MagicMock(return_value=post or {"data": []})
    return c


# what /data/flights/airports returned for "Goa" in the sandbox (Genoa first)
GOA = [{"city": "Genoa", "iata": "GOA", "name": "Genoa Cristoforo Colombo Airport",
        "hasAirlineService": True},
       {"city": "Goa", "iata": "GOI", "name": "Goa - All Airports", "hasAirlineService": False},
       {"city": "Goa", "iata": "GOI", "name": "Goa Dabolim International Airport",
        "hasAirlineService": True},
       {"city": "Mopa", "iata": "GOX", "name": "Manohar International Airport",
        "hasAirlineService": True}]


def test_goa_resolves_to_goa_not_genoa():
    assert api(GOA).resolve_iata("Goa") == ("GOI", "Goa Dabolim International Airport")
    assert api().resolve_iata("BOM") == ("BOM", "BOM")             # an uppercase code
    mumbai = [{"city": "Mumbai", "iata": "BOM", "name": "Chhatrapati Shivaji Maharaj Intl"},
              {"city": "Navi Mumbai", "iata": "NMI", "name": "Navi Mumbai International"}]
    assert api(mumbai).resolve_iata("Mumbai")[0] == "BOM"


def test_round_trip_is_one_search_with_two_legs_and_no_assumed_currency():
    c = api()
    c.search_flights("PNQ", "BOM", "2026-11-14", return_date="2026-11-16",
                     cabin_class="premium_economy")
    body = c._post.call_args.args[1]
    assert body["legs"] == [{"origin": "PNQ", "destination": "BOM", "date": "2026-11-14"},
                            {"origin": "BOM", "destination": "PNQ", "date": "2026-11-16"}]
    assert body["cabinClass"] == "PREMIUM_ECONOMY" and "currency" not in body
    c.search_flights("PNQ", "BOM", "2026-11-14", currency="inr")
    assert c._post.call_args.args[1]["currency"] == "INR"
    assert len(c._post.call_args.args[1]["legs"]) == 1


def test_real_round_trip_offers_split_by_direction():
    offers = _extract_offers(fixture("rates_round_trip")["data"])
    o = offers[0]
    assert o["trip_type"] == "round_trip" and (o["origin"], o["destination"]) == ("PNQ", "BOM")
    assert (o["stops"], o["return_stops"]) == (0, 0)               # not "1 stop"
    assert o["return_flight_number"] and o["return_departure_time"].startswith("2026-12-16")
    assert o["price"] > 0 and o["currency"] == "INR" and o["expiration"]
    one_way = _extract_offers(fixture("rates_one_way")["data"])[0]
    assert one_way["trip_type"] == "one_way" and "return_flight_number" not in one_way


def test_normalized_offer_never_assumes_usd():
    o = normalize_offer({"offerId": "x", "pricing": {"display": {"total": 5100}}},
                        [{"originCode": "PNQ", "destinationCode": "BOM",
                          "departureTime": "2026-11-14T18:30:00"}])
    assert (o["price"], o["currency"], o["departure_period"]) == (5100.0, None, "evening")
    assert "price_usd" not in o


# ── Trip adapter ─────────────────────────────────────────────────────────────

def test_trip_adapter_takes_currency_from_the_trip_and_not_the_total_budget():
    req = flight_request_from_trip(TRIP)
    assert (req.origin, req.destination, req.num_passengers) == ("Pune", "Mumbai", 2)
    assert req.currency == "INR" and req.budget is None        # set by the orchestrator
    assert "40,000" not in req.preferences and "budget" not in req.preferences
    no_currency = TRIP.model_copy(update={"trip_extraction": TRIP.trip_extraction.model_copy(
        update={"currency": None})})
    assert flight_request_from_trip(no_currency).currency is None   # never "USD"


def test_initial_state_keeps_city_names_as_written():
    req = flight_request_from_trip(TRIP)
    req.origin = "Goa"
    assert initial_state(req)["origin"] == "Goa"                     # not "GOA"


@pytest.mark.parametrize("missing", ["origin", "destination"])
def test_trip_adapter_requires_origin_and_destination(missing):
    trip = TRIP.model_copy(update={"trip_extraction": TRIP.trip_extraction.model_copy(
        update={missing: None})})
    with pytest.raises(ValueError):
        flight_request_from_trip(trip)


# ── Workflow ─────────────────────────────────────────────────────────────────

def run(client, llm, request):
    graph = build_flight_graph(client=client, llm=llm, checkpointer=InMemorySaver())
    return graph, search_flights_for_trip(request, thread_id="t1", graph=graph)


def test_asks_then_searches_round_trips_within_the_flight_budget():
    client, llm = FakeFlightClient(), FakeFlightLLM()
    req = flight_request_from_trip(TRIP)
    req.budget = 12000.0                                          # flight allocation
    graph, first_out = run(client, llm, req)
    assert first_out.needs_input and "business" in first_out.question and client.searches == []

    out = resume_flight_search("t1", "economy, any stops, mornings", graph=graph)
    assert out.status == "complete"
    [search] = client.searches                                    # one round-trip search
    assert (search["origin"], search["destination"], search["departure_date"],
            search["return_date"], search["currency"]) == (
        "PNQ", "BOM", "2026-11-14", "2026-11-16", "INR")
    r = out.result
    assert [f.flight_number for f in r.flights] == ["AI101", "AI102", "AI103"]
    f = r.flights[0]
    assert f.trip_type == "round_trip" and f.return_flight_number == "AI201"
    assert f.price == 9000.0 and f.expiration
    assert (r.budget, r.currency, r.candidates_found, r.num_passengers) == (12000.0, "INR", 3, 2)
    # ranked against the whole-journey flight budget; the LLM sees both directions
    [rank] = llm.rank_calls
    assert (rank["budget"], rank["budget_currency"]) == (12000.0, "INR")
    assert rank["flights"][0]["return"]["flight_number"] == "AI201"


class PricedFlightClient(FakeFlightClient):
    """Search returns one offer per price given."""

    def __init__(self, prices):
        super().__init__(n=len(prices))
        self.prices = prices

    def search_flights(self, **kw):
        self.searches.append(kw)
        return [offer(i, kw["origin"], kw["destination"], price=p)
                for i, p in enumerate(self.prices, start=1)]


def test_flights_over_budget_are_flagged_and_far_over_ones_dropped():
    # budget 10000: 9000 within, 10500 slightly over (kept, flagged), 15000 far over (dropped)
    req = flight_request_from_trip(TRIP)
    req.budget = 10000.0
    _, out = run(PricedFlightClient([15000.0, 10500.0, 9000.0]), FakeFlightLLM(clear=True), req)
    flights = out.result.flights
    assert [f.price for f in flights] == [9000.0, 10500.0]     # within budget ranks first
    assert [f.rank for f in flights] == [1, 2]
    assert flights[0].budget_fit["status"] == "within"
    assert flights[1].budget_fit["status"] == "slightly_over"
    assert any("Left out 1 flight" in w for w in out.result.warnings)


def test_no_flight_under_budget_shows_cheapest_few_flagged_as_over_budget():
    from ui.flight_view import over_budget_only

    req = flight_request_from_trip(TRIP)
    req.budget = 5000.0                                        # everything is >20% over
    _, out = run(PricedFlightClient([20000.0, 9000.0, 12000.0, 8000.0, 30000.0]),
                 FakeFlightLLM(clear=True), req)
    flights = out.result.flights
    assert [f.price for f in flights] == [8000.0, 9000.0, 12000.0]   # the 3 cheapest
    assert all(f.budget_fit["status"] == "far_over" for f in flights)
    assert flights[0].budget_fit["over_by"] == 3000.0
    [warning] = [w for w in out.result.warnings if "fits your flight budget" in w]
    assert "overshoot your budget" in warning and "5,000 INR" in warning
    from dataclasses import asdict
    assert over_budget_only({"recommended_flights": [asdict(f) for f in flights]})


def test_without_a_budget_flights_are_not_budget_checked():
    req = flight_request_from_trip(TRIP)
    req.budget = None
    _, out = run(PricedFlightClient([50000.0, 9000.0]), FakeFlightLLM(clear=True), req)
    assert [f.price for f in out.result.flights] == [50000.0, 9000.0]
    assert all(f.budget_fit is None for f in out.result.flights)


class StopsFlightClient(FakeFlightClient):
    """Search honours max_connections: ``fares`` is [(stops, price)]."""

    def __init__(self, fares):
        super().__init__(n=len(fares))
        self.fares = fares

    def search_flights(self, **kw):
        self.searches.append(kw)
        limit = kw.get("max_connections")
        return [{**offer(i, kw["origin"], kw["destination"], price=p, stops=s),
                 "return_stops": s}
                for i, (s, p) in enumerate(self.fares, start=1)
                if limit is None or s <= limit]


def direct_request(budget, max_stops=0):
    req = flight_request_from_trip(TRIP)
    req.budget, req.max_stops = budget, max_stops
    req.cabin_class, req.preferred_departure_period = "economy", "any"
    return req


def test_direct_over_budget_adds_one_stop_flights_and_suggests_the_cheaper_one():
    client, llm = StopsFlightClient([(0, 14000.0), (0, 16000.0), (1, 9000.0), (1, 11500.0),
                                     (2, 5000.0)]), FakeFlightLLM(clear=True)
    _, out = run(client, llm, direct_request(10000.0))
    # direct first; none fits the budget -> one more search allowing 1 stop
    assert [s["max_connections"] for s in client.searches] == [0, 1]
    flights = out.result.flights
    assert [(f.stops, f.price) for f in flights] == [
        (1, 9000.0), (1, 11500.0), (0, 14000.0), (0, 16000.0)]    # never the 2-stop one
    best = flights[0]
    assert best.suggested and best.extra_stops and best.budget_fit["status"] == "within"
    assert flights[2].budget_fit["over_by"] == 4000.0 and not flights[2].extra_stops
    assert not any(f.suggested for f in flights[1:])
    warnings = " ".join(out.result.warnings)
    assert "No direct flight fits your flight budget of 10,000 INR" in warnings
    assert "4,000 INR (40%) over budget" in warnings and "1-stop flights are included" in warnings
    assert "Suggested: Air 3 AI103 (1-stop) at 9,000 INR, fits your budget, 5,000 INR " \
           "cheaper than the cheapest direct flight" in warnings
    # the LLM keeps the 1-stop offers but knows the traveller prefers direct
    assert (llm.rank_calls[0]["max_stops"], llm.rank_calls[0]["preferred_max_stops"]) == (1, 0)


def test_direct_within_budget_does_not_search_for_more_stops():
    client = StopsFlightClient([(0, 9500.0), (1, 6000.0)])
    _, out = run(client, FakeFlightLLM(clear=True), direct_request(10000.0))
    assert [s["max_connections"] for s in client.searches] == [0]
    assert [f.stops for f in out.result.flights] == [0]
    assert not any(f.extra_stops or f.suggested for f in out.result.flights)


def test_one_stop_limit_relaxes_to_any_and_flags_overshoot_when_nothing_fits():
    client = StopsFlightClient([(1, 13000.0), (2, 12000.0)])
    _, out = run(client, FakeFlightLLM(clear=True), direct_request(10000.0, max_stops=1))
    assert [s["max_connections"] for s in client.searches] == [1, None]
    flights = out.result.flights
    assert [(f.stops, f.price) for f in flights] == [(2, 12000.0), (1, 13000.0)]
    assert flights[0].suggested and flights[0].budget_fit["status"] == "over"
    assert any("still 2,000 INR (20%) over your budget" in w for w in out.result.warnings)


def test_one_way_trip_has_no_return_leg():
    client, llm = FakeFlightClient(), FakeFlightLLM(clear=True)
    req = flight_request_from_trip(TRIP)
    req.return_date, req.budget = None, 12000.0
    _, out = run(client, llm, req)
    assert out.status == "complete" and client.searches[0]["return_date"] is None
    assert out.result.flights[0].trip_type == "one_way"
    assert "return" not in llm.rank_calls[0]["flights"][0]


def test_search_failure_is_an_error_not_a_crash():
    _, out = run(FakeFlightClient(error=LiteAPIError("LiteAPI 500: boom")),
                 FakeFlightLLM(clear=True), flight_request_from_trip(TRIP))
    assert out.status == "error" and "boom" in out.error


def test_unresolvable_city_is_an_error_not_a_crash():
    req = flight_request_from_trip(TRIP)
    req.destination = "Atlantis"
    _, out = run(FakeFlightClient(), FakeFlightLLM(clear=True), req)
    assert out.status == "error" and "Atlantis" in out.error


# ── Booking: parsing real sandbox responses ──────────────────────────────────

def test_parse_real_verify_prebook_and_booking():
    v = parse_verify(first(fixture("verify")), "offer-1")
    assert (v.price, v.currency, v.changed) == (11157.82, "INR", False)
    assert v.refundable is False and "Non-refundable ticket" in v.terms and v.baggage

    p = parse_prebook(first(fixture("prebook")), "offer-1", 1, sandbox=True)
    assert p.prebook_id and (p.price, p.currency, p.passengers) == (11157.82, "INR", 1)

    pending = parse_booking(first(fixture("book")), sandbox=True)
    assert pending.status == "PENDING_CONFIRMATION" and not pending.is_confirmed

    done = parse_booking(first(fixture("get_booking")), sandbox=True)
    assert done.is_confirmed and done.booking_ref == "FH-26B-CJ9AORMQ"
    assert done.airline_pnrs == ["ND RNKFZM"] and done.ticket_numbers
    assert done.route == "PNQ → BOM (round trip)"
    assert (done.start_date, done.end_date) == ("2026-12-14", "2026-12-16")
    assert [s.direction for s in done.segments] == ["OUTBOUND", "INBOUND"]
    assert FlightBookingDetails.from_dict(done.to_dict()) == done   # stored + restored


# ── Booking: the booker ──────────────────────────────────────────────────────

PAX = FlightPassenger("Arjun", "Mehta", "1990-01-01", "M", "IN", "MR")
CONTACT = FlightContact("Arjun", "Mehta", "arjun@example.com", "91", "9999999999")


class FakeBookingClient:
    def __init__(self, polls_until_confirmed=1, verify_error=None):
        self.calls: list = []
        self.left = polls_until_confirmed
        self.verify_error = verify_error

    def verify_offer(self, offer_id):
        self.calls.append(("verify", offer_id))
        if self.verify_error:
            raise self.verify_error
        return first(fixture("verify"))

    def prebook(self, offer_id, passengers, contact, use_payment_sdk=False):
        self.calls.append(("prebook", offer_id, passengers, contact, use_payment_sdk))
        return first(fixture("prebook"))

    def book(self, prebook_id, payment_method="ACC_CREDIT_CARD", transaction_id=None):
        self.calls.append(("book", prebook_id, payment_method))
        return first(fixture("book"))

    def get_booking(self, booking_id):
        self.calls.append(("get_booking", booking_id))
        self.left -= 1
        return first(fixture("get_booking" if self.left <= 0 else "book"))


def booker(client):
    return FlightBooker(client, sleep=lambda s: None, polls=3, sandbox=True)


def test_full_booking_flow_waits_for_confirmation():
    client = FakeBookingClient(polls_until_confirmed=2)
    b = booker(client)
    verify = b.verify("offer-1")
    prebook = b.prebook(verify.offer_id, [PAX], CONTACT)
    details = b.book(prebook)
    assert details.is_confirmed and details.sandbox
    kinds = [c[0] for c in client.calls]
    assert kinds == ["verify", "prebook", "book", "get_booking", "get_booking"]
    _, _, pax, contact, sdk = client.calls[1]
    assert pax == [{"passengerType": 0, "firstName": "Arjun", "lastName": "Mehta",
                    "birthday": "1990-01-01", "gender": "M", "nationality": "IN", "title": "MR"}]
    assert contact["phoneCountryCode"] == "91" and sdk is False
    assert client.calls[2][2] == "ACC_CREDIT_CARD"


def test_booking_still_pending_after_polling_is_reported_as_pending():
    client = FakeBookingClient(polls_until_confirmed=99)
    details = booker(client).book(booker(client).prebook("o", [PAX], CONTACT))
    assert details.status == "PENDING_CONFIRMATION" and not details.is_confirmed


def test_invalid_passenger_details_never_reach_the_api():
    client = FakeBookingClient()
    bad = FlightPassenger("", "Mehta", "01/01/1990", "male", "India")
    with pytest.raises(FlightBookingError) as err:
        booker(client).prebook("o", [bad], FlightContact("A", "B", "nope", "+", "12"))
    text = str(err.value)
    for problem in ("first and last name", "YYYY-MM-DD", "M, F or X", "2-letter", "email",
                    "country code", "phone"):
        assert problem in text
    assert client.calls == []


def test_expired_offer_has_a_clear_message():
    client = FakeBookingClient(verify_error=LiteAPIError("LiteAPI 404: offer not found"))
    with pytest.raises(FlightBookingError, match="no longer available"):
        booker(client).verify("old-offer")


def test_llm_schemas_have_no_empty_enum_values():
    """Gemini rejects "" in a response_schema enum (400 INVALID_ARGUMENT); that made
    every flight preference question silently fall back to defaults."""
    def enums(node):
        if isinstance(node, dict):
            if "enum" in node:
                yield node["enum"]
            for v in node.values():
                yield from enums(v)
        elif isinstance(node, list):
            for v in node:
                yield from enums(v)
    for schema in (CLARIFY_SCHEMA, RANKING_SCHEMA):
        assert all("" not in e for e in enums(schema))
