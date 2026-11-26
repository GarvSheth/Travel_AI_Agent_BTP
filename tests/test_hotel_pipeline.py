"""Hotel LangGraph workflow: clarify location -> geocode -> Nuitee search -> LLM ranking -> Nuitee ask.

All HTTP and LLM calls are faked; response shapes mirror live LiteAPI responses
(GET /data/hotels, GET /data/facilities, GET /data/hotel/ask).
"""
from __future__ import annotations

import json

import pytest

from agents.hotel_agent import (
    HotelRankingError,
    HotelSearchRequest,
    build_hotel_graph,
    resume_hotel_search,
    search_hotels,
)
from agents.hotel_agent.clarification import CLARIFY_SCHEMA, STAR_SCHEMA
from agents.hotel_agent.ranking import rank_hotels, summarize_hotel
from config.settings import HOTEL_DESCRIPTION_QUESTION
from services import geocoding
from services.geocoding import GeoLocation
from services.hotel_provider.nuitee_client import NuiteeClient

GATEWAY = GeoLocation(18.92197, 72.83457, "Gateway of India, Colaba, Mumbai")
MUMBAI = GeoLocation(19.05444, 72.86919, "Mumbai, Maharashtra, India")


def make_hotel(i: int, **overrides) -> dict:
    hotel = {
        "id": f"lp{i:04d}",
        "name": f"Hotel {i}",
        "hotelDescription": f"<p><strong>Hotel {i}</strong><br>Sea-facing rooms.</p>",
        "country": "IN",
        "city": "Mumbai",
        "latitude": 18.92 + i * 0.001,
        "longitude": 72.83,
        "address": f"{i} Marine Drive",
        "main_photo": f"https://static.cupid.travel/hotels/{i}.jpg",
        "thumbnail": f"https://static.cupid.travel/hotels/thumbnail/{i}.jpg",
        "stars": 4,
        "rating": 8.5,
        "reviewCount": 1000 + i,
        "chain": "Not Available",
        "facilityIds": [1, 2],
        "accessibilityAttributes": {"petFriendly": ""},
    }
    hotel.update(overrides)
    return hotel


FACILITIES = {"data": [
    {"facility_id": 1, "facility": "Swimming pool", "sort": 0},
    {"facility_id": 2, "facility": "Restaurant", "sort": 0},
]}


# ── Fakes ──────────────────────────────────────────────────────────────────────

class FakeResponse:
    def __init__(self, status: int, body):
        self.status_code = status
        self.ok = 200 <= status < 300
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


class FakeSession:
    """Routes requests by endpoint; records every call."""

    def __init__(self, hotels=None, ask_failures=(), facilities_status=200,
                 rates=None, rates_status=200, prebook=None, book=None, book_status=200,
                 booking_record=None, prices=None, prebook_status=200, excluded_taxes=None):
        """Without ``rates`` / ``prebook``, every requested hotel has one room at
        ``prices[hotel_id]`` (default 5000 INR) and repricing confirms that price."""
        self.hotels = hotels if hotels is not None else []
        self.rates = rates
        self.prices = dict(prices or {})
        self.prebook_status = prebook_status
        self.excluded_taxes = dict(excluded_taxes or {})
        self.rates_status = rates_status
        self.prebook = prebook
        self.book = book
        self.book_status = book_status
        self.booking_record = booking_record
        self.ask_failures = set(ask_failures)
        self.facilities_status = facilities_status
        self.calls: list[dict] = []
        self.headers: dict = {}

    def request(self, method, url, params=None, json=None, timeout=None):
        self.calls.append({"method": method, "url": url, "params": params or {}, "json": json})
        if url.endswith("/rates/prebook"):
            if self.prebook_status != 200:
                return FakeResponse(self.prebook_status, {"error": {"code": 2001,
                                                                    "message": "no availability"}})
            return FakeResponse(200, self.prebook or self._auto_prebook(json["offerId"]))
        if "/bookings/" in url:
            return FakeResponse(200 if self.booking_record else 404,
                                self.booking_record or {"error": {"code": 4004}})
        if url.endswith("/rates/book"):
            return FakeResponse(self.book_status, self.book if self.book_status == 200
                                else {"error": {"code": 4012, "message": "rate expired"}})
        if url.endswith("/hotels/rates"):
            if self.rates_status != 200:
                return FakeResponse(self.rates_status,
                                    {"error": {"code": 4000, "message": "bad request"}})
            return FakeResponse(200, self.rates if self.rates is not None
                                else self._auto_rates(json.get("hotelIds") or []))
        if url.endswith("/data/hotels"):
            return FakeResponse(200, {
                "data": self.hotels,
                "hotelIds": [h["id"] for h in self.hotels] if self.hotels else "",
                "total": len(self.hotels),
            })
        if url.endswith("/data/facilities"):
            return FakeResponse(self.facilities_status, FACILITIES if self.facilities_status == 200
                                else {"error": {"code": 5000}})
        if url.endswith("/data/hotel/ask"):
            if params["hotelId"] in self.ask_failures:
                return FakeResponse(500, {"error": {"code": 5001, "message": "technical failure"}})
            return FakeResponse(200, {"data": {"answer": f"About {params['hotelId']}.",
                                               "citations": [], "search_used": False}})
        raise AssertionError(f"unexpected request {method} {url}")

    def _price(self, hotel_id):
        return self.prices.get(hotel_id, 5000.0)

    def _auto_rates(self, hotel_ids):
        return {"sandbox": True, "data": [
            {"hotelId": hid, "roomTypes": [{
                "offerId": f"offer-{hid}",
                "offerRetailRate": {"amount": self._price(hid), "currency": "INR"},
                "rates": [{"name": "Deluxe Room", "boardName": "Room Only", "maxOccupancy": 2,
                           "cancellationPolicies": {"refundableTag": "RFN"}}]}]}
            for hid in hotel_ids if self._price(hid) is not None]}

    def _auto_prebook(self, offer_id):
        hid = offer_id.removeprefix("offer-")
        tax = self.excluded_taxes.get(hid)
        return {"sandbox": True, "data": {
            "prebookId": f"pb-{hid}", "offerId": offer_id, "hotelId": hid, "currency": "INR",
            "price": self._price(hid), "priceDifferencePercent": 0, "checkin": "2026-11-14",
            "checkout": "2026-11-16",
            "roomTypes": [{"rates": [{"name": "Deluxe Room", "boardName": "Room Only",
                                      "occupancyNumber": 1,
                                      "retailRate": {"taxesAndFees": [
                                          {"included": False, "amount": tax, "currency": "INR"}]
                                          if tax else []}}]}]}}

    def calls_to(self, suffix):
        return [c for c in self.calls if c["url"].endswith(suffix)]

    def close(self):
        pass


class FakeRankingLLM:
    """Ranking: returns the given rankings, or ranks every hotel in input order.
    Location clarification: pops scripted decisions (default: city centre)."""

    def __init__(self, rankings=None, raw=None, clarify=None, stars=None):
        self.rankings = rankings
        self.raw = raw
        self.clarify = list(clarify or [])
        self.stars = stars or []                  # parsed answer to the star question
        self.payloads: list[dict] = []          # ranking calls
        self.clarify_calls: list[dict] = []
        self.star_calls: list[str] = []

    def structured_output(self, messages, system="", schema=None):
        if schema is STAR_SCHEMA:
            self.star_calls.append(messages[-1]["content"])
            return json.dumps({"stars": self.stars})
        payload = json.loads(messages[-1]["content"])
        if schema is CLARIFY_SCHEMA:
            self.clarify_calls.append(payload)
            d = self.clarify.pop(0) if self.clarify else {"status": "city_centre"}
            return json.dumps({"location_query": "", "question": "", "stars_mentioned": [],
                               "star_question": "", **d})
        self.payloads.append(payload)
        if self.raw is not None:
            return self.raw
        rankings = self.rankings
        if rankings is None:
            rankings = [
                {"hotel_id": h["hotel_id"], "hotel_name": h["hotel_name"], "rank": i,
                 "match_score": 90 - i, "explanation": f"{h['hotel_name']} has a pool."}
                for i, h in enumerate(payload["hotels"], start=1)
            ]
        return json.dumps({"rankings": rankings})


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("NUITEE_API_KEY", "test-key")

    def build(**kwargs) -> tuple[NuiteeClient, FakeSession]:
        c = NuiteeClient()
        session = FakeSession(**kwargs)
        c.session = session
        return c, session
    return build


@pytest.fixture
def geo(monkeypatch):
    """Fake geocoder: maps query -> GeoLocation (None = not found)."""
    calls: list[str] = []

    def install(mapping: dict):
        def fake(query, country_code=None):
            calls.append(query)
            return mapping.get(query)
        monkeypatch.setattr("agents.hotel_agent.nodes.geocode", fake)
        return calls
    return install


def run(c, llm, req, **kw):
    """Run the workflow on a fresh graph; returns (outcome, graph)."""
    graph = build_hotel_graph(client=c, llm=llm)
    return search_hotels(req, graph=graph, **kw), graph


def skip_stars(outcome, graph, answer=None):
    """Answer the star-category question (as the UI picker does: a list) if pending."""
    if outcome.needs_input and outcome.input_kind == "star_rating":
        return resume_hotel_search(outcome.thread_id, [] if answer is None else answer,
                                   graph=graph)
    return outcome


def recommend(c, llm, req):
    outcome, graph = run(c, llm, req)
    outcome = skip_stars(outcome, graph)
    assert outcome.status == "complete", outcome
    return outcome.result


def request(**overrides) -> HotelSearchRequest:
    base = dict(city="Mumbai", country_code="IN", preferences="couple trip",
                mandatory_requirements=["swimming pool"], vibe="romantic")
    base.update(overrides)
    return HotelSearchRequest(**base)


# ── 1. Successful hotel search ─────────────────────────────────────────────────

def test_search_hotels_success(client):
    c, session = client(hotels=[make_hotel(1), make_hotel(2)])

    hotels = c.search_hotels(
        country_code="in", city_name="Mumbai", latitude=18.9, longitude=72.8,
        radius=5000, star_rating=[5, 4, 3.5], min_rating=7,
    )

    assert [h["id"] for h in hotels] == ["lp0001", "lp0002"]
    call = session.calls_to("/data/hotels")[0]
    assert call["method"] == "GET"
    assert call["params"] == {
        "countryCode": "IN", "cityName": "Mumbai", "limit": 50,
        "latitude": 18.9, "longitude": 72.8, "radius": 5000,
        "starRating": "3.5,4.0,5.0", "minRating": 7,
    }


def test_search_hotels_validates_inputs(client):
    c, _ = client()
    with pytest.raises(ValueError):
        c.search_hotels(country_code="IN", city_name="Mumbai", latitude=18.9)
    with pytest.raises(ValueError):
        c.search_hotels(country_code="IN", city_name="Mumbai", star_rating=[4.2])
    with pytest.raises(ValueError):
        c.search_hotels(country_code="IN", latitude=1, longitude=1, radius=500)


# ── 2. Location clarification (interrupt / resume) ─────────────────────────────

def test_location_given_up_front_skips_clarification(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo_calls = geo({"Gateway of India, Mumbai": GATEWAY, "Mumbai": MUMBAI})
    llm = FakeRankingLLM()

    result = recommend(c, llm, request(location="Gateway of India"))

    assert llm.clarify_calls == []                    # no unnecessary LLM call
    assert geo_calls == ["Mumbai", "Gateway of India, Mumbai"]
    params = session.calls_to("/data/hotels")[0]["params"]
    assert (params["latitude"], params["longitude"]) == (GATEWAY.latitude, GATEWAY.longitude)
    assert params["radius"] == 5000
    assert result.location.source == "landmark"
    assert result.warnings == []


def test_unclear_location_interrupts_then_resumes_same_thread(client, geo):
    c, session = client(hotels=[make_hotel(1), make_hotel(2)])
    geo({"Gateway of India, Mumbai": GATEWAY, "Mumbai": MUMBAI})
    question = "Where in Mumbai would you like to stay? Near Colaba, Bandra, or elsewhere?"
    llm = FakeRankingLLM(clarify=[
        {"status": "unclear", "question": question},
        {"status": "specific", "location_query": "Gateway of India"},
    ])

    outcome, graph = run(c, llm, request(), thread_id="t-1")

    assert outcome.needs_input and outcome.question == question
    assert outcome.thread_id == "t-1"
    assert session.calls == []                        # nothing searched before the answer
    assert llm.clarify_calls[0]["destination"] == "Mumbai"
    assert llm.clarify_calls[0]["traveller_preferences"] == "couple trip"

    done = skip_stars(resume_hotel_search("t-1", "somewhere near the Gateway please",
                                          graph=graph), graph)

    assert done.status == "complete" and done.thread_id == "t-1"
    assert llm.clarify_calls[1]["location_conversation"] == [
        {"question": question, "answer": "somewhere near the Gateway please"}]
    params = session.calls_to("/data/hotels")[0]["params"]
    assert params["latitude"] == GATEWAY.latitude
    assert done.result.location.source == "landmark"
    state = graph.get_state({"configurable": {"thread_id": "t-1"}}).values
    assert state["user_location_answer"] == "somewhere near the Gateway please"
    assert state["accommodation_location"] == "Gateway of India"


def test_no_preference_uses_city_centre(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM(clarify=[{"status": "unclear", "question": "Where?"},
                                  {"status": "city_centre"}])

    outcome, graph = run(c, llm, request())
    done = skip_stars(resume_hotel_search(outcome.thread_id, "anywhere central", graph=graph),
                      graph)

    assert done.result.location.source == "city_centre"
    assert session.calls_to("/data/hotels")[0]["params"]["latitude"] == MUMBAI.latitude


def test_still_unclear_after_max_questions_falls_back_to_city(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM(clarify=[{"status": "unclear", "question": f"Where? ({i})"}
                                  for i in range(5)])

    outcome, graph = run(c, llm, request())
    outcome = resume_hotel_search(outcome.thread_id, "hmm", graph=graph)
    assert outcome.needs_input and outcome.question == "Where? (1)"
    outcome = skip_stars(resume_hotel_search(outcome.thread_id, "not sure", graph=graph), graph)

    assert outcome.status == "complete"
    assert outcome.result.location.source == "city_centre"
    assert any("central Mumbai" in w for w in outcome.result.warnings)


# ── 3. Coordinates + fallback ──────────────────────────────────────────────────

def test_unresolvable_landmark_falls_back_to_city(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})

    result = recommend(c, FakeRankingLLM(), request(location="Nowhere Plaza"))

    params = session.calls_to("/data/hotels")[0]["params"]
    assert params["latitude"] == MUMBAI.latitude
    assert result.location.source == "city_fallback"
    assert "Nowhere Plaza" in result.warnings[0]


def test_far_away_geocode_is_ambiguous_and_falls_back(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    elsewhere = GeoLocation(28.61, 77.21, "Gateway, Delhi")    # ~1150 km away
    geo({"Gateway, Mumbai": elsewhere, "Mumbai": MUMBAI})

    result = recommend(c, FakeRankingLLM(), request(location="Gateway"))

    assert session.calls_to("/data/hotels")[0]["params"]["latitude"] == MUMBAI.latitude
    assert result.location.source == "city_fallback"


def test_invalid_zero_coordinates_are_rejected(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Somewhere, Mumbai": GeoLocation(0.0, 0.0, "Null Island"), "Mumbai": MUMBAI})

    result = recommend(c, FakeRankingLLM(), request(location="Somewhere"))

    assert session.calls_to("/data/hotels")[0]["params"]["latitude"] == MUMBAI.latitude
    assert result.location.source == "city_fallback"


def test_city_geocoding_failure_errors_without_searching(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({})

    outcome, graph = run(c, FakeRankingLLM(), request())
    outcome = skip_stars(outcome, graph)

    assert outcome.status == "error"
    assert "coordinates for Mumbai" in outcome.error
    assert session.calls_to("/data/hotels") == []


def test_geocode_parses_nominatim_and_handles_no_match(monkeypatch):
    geocoding.geocode.cache_clear()
    responses = {
        "Gateway of India": [{"lat": "18.9219661", "lon": "72.8345657", "display_name": "Gateway"}],
        "Atlantis": [],
        "Udaipur": [{"lat": "24.58", "lon": "73.71", "display_name": "Udaipur",
                     "address": {"country_code": "in"}}],
    }

    class R:
        def __init__(self, body): self.body = body
        def raise_for_status(self): pass
        def json(self): return self.body

    monkeypatch.setattr(geocoding.requests, "get",
                        lambda url, params, headers, timeout: R(responses[params["q"]]))

    assert geocoding.geocode("Gateway of India", "IN") == GeoLocation(18.9219661, 72.8345657, "Gateway")
    assert geocoding.geocode("Atlantis", "IN") is None
    assert geocoding.geocode("Udaipur").country_code == "IN"
    geocoding.geocode.cache_clear()


# ── 4. LLM ranking with multiple results ───────────────────────────────────────

def test_ranking_validates_llm_output():
    hotels = [make_hotel(i) for i in range(1, 8)]
    llm = FakeRankingLLM(rankings=[
        {"hotel_id": "lp0003", "hotel_name": "Renamed by LLM", "rank": 2, "match_score": 150, "explanation": "b"},
        {"hotel_id": "lp0001", "hotel_name": "Hotel 1", "rank": 1, "match_score": 92, "explanation": "a"},
        {"hotel_id": "lp9999", "hotel_name": "Invented", "rank": 3, "match_score": 99, "explanation": "x"},
        {"hotel_id": "lp0001", "hotel_name": "Hotel 1", "rank": 4, "match_score": 50, "explanation": "dup"},
        {"hotel_id": "lp0005", "hotel_name": "Hotel 5", "rank": 5, "match_score": 70, "explanation": "c"},
        {"hotel_id": "lp0006", "hotel_name": "Hotel 6", "rank": 6, "match_score": 60, "explanation": "d"},
        {"hotel_id": "lp0007", "hotel_name": "Hotel 7", "rank": 7, "match_score": 55, "explanation": "e"},
        {"hotel_id": "lp0002", "hotel_name": "Hotel 2", "rank": 8, "match_score": 50, "explanation": "f"},
    ])

    ranked = rank_hotels(hotels, preferences="pool", vibe="calm", top_n=5, llm=llm,
                         facilities={1: "Swimming pool", 2: "Restaurant"})

    assert [r.hotel_id for r in ranked] == ["lp0001", "lp0003", "lp0005", "lp0006", "lp0007"]
    assert [r.rank for r in ranked] == [1, 2, 3, 4, 5]
    assert ranked[1].hotel_name == "Hotel 3"          # name from API, not the LLM
    assert ranked[1].match_score == 100               # clamped
    sent = llm.payloads[0]
    assert sent["preferred_vibe"] == "calm" and len(sent["hotels"]) == 7
    assert sent["hotels"][0]["facilities"] == ["Restaurant", "Swimming pool"]
    assert sent["hotels"][0]["description_excerpt"] == "Hotel 1 Sea-facing rooms."


def test_ranking_invalid_llm_json_raises():
    with pytest.raises(HotelRankingError):
        rank_hotels([make_hotel(1)], llm=FakeRankingLLM(raw="not json"))


# ── 4. Fewer than five matches ─────────────────────────────────────────────────

def test_fewer_than_five_matches(client, geo):
    c, session = client(hotels=[make_hotel(i) for i in range(1, 9)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM(rankings=[
        {"hotel_id": "lp0004", "hotel_name": "Hotel 4", "rank": 1, "match_score": 80, "explanation": "pool"},
        {"hotel_id": "lp0002", "hotel_name": "Hotel 2", "rank": 2, "match_score": 65, "explanation": "pool"},
    ])

    result = recommend(c, llm, request())

    assert result.candidates_found == 8
    assert [h.hotel_id for h in result.hotels] == ["lp0004", "lp0002"]
    assert len(session.calls_to("/data/hotel/ask")) == 2


# ── 5. Ask API success for all five ────────────────────────────────────────────

def test_ask_api_success_for_all_five(client, geo):
    c, session = client(hotels=[make_hotel(i) for i in range(1, 11)])
    geo({"Mumbai": MUMBAI})

    result = recommend(c, FakeRankingLLM(), request())

    assert len(result.hotels) == 5
    asks = session.calls_to("/data/hotel/ask")
    assert sorted(a["params"]["hotelId"] for a in asks) == [h.hotel_id for h in result.hotels]
    assert all(a["method"] == "GET" and a["params"]["query"] == HOTEL_DESCRIPTION_QUESTION for a in asks)
    for h in result.hotels:
        assert h.description == f"About {h.hotel_id}."
        assert h.description_error is None
        assert h.image_url and h.stars == 4 and h.guest_rating == 8.5


# ── 6. Ask API failure for one hotel ───────────────────────────────────────────

def test_ask_api_failure_for_one_hotel(client, geo):
    c, _ = client(hotels=[make_hotel(i) for i in range(1, 6)], ask_failures={"lp0003"})
    geo({"Mumbai": MUMBAI})

    result = recommend(c, FakeRankingLLM(), request())

    assert len(result.hotels) == 5
    failed = [h for h in result.hotels if h.description is None]
    assert [h.hotel_id for h in failed] == ["lp0003"]
    assert failed[0].description_error
    assert all(h.description for h in result.hotels if h.hotel_id != "lp0003")


# ── 7. Empty search results ────────────────────────────────────────────────────

def test_empty_search_results(client, geo):
    c, session = client(hotels=[])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM()

    result = recommend(c, llm, request())

    assert result.hotels == [] and result.candidates_found == 0
    assert llm.payloads == []                       # no LLM call
    assert session.calls_to("/data/hotel/ask") == []


# ── 8. Missing hotel information ───────────────────────────────────────────────

def test_missing_hotel_information_is_unknown(client, geo):
    sparse = {"id": "lp0099", "name": "Sparse Inn"}  # only required-ish fields
    c, _ = client(hotels=[sparse, make_hotel(1)], facilities_status=500)
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM()

    result = recommend(c, llm, request())

    sent = {h["hotel_id"]: h for h in llm.payloads[0]["hotels"]}
    assert sent["lp0099"] == {
        "hotel_id": "lp0099", "hotel_name": "Sparse Inn", "stars": None,
        "guest_rating": None, "review_count": None, "address": None, "city": None,
        "distance_km": None, "chain": None, "pet_friendly": None,
        "facilities": None, "description_excerpt": None,
    }
    assert sent["lp0001"]["facilities"] is None      # facility lookup failed -> unknown
    assert any("Facility" in w for w in result.warnings)

    hotel = next(h for h in result.hotels if h.hotel_id == "lp0099")
    assert hotel.stars is None and hotel.guest_rating is None
    assert hotel.image_url is None and hotel.address is None and hotel.distance_km is None


def test_summary_without_reference_has_no_distance():
    assert summarize_hotel(make_hotel(1), None, None)["distance_km"] is None


def test_ranking_failure_becomes_workflow_error(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})

    outcome, graph = run(c, FakeRankingLLM(raw="not json"), request())
    outcome = skip_stars(outcome, graph)

    assert outcome.status == "error" and "rank" in outcome.error
    assert session.calls_to("/data/hotel/ask") == []


# ── Ask API (/data/hotel/ask) ──────────────────────────────────────────────────

def test_ask_api_is_get_with_hotel_id_and_query_params(client):
    from agents.hotel_agent import HotelAgent

    c, session = client()
    answer = HotelAgent(c).get_hotel_details("lp6844f")

    assert answer == "About lp6844f."
    call = session.calls_to("/data/hotel/ask")[0]
    assert call["method"] == "GET"
    assert call["url"] == "https://api.liteapi.travel/v3.0/data/hotel/ask"
    assert call["params"] == {"hotelId": "lp6844f", "query": HOTEL_DESCRIPTION_QUESTION}


def test_ask_api_failure_and_empty_answer_raise(client):
    from services.hotel_provider.nuitee_client import NuiteeAPIError

    c, session = client(ask_failures={"lp_bad"})
    with pytest.raises(NuiteeAPIError):
        c.get_hotel_details("lp_bad", "q")

    session.request = lambda *a, **k: FakeResponse(200, {"data": {"answer": "  "}})
    with pytest.raises(NuiteeAPIError):
        c.get_hotel_details("lp6844f", "q")
    with pytest.raises(ValueError):
        c.get_hotel_details("", "q")


@pytest.mark.skipif(not __import__("os").getenv("NUITEE_LIVE"),
                    reason="live Nuitee call; set NUITEE_LIVE=1 to run")
def test_ask_api_live_known_hotel():
    from dotenv import load_dotenv

    from agents.hotel_agent import HotelAgent
    load_dotenv()
    answer = HotelAgent().get_hotel_details("lp6844f")
    assert isinstance(answer, str) and len(answer) > 50


def test_missing_country_is_taken_from_city_geocoding(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    mumbai = GeoLocation(19.05444, 72.86919, "Mumbai, India", "IN")
    geo({"Mumbai": mumbai})

    result = recommend(c, FakeRankingLLM(), request(country_code=""))

    assert session.calls_to("/data/hotels")[0]["params"]["countryCode"] == "IN"
    assert result.location.source == "city_centre"


def test_hotel_request_from_trip_maps_fields_directly():
    from agents.hotel_agent import hotel_request_from_trip
    from schemas.trip_schema import OrchestratorInput, TripExtraction

    oi = OrchestratorInput(original_prompt="x", trip_extraction=TripExtraction(
        destination="Ahmedabad", trip_style="relaxed", num_travelers=2,
        traveler_details=["couple"], interests=["food"]))
    req = hotel_request_from_trip(oi)

    assert (req.city, req.vibe, req.location, req.country_code) == ("Ahmedabad", "relaxed", None, "")
    assert req.preferences == "2 traveler(s); couple; interests: food"


# ── Star-category question ─────────────────────────────────────────────────────

def test_star_question_follows_location_and_sets_star_rating(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM(
        clarify=[{"status": "unclear", "question": "Where in Mumbai?"},
                 {"status": "city_centre",
                  "star_question": "Which star category in Mumbai: 3, 4 or 5-star?"}],
        stars=[4, 5])

    outcome, graph = run(c, llm, request(), thread_id="t-s")
    assert outcome.question == "Where in Mumbai?"
    outcome = resume_hotel_search("t-s", "central please", graph=graph)
    assert outcome.needs_input
    assert outcome.question == "Which star category in Mumbai: 3, 4 or 5-star?"
    assert session.calls == []                        # still nothing searched

    done = resume_hotel_search("t-s", "4 or 5 star", graph=graph)

    assert done.status == "complete"
    assert llm.star_calls == ["4 or 5 star"]          # answer parsed exactly once
    params = session.calls_to("/data/hotels")[0]["params"]
    assert params["starRating"] == "4.0,5.0"
    assert params["minRating"] == 6.0 and params["radius"] == 5000
    state = graph.get_state({"configurable": {"thread_id": "t-s"}}).values
    assert state["star_rating"] == [4.0, 5.0] and state["star_answer"] == "4 or 5 star"


def test_star_question_skipped_when_already_stated(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM(clarify=[{"status": "city_centre", "stars_mentioned": [5, 7]}])

    outcome, _ = run(c, llm, request(preferences="a 5-star stay"))

    assert outcome.status == "complete" and llm.star_calls == []
    assert session.calls_to("/data/hotels")[0]["params"]["starRating"] == "5.0"


def test_no_star_preference_means_no_star_filter(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})

    recommend(c, FakeRankingLLM(stars=[]), request())

    params = session.calls_to("/data/hotels")[0]["params"]
    assert "starRating" not in params and params["minRating"] == 6.0


def test_star_rating_given_up_front_is_not_asked(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM()

    outcome, _ = run(c, llm, request(star_rating=[3.0]))

    assert outcome.status == "complete" and llm.star_calls == []
    assert session.calls_to("/data/hotels")[0]["params"]["starRating"] == "3.0"


# ── Terminal output ────────────────────────────────────────────────────────────

def test_every_step_is_traced_from_input_to_output(client, geo, capsys):
    c, _ = client(hotels=[make_hotel(i) for i in range(1, 8)], facilities_status=500,
                  ask_failures={"lp0002"})
    geo({"Mumbai": MUMBAI})                              # landmark lookup fails -> warning

    result = recommend(c, FakeRankingLLM(), request(location="Nowhere Plaza"))

    assert result.warnings
    out = capsys.readouterr().out
    assert "[hotel_agent] START" in out and "city                     = 'Mumbai'" in out
    steps = [line.split("▶ ")[1] for line in out.splitlines() if "[hotel_agent] ▶" in line]
    assert steps[-7:] == ["resolve_location", "search_hotels", "load_facilities",
                          "rank_hotels", "verify_prices", "get_hotel_details", "prepare_output"]
    assert "7 hotel(s) found: Hotel 1, Hotel 2, Hotel 3, … (+4 more)" in out
    assert "⏸ clarify_star_rating: waiting for the user (star_rating)" in out
    assert "[hotel_agent] RESUME" in out and "user answer: []" in out
    assert "OUTCOME status=complete" in out and "#1 Hotel 1 · score" in out
    assert out.count("[hotel_agent] OUTCOME") == 2       # paused, then complete
    assert "Hotels fetched: 7" in out


def test_pause_and_error_are_traced(client, geo, capsys):
    c, _ = client(hotels=[make_hotel(1)])
    geo({})                                              # city lookup fails -> error

    outcome, graph = run(c, FakeRankingLLM(), request())
    assert outcome.needs_input                           # star question pending
    assert skip_stars(outcome, graph).status == "error"
    out = capsys.readouterr().out
    assert "OUTCOME status=needs_input" in out
    assert "OUTCOME status=error" in out and "  error: " in out


# ── Live prices for a selected hotel (/hotels/rates) ───────────────────────────

def room_type(name, amount, board="Room Only", tag="RFN", currency="INR"):
    """One roomTypes[] entry in the real /hotels/rates shape (trimmed)."""
    return {
        "offerId": f"offer-{name}-{amount:g}",
        "offerRetailRate": {"amount": amount, "currency": currency},
        "rates": [{
            "name": name, "boardName": board, "maxOccupancy": 2,
            "cancellationPolicies": {"refundableTag": tag, "cancelPolicyInfos": []},
            "retailRate": {"total": [{"amount": amount, "currency": currency}],
                           "taxesAndFees": [{"included": True, "amount": 10.0}]},
        }],
    }


def rates_response(*room_types, hotel_id="lp6844f", sandbox=True):
    return {"data": [{"hotelId": hotel_id, "roomTypes": list(room_types)}],
            "guestLevel": 0, "sandbox": sandbox}


def _stay(**kw):
    from agents.hotel_agent import StayDetails
    base = dict(check_in="2026-12-10", check_out="2026-12-12", adults=3, rooms=2, currency="INR")
    base.update(kw)
    return StayDetails(**base)


def test_rates_request_is_post_with_hotel_ids_and_split_occupancies(client):
    from agents.hotel_agent import HotelAgent

    c, session = client(rates=rates_response(room_type("Deluxe", 9000.0)))
    HotelAgent(c).get_room_offers("lp6844f", _stay())

    call = session.calls_to("/hotels/rates")[0]
    assert call["method"] == "POST"
    assert call["json"] == {
        "hotelIds": ["lp6844f"], "checkin": "2026-12-10", "checkout": "2026-12-12",
        "occupancies": [{"adults": 2}, {"adults": 1}], "currency": "INR",
        "guestNationality": "IN", "timeout": 10, "roomMapping": True,
    }


def test_room_offers_cheapest_per_room_sorted_and_capped(client):
    from agents.hotel_agent import HotelAgent

    c, _ = client(rates=rates_response(
        room_type("King", 12000.0, tag="NRFN"),
        room_type("King", 11000.0, tag="NRFN"),          # cheaper duplicate wins
        room_type("King", 13000.0, tag="RFN"),
        room_type("Twin", 9000.0, board="Breakfast Included"),
        room_type("Suite", 30000.0), room_type("Studio", 15000.0),
        room_type("Family", 20000.0), room_type("Villa", 50000.0),
        {"rates": [{"name": "No price"}]},                 # skipped: no amount
    ))

    rates = HotelAgent(c).get_room_offers("lp6844f", _stay())

    assert rates.sandbox is True and rates.stay.nights == 2
    assert [(o.room_name, o.total) for o in rates.offers] == [
        ("Twin", 9000.0), ("King", 11000.0), ("King", 13000.0),
        ("Studio", 15000.0), ("Family", 20000.0), ("Suite", 30000.0)]   # top 6
    king = rates.offers[1]
    assert king.refundable is False and king.board == "Room Only"
    assert rates.offers[2].refundable is True and king.taxes_included is True


def test_no_availability_and_api_error(client):
    from agents.hotel_agent import HotelAgent
    from services.hotel_provider.nuitee_client import NuiteeAPIError

    c, _ = client(rates={"data": [], "sandbox": False})
    assert HotelAgent(c).get_room_offers("lp6844f", _stay()).offers == []

    c, _ = client(rates_status=400)
    with pytest.raises(NuiteeAPIError):
        HotelAgent(c).get_room_offers("lp6844f", _stay())


def test_rates_input_validation(client):
    c, _ = client()
    with pytest.raises(ValueError):
        c.search_hotel_rates(check_in="2026-12-10", check_out="2026-12-12")      # no ids/city
    with pytest.raises(ValueError):
        c.search_hotel_rates(hotel_ids=["lp1"], check_in="2026-12-12", check_out="2026-12-10")


def test_trip_stay_passes_through_graph_to_result(client, geo):
    from agents.hotel_agent import hotel_request_from_trip
    from schemas.trip_schema import OrchestratorInput, TripExtraction

    oi = OrchestratorInput(original_prompt="x", trip_extraction=TripExtraction(
        destination="Mumbai", departure_date="2027-01-10", return_date="2027-01-10",
        num_travelers=3, currency="inr"))
    req = hotel_request_from_trip(oi)
    assert (req.stay.check_in, req.stay.check_out) == ("2027-01-10", "2027-01-11")  # >= 1 night
    assert req.adults == 3 and req.stay.currency == "INR"

    c, _ = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    req.country_code = "IN"
    outcome, graph = run(c, FakeRankingLLM(), req, thread_id="t-stay")
    outcome = skip_stars(outcome, graph)
    state = graph.get_state({"configurable": {"thread_id": "t-stay"}}).values
    assert state["adults"] == 3                          # adults stored in graph state
    assert state["stay"] == {"check_in": "2027-01-10", "check_out": "2027-01-11",
                             "currency": "INR"}
    stay = outcome.result.stay
    assert (stay.adults, stay.rooms) == (3, 1)           # rooms = [3/2] = 1



def test_rooms_are_greatest_integer_of_half_the_adults():
    from agents.hotel_agent.agent import rooms_for_adults
    assert [rooms_for_adults(n) for n in (1, 2, 3, 4, 5, 6)] == [1, 1, 1, 2, 2, 3]


def test_state_adults_feed_rates_occupancies(client):
    from agents.hotel_agent import HotelAgent

    c, session = client(rates=rates_response(room_type("Deluxe", 9000.0)))
    HotelAgent(c).get_room_offers("lp6844f", _stay(adults=5, rooms=2))   # [5/2] = 2 rooms
    assert session.calls_to("/hotels/rates")[0]["json"]["occupancies"] == [
        {"adults": 3}, {"adults": 2}]


# ── Prebook and book (book.liteapi.travel) ─────────────────────────────────────

PREBOOK = {"data": {
    "prebookId": "OXBc6--wA", "offerId": "offer-x", "hotelId": "lp6844f", "currency": "INR",
    "price": 32321.58, "priceDifferencePercent": 0, "cancellationChanged": False,
    "boardChanged": False, "checkin": "2026-12-10", "checkout": "2026-12-12",
    "roomTypes": [{"rates": [{"name": "2 Twin Beds, Pool View", "boardName": "Room Only",
                              "occupancyNumber": 1, "adultCount": 2,
                              "cancellationPolicies": {"refundableTag": "NRFN"}}]}],
}, "guestLevel": 0, "sandbox": True}

BOOKING = {"data": {
    "bookingId": "cnQpgLo3-", "status": "CONFIRMED", "hotelConfirmationCode": "test",
    "checkin": "2026-12-10", "checkout": "2026-12-12", "price": 32321.58, "currency": "INR",
    "tag": "NRFN", "lastFreeCancellationDate": None,
    "hotel": {"hotelId": "lp6844f", "name": "Hyatt Ahmedabad"},
}, "guestLevel": 0, "sandbox": True}


def _guest():
    from agents.hotel_agent import GuestDetails
    return GuestDetails("Test", "User", "test.user@example.com", "+919999999999")


def test_prebook_posts_offer_id_to_book_host(client):
    from agents.hotel_agent import HotelAgent

    c, session = client(prebook=PREBOOK)
    pre = HotelAgent(c).prebook("offer-x", "Hyatt Ahmedabad")

    call = session.calls_to("/rates/prebook")[0]
    assert call["method"] == "POST"
    assert call["url"] == "https://book.liteapi.travel/v3.0/rates/prebook"
    assert call["json"] == {"offerId": "offer-x", "usePaymentSdk": False}
    assert (pre.prebook_id, pre.room_name, pre.price, pre.currency) == (
        "OXBc6--wA", "2 Twin Beds, Pool View", 32321.58, "INR")
    assert pre.refundable is False and pre.rooms == 1 and pre.sandbox
    assert not pre.price_changed and not pre.terms_changed


def test_book_posts_prebook_holder_guests_and_payment(client):
    from agents.hotel_agent import HotelAgent
    from agents.hotel_agent.booking import parse_prebook

    c, session = client(book=BOOKING)
    pre = parse_prebook({**PREBOOK, "data": {**PREBOOK["data"], "roomTypes": [{"rates": [
        {"name": "Twin", "occupancyNumber": 1}, {"name": "Twin", "occupancyNumber": 2}]}]}},
        "Hyatt Ahmedabad")
    booking = HotelAgent(c).book(pre, _guest())

    call = session.calls_to("/rates/book")[0]
    assert call["url"] == "https://book.liteapi.travel/v3.0/rates/book"
    body = call["json"]
    assert body["prebookId"] == "OXBc6--wA"
    assert body["holder"] == {"firstName": "Test", "lastName": "User",
                              "email": "test.user@example.com", "phone": "+919999999999"}
    assert [g["occupancyNumber"] for g in body["guests"]] == [1, 2]     # one guest per room
    assert body["payment"] == {"method": "ACC_CREDIT_CARD"}
    assert body["clientReference"] == "travel-ai-OXBc6--wA"
    assert (booking.booking_id, booking.status, booking.hotel_name) == (
        "cnQpgLo3-", "CONFIRMED", "Hyatt Ahmedabad")
    assert booking.hotel_confirmation_code == "test" and booking.refundable is False


def test_book_failure_and_missing_guest_details(client):
    from agents.hotel_agent import GuestDetails, HotelAgent
    from agents.hotel_agent.booking import parse_prebook
    from services.hotel_provider.nuitee_client import NuiteeAPIError

    pre = parse_prebook(PREBOOK, "Hyatt Ahmedabad")
    c, session = client(book_status=410)
    with pytest.raises(NuiteeAPIError):
        HotelAgent(c).book(pre, _guest())
    with pytest.raises(ValueError):
        HotelAgent(c).book(pre, GuestDetails("Test", "", "t@example.com", ""))
    assert len(session.calls_to("/rates/book")) == 1     # invalid details never sent


# ── Always five when five exist ────────────────────────────────────────────────

def test_backfills_to_five_when_llm_returns_fewer_and_no_must_haves():
    hotels = [make_hotel(i, rating=6.0 + i * 0.3, reviewCount=100 * i) for i in range(1, 9)]
    llm = FakeRankingLLM(rankings=[
        {"hotel_id": "lp0002", "hotel_name": "Hotel 2", "rank": 1, "match_score": 80, "explanation": "a"},
        {"hotel_id": "lp0005", "hotel_name": "Hotel 5", "rank": 2, "match_score": 70, "explanation": "b"},
    ])

    ranked = rank_hotels(hotels, preferences="3 star", top_n=5, llm=llm, star_filter=[3.0],
                         reference=(18.92, 72.83))

    assert [r.hotel_id for r in ranked] == ["lp0002", "lp0005", "lp0008", "lp0007", "lp0006"]
    assert [r.rank for r in ranked] == [1, 2, 3, 4, 5]
    assert all(r.match_score < 70 for r in ranked[2:])            # below the LLM's picks
    assert ranked[2].explanation.startswith("Added as one of the best-rated nearby options")
    assert "guest rating 8.4/10 from 800 reviews" in ranked[2].explanation
    assert llm.payloads[0]["star_filter_applied"] == [3.0]


def test_no_backfill_when_must_haves_could_exclude():
    hotels = [make_hotel(i) for i in range(1, 9)]
    llm = FakeRankingLLM(rankings=[
        {"hotel_id": "lp0002", "hotel_name": "Hotel 2", "rank": 1, "match_score": 80, "explanation": "pool"}])

    ranked = rank_hotels(hotels, mandatory_requirements=["swimming pool"], top_n=5, llm=llm)

    assert [r.hotel_id for r in ranked] == ["lp0002"]


def test_fewer_than_five_candidates_returns_all_available():
    llm = FakeRankingLLM(rankings=[])
    ranked = rank_hotels([make_hotel(1), make_hotel(2)], top_n=5, llm=llm)
    assert sorted(r.hotel_id for r in ranked) == ["lp0001", "lp0002"]



# ── Booking details + confirmation PDF ─────────────────────────────────────────

# Trimmed from the real sandbox GET /bookings/cnQpgLo3- response.
BOOKING_RECORD = {"data": {
    "bookingId": "cnQpgLo3-", "status": "CONFIRMED", "paymentStatus": "succeeded",
    "hotelConfirmationCode": "test", "checkin": "2026-12-10", "checkout": "2026-12-12",
    "price": 32321.58, "currency": "INR", "sandbox": 1, "adults": 2, "children": "",
    "tag": "NRFN", "lastFreeCancellationDate": None, "createdAt": "2026-11-03T06:38:05",
    "hotel": {"hotelId": "lp6844f", "name": "Hyatt Ahmedabad",
              "address": "Next to Ahmedabad One Mall, Vastrapur", "city": "Ahmedabad",
              "zip": "380015", "country": "IN", "phone": "+91 79 6160 1234",
              "checkinCheckoutTimes": {"checkin_start": "02:00 PM", "checkout": "12:00 PM",
                                       "instructions": [], "special_instructions": ""}},
    "holder": {"firstName": "Test", "lastName": "User", "email": "test.user@example.com",
               "phone": "+919999999999"},
    "bookedRooms": [{"roomType": {"roomTypeId": "", "name": "Test rate 1"},
                     "boardName": "Room Only", "adults": 1, "children": 0,
                     "guests": [{"firstName": "Test", "lastName": "User", "occupancyNumber": 1}]}],
    "cancellationPolicies": {"cancelPolicyInfos": None, "hotelRemarks": [], "refundableTag": "NRFN"},
    "hotelRemarks": "<br/><br/>Non-Smoking Policy: no smoking in rooms. <br/> Taxes may change.<br/>",
    "specialRemarks": "", "knowBeforeYouGo": "", "remarks": "",
}}


def pdf_text(pdf: bytes) -> str:
    """Decode ReportLab's (ASCII85 +) Flate streams so tests can search the page text."""
    import base64
    import re as _re
    import zlib
    out = []
    for m in _re.finditer(rb"stream\r?\n(.*?)endstream", pdf, _re.S):
        raw = m.group(1).strip()
        for decode in (lambda b: zlib.decompress(b),
                       lambda b: zlib.decompress(base64.a85decode(
                           b.removeprefix(b"<~").removesuffix(b"~>")))):
            try:
                out.append(decode(raw).decode("latin-1"))
                break
            except Exception:
                continue
    return "".join(out)


def test_get_booking_details_calls_get_bookings_by_id(client):
    from agents.hotel_agent import get_booking_details

    c, session = client(booking_record=BOOKING_RECORD)
    d = get_booking_details("cnQpgLo3-", client=c)

    call = session.calls[-1]
    assert call["method"] == "GET"
    assert call["url"] == "https://book.liteapi.travel/v3.0/bookings/cnQpgLo3-"
    assert (d.booking_id, d.status, d.is_confirmed, d.sandbox) == ("cnQpgLo3-", "CONFIRMED", True, True)
    assert d.hotel_name == "Hyatt Ahmedabad"
    assert d.hotel_address == "Next to Ahmedabad One Mall, Vastrapur, Ahmedabad, 380015, IN"
    assert (d.check_in, d.check_out, d.check_in_time, d.check_out_time) == (
        "2026-12-10", "2026-12-12", "02:00 PM", "12:00 PM")
    assert d.guest_count == 2 and d.children is None             # "" -> unknown, not 0
    assert [(r.room_type, r.board, r.guests) for r in d.rooms] == [
        ("Test rate 1", "Room Only", ["Test User"])]
    assert (d.total, d.currency, d.payment_status) == (32321.58, "INR", "succeeded")
    assert d.refundable is False and d.cancellation_rules == []
    assert d.remarks == ["Non-Smoking Policy: no smoking in rooms.", "Taxes may change."]


def test_booking_retrieval_failure_raises(client):
    from agents.hotel_agent import get_booking_details
    from services.hotel_provider.nuitee_client import NuiteeAPIError

    c, _ = client(booking_record=None)
    with pytest.raises(NuiteeAPIError):
        get_booking_details("missing", client=c)
    with pytest.raises(ValueError):
        get_booking_details(" ", client=c)


def test_confirmation_pdf_contents_and_test_banner():
    from agents.hotel_agent.booking import parse_booking_details
    from services.booking_pdf import generate_booking_confirmation_pdf

    pdf = generate_booking_confirmation_pdf(parse_booking_details(BOOKING_RECORD))

    assert pdf.startswith(b"%PDF-") and pdf.rstrip().endswith(b"%%EOF")
    text = pdf_text(pdf)
    for expected in ("Booking Confirmation", "TEST BOOKING", "cnQpgLo3-", "CONFIRMED",
                     "Hyatt Ahmedabad", "Vastrapur", "2026-12-10", "2026-12-12",
                     "Test rate 1", "Test User", "32,321.58 INR", "succeeded",
                     "Non-refundable", "Non-Smoking Policy", "not a hotel invoice"):
        assert expected in text, expected


def test_pdf_handles_missing_optional_fields_without_inventing():
    from agents.hotel_agent.booking import parse_booking_details
    from services.booking_pdf import generate_booking_confirmation_pdf

    d = parse_booking_details({"data": {"bookingId": "bk-min", "status": "CONFIRMED"}})
    assert d.hotel_name is None and d.total is None and d.rooms == [] and d.remarks == []

    text = pdf_text(generate_booking_confirmation_pdf(d))
    assert "bk-min" in text and "Not provided" in text
    assert "TEST BOOKING" not in text                     # not sandbox -> no test banner



# ── Star question as selectable options ────────────────────────────────────────

def test_star_question_offers_options_and_list_answer_skips_llm(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM()

    outcome, graph = run(c, llm, request(), thread_id="t-pick")

    assert outcome.needs_input and outcome.input_kind == "star_rating"
    assert outcome.options == [3.0, 4.0, 5.0]
    done = resume_hotel_search("t-pick", [5.0, 4.0, 4.2], graph=graph)   # 4.2 is invalid

    assert done.status == "complete"
    assert llm.star_calls == []                                    # no LLM to read a click
    assert session.calls_to("/data/hotels")[0]["params"]["starRating"] == "4.0,5.0"
    state = graph.get_state({"configurable": {"thread_id": "t-pick"}}).values
    assert state["star_rating"] == [4.0, 5.0] and state["star_answer"] == "4★, 5★"


def test_star_picker_no_preference_means_no_filter(client, geo):
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})

    outcome, graph = run(c, FakeRankingLLM(), request(), thread_id="t-none")
    resume_hotel_search("t-none", [], graph=graph)

    assert "starRating" not in session.calls_to("/data/hotels")[0]["params"]
    state = graph.get_state({"configurable": {"thread_id": "t-none"}}).values
    assert state["star_answer"] == "No preference"


def test_location_question_is_text_kind(client, geo):
    c, _ = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    llm = FakeRankingLLM(clarify=[{"status": "unclear", "question": "Where?"}])

    outcome, _ = run(c, llm, request())

    assert outcome.input_kind == "text" and outcome.options == []



def test_stated_star_category_goes_to_hotel_state_and_skips_question(client, geo):
    from agents.hotel_agent import hotel_request_from_trip
    from schemas.trip_schema import OrchestratorInput, TripExtraction

    oi = OrchestratorInput(original_prompt="x", trip_extraction=TripExtraction(
        destination="Mumbai", accommodation_type="4 or 5 star", trip_style="relaxed"))
    req = hotel_request_from_trip(oi)
    assert req.star_rating == [4.0, 5.0]
    assert "accommodation" not in req.preferences

    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    req.country_code = "IN"
    outcome, graph = run(c, FakeRankingLLM(), req, thread_id="t-acc")

    assert outcome.status == "complete"                      # no star question asked
    state = graph.get_state({"configurable": {"thread_id": "t-acc"}}).values
    assert state["star_rating"] == [4.0, 5.0]
    assert session.calls_to("/data/hotels")[0]["params"]["starRating"] == "4.0,5.0"


def test_no_star_category_leaves_star_rating_for_the_picker():
    from agents.hotel_agent import hotel_request_from_trip
    from schemas.trip_schema import OrchestratorInput, TripExtraction

    oi = OrchestratorInput(original_prompt="x", trip_extraction=TripExtraction(destination="Pune"))
    assert hotel_request_from_trip(oi).star_rating is None



# ── usual stars from the profile: confirmed first ──────────────────────────────

@pytest.mark.parametrize("answer,expected", [
    (True, [4.0]), (False, None), ("yes please", [4.0]), ("Yeah", [4.0]), ("no", None),
    ("no, 5 star this time", [5.0]), ("nope", None), ([3.0], [3.0])])
def test_confirm_answer(answer, expected):
    from agents.hotel_agent.nodes import confirm_answer
    assert confirm_answer(answer, [4.0]) == expected


def test_usual_stars_are_confirmed_before_use(client, geo):
    from agents.hotel_agent import resume_hotel_search
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    outcome, graph = run(c, FakeRankingLLM(), request(usual_stars=[4.0]))
    assert outcome.input_kind == "star_confirm" and outcome.options == [4.0]
    assert outcome.question == ("You usually stay in 4★ hotels. Do you want to continue "
                                "with 4★ this time?")
    done = resume_hotel_search(outcome.thread_id, True, graph=graph)
    assert done.status == "complete"
    assert session.calls_to("/data/hotels")[0]["params"]["starRating"] == "4.0"


def test_declining_usual_stars_shows_the_options(client, geo):
    from agents.hotel_agent import resume_hotel_search
    c, session = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    outcome, graph = run(c, FakeRankingLLM(), request(usual_stars=[4.0]))
    picker = resume_hotel_search(outcome.thread_id, False, graph=graph)
    assert picker.input_kind == "star_rating" and picker.options == [3.0, 4.0, 5.0]
    resume_hotel_search(outcome.thread_id, [5.0], graph=graph)
    assert session.calls_to("/data/hotels")[0]["params"]["starRating"] == "5.0"


def test_no_confirmation_when_this_trip_names_stars_or_no_profile(client, geo):
    c, _ = client(hotels=[make_hotel(1)])
    geo({"Mumbai": MUMBAI})
    outcome, _ = run(c, FakeRankingLLM(), request(usual_stars=[4.0], star_rating=[5.0]))
    assert outcome.status == "complete"
    outcome, _ = run(c, FakeRankingLLM(), request())
    assert outcome.input_kind == "star_rating"
