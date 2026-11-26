"""Itinerary agent: weather tool, LLM planning, place verification (no network)."""
import json
from datetime import date
from unittest.mock import MagicMock

import pytest
import requests

from agents.itinerary_agent import (
    ItineraryRequest,
    WeatherDay,
    WeatherError,
    build_itinerary_graph,
    get_weather_forecast,
    itinerary_request_from_trip,
    run_itinerary,
)
from schemas.trip_schema import OrchestratorInput, TripExtraction
from services.geocoding import GeoLocation

JODHPUR = GeoLocation(26.2968, 73.0351, "Jodhpur, Rajasthan, India", "IN")
PLACES = {
    "Mehrangarh Fort, Jodhpur": GeoLocation(26.2979, 73.0184, "Mehrangarh Fort", "IN"),
    "Jaswant Thada, Jodhpur": GeoLocation(26.3036, 73.0222, "Jaswant Thada", "IN"),
    "Clock Tower, Jodhpur": GeoLocation(26.2934, 73.0237, "Ghanta Ghar", "IN"),
    "Fake Palace, Jodhpur": GeoLocation(19.07, 72.87, "Somewhere in Mumbai", "IN"),  # too far
}


def request(**kw):
    base = dict(destination="Jodhpur", start_date="2026-11-14", end_date="2026-11-16",
                travellers=2, budget=40000, currency="INR", interests=["food", "forts"])
    base.update(kw)
    return ItineraryRequest(**base)


def act(name, location, **kw):
    return {"name": name, "location": location, "description": f"Visit {name}.", **kw}


def plan(days=3, note="Sunny, start early."):
    return {"overview": "Forts and food.", "general_tips": ["Carry water"], "days": [
        {"day": i, "theme": f"Day {i}", "weather_note": note,
         "morning": [act("Mehrangarh Fort", "Mehrangarh Fort", estimated_cost=600)],
         "afternoon": [act("Jaswant Thada", "Jaswant Thada", estimated_cost=50, indoor=False)],
         "evening": [act("Sardar Market", "Clock Tower", estimated_cost=300)],
         "tips": ["Wear a hat"]} for i in range(1, days + 1)]}


class FakeLLM:
    def __init__(self, response=None, error=None):
        self.response, self.error, self.calls = response, error, []

    def structured_output(self, messages, system="", schema=None):
        self.calls.append({"payload": json.loads(messages[-1]["content"]), "system": system})
        if self.error:
            raise self.error
        return json.dumps(self.response)


class Weather:
    def __init__(self, days=None, error=None):
        self.days, self.error, self.calls = days, error, []

    def __call__(self, lat, lon, dates):
        self.calls.append((lat, lon, list(dates)))
        if self.error:
            raise self.error
        return self.days if self.days is not None else [
            WeatherDay(d, "Clear sky", 0, 31.0, 17.0, 0, 0.0) for d in dates]


def locate(mapping):
    calls = []

    def fake(query, country_code=None):
        calls.append(query)
        return JODHPUR if query == "Jodhpur" else mapping.get(query)
    fake.calls = calls
    return fake


def run(llm, weather, loc=None, req=None):
    graph = build_itinerary_graph(llm=llm, weather_fn=weather, locate_fn=loc or locate(PLACES))
    return run_itinerary(req or request(), graph)


def test_weather_tool_is_called_and_shapes_the_itinerary():
    llm, weather = FakeLLM(plan()), Weather()
    itinerary, error = run(llm, weather)

    assert error is None
    assert weather.calls == [(JODHPUR.latitude, JODHPUR.longitude,
                              ["2026-11-14", "2026-11-15", "2026-11-16"])]
    sent = llm.calls[0]["payload"]
    assert sent["weather_available"] is True
    assert sent["forecast"]["2026-11-14"]["condition"] == "Clear sky"
    assert itinerary.weather_status == "available"
    assert [d.date for d in itinerary.days] == ["2026-11-14", "2026-11-15", "2026-11-16"]
    day1 = itinerary.days[0]
    assert day1.weather.summary() == "Clear sky, 17–31°C, 0% chance of rain"
    assert day1.weather_note == "Sunny, start early."
    assert day1.morning[0].name == "Mehrangarh Fort" and day1.morning[0].estimated_cost == 600


def test_weather_failure_still_produces_itinerary_without_weather_claims():
    llm = FakeLLM(plan(note="Hot and sunny"))            # LLM tries to talk about weather
    itinerary, error = run(llm, Weather(error=WeatherError("timeout")))

    assert error is None and len(itinerary.days) == 3
    assert llm.calls[0]["payload"]["weather_available"] is False
    assert itinerary.weather_status == "unavailable"
    assert all(d.weather is None and d.weather_note == "" for d in itinerary.days)
    assert any("weather service is unavailable" in w for w in itinerary.warnings)


def test_dates_beyond_forecast_window_are_partial():
    weather = Weather(days=[WeatherDay("2026-11-14", "Overcast", 3, 28.0, 18.0, 10, 0.0)])
    itinerary, _ = run(FakeLLM(plan()), weather)
    assert itinerary.weather_status == "partial"
    assert itinerary.days[0].weather is not None and itinerary.days[0].weather_note
    assert itinerary.days[1].weather is None and itinerary.days[1].weather_note == ""
    assert any("No weather forecast yet for 2 of 3" in w for w in itinerary.warnings)


def test_llm_failure_returns_error_not_itinerary():
    itinerary, error = run(FakeLLM(error=RuntimeError("quota")), Weather())
    assert itinerary is None and "Could not generate the itinerary" in error


def test_places_are_verified_and_distances_are_straight_line():
    loc = locate(PLACES)
    response = plan(days=1)
    response["days"][0]["evening"].append(act("Fake Palace", "Fake Palace"))
    itinerary, _ = run(FakeLLM(response), Weather(), loc,
                       request(end_date="2026-11-14"))
    acts = itinerary.days[0].activities()
    assert [a.verified for a in acts] == [True, True, True, False]
    assert acts[0].distance_from_previous_km is None
    assert acts[1].distance_from_previous_km is not None and acts[1].distance_from_previous_km < 5
    assert any("Couldn't confirm on the map: Fake Palace" in w for w in itinerary.warnings)
    # each place geocoded once, scoped to the destination
    assert loc.calls.count("Mehrangarh Fort, Jodhpur") == 1


def test_unknown_destination_skips_weather_but_plans():
    weather = Weather()
    itinerary, error = run(FakeLLM(plan()), weather, locate({}), request(destination="Atlantis"))
    assert error is None and weather.calls == []
    assert itinerary.location_label is None and itinerary.weather_status == "unavailable"
    assert not any(a.verified for d in itinerary.days for a in d.activities())


def test_request_from_trip_payload():
    oi = OrchestratorInput(original_prompt="Jodhpur trip", trip_extraction=TripExtraction(
        destination="Jodhpur", origin="Delhi", departure_date="2026-11-14",
        return_date="2026-11-18", num_travelers=2, budget=40000, currency="INR",
        interests=["food"], trip_style="premium"))
    req = itinerary_request_from_trip(oi)
    assert (req.destination, req.travellers, req.currency, req.trip_style) == \
        ("Jodhpur", 2, "INR", "premium")
    assert req.dates() == ["2026-11-14", "2026-11-15", "2026-11-16", "2026-11-17", "2026-11-18"]


# ── Weather tool against the Open-Meteo response shape ─────────────────────────

def _open_meteo(days):
    return {"daily": {
        "time": days, "weather_code": [61] * len(days),
        "temperature_2m_max": [30.1] * len(days), "temperature_2m_min": [18.4] * len(days),
        "precipitation_probability_max": [70] * len(days),
        "precipitation_sum": [4.2] * len(days), "wind_speed_10m_max": [12.0] * len(days),
        "uv_index_max": [6.5] * len(days), "sunrise": ["06:40"] * len(days),
        "sunset": ["17:40"] * len(days)}}


def test_weather_tool_parses_and_limits_to_forecast_window(monkeypatch):
    sent = {}

    def fake_get(url, params=None, timeout=None):
        sent.update(params)
        resp = MagicMock()
        resp.json.return_value = _open_meteo(["2026-11-14", "2026-11-15"])
        return resp

    monkeypatch.setattr("agents.itinerary_agent.tools.requests.get", fake_get)
    days = get_weather_forecast(26.3, 73.0, ["2026-11-14", "2026-11-15", "2027-03-01"],
                                today=date(2026, 11, 10))
    assert (sent["start_date"], sent["end_date"]) == ("2026-11-14", "2026-11-15")   # in window only
    assert [d.date for d in days] == ["2026-11-14", "2026-11-15"]
    assert days[0].condition == "Slight rain" and days[0].precipitation_probability == 70


def test_weather_tool_outside_window_makes_no_request(monkeypatch):
    monkeypatch.setattr("agents.itinerary_agent.tools.requests.get",
                        lambda *a, **k: pytest.fail("no request expected"))
    assert get_weather_forecast(26.3, 73.0, ["2027-06-01"], today=date(2026, 11, 10)) == []


def test_weather_tool_http_error_raises_weather_error(monkeypatch):
    def boom(*a, **k):
        raise requests.ConnectionError("down")
    monkeypatch.setattr("agents.itinerary_agent.tools.requests.get", boom)
    with pytest.raises(WeatherError):
        get_weather_forecast(26.3, 73.0, ["2026-11-14"], today=date(2026, 11, 10))


def test_itinerary_never_names_a_hotel_and_uses_the_placeholder():
    from agents.itinerary_agent.prompts import HOTEL_PLACEHOLDER
    response = plan(days=2)
    response["days"][0]["morning"].insert(0, act("Check in at your hotel", HOTEL_PLACEHOLDER))
    llm, loc = FakeLLM(response), locate(PLACES)
    itinerary, _ = run(llm, Weather(), loc, request(end_date="2026-11-15"))

    system = llm.calls[0]["system"]
    assert "NOT chosen a hotel yet" in system and f'location "{HOTEL_PLACEHOLDER}"' in system
    check_in = itinerary.days[0].morning[0]
    assert (check_in.name, check_in.location, check_in.verified) == \
        ("Check in at your hotel", HOTEL_PLACEHOLDER, False)
    assert not any(HOTEL_PLACEHOLDER in q for q in loc.calls)       # never looked up
    assert not any(HOTEL_PLACEHOLDER in w for w in itinerary.warnings)


def test_traveller_profile_reaches_the_planner():
    llm = FakeLLM(plan())
    run(llm, Weather(), req=request(traveller_profile={"food": ["vegetarian"]}))
    assert llm.calls[0]["payload"]["trip"]["traveller_profile"] == {"food": ["vegetarian"]}
    assert "traveller_profile" in llm.calls[0]["system"]
