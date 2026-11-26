"""LangGraph itinerary workflow.

    locate_destination -> fetch_weather -> plan_itinerary -> verify_places -> END

- locate_destination: destination coordinates + country (shared geocoder).
- fetch_weather: the weather tool (Open-Meteo). Failure or no forecast for the dates
  never stops the workflow; the itinerary then says weather is unavailable.
- plan_itinerary: one LLM call returning a structured day-wise plan.
- verify_places: dates and weather are attached from the tool data (never from the
  LLM); activity locations are checked with the geocoder; straight-line distances
  between consecutive verified places are computed.

Only an LLM failure leaves no itinerary (``error`` is set).
"""
from __future__ import annotations

import json
import logging
import math
from typing import Any, Callable, Optional

from langgraph.graph import END, START, StateGraph

from agents.hotel_agent.ranking import haversine_km
from agents.hotel_agent.trace import traced
from config.settings import (
    ITINERARY_MAX_KM_FROM_CITY,
    ITINERARY_MAX_LOCATION_CHECKS,
    WEATHER_FORECAST_DAYS,
)

from .agent import Activity, Itinerary, ItineraryDay, ItineraryRequest, WeatherDay
from .prompts import HOTEL_PLACEHOLDER, ITINERARY_SCHEMA, SYSTEM
from .state import ItineraryState
from .tools import WeatherError, get_weather_forecast, locate

logger = logging.getLogger(__name__)
_PARTS = ("morning", "afternoon", "evening")


def _num(value) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) and v >= 0 else None


def _activity(raw: Any) -> Optional[Activity]:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    location = str(raw.get("location") or "").strip()
    if not name or not location:
        return None
    indoor = raw.get("indoor")
    return Activity(
        name=name, location=location,
        description=str(raw.get("description") or "").strip(),
        estimated_cost=_num(raw.get("estimated_cost")),
        indoor=indoor if isinstance(indoor, bool) else None,
        weather_alternative=str(raw.get("weather_alternative") or "").strip() or None,
    )


class ItineraryWorkflowNodes:
    def __init__(self, llm=None, weather_fn: Callable = get_weather_forecast,
                 locate_fn: Callable = locate):
        self._llm = llm
        self._weather = weather_fn
        self._locate = locate_fn

    @property
    def llm(self):
        if self._llm is None:
            from services.llm_client import get_client
            return get_client()
        return self._llm

    def locate_destination_node(self, state: ItineraryState) -> dict:
        req = ItineraryRequest.from_dict(state["request"])
        loc = self._locate(req.destination, None)
        if loc is None:
            return {"warnings": [f"Couldn't locate {req.destination} on the map, so the "
                                 "weather forecast and place checks were skipped."]}
        return {"latitude": loc.latitude, "longitude": loc.longitude,
                "location_label": loc.display_name, "country_code": loc.country_code}

    def fetch_weather_node(self, state: ItineraryState) -> dict:
        """The weather tool. Never raises: failures become 'weather unavailable'."""
        req = ItineraryRequest.from_dict(state["request"])
        dates = [d for d in req.dates() if d]
        if state.get("latitude") is None or not dates:
            reason = ("the trip has no dates" if not dates
                      else "the destination couldn't be located")
            return {"weather": [], "weather_status": "unavailable",
                    "warnings": [f"Weather forecast unavailable: {reason}."]}
        try:
            days = self._weather(state["latitude"], state["longitude"], dates)
        except WeatherError as exc:
            logger.warning("%s", exc)
            return {"weather": [], "weather_status": "unavailable",
                    "warnings": ["The weather service is unavailable, so this itinerary "
                                 "does not take the forecast into account."]}
        covered = {d.date for d in days}
        missing = [d for d in dates if d not in covered]
        status = "available" if not missing else ("partial" if covered else "unavailable")
        warnings = []
        if missing:
            warnings.append(f"No weather forecast yet for {len(missing)} of {len(dates)} day(s) "
                            f"(forecasts cover about {WEATHER_FORECAST_DAYS} days ahead).")
        return {"weather": [vars(d) for d in days], "weather_status": status,
                "warnings": warnings}

    def plan_itinerary_node(self, state: ItineraryState) -> dict:
        req = ItineraryRequest.from_dict(state["request"])
        dates = req.dates()
        forecast = {w["date"]: {k: v for k, v in w.items() if v is not None and k != "date"}
                    for w in state.get("weather") or []}
        payload = {
            "trip": {
                "destination": req.destination,
                "country_code": state.get("country_code"),
                "days": [{"day": i + 1, "date": d or None} for i, d in enumerate(dates)],
                "travellers": req.travellers, "origin": req.origin,
                "budget_total": req.budget, "currency": req.currency,
                "spending_budget": req.spending_budget,
                "trip_style": req.trip_style, "interests": req.interests,
                "traveller_details": req.traveller_details,
                "hotel_star_category": req.accommodation,
                "mandatory_requirements": req.mandatory_requirements,
                "original_request": req.original_prompt,
                "traveller_profile": req.traveller_profile or None,
            },
            "weather_available": bool(forecast),
            "forecast": forecast,
        }
        system = SYSTEM.format(num_days=len(dates), destination=req.destination,
                               currency_text=req.currency or "the local currency",
                               hotel=HOTEL_PLACEHOLDER)
        try:
            raw = self.llm.structured_output(
                messages=[{"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                system=system, schema=ITINERARY_SCHEMA)
            plan = json.loads(raw)
            if not isinstance(plan, dict) or not isinstance(plan.get("days"), list) \
                    or not plan["days"]:
                raise ValueError("no days in the response")
        except Exception as exc:
            logger.warning("Itinerary generation failed: %s", exc)
            return {"plan": None, "error": f"Could not generate the itinerary: {exc}"}
        return {"plan": plan}

    def verify_places_node(self, state: ItineraryState) -> dict:
        req = ItineraryRequest.from_dict(state["request"])
        dates = req.dates()
        weather = {w["date"]: WeatherDay(**w) for w in state.get("weather") or []}
        raw_days = {int(d["day"]): d for d in state["plan"]["days"]
                    if isinstance(d, dict) and str(d.get("day", "")).isdigit()}
        warnings: list[str] = []

        days: list[ItineraryDay] = []
        for i, day_date in enumerate(dates, start=1):
            raw = raw_days.get(i) or (state["plan"]["days"][i - 1]
                                      if i - 1 < len(state["plan"]["days"]) else {})
            forecast = weather.get(day_date)
            day = ItineraryDay(
                day=i, date=day_date, theme=str(raw.get("theme") or "").strip(),
                weather=forecast,
                # the LLM's weather wording is kept only where a real forecast exists
                weather_note=str(raw.get("weather_note") or "").strip() if forecast else "",
                tips=[str(t).strip() for t in raw.get("tips") or [] if str(t).strip()][:3],
            )
            for part in _PARTS:
                setattr(day, part, [a for a in map(_activity, raw.get(part) or []) if a])
            days.append(day)
        if len(raw_days) < len(dates):
            warnings.append(f"The planner returned {len(raw_days)} of {len(dates)} day(s).")

        self._verify(days, req, state, warnings)
        itinerary = Itinerary(
            destination=req.destination, location_label=state.get("location_label"),
            country_code=state.get("country_code"), currency=req.currency, days=days,
            overview=str(state["plan"].get("overview") or "").strip(),
            general_tips=[str(t).strip() for t in state["plan"].get("general_tips") or []
                          if str(t).strip()][:5],
            weather_status=state.get("weather_status", "unavailable"),
            warnings=list(state.get("warnings") or []) + warnings,
        )
        return {"itinerary": itinerary.to_dict(), "warnings": warnings}

    def _verify(self, days: list[ItineraryDay], req: ItineraryRequest, state: ItineraryState,
                warnings: list[str]) -> None:
        """Check activity places with the geocoder (rate-limited, so capped)."""
        lat, lon = state.get("latitude"), state.get("longitude")
        if lat is None:
            return
        places: list[str] = []
        for day in days:
            for a in day.activities():
                if a.location not in places and a.location != HOTEL_PLACEHOLDER:
                    places.append(a.location)
        found: dict[str, tuple[float, float]] = {}
        for place in places[:ITINERARY_MAX_LOCATION_CHECKS]:
            query = place if req.destination.lower() in place.lower() \
                else f"{place}, {req.destination}"
            loc = self._locate(query, state.get("country_code"))
            if loc is not None and haversine_km(lat, lon, loc.latitude, loc.longitude) \
                    <= ITINERARY_MAX_KM_FROM_CITY:
                found[place] = (loc.latitude, loc.longitude)
        if len(places) > ITINERARY_MAX_LOCATION_CHECKS:
            warnings.append(f"{len(places) - ITINERARY_MAX_LOCATION_CHECKS} place(s) were not "
                            "checked on the map.")
        unverified = [p for p in places[:ITINERARY_MAX_LOCATION_CHECKS] if p not in found]
        if unverified:
            warnings.append("Couldn't confirm on the map: " + ", ".join(unverified) + ".")

        for day in days:
            previous = None
            for a in day.activities():
                if a.location in found:
                    a.verified = True
                    a.latitude, a.longitude = found[a.location]
                    if previous is not None:
                        a.distance_from_previous_km = round(
                            haversine_km(previous[0], previous[1], a.latitude, a.longitude), 1)
                    previous = (a.latitude, a.longitude)


def _route_after_plan(state: ItineraryState) -> str:
    return END if state.get("error") else "verify_places"


def build_itinerary_graph(llm=None, weather_fn: Callable = get_weather_forecast,
                          locate_fn: Callable = locate, checkpointer=None):
    """Compile the workflow. It never pauses for input, so by default it has no
    checkpointer of its own: standalone it just runs, and as a subgraph of the trip
    orchestrator it inherits the parent's (shared thread, own checkpoint namespace)."""
    n = ItineraryWorkflowNodes(llm=llm, weather_fn=weather_fn, locate_fn=locate_fn)
    g = StateGraph(ItineraryState)
    for name in ("locate_destination", "fetch_weather", "plan_itinerary", "verify_places"):
        g.add_node(name, traced(name, getattr(n, f"{name}_node"), prefix="itinerary_agent"))
    g.add_edge(START, "locate_destination")
    g.add_edge("locate_destination", "fetch_weather")
    g.add_edge("fetch_weather", "plan_itinerary")
    g.add_conditional_edges("plan_itinerary", _route_after_plan, ["verify_places", END])
    g.add_edge("verify_places", END)
    return g.compile(checkpointer=checkpointer)


def run_itinerary(request: ItineraryRequest, graph) -> tuple[Optional[Itinerary], Optional[str]]:
    """Run the workflow; returns (itinerary, None) or (None, error)."""
    values = graph.invoke({"request": request.to_dict(), "warnings": [], "error": None})
    if values.get("error") or not values.get("itinerary"):
        return None, values.get("error") or "No itinerary was produced."
    return Itinerary.from_dict(values["itinerary"]), None
