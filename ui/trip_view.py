"""Streamlit pieces for the trip orchestrator (hotel + itinerary agents in parallel).

start/resume/restore wrap workflows/trip_orchestrator; render_trip_workspace draws
the Trip Workspace page (itinerary), unlocked once a valid itinerary exists.
"""
from __future__ import annotations

import logging
from datetime import date

import streamlit as st

from agents.itinerary_agent.prompts import HOTEL_PLACEHOLDER

from ui.hotel_view import _init_llm

log = logging.getLogger(__name__)


def _guard(thread_id: str, call):
    """Run an orchestrator call; an unexpected failure becomes an error outcome for both."""
    from agents.hotel_agent import HotelWorkflowOutcome
    from workflows.trip_orchestrator import TripAgentsOutcome

    try:
        from services.llm_client import provider_api_key
        _init_llm(provider_api_key())
        return call()
    except Exception as exc:  # each agent reports its own expected failures
        log.exception("Trip agents call failed.")
        return TripAgentsOutcome(thread_id, HotelWorkflowOutcome(thread_id, "error", error=str(exc)),
                                 None, str(exc))


def start_trip(payload, thread_id: str):
    """Run the hotel and itinerary agents in parallel on the conversation's thread."""
    from workflows.trip_orchestrator import start_trip_agents
    return _guard(thread_id, lambda: start_trip_agents(payload, thread_id))


def resume_trip(thread_id: str, answer):
    """Answer the hotel agent's question (text, or a list of stars)."""
    from workflows.trip_orchestrator import resume_trip_agents
    return _guard(thread_id, lambda: resume_trip_agents(thread_id, answer))


def record_hotel_cost(thread_id: str, prebook, stars=None):
    """Save the held hotel and its verified (prebook) price in the shared trip state.
    Returns the new budget state, or None (no budget / couldn't save)."""
    from workflows.trip_orchestrator import record_hotel_cost as record
    try:
        return record(thread_id, prebook.total_due, prebook.currency, stars,
                      hotel_id=prebook.hotel_id, hotel_name=prebook.hotel_name,
                      prebook_id=prebook.prebook_id)
    except Exception:
        log.warning("Could not update the trip budget.", exc_info=True)
        return None


def hotel_budget_fit(budget: dict | None, prebook, stars=None):
    """BudgetFit of a held room's total due against the hotel budget, or None."""
    from services import budget as budgeting
    if not budget:
        return None
    allocation = budgeting.hotel_allocation(budget["total"],
                                            stars if stars is not None else budget.get("hotel_stars"))
    return budgeting.assess(prebook.total_due, prebook.currency, allocation, budget["currency"])


def render_budget(budget: dict | None) -> None:
    """The shared trip budget: allocations, verified costs and what's left."""
    from services.budget import money

    if not budget:
        st.info("No trip budget was given, so there's nothing to compare prices with.")
        return
    cur = budget["currency"]
    rows = []
    if budget.get("hotel_allocation") is not None:
        stars = budget.get("hotel_stars")
        label = f"Hotel ({stars:g}★)" if stars else "Hotel"
        rows.append((label, f"{budget['hotel_share']:.0%}", money(budget["hotel_allocation"], cur),
                     money(budget["hotel_cost"], cur) if budget.get("hotel_cost") is not None
                     else "not chosen yet"))
    if budget.get("flight_allocation") is not None:
        rows.append(("Flights", f"{budget['flight_share']:.0%}",
                     money(budget["flight_allocation"], cur),
                     money(budget["flight_cost"], cur) if budget.get("flight_cost") is not None
                     else "not verified (no flight agent yet)"))
    st.metric("Total trip budget", money(budget["total"], cur))
    if rows:
        st.table({"": [r[0] for r in rows], "Share": [r[1] for r in rows],
                  "Allocated": [r[2] for r in rows], "Verified cost": [r[3] for r in rows]})
    left = budget["remaining"]
    st.metric("Left for food, activities and local transport", money(left, cur),
              help="Total minus the verified cost of what's chosen, or its allocation "
                   "until then.")
    if budget.get("estimated_other") is not None:
        st.caption(f"The itinerary's estimated spending: {money(budget['estimated_other'], cur)} "
                   "(rough estimates, all travellers).")
    for note in budget.get("notes") or []:
        st.warning(note)


def restore_trip(thread_id: str):
    """Saved outcome of both agents, or None if they never ran. Errors propagate."""
    from workflows.trip_orchestrator import get_trip_agents_outcome
    return get_trip_agents_outcome(thread_id)


# ── Trip Workspace (page 2) ──────────────────────────────────────────────────

_PARTS = (("morning", "🌅 Morning"), ("afternoon", "☀️ Afternoon"), ("evening", "🌙 Evening"))


def trip_summary(input_graph, thread_id: str):
    """The validated trip details (input pipeline's saved payload), or None. Read-only."""
    from workflows.input_pipeline import restore_turn
    try:
        turn = restore_turn(input_graph, thread_id)
    except Exception:
        log.warning("Trip details unavailable for the workspace.", exc_info=True)
        return None
    return turn.payload.trip_extraction if turn.complete else None


def _pretty(d: str, fmt: str = "%a %d %b") -> str:
    try:
        return date.fromisoformat(d).strftime(fmt)
    except (TypeError, ValueError):
        return d or ""


def _cost(value, currency) -> str:
    if value is None:
        return ""
    if value == 0:
        return "Free"
    return f"≈ {value:,.0f} {currency or ''} per person (estimate)".replace("  ", " ")


def _activity_card(a, currency) -> None:
    with st.container(border=True):
        st.markdown(f"**{a.name}**")
        if a.location == HOTEL_PLACEHOLDER:   # hotel not chosen yet: nothing to locate
            st.caption("🏨 The hotel you choose in the chat")
        else:
            st.caption(f"📍 {a.location} · " + ("✓ found on the map" if a.verified
                                                 else "not checked on the map"))
        if a.description:
            st.write(a.description)
        badges = [b for b in (_cost(a.estimated_cost, currency),
                              "🏠 Indoor" if a.indoor else "") if b]
        if badges:
            st.caption(" · ".join(badges))
        if a.distance_from_previous_km is not None:
            st.caption(f"↔ ≈ {a.distance_from_previous_km} km from the previous stop "
                       "(straight line)")
        if a.weather_alternative:
            st.caption(f"☔ If the weather is bad: {a.weather_alternative}")


def _weather_strip(day) -> None:
    w = day.weather
    if w is None:
        st.caption("🌤️ No weather forecast for this date." if day.date else "")
        return
    cols = st.columns(4)
    temps = (f"{w.temp_min_c:.0f}–{w.temp_max_c:.0f} °C"
             if w.temp_min_c is not None and w.temp_max_c is not None else "—")
    cols[0].metric(w.condition, temps)
    cols[1].metric("Chance of rain", f"{w.precipitation_probability}%"
                   if w.precipitation_probability is not None else "—")
    cols[2].metric("Wind", f"{w.wind_max_kmh:.0f} km/h" if w.wind_max_kmh is not None else "—")
    sun = " → ".join(t.split("T")[-1] for t in (w.sunrise, w.sunset) if t)
    cols[3].metric("Sunrise → sunset", sun or "—")
    if day.weather_note:
        st.caption(f"🌦️ {day.weather_note}")


def _day_by_day(itinerary) -> None:
    for day in itinerary.days:
        title = f"Day {day.day}" + (f" · {_pretty(day.date)}" if day.date else "") \
            + (f" — {day.theme}" if day.theme else "")
        with st.expander(title, expanded=day.day == 1):
            _weather_strip(day)
            for col, (part, label) in zip(st.columns(3), _PARTS):
                with col:
                    st.markdown(f"##### {label}")
                    acts = getattr(day, part)
                    if not acts:
                        st.caption("Free time")
                    for a in acts:
                        _activity_card(a, itinerary.currency)
            for tip in day.tips:
                st.write(f"💡 {tip}")


def _travel_tips(itinerary) -> None:
    tips = list(itinerary.general_tips)
    tips += [t for d in itinerary.days for t in d.tips if t not in tips]
    if tips:
        for tip in tips:
            st.write(f"• {tip}")
    else:
        st.caption("No extra tips for this trip.")
    st.markdown("##### About this plan")
    st.caption("Costs are rough per-person estimates. Opening hours and travel times are not "
               "included; check them before you go. Distances are straight-line.")
    for warning in itinerary.warnings:
        st.caption(f"ℹ️ {warning}")


# Workspace sections, in tab order. Later modules (selected hotel, flights, local
# transport, budget, booking documents) are added here as (label, render) pairs.
WORKSPACE_SECTIONS = (("📅 Day by day", _day_by_day), ("💡 Travel tips", _travel_tips))


def render_trip_workspace(itinerary, trip=None, budget: dict | None = None) -> None:
    """Page 2: the trip at a glance plus the itinerary. ``trip``: TripExtraction or None."""
    dated = [d.date for d in itinerary.days if d.date]
    st.header(f"🗺️ {itinerary.destination}")
    if dated:
        year = _pretty(dated[-1], " %Y")
        st.caption(f"{_pretty(dated[0])} → {_pretty(dated[-1])}{year}"
                   + (f" · {itinerary.location_label}" if itinerary.location_label else ""))

    cols = st.columns(4)
    cols[0].metric("Days", len(itinerary.days))
    travellers = getattr(trip, "num_travelers", None)
    cols[1].metric("Travellers", travellers if travellers else "—")
    total = getattr(trip, "budget", None)
    cols[2].metric("Budget", f"{total:,.0f} {trip.currency or ''}".strip() if total else "—")
    cols[3].metric("Weather", {"available": "Forecast ✓", "partial": "Partial",
                               "unavailable": "Unavailable"}[itinerary.weather_status])
    if trip is not None and (trip.trip_style or trip.interests):
        st.caption(" · ".join(x for x in [trip.trip_style and f"Style: {trip.trip_style}",
                                         trip.interests and "Interests: " + ", ".join(trip.interests)]
                              if x))
    if itinerary.overview:
        st.info(itinerary.overview)

    sections = list(WORKSPACE_SECTIONS)
    if budget:
        sections.append(("💰 Budget", lambda _: render_budget(budget)))
    for tab, (_, render) in zip(st.tabs([label for label, _ in sections]), sections):
        with tab:
            render(itinerary)


# ── Task picker (end of the trip chat) ───────────────────────────────────────

def render_task_picker(prompt: dict, key: str = "tasks"):
    """Multi-select of the trip tasks. Returns the chosen keys on Continue, else None."""
    labels = prompt.get("labels") or {}
    chosen = st.pills("Tasks", prompt["options"], selection_mode="multi",
                      default=prompt.get("default") or None,
                      format_func=lambda t: labels.get(t, t), key=key,
                      label_visibility="collapsed")
    if st.button("Continue", key=f"{key}_go", type="primary", disabled=not chosen):
        return list(chosen)
    if not chosen:
        st.caption("Pick at least one.")
    return None
