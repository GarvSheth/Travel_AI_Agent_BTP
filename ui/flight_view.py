"""Flights page (Streamlit): the flight agent's options, then select -> passenger
details -> hold the fare (prebook) -> book -> confirmation with a PDF.

API work happens in agents/flight_agent/booking.py; the helpers here only turn its
errors into messages. Callbacks (on_select / on_prebook / on_book) are supplied by
streamlit_app.py, which keeps the session state and saves confirmed bookings.
"""
from __future__ import annotations

import logging
from datetime import date, datetime

import streamlit as st

log = logging.getLogger(__name__)


def _money(amount, currency) -> str:
    from services.budget import money
    return money(amount, currency)


def _time(iso: str) -> str:
    try:
        return datetime.fromisoformat(iso).strftime("%a %d %b, %H:%M")
    except (TypeError, ValueError):
        return iso or "—"


def _date(d: str) -> str:
    try:
        return date.fromisoformat(d).strftime("%a %d %b %Y")
    except (TypeError, ValueError):
        return d or ""


def _stops(n) -> str:
    return "direct" if not n else f"{n} stop(s)"


# ── API helpers: (result, None) or (None, message) ───────────────────────────

def _booker():
    from agents.flight_agent.booking import FlightBooker
    return FlightBooker()


def verify_flight(offer_id: str):
    from agents.flight_agent.booking import FlightBookingError
    try:
        return _booker().verify(offer_id), None
    except FlightBookingError as exc:
        return None, str(exc)


def prebook_flight(offer_id: str, passengers, contact):
    from agents.flight_agent.booking import FlightBookingError
    try:
        return _booker().prebook(offer_id, passengers, contact), None
    except FlightBookingError as exc:
        return None, str(exc)


def book_flight(prebook):
    from agents.flight_agent.booking import FlightBookingError
    try:
        return _booker().book(prebook), None
    except FlightBookingError as exc:
        return None, str(exc)


def refresh_flight_booking(details):
    """Ask the provider again for a booking that wasn't final yet."""
    from agents.flight_agent.booking import FlightBookingError, parse_booking
    booker = _booker()
    try:
        return parse_booking(booker.client.get_booking(details.booking_id), booker.sandbox), None
    except (FlightBookingError, Exception) as exc:      # network etc.: keep the old state
        return None, f"Couldn't check the booking: {exc}"


def record_flight_cost(thread_id: str, prebook, flight: dict | None):
    """Save the held fare in the shared trip state (budget + selected flight)."""
    from workflows.trip_orchestrator import record_flight_cost as record
    flight = flight or {}
    try:
        return record(thread_id, prebook.price, prebook.currency, offer_id=prebook.offer_id,
                      prebook_id=prebook.prebook_id, flight_number=flight.get("flight_number"),
                      route=f"{flight.get('origin', '')} → {flight.get('destination', '')}")
    except Exception:
        log.warning("Could not update the trip budget with the flight fare.", exc_info=True)
        return None


# ── Rendering ────────────────────────────────────────────────────────────────

_OVER_BUDGET = ("slightly_over", "over", "far_over")


def over_budget_only(flights: dict | None) -> bool:
    """True when every recommended option is priced above the flight budget."""
    options = (flights or {}).get("recommended_flights") or []
    return bool(options) and all((f.get("budget_fit") or {}).get("status") in _OVER_BUDGET
                                 for f in options)


def _option_card(f: dict, selected: bool, on_select, disabled: bool) -> None:
    with st.container(border=True):
        cols = st.columns([3, 2, 2])
        cols[0].markdown(f"**#{f.get('rank')} {f.get('airline') or 'Unknown airline'}** · "
                         f"{f.get('flight_number') or ''}"
                         + (f" / {f['return_flight_number']}" if f.get("return_flight_number")
                            else ""))
        cols[0].caption(f"Out: {f.get('origin')} {_time(f.get('departure_time'))} → "
                        f"{f.get('destination')} {_time(f.get('arrival_time'))} · "
                        f"{f.get('duration') or '—'} · {_stops(f.get('stops'))}")
        if f.get("trip_type") == "round_trip":
            cols[0].caption(f"Back: {f.get('destination')} "
                            f"{_time(f.get('return_departure_time'))} → {f.get('origin')} "
                            f"{_time(f.get('return_arrival_time'))} · "
                            f"{f.get('return_duration') or '—'} · "
                            f"{_stops(f.get('return_stops'))}")
        cols[1].markdown(" · ".join(filter(None, ((f.get("cabin_class") or "").title(),
                                                   f.get("fare_family")))))
        cols[1].caption("Round trip" if f.get("trip_type") == "round_trip" else "One way")
        cols[2].metric("Total", _money(f.get("price"), f.get("currency")))
        if f.get("suggested"):
            st.success("💡 **Suggested: better value for your budget.** It has more stops "
                       "than you asked for, but costs less than the flights that match "
                       "your stop preference.")
        elif f.get("extra_stops"):
            st.info("🔁 More stops than you asked for: shown because no flight with your "
                    "preferred stops fits your budget.")
        fit = f.get("budget_fit") or {}
        if fit.get("status") in _OVER_BUDGET:
            from services.budget import fit_from_dict
            st.warning(f"⚠️ **Overshooting your budget:** "
                       f"{fit_from_dict(fit).note('flight budget')}")
        elif fit.get("status") == "within":
            from services.budget import fit_from_dict
            st.caption(f"✅ {fit_from_dict(fit).note('flight budget')}")
        if f.get("explanation"):
            st.caption(f"Match {f.get('match_score')}/100 · {f['explanation']}")
        if selected:
            st.success("Selected")
        elif on_select is not None and st.button("Select this flight", key=f"fsel_{f['flight_id'][-24:]}",
                                                 disabled=disabled):
            on_select(f)


def render_flight_options(flights: dict, selected_id: str | None, on_select=None,
                          locked: bool = False) -> None:
    st.header("✈️ Flights")
    cols = st.columns(3)
    cols[0].metric("From", flights.get("origin") or "—")
    cols[1].metric("To", flights.get("destination") or "—")
    cols[2].metric("Travellers", flights.get("num_passengers") or "—")
    dates = _date(flights.get("departure_date") or "")
    if flights.get("return_date"):
        dates += f" → {_date(flights['return_date'])} (round trip)"
    st.caption(dates)
    if flights.get("budget"):
        st.caption(f"💰 Flight budget (whole journey, all travellers): "
                   f"{_money(flights['budget'], flights.get('currency'))}. Prices below are "
                   "for the whole journey and all travellers.")
    options = flights.get("recommended_flights") or []
    all_over = over_budget_only(flights)
    for warning in flights.get("warnings") or []:
        if (all_over and warning.startswith("None of the flights fits your flight budget")) \
                or warning.startswith("Suggested: ") or "flights are included too" in warning:
            continue                                  # shown more prominently below
        st.caption(f"ℹ️ {warning}")
    for warning in flights.get("warnings") or []:
        if "flights are included too" in warning:
            st.warning(f"⚠️ {warning}")
        elif warning.startswith("Suggested: "):
            st.success(f"💡 {warning}")
    if all_over:
        st.warning("⚠️ **No flight fits your flight budget.** These are the closest options, "
                   "and every one of them overshoots your budget (see each option).")
    if not options:
        st.info("No suitable flights were found."
                + (f" ({flights.get('candidates_found')} checked)"
                   if flights.get("candidates_found") else ""))
        return
    st.caption(f"Top {len(options)} of {flights.get('candidates_found') or len(options)} "
               "option(s) found. Selecting one re-checks its price; nothing is booked yet.")
    for f in options:
        _option_card(f, f.get("flight_id") == selected_id, on_select, disabled=locked)


def render_verified_fare(verify) -> None:
    with st.container(border=True):
        a, b = st.columns(2)
        a.metric("Current price (whole journey)", _money(verify.price, verify.currency))
        rules = []
        if verify.refundable is not None:
            rules.append("refundable" if verify.refundable else "non-refundable")
        if verify.changeable is not None:
            rules.append("changeable" if verify.changeable else "non-changeable")
        b.metric("Fare rules", ", ".join(rules).capitalize() or "—")
        if verify.price_changed:
            st.warning("The price changed since the search; the price above is the new one.")
        if verify.fare_changed or verify.cabin_changed:
            st.warning("The fare or cabin changed since the search.")
        if verify.baggage:
            st.caption("Included: " + ", ".join(verify.baggage))
        for term in verify.terms:
            st.caption(f"• {term}")


def render_passenger_form(num_passengers: int, key: str, on_prebook=None) -> None:
    """One form for every traveller plus the booking contact; on_prebook(passengers,
    contact) runs with what was entered (validated by the booker)."""
    from agents.flight_agent.booking import FlightContact, FlightPassenger

    with st.form(key):
        passengers = []
        for i in range(num_passengers):
            st.markdown(f"**Passenger {i + 1}** (as on the ID/passport)")
            c1, c2, c3 = st.columns([1, 2, 2])
            title = c1.selectbox("Title", ["MR", "MS", "MRS", "MISS"], key=f"{key}_t{i}")
            first = c2.text_input("First name", key=f"{key}_f{i}")
            last = c3.text_input("Last name", key=f"{key}_l{i}")
            c4, c5, c6 = st.columns(3)
            born = c4.date_input("Date of birth", value=None, min_value=date(1900, 1, 1),
                                 max_value=date.today(), key=f"{key}_b{i}")
            gender = c5.selectbox("Gender", ["M", "F", "X"], key=f"{key}_g{i}")
            nationality = c6.text_input("Nationality (2 letters)", value="IN",
                                        key=f"{key}_n{i}", max_chars=2)
            passengers.append(FlightPassenger(first, last, born.isoformat() if born else "",
                                              gender, nationality.upper(), title))
        st.markdown("**Booking contact** (receives the confirmation)")
        k1, k2, k3 = st.columns([2, 1, 2])
        email = k1.text_input("Email", key=f"{key}_email")
        country = k2.text_input("Country code", value="91", key=f"{key}_cc", max_chars=4)
        phone = k3.text_input("Phone", key=f"{key}_phone")
        clicked = st.form_submit_button("Hold this fare", type="primary", width="stretch")
    if clicked and on_prebook is not None:
        lead = passengers[0] if passengers else FlightPassenger("", "", "", "M", "IN")
        on_prebook(passengers, FlightContact(lead.first_name, lead.last_name, email,
                                             country, phone))


def render_flight_prebook(prebook, booked: bool, on_book=None, budget: dict | None = None) -> None:
    st.markdown("#### 🛫 Fare held")
    with st.container(border=True):
        a, b = st.columns(2)
        a.metric("Total to pay", _money(prebook.price, prebook.currency))
        b.metric("Passengers", prebook.passengers)
        if budget and budget.get("flight_allocation") is not None:
            from services import budget as budgeting
            fit = budgeting.assess(prebook.price, prebook.currency, budget["flight_allocation"],
                                   budget.get("currency"))
            (st.success if fit.status == "within" else st.caption if fit.status == "unknown"
             else st.warning)(fit.note("flight budget"))
        st.caption(f"Prebook `{prebook.prebook_id}`. Nothing is booked until you press Book.")
        if booked:
            st.success("Booked. See the confirmation below.")
            return
        if prebook.sandbox:
            st.caption("⚠️ Sandbox key: the booking is simulated and nothing is charged.")
        else:
            st.caption("Booking charges the card stored on your Nuitee account.")
        if on_book is not None and st.button("Book this flight", type="primary",
                                             key=f"fbook_{prebook.prebook_id}"):
            on_book(prebook)


def render_flight_booking(details, pdf: bytes | None, on_refresh=None) -> None:
    if details.sandbox:
        st.warning("**TEST BOOKING:** sandbox environment, no real ticket was issued and "
                   "nothing was charged.")
    if not details.is_confirmed:
        st.info(f"### Flight booking {details.booking_ref or details.booking_id}\n"
                f"{details.route}  \nStatus: {details.status.replace('_', ' ').title()}")
        if pdf:
            st.download_button("Download booking (PDF)", data=pdf,
                               file_name=f"flight-{details.booking_ref or details.booking_id}"
                                         f"-{details.status.lower()}.pdf",
                               mime="application/pdf",
                               key=f"fpdf_{details.booking_id}_{details.status}")
        if on_refresh is not None and st.button("Check booking status",
                                                key=f"frefresh_{details.booking_id}"):
            on_refresh(details)
        return
    st.success(f"### ✅ Flight booked\n{details.route}")
    with st.container(border=True):
        a, b, c = st.columns(3)
        a.metric("Booking reference", details.booking_ref or details.booking_id)
        b.metric("Airline PNR", ", ".join(details.airline_pnrs) or "—")
        c.metric("Total", _money(details.total, details.currency))
        for s in details.segments:
            st.caption(f"{'Return' if s.direction == 'INBOUND' else 'Outbound'}: "
                       f"{s.flight_number} {s.origin} {_time(s.departure_time)} → "
                       f"{s.destination} {_time(s.arrival_time)}")
        if details.ticket_numbers:
            st.caption("Tickets: " + "; ".join(details.ticket_numbers))
        if pdf:
            st.download_button("Download confirmation (PDF)", data=pdf,
                               file_name=f"flight-{details.booking_ref or details.booking_id}.pdf",
                               mime="application/pdf", key=f"fpdf_{details.booking_id}")
