"""Terminal version of the Travel AI Agent (same flow as streamlit_app.py).

    trip chat (input pipeline, ends with the task choice: flights / accommodation /
    itinerary) -> the chosen agents in parallel (the hotel agent asks location / star
    questions, the flight agent cabin / stops / timing) -> flight options (round trips)
    -> optional flight booking (verify -> passengers -> hold -> book -> PDF) -> top
    hotels, the itinerary
    -> live room prices -> prebook -> guest details -> book
    -> booking confirmation (GET /bookings/{id}) + PDF saved to disk

One run = one thread id, shared by the input pipeline and the trip orchestrator.
Their state is checkpointed to MongoDB when MONGODB_URI is reachable (in memory
otherwise, with a warning). The CLI has no saved-conversation list, so a run
can't be reopened later; use the Streamlit app for that.

Run:
    python main.py                 # PDF saved in the current folder
    python main.py --pdf-dir out   # PDF saved in ./out
"""
from __future__ import annotations

import argparse
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from config.settings import APP_NAME, APP_VERSION
from services.credential_manager import CredentialManager
from services.llm_client import initialize_client

console = Console()


class Quit(Exception):
    """User chose to leave (q / Ctrl+C / Ctrl+D)."""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="travel-agent",
        description=f"{APP_NAME} v{APP_VERSION}: plan and book a hotel from the terminal",
    )
    parser.add_argument("--pdf-dir", default=".", help="folder for the booking confirmation PDF")
    return parser.parse_args(argv)


def bootstrap_credentials() -> str:
    """Return the active LLM provider's key; stop with a clear message if any key is missing."""
    from services.llm_client import active_provider, api_key_env_var
    load_dotenv()
    provider = active_provider()
    cm = CredentialManager(provider=provider)
    missing = cm.load_from_environment()
    if not os.getenv("NUITEE_API_KEY", "").strip():
        missing.append("NUITEE_API_KEY")
    if missing:
        names = "\n".join(f"  - {name}" for name in missing)
        raise SystemExit(f"Missing credentials. Set these in .env:\n{names}")
    return cm.get_credential(api_key_env_var(provider))


# ── Small input helpers ───────────────────────────────────────────────────────

def ask(prompt: str) -> str:
    try:
        return console.input(f"[bold yellow]{prompt}[/bold yellow]").strip()
    except (KeyboardInterrupt, EOFError):
        raise Quit from None


def agent_says(text: str) -> None:
    console.print(f"\n[bold cyan]Agent:[/bold cyan] {text}")


def choose(prompt: str, count: int, extra: tuple[str, ...] = ("q",)) -> int | str:
    """A number 1..count, or one of the ``extra`` letters (q always quits)."""
    while True:
        answer = ask(prompt).lower()
        if answer == "q":
            raise Quit
        if answer in extra:
            return answer
        if answer.isdigit() and 1 <= int(answer) <= count:
            return int(answer)
        console.print(f"[red]Enter a number from 1 to {count}"
                      + "".join(f", or '{e}'" for e in extra) + ".[/red]")


def ask_stars(options: list[float]) -> list[float]:
    """Numbered star choices; "2" or "2,3" picks stars, the last number = no preference."""
    stars = [float(s) for s in options]
    none = len(stars) + 1
    console.print("  " + "  ".join(f"{i}) {s:g}★" for i, s in enumerate(stars, start=1))
                  + f"  {none}) No preference")
    while True:
        raw = ask(f"Choose one or more (e.g. 2 or 2,3), {none} for no preference: ")
        if raw.lower() == "q":
            raise Quit
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if parts and all(p.isdigit() and 1 <= int(p) <= none for p in parts):
            picks = {int(p) for p in parts}
            if picks == {none}:
                return []
            if none not in picks:
                return sorted(stars[i - 1] for i in picks)
        console.print(f"[red]Enter numbers from 1 to {none} separated by commas "
                      f"(and not {none} together with stars).[/red]")


def money(amount, currency) -> str:
    return "—" if amount is None else f"{amount:,.0f} {currency or ''}".strip()


# ── Persistence ───────────────────────────────────────────────────────────────

_memory_fallback = None


def _workflow_checkpointer(name: str):
    """MongoDB checkpointer for a workflow, else an in-memory one (same namespacing)."""
    global _memory_fallback
    from services.checkpointing import (
        NamespacedCheckpointSaver,
        workflow_checkpointer,
        workflow_namespace,
    )

    if _memory_fallback is None:
        try:
            return workflow_checkpointer(name)
        except Exception as exc:
            from langgraph.checkpoint.memory import InMemorySaver
            console.print(f"[yellow]Conversation state can't be saved to MongoDB ({exc}). "
                          "This run keeps it in memory only.[/yellow]")
            _memory_fallback = InMemorySaver()
    # both workflows share the run's thread id, so each needs its own namespace
    return NamespacedCheckpointSaver(_memory_fallback, workflow_namespace(name))


# ── Steps ─────────────────────────────────────────────────────────────────────

def ask_tasks(options: list[str], labels: dict, default: list[str]) -> list[str]:
    """Numbered task choices; "2" or "1,3" picks tasks (at least one)."""
    console.print("  " + "  ".join(f"{i}) {labels.get(t, t)}" for i, t in enumerate(options, 1)))
    hint = (" (Enter for " + ", ".join(str(options.index(t) + 1) for t in default) + ")"
            if default else "")
    while True:
        raw = ask(f"Choose one or more (e.g. 2 or 1,3){hint}: ")
        if raw.lower() == "q":
            raise Quit
        if not raw and default:
            return list(default)
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if parts and all(p.isdigit() and 1 <= int(p) <= len(options) for p in parts):
            return [options[int(p) - 1] for p in sorted({int(p) for p in parts})]
        console.print(f"[red]Enter numbers from 1 to {len(options)} separated by commas.[/red]")


def collect_trip(thread: str):
    """Input pipeline: chat until every required trip detail is known."""
    from workflows.input_pipeline import build_input_graph, start_conversation, submit_answer

    graph = build_input_graph(checkpointer=_workflow_checkpointer("input"))
    console.print("[bold]Tell me about your trip[/bold] "
                  "(e.g. Plan a trip to Jaipur for 3 days from Delhi)\n")
    prompt = ""
    while not prompt:
        prompt = ask("You: ")
    turn = start_conversation(graph, thread, prompt)
    while not turn.complete:
        agent_says(turn.question)
        answer = (ask_tasks(turn.options, turn.labels, turn.default) if turn.kind == "tasks"
                  else ask("You: "))
        turn = submit_answer(graph, thread, answer)
    return turn.payload


def plan_trip(payload, thread: str):
    """The requested agents in parallel on the same thread; answer the hotel and flight
    agents' questions until all are done. Returns a TripAgentsOutcome."""
    from workflows.trip_orchestrator import (
        build_trip_graph,
        resume_trip_agents,
        start_trip_agents,
    )

    graph = build_trip_graph(checkpointer=_workflow_checkpointer("orchestrator"))
    city = payload.trip_extraction.destination
    with console.status(f"Trip agents working on {city}…"):
        outcome = start_trip_agents(payload, thread, graph=graph)
    while outcome.needs_input:
        pending = outcome.pending            # the hotel agent's question first, then flights
        agent_says(pending.question)
        if pending.input_kind == "star_rating":
            answer = ask_stars(pending.options)
        elif pending.input_kind == "star_confirm":
            answer = ask("You (yes / no): ").strip().lower().startswith("y")
        else:
            answer = ask("You: ")
        busy = ("Searching and ranking hotels…" if pending is outcome.hotel
                else "Searching and ranking flights…")
        with console.status(busy):
            outcome = resume_trip_agents(thread, answer, graph=graph)
    return outcome


def show_flights(flight) -> None:
    """The flight agent's recommendations (a FlightWorkflowOutcome); nothing is booked."""
    if flight.status == "error":
        console.print(f"[red]Sorry, I couldn't find flights: {flight.error}[/red]")
        return
    r = flight.result
    table = Table(title=f"✈️  Flights ({len(r.flights)} of {r.candidates_found})")
    for col in ("#", "Out", "Back", "Price (all, both ways)", "Why"):
        table.add_column(col)
    for f in r.flights:
        out = (f"{f.airline} {f.flight_number}\n{f.departure_time} → {f.arrival_time}\n"
               f"{f.duration} · {'direct' if not f.stops else f'{f.stops} stop(s)'}")
        back = (f"{f.return_flight_number}\n{f.return_departure_time} → {f.return_arrival_time}"
                f"\n{f.return_duration} · "
                f"{'direct' if not f.return_stops else f'{f.return_stops} stop(s)'}"
                if f.trip_type == "round_trip" else "—")
        table.add_row(str(f.rank), out, back, money(f.price, f.currency), f.explanation)
    console.print(table)
    if r.budget:
        console.print(f"[dim]Flight budget (whole journey, all travellers): "
                      f"{money(r.budget, r.currency)}.[/dim]")


def collect_passenger(n: int):
    from agents.flight_agent.booking import FlightPassenger

    console.print(f"[bold]Passenger {n}[/bold] (as on the ID/passport)")
    while True:
        p = FlightPassenger(
            first_name=ask("  First name: "), last_name=ask("  Last name: "),
            birthday=ask("  Date of birth (YYYY-MM-DD): "),
            gender=ask("  Gender (M/F/X): ").upper(),
            nationality=(ask("  Nationality (2 letters, Enter = IN): ") or "IN").upper(),
            title=(ask("  Title (MR/MS/MRS/MISS, Enter = none): ").upper() or None))
        problems = p.problems(f"Passenger {n}")
        if not problems:
            return p
        console.print("[red]" + " ".join(problems) + "[/red]")


def collect_contact(lead):
    from agents.flight_agent.booking import FlightContact

    while True:
        c = FlightContact(lead.first_name, lead.last_name, ask("  Contact email: "),
                          ask("  Phone country code (Enter = 91): ") or "91",
                          ask("  Phone number: "))
        problems = c.problems()
        if not problems:
            return c
        console.print("[red]" + " ".join(problems) + "[/red]")


def book_flight(result, pdf_dir: Path) -> None:
    """Optional: pick an option -> verify -> passengers -> hold -> book -> PDF.
    Errors are reported and the rest of the trip (hotels) continues."""
    from agents.flight_agent.booking import FlightBooker, FlightBookingError
    from services.booking_pdf import generate_flight_confirmation_pdf

    if not result.flights:
        return
    pick = choose("Book a flight? Its number, 's' to skip, or 'q' to quit: ",
                  len(result.flights), extra=("s",))
    if pick == "s":
        return
    flight, booker = result.flights[pick - 1], FlightBooker()
    try:
        with console.status("Checking the current price…"):
            verify = booker.verify(flight.flight_id)
        console.print(f"Current price: [bold]{money(verify.price, verify.currency)}[/bold]"
                      + (" [yellow](changed since the search)[/yellow]" if verify.changed else "")
                      + (f" · {', '.join(verify.terms)}" if verify.terms else ""))
        passengers = [collect_passenger(i) for i in range(1, result.num_passengers + 1)]
        contact = collect_contact(passengers[0])
        with console.status("Holding the fare…"):
            prebook = booker.prebook(verify.offer_id, passengers, contact)
        note = ("sandbox: simulated, nothing is charged" if prebook.sandbox
                else "charges the card stored on your Nuitee account")
        console.print(f"Fare held: [bold]{money(prebook.price, prebook.currency)}[/bold] "
                      f"for {prebook.passengers} passenger(s) ({note}).")
        if not ask("Book it? (yes / no): ").strip().lower().startswith("y"):
            console.print("[dim]Not booked.[/dim]")
            return
        with console.status("Booking the flight…"):
            details = booker.book(prebook)
    except FlightBookingError as exc:
        console.print(f"[red]{exc}[/red]")
        return
    if not details.is_confirmed:
        console.print(f"[yellow]Booking {details.booking_ref or details.booking_id} is "
                      f"{details.status.replace('_', ' ').lower()}.[/yellow]")
        return
    pdf_dir.mkdir(parents=True, exist_ok=True)
    path = pdf_dir / f"flight-{details.booking_ref or details.booking_id}.pdf"
    path.write_bytes(generate_flight_confirmation_pdf(details))
    console.print(Panel(f"{details.route}\nReference {details.booking_ref} · PNR "
                        f"{', '.join(details.airline_pnrs) or '—'} · "
                        f"{money(details.total, details.currency)}\nPDF: {path}",
                        title="✅ Flight booked" + (" (sandbox)" if details.sandbox else ""),
                        border_style="green"))


def show_itinerary(outcome) -> None:
    it = outcome.itinerary
    if it is None:
        console.print(f"[red]Sorry, I couldn't plan the itinerary: {outcome.itinerary_error}[/red]")
        return
    weather = {"available": "forecast for every day", "partial": "forecast for some days",
               "unavailable": "weather unavailable"}[it.weather_status]
    console.print(Panel(it.overview or f"{len(it.days)}-day plan for {it.destination}",
                        title=f"🗺️  Itinerary · {it.destination} · {weather}",
                        border_style="cyan"))
    for day in it.days:
        head = f"[bold]Day {day.day}[/bold]" + (f" · {day.date}" if day.date else "") \
            + (f" — {day.theme}" if day.theme else "")
        console.print(head)
        if day.weather is not None:
            console.print(f"  [dim]Weather: {day.weather.summary()}"
                          + (f" · {day.weather_note}" if day.weather_note else "") + "[/dim]")
        for part in ("morning", "afternoon", "evening"):
            for a in getattr(day, part):
                cost = "" if a.estimated_cost is None else (
                    " · free" if a.estimated_cost == 0
                    else f" · ≈{a.estimated_cost:,.0f} {it.currency or ''} pp (estimate)")
                mark = "✓" if a.verified else "?"
                console.print(f"  {part.capitalize():9} {mark} {a.name} — {a.location}{cost}")
                if a.weather_alternative:
                    console.print(f"            [dim]☔ alternative: {a.weather_alternative}[/dim]")
        for tip in day.tips:
            console.print(f"  [dim]💡 {tip}[/dim]")
    for w in it.warnings:
        console.print(f"[yellow]ℹ {w}[/yellow]")
    console.print("[dim]✓ = place found on the map · costs are rough estimates[/dim]\n")


def show_hotels(result) -> None:
    for warning in result.warnings:
        console.print(f"[yellow]⚠ {warning}[/yellow]")
    near = f" near {result.location.label.split(',')[0]}" if result.location else ""
    table = Table(title=f"Top {len(result.hotels)} of {result.candidates_found} hotels{near}")
    for col in ("#", "Hotel", "Stars", "Guest rating", "Distance", "Match",
                "Verified total", "Budget", "Why it matches"):
        table.add_column(col, overflow="fold")
    from services.budget import BudgetFit
    for h in result.hotels:
        fit = BudgetFit(**h.budget) if h.budget else None
        table.add_row(
            str(h.rank), h.name,
            f"{h.stars:g}★" if h.stars else "—",
            f"{h.guest_rating:g}/10" if h.guest_rating is not None else "—",
            f"{h.distance_km:.1f} km" if h.distance_km is not None else "—",
            f"{h.match_score}/100",
            money(h.price_total, h.price_currency) if h.price_total is not None else "not verified",
            fit.note("hotel budget") if fit else "—",
            h.explanation or "—",
        )
    console.print(table)
    if result.budget:
        parts = ", ".join(f"{money(a['amount'], result.budget['currency'])} ({a['share']:.0%})"
                          for a in result.budget["allocations"])
        console.print(f"[dim]Hotel budget for the whole stay: {parts} of "
                      f"{money(result.budget['total'], result.budget['currency'])}. Totals are "
                      "re-checked prices incl. taxes; nothing is booked.[/dim]")


def show_offers(hotel, rates) -> None:
    stay = rates.stay
    table = Table(title=f"Prices at {hotel.name} · {stay.check_in} → {stay.check_out} · "
                        f"{stay.nights} night(s) · {stay.adults} adult(s) · {stay.rooms} room(s)")
    for col in ("#", "Room", "Board", "Refundable", "Total", "≈ per night"):
        table.add_column(col, overflow="fold")
    for i, o in enumerate(rates.offers, start=1):
        table.add_row(str(i), o.room_name, o.board or "—",
                      {True: "✓", False: "✗"}.get(o.refundable, "?"),
                      money(o.total, o.currency),
                      money(o.total / stay.nights, o.currency) if stay.nights else "—")
    console.print(table)
    if rates.sandbox:
        console.print("[yellow]Sandbox prices: test data, not bookable for real.[/yellow]")


def pick_and_prebook(result, show_first: bool = True):
    """Hotel -> live prices -> offer -> prebook. Returns a PrebookResult."""
    from agents.hotel_agent import HotelAgent
    from services.hotel_provider.nuitee_client import NuiteeAPIError

    if result.stay is None:
        raise SystemExit("Trip dates are missing, so prices can't be checked.")
    agent = HotelAgent()
    show = show_first
    while True:
        if show:
            show_hotels(result)
        show = True
        n = choose("Pick a hotel for live prices (number, or q to quit): ", len(result.hotels))
        hotel = result.hotels[n - 1]
        try:
            with console.status(f"Checking live prices for {hotel.name}…"):
                rates = agent.get_room_offers(hotel.hotel_id, result.stay)
        except (NuiteeAPIError, ValueError) as exc:
            console.print(f"[red]Couldn't get prices for {hotel.name}: {exc}[/red]")
            continue
        if not rates.offers:
            console.print("[yellow]No rooms available for these dates.[/yellow]")
            continue
        show_offers(hotel, rates)
        pick = choose("Prebook which room? (number, b = back to hotels, q = quit): ",
                      len(rates.offers), extra=("b",))
        if pick == "b":
            continue
        offer = rates.offers[pick - 1]
        try:
            with console.status(f"Holding {offer.room_name}…"):
                return agent.prebook(offer.offer_id, hotel.name)
        except (NuiteeAPIError, ValueError) as exc:
            console.print(f"[red]Prebook failed: {exc} Pick the hotel again for fresh "
                          "prices.[/red]")


def collect_guest():
    from agents.hotel_agent import GuestDetails

    console.print("\n[bold]Guest details[/bold] (used for every room)")
    values = {}
    for key, label in (("first", "First name: "), ("last", "Last name: "),
                       ("email", "Email: "), ("phone", "Phone: ")):
        while True:
            value = ask(label)
            if value and (key != "email" or "@" in value):
                values[key] = value
                break
            console.print("[red]Please enter a valid value.[/red]")
    return GuestDetails(values["first"], values["last"], values["email"], values["phone"])


def book(prebook):
    """Show the held room, take guest details, confirm, book. Returns BookingResult."""
    from agents.hotel_agent import HotelAgent
    from services.hotel_provider.nuitee_client import NuiteeAPIError

    console.print(Panel(
        f"[bold]{prebook.room_name}[/bold] at {prebook.hotel_name}\n"
        f"{prebook.check_in} → {prebook.check_out} · {prebook.board or 'board unknown'} · "
        f"{prebook.rooms} room(s)\nTotal: [green]{money(prebook.price, prebook.currency)}[/green]"
        f" · refundable: {({True: 'yes', False: 'no'}).get(prebook.refundable, 'unknown')}",
        title="Room held", border_style="cyan"))
    if prebook.price_changed:
        console.print("[yellow]The price changed since the search; the total above is new.[/yellow]")
    if prebook.terms_changed:
        console.print("[yellow]The cancellation policy or meal plan changed.[/yellow]")

    guest = collect_guest()
    if prebook.sandbox:
        console.print("[yellow]Sandbox key: the booking is simulated, nothing is charged.[/yellow]")
        confirm = ask("Book now? (y/n): ").lower() == "y"
    else:
        console.print("[bold red]This makes a real booking and charges the card stored on "
                      "your Nuitee account.[/bold red]")
        confirm = ask("Type 'yes' to book: ").lower() == "yes"
    if not confirm:
        raise Quit

    try:
        with console.status("Booking…"):
            return HotelAgent().book(prebook, guest)
    except (NuiteeAPIError, ValueError) as exc:
        raise SystemExit(f"Sorry, the booking didn't go through: {exc}") from None


def confirm_and_save(booking, pdf_dir: Path) -> None:
    """Retrieve the booking record, print the confirmation and save the PDF."""
    from agents.hotel_agent import get_booking_details
    from agents.hotel_agent.booking import parse_booking_details
    from services.booking_pdf import generate_booking_confirmation_pdf
    from services.hotel_provider.nuitee_client import NuiteeAPIError

    try:
        with console.status("Fetching your booking confirmation…"):
            d = get_booking_details(booking.booking_id)
    except (NuiteeAPIError, ValueError) as exc:
        console.print(f"[yellow]Couldn't retrieve the booking record ({exc}); "
                      "using the booking response.[/yellow]")
        d = parse_booking_details(booking.raw)

    if d.sandbox:
        console.print(Panel("TEST BOOKING: sandbox environment, no real reservation was made "
                            "and nothing was charged.", style="bold white on red"))
    if not d.is_confirmed:
        raise SystemExit(f"Booking {d.booking_id} is not confirmed (status: {d.status}). "
                         "Contact support with this booking ID.")

    na = "Not provided"
    rooms = "\n".join(f"  • {r.room_type or na} ({r.board or na}): {', '.join(r.guests) or na}"
                      for r in d.rooms) or f"  {na}"
    console.print(Panel(
        f"[bold]{d.hotel_name or na}[/bold]\n{d.hotel_address or ''}\n\n"
        f"Booking ID: [bold]{d.booking_id}[/bold] · Hotel confirmation: "
        f"{d.hotel_confirmation_code or na}\n"
        f"Check-in: {d.check_in or na} {('from ' + d.check_in_time) if d.check_in_time else ''}\n"
        f"Check-out: {d.check_out or na} {('by ' + d.check_out_time) if d.check_out_time else ''}\n"
        f"Guests: {d.guest_count if d.guest_count is not None else na} · "
        f"Rooms: {len(d.rooms) or na}\n{rooms}\n"
        f"Total: [green]{money(d.total, d.currency)}[/green] · Payment: {d.payment_status or na}\n"
        f"Cancellation: {'non-refundable' if d.refundable is False else 'refundable' if d.refundable else na}",
        title="✅ Booking confirmed", border_style="green"))

    pdf_dir.mkdir(parents=True, exist_ok=True)
    path = pdf_dir / f"booking_confirmation_{d.booking_id}.pdf"
    path.write_bytes(generate_booking_confirmation_pdf(d))
    console.print(f"PDF saved: [bold]{path.resolve()}[/bold]")


def run(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    console.print(Panel(f"[bold cyan]{APP_NAME}[/bold cyan] v{APP_VERSION}\n"
                        "[dim]Gemini/OpenRouter · LangGraph · Nuitee (LiteAPI)[/dim]",
                        border_style="cyan", padding=(1, 4)))
    initialize_client(bootstrap_credentials())

    try:
        thread = uuid.uuid4().hex          # one thread for every workflow in this run
        payload = collect_trip(thread)
        outcome = plan_trip(payload, thread)
        if outcome.flight is not None:
            show_flights(outcome.flight)
            if outcome.flight.status == "complete":
                book_flight(outcome.flight.result, Path(args.pdf_dir))
        hotel = outcome.hotel                               # None: accommodation not chosen
        if hotel is not None and hotel.status == "error":
            console.print(f"[red]Sorry, I couldn't find hotels: {hotel.error}[/red]")
        elif hotel is not None and hotel.result.hotels:
            show_hotels(hotel.result)
        if "itinerary" in outcome.requested_tasks:
            show_itinerary(outcome)
        if hotel is None:
            console.print("\n[bold cyan]Safe travels! ✈[/bold cyan]")
            return
        if hotel.status == "error" or not hotel.result.hotels:
            raise SystemExit("No hotels to book." if hotel.status == "error"
                             else "No hotels matched this search.")
        booking = book(pick_and_prebook(hotel.result, show_first=False))
        confirm_and_save(booking, Path(args.pdf_dir))
    except Quit:
        console.print("\n[dim]Session ended.[/dim]")
        return
    console.print("\n[bold cyan]Safe travels! ✈[/bold cyan]")


if __name__ == "__main__":
    run()
