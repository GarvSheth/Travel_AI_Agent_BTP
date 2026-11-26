"""Flight booking: verify the offer -> prebook (passengers + contact) -> book -> confirm.

LiteAPI flow (docs.liteapi.travel "Build a flight booking experience"):

    POST /flights/verify      required before prebook; fresh price + what changed
    POST /flights/prebooks    passengers (one per traveller searched) + contact;
                              usePaymentSdk=false -> no Stripe intent
    POST /flights/bookings    payment.method FLIGHT_PAYMENT_METHOD (ACC_CREDIT_CARD:
                              the account's stored card; simulated with a sandbox key)
    GET  /flights/bookings/id the booking is usually PENDING_CONFIRMATION right after
                              booking; polled until CONFIRMED (or a final status)

Parsers read only fields present in the responses; nothing is invented. A booking is
"confirmed" only when the provider says CONFIRMED.
"""
from __future__ import annotations

import logging
import os
import re
import time
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any, Callable, Optional

from config.settings import (
    FLIGHT_CONFIRM_POLL_SECONDS,
    FLIGHT_CONFIRM_POLLS,
    FLIGHT_PAYMENT_METHOD,
)

logger = logging.getLogger(__name__)

FINAL_STATUSES = {"CONFIRMED", "CANCELLED", "CANCELLED_WITH_CHARGES"}
_GENDERS = {"M", "F", "X"}
_TITLES = {"MR", "MS", "MRS", "MISS"}


class FlightBookingError(RuntimeError):
    """A booking step failed; the message is safe to show the user."""


# ── What the user enters ─────────────────────────────────────────────────────

@dataclass
class FlightPassenger:
    first_name: str
    last_name: str
    birthday: str                      # YYYY-MM-DD
    gender: str                        # M | F | X
    nationality: str                   # ISO 3166-1 alpha-2, e.g. "IN"
    title: Optional[str] = None        # MR | MS | MRS | MISS
    passenger_type: int = 0            # 0 adult (12+), 1 child, 2 infant

    def problems(self, label: str = "Passenger") -> list[str]:
        out = []
        if not self.first_name.strip() or not self.last_name.strip():
            out.append(f"{label}: first and last name are required.")
        try:
            born = date.fromisoformat(self.birthday)
            if born >= date.today():
                out.append(f"{label}: date of birth must be in the past.")
        except (TypeError, ValueError):
            out.append(f"{label}: date of birth must be YYYY-MM-DD.")
        if self.gender not in _GENDERS:
            out.append(f"{label}: gender must be M, F or X.")
        if not re.fullmatch(r"[A-Za-z]{2}", self.nationality or ""):
            out.append(f"{label}: nationality must be a 2-letter country code (e.g. IN).")
        if self.title and self.title not in _TITLES:
            out.append(f"{label}: title must be one of {', '.join(sorted(_TITLES))}.")
        return out

    def to_api(self) -> dict[str, Any]:
        body = {"passengerType": self.passenger_type, "firstName": self.first_name.strip(),
                "lastName": self.last_name.strip(), "birthday": self.birthday,
                "gender": self.gender, "nationality": self.nationality.upper()}
        if self.title:
            body["title"] = self.title
        return body


@dataclass
class FlightContact:
    first_name: str
    last_name: str
    email: str
    phone_country_code: str            # digits only, e.g. "91"
    phone_number: str                  # without the country code

    def problems(self) -> list[str]:
        out = []
        if not self.first_name.strip() or not self.last_name.strip():
            out.append("Contact: first and last name are required.")
        if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", self.email.strip()):
            out.append("Contact: enter a valid email address.")
        if not re.fullmatch(r"\d{1,4}", self.phone_country_code.strip().lstrip("+")):
            out.append("Contact: country code must be 1-4 digits (e.g. 91).")
        if len(re.sub(r"\D", "", self.phone_number)) < 6:
            out.append("Contact: enter a valid phone number.")
        return out

    def to_api(self) -> dict[str, Any]:
        return {"firstName": self.first_name.strip(), "lastName": self.last_name.strip(),
                "email": self.email.strip(),
                "phoneCountryCode": self.phone_country_code.strip().lstrip("+"),
                "phoneNumber": re.sub(r"[^\d-]", "", self.phone_number)}


# ── What the provider returns ────────────────────────────────────────────────

@dataclass
class FlightVerifyResult:
    offer_id: str
    price: Optional[float]
    currency: Optional[str]
    expiration: str = ""
    price_changed: bool = False
    fare_changed: bool = False
    cabin_changed: bool = False
    refundable: Optional[bool] = None
    changeable: Optional[bool] = None
    terms: list[str] = field(default_factory=list)       # e.g. "Non-refundable ticket"
    baggage: list[str] = field(default_factory=list)     # included allowance

    @property
    def changed(self) -> bool:
        return self.price_changed or self.fare_changed or self.cabin_changed


@dataclass
class FlightPrebookResult:
    prebook_id: str
    offer_id: str
    price: Optional[float]
    currency: Optional[str]
    passengers: int
    payment_types: list[str] = field(default_factory=list)
    sandbox: bool = False


@dataclass
class FlightSegment:
    direction: str                     # OUTBOUND | INBOUND
    flight_number: str
    airline: str
    origin: str
    destination: str
    departure_time: str
    arrival_time: str


@dataclass
class FlightBookingDetails:
    booking_id: str
    booking_ref: str
    status: str                        # CREATED | PENDING_CONFIRMATION | CONFIRMED | ...
    payment_status: Optional[str]
    total: Optional[float]
    currency: Optional[str]
    airline_pnrs: list[str] = field(default_factory=list)      # "ND RNKFZM"
    confirmation_id: Optional[str] = None
    ticket_numbers: list[str] = field(default_factory=list)    # "ARJUN MEHTA: 999..."
    passengers: list[str] = field(default_factory=list)
    contact_name: Optional[str] = None
    contact_email: Optional[str] = None
    segments: list[FlightSegment] = field(default_factory=list)
    refundable: Optional[bool] = None
    changeable: Optional[bool] = None
    created_at: Optional[str] = None
    sandbox: bool = False

    @property
    def is_confirmed(self) -> bool:
        return self.status == "CONFIRMED"

    @property
    def route(self) -> str:
        out = [s for s in self.segments if s.direction != "INBOUND"]
        if not out:
            return ""
        return f"{out[0].origin} → {out[-1].destination}" + (
            " (round trip)" if any(s.direction == "INBOUND" for s in self.segments) else "")

    @property
    def start_date(self) -> Optional[str]:
        return self.segments[0].departure_time[:10] if self.segments else None

    @property
    def end_date(self) -> Optional[str]:
        return self.segments[-1].arrival_time[:10] if self.segments else None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FlightBookingDetails":
        d = dict(d)
        d["segments"] = [FlightSegment(**s) for s in d.get("segments") or []]
        return cls(**d)


# ── Parsers ──────────────────────────────────────────────────────────────────

def _price(pricing: dict) -> tuple[Optional[float], Optional[str]]:
    display = (pricing or {}).get("display") or pricing or {}
    total = display.get("total")
    return (float(total) if total is not None else None), (display.get("currency") or None)


def _terms(terms: dict) -> tuple[Optional[bool], Optional[bool], list[str]]:
    terms = terms or {}
    return (terms.get("refundable"), terms.get("changeable"),
            [str(t.get("message")) for t in terms.get("summary") or [] if t.get("message")])


def parse_verify(data: dict, offer_id: str) -> FlightVerifyResult:
    journey = data.get("journey") or {}
    changes = data.get("changes") or {}
    price, currency = _price(journey.get("pricing") or {})
    refundable, changeable, terms = _terms(journey.get("terms"))
    baggage = [str(b.get("description")) for b in (journey.get("baggage") or {}).get("included") or []
               if b.get("description")]
    return FlightVerifyResult(
        offer_id=data.get("offerId") or offer_id, price=price, currency=currency,
        expiration=journey.get("expiration") or "",
        price_changed=bool(changes.get("priceChanged")),
        fare_changed=bool(changes.get("fareChanged")),
        cabin_changed=bool(changes.get("cabinChanged")),
        refundable=refundable, changeable=changeable, terms=terms, baggage=baggage)


def parse_prebook(data: dict, offer_id: str, passengers: int, sandbox: bool) -> FlightPrebookResult:
    if not data.get("prebookId"):
        raise FlightBookingError("The airline didn't return a prebook reference.")
    return FlightPrebookResult(
        prebook_id=str(data["prebookId"]), offer_id=data.get("offerId") or offer_id,
        price=float(data["price"]) if data.get("price") is not None else None,
        currency=data.get("currency") or None, passengers=passengers,
        payment_types=list(data.get("paymentTypes") or []), sandbox=sandbox)


def _segment(s: dict) -> FlightSegment:
    carrier = s.get("carrier") or {}
    code = carrier.get("marketingCode") or carrier.get("operatingCode") or ""
    return FlightSegment(
        direction=(s.get("direction") or "OUTBOUND").upper(),
        flight_number=f"{code}{(s.get('flight') or {}).get('marketingNumber') or ''}",
        airline=carrier.get("marketingName") or carrier.get("operatingName") or "",
        origin=s.get("originCode") or "", destination=s.get("destinationCode") or "",
        departure_time=s.get("departureTime") or "", arrival_time=s.get("arrivalTime") or "")


def parse_booking(data: dict, sandbox: bool) -> FlightBookingDetails:
    b = data.get("booking") or data
    if not b.get("bookingId"):
        raise FlightBookingError("The airline didn't return a booking reference.")
    pricing = b.get("pricing") or {}
    total = pricing.get("totalAmount", (b.get("payment") or {}).get("amount"))
    tickets = (b.get("ticketData") or {}).get("tickets") or []
    contact = b.get("contact") or {}
    journey = b.get("journey") or {}
    refundable, changeable, _ = _terms(journey.get("terms"))
    pnrs = [f"{a.get('airlineCode') or ''} {a.get('airlinePnr') or ''}".strip()
            for a in b.get("airlineLocators") or [] if a.get("airlinePnr")]
    return FlightBookingDetails(
        booking_id=str(b["bookingId"]), booking_ref=b.get("bookingRef") or "",
        status=str(b.get("status") or "").upper(), payment_status=b.get("paymentStatus"),
        total=float(total) if total is not None else None,
        currency=pricing.get("currency") or (b.get("payment") or {}).get("currency"),
        airline_pnrs=pnrs,
        confirmation_id=(b.get("ticketData") or {}).get("confirmationId"),
        ticket_numbers=[f"{t.get('firstName', '')} {t.get('lastName', '')}: {t['ticketNumber']}"
                        .strip() for t in tickets if t.get("ticketNumber")],
        passengers=[" ".join(filter(None, (p.get("title"), p.get("firstName"), p.get("lastName"))))
                    for p in b.get("passengers") or []],
        contact_name=" ".join(filter(None, (contact.get("firstName"),
                                            contact.get("lastName")))) or None,
        contact_email=contact.get("email"),
        segments=[_segment(s) for s in journey.get("segments") or []],
        refundable=refundable, changeable=changeable,
        created_at=b.get("timestamp"), sandbox=sandbox)


# ── The booker ───────────────────────────────────────────────────────────────

class FlightBooker:
    """Runs the booking steps against LiteAPI (client and sleep injectable for tests)."""

    def __init__(self, client=None, *, payment_method: str = FLIGHT_PAYMENT_METHOD,
                 polls: int = FLIGHT_CONFIRM_POLLS, poll_seconds: float = FLIGHT_CONFIRM_POLL_SECONDS,
                 sleep: Callable[[float], None] = time.sleep, sandbox: Optional[bool] = None):
        self._client = client
        self.payment_method = payment_method
        self.polls, self.poll_seconds, self._sleep = polls, poll_seconds, sleep
        self.sandbox = (os.getenv("NUITEE_API_KEY", "").startswith("sand_")
                        if sandbox is None else sandbox)

    @property
    def client(self):
        if self._client is None:
            from services.flight_provider.liteapi_client import LiteAPIClient
            self._client = LiteAPIClient(api_key=os.getenv("NUITEE_API_KEY", ""))
        return self._client

    def _call(self, what: str, fn):
        from services.flight_provider.liteapi_client import LiteAPIError
        try:
            return fn()
        except LiteAPIError as exc:
            text = str(exc)
            if "404" in text:
                raise FlightBookingError(
                    "This fare is no longer available. Please pick another flight.") from exc
            raise FlightBookingError(f"Couldn't {what}: {text}") from exc

    def verify(self, offer_id: str) -> FlightVerifyResult:
        data = self._call("check this fare", lambda: self.client.verify_offer(offer_id))
        return parse_verify(data, offer_id)

    def prebook(self, offer_id: str, passengers: list[FlightPassenger],
                contact: FlightContact) -> FlightPrebookResult:
        problems = [p for i, pax in enumerate(passengers, start=1)
                    for p in pax.problems(f"Passenger {i}")] + contact.problems()
        if problems:
            raise FlightBookingError(" ".join(problems))
        data = self._call("hold this fare", lambda: self.client.prebook(
            offer_id, [p.to_api() for p in passengers], contact.to_api(),
            use_payment_sdk=False))
        return parse_prebook(data, offer_id, len(passengers), self.sandbox)

    def book(self, prebook: FlightPrebookResult) -> FlightBookingDetails:
        """Book, then poll until the provider reports a final status."""
        data = self._call("book this flight", lambda: self.client.book(
            prebook.prebook_id, payment_method=self.payment_method))
        details = parse_booking(data, self.sandbox)
        for _ in range(self.polls):
            if details.status in FINAL_STATUSES:
                break
            self._sleep(self.poll_seconds)
            try:
                details = parse_booking(self.client.get_booking(details.booking_id),
                                        self.sandbox)
            except Exception:                 # keep the last known state; try again
                logger.warning("Polling flight booking %s failed.", details.booking_id,
                               exc_info=True)
        return details
