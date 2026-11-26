"""LiteAPI (Nuitee Connect) REST client for flight operations.

Uses the LiteAPI REST API at https://api.liteapi.travel/v3.0/.
The LiteAPI MCP server (https://mcp.liteapi.travel/api/mcp) was used during
development for discovery and documentation; direct REST calls are used here
because the MCP SSE transport cannot handle the large flight-search response
payloads (>1 MB per batch from multiple providers).
"""
from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

import httpx

logger = logging.getLogger(__name__)

LITEAPI_BASE = "https://api.liteapi.travel/v3.0"


class LiteAPIError(Exception):
    pass


class LiteAPIAuthError(LiteAPIError):
    pass


class LiteAPIClient:
    """HTTP client for the LiteAPI / Nuitee Connect flight endpoints."""

    def __init__(self, api_key: str) -> None:
        if not api_key:
            raise LiteAPIAuthError("NUITEE_API_KEY is not set.")
        self._session = httpx.Client(
            base_url=LITEAPI_BASE,
            headers={
                "X-API-Key": api_key,
                "accept": "application/json",
                "content-type": "application/json",
            },
            timeout=30.0,
            follow_redirects=True,
        )

    def _get(self, path: str, params: dict | None = None) -> Any:
        resp = self._session.get(path, params=params)
        self._raise_for_status(resp)
        return resp.json()

    def _post(self, path: str, body: dict) -> Any:
        resp = self._session.post(path, json=body)
        self._raise_for_status(resp)
        return resp.json()

    @staticmethod
    def _raise_for_status(resp: httpx.Response) -> None:
        if resp.status_code == 401:
            raise LiteAPIAuthError("Invalid or missing NUITEE_API_KEY.")
        if resp.status_code >= 400:
            try:
                detail = resp.json()
            except Exception:
                detail = resp.text[:200]
            raise LiteAPIError(f"LiteAPI {resp.status_code}: {detail}")

    # ── Airport lookup ───────────────────────────────────────────────────

    def search_airports(self, query: str, limit: int = 5) -> list[dict]:
        """Find airports by name, city, or IATA code.

        Response shape: {"data": [{"airports": [...], "count": N}]}
        """
        resp = self._get("/data/flights/airports", params={"q": query})
        airports: list[dict] = []
        for group in (resp.get("data") or []):
            airports.extend(group.get("airports") or [])
        return airports[:limit]

    def resolve_iata(self, name: str) -> tuple[str, str]:
        """Return (iata_code, display_name) for a city/airport name or IATA code.

        Only an all-uppercase 3-letter input ("BOM") is taken as a code as-is. A city
        name that happens to have 3 letters ("Goa", "Ooty") is looked up, so it isn't
        mistaken for an unrelated airport (GOA is Genoa).
        """
        name = name.strip()
        if len(name) == 3 and name.isalpha() and name.isupper():
            return name, name
        airports = [a for a in self.search_airports(name, limit=10) if len(_code(a)) == 3]
        if airports:
            best = min(enumerate(airports), key=lambda ia: (_airport_rank(ia[1], name), ia[0]))[1]
            return _code(best), best.get("name") or best.get("city") or _code(best)
        raise ValueError(
            f"Could not resolve {name!r} to an IATA code. "
            "Try using a 3-letter airport code (e.g. BOM, LHR, JFK)."
        )

    # ── Flight search ────────────────────────────────────────────────────

    def search_flights(
        self,
        origin: str,
        destination: str,
        departure_date: str,
        num_passengers: int = 1,
        cabin_class: str = "economy",
        max_connections: int | None = None,
        currency: str | None = None,
        limit: int = 30,
        return_date: str | None = None,
    ) -> list[dict]:
        """Search and return normalized offer dicts.

        With ``return_date`` it is one round-trip search (two legs): every offer is a
        complete round trip with one price for both directions and all passengers,
        and books with a single offerId. ``currency`` is the trip's currency; when
        unknown it is left out and the API prices in its own default (each offer
        carries its currency).
        """
        legs = [{"origin": origin, "destination": destination, "date": departure_date}]
        if return_date:
            legs.append({"origin": destination, "destination": origin, "date": return_date})
        body: dict[str, Any] = {"legs": legs, "adults": max(num_passengers, 1)}
        if currency:
            body["currency"] = currency.upper()
        cabin_map = {
            "economy": "ECONOMY",
            "premium economy": "PREMIUM_ECONOMY",
            "business": "BUSINESS",
            "first": "FIRST",
        }
        # the clarification step says "premium_economy"
        cab = cabin_map.get((cabin_class or "").lower().replace("_", " "), "ECONOMY")
        if cab != "ECONOMY":
            body["cabinClass"] = cab
        if max_connections is not None and max_connections < 2:
            body["filters"] = {"maxStops": max_connections}

        resp = self._post("/flights/rates", body)
        raw_data = resp.get("data") or []
        offers = _extract_offers(raw_data)
        logger.info("LiteAPI search returned %d offers (limit %d).", len(offers), limit)
        return offers[:limit]

    # ── Verify ───────────────────────────────────────────────────────────

    def verify_offer(self, offer_id: str) -> dict:
        """Confirm offer is still live and get a binding price snapshot."""
        resp = self._post("/flights/verify", {"offerId": offer_id})
        data = resp.get("data") or resp
        if isinstance(data, list):
            return data[0] if data else {}
        return data if isinstance(data, dict) else {}

    # ── Prebook ──────────────────────────────────────────────────────────

    def prebook(
        self,
        offer_id: str,
        passengers: list[dict],
        contact: dict,
        use_payment_sdk: bool = False,
    ) -> dict:
        """Reserve the offer and create a Stripe payment intent (or not).

        Returns prebookId, transactionId, secretKey (Stripe) on success.
        """
        body: dict[str, Any] = {
            "offerId": offer_id,
            "passengers": passengers,
            "contact": contact,
            "usePaymentSdk": use_payment_sdk,
        }
        resp = self._post("/flights/prebooks", body)
        data = resp.get("data") or resp
        if isinstance(data, list):
            return data[0] if data else {}
        return data if isinstance(data, dict) else {}

    # ── Attach services ──────────────────────────────────────────────────

    def attach_services(self, prebook_id: str, selected_services: list[dict]) -> dict:
        """Attach seat/baggage selections; returns new transactionId + secretKey."""
        resp = self._post(
            f"/flights/prebooks/{prebook_id}/services",
            {"prebookId": prebook_id, "selectedServices": selected_services},
        )
        data = resp.get("data") or resp
        if isinstance(data, list):
            return data[0] if data else {}
        return data if isinstance(data, dict) else {}

    # ── Book ─────────────────────────────────────────────────────────────

    def book(
        self,
        prebook_id: str,
        transaction_id: str | None = None,
        payment_method: str = "ACC_CREDIT_CARD",
    ) -> dict:
        """Complete the booking.

        "ACC_CREDIT_CARD" charges the card stored on the account (simulated, no
        charge, with a sandbox key); "TRANSACTION_ID" with a Stripe transaction_id
        for the Stripe flow; "CREDIT" for an enabled credit line. The booking is
        usually PENDING_CONFIRMATION here; poll get_booking for CONFIRMED.
        """
        if payment_method == "TRANSACTION_ID" and transaction_id:
            payment: dict[str, Any] = {
                "method": "TRANSACTION_ID",
                "transactionId": transaction_id,
            }
        else:
            payment = {"method": payment_method}

        resp = self._post(
            "/flights/bookings",
            {"prebookId": prebook_id, "payment": payment},
        )
        data = resp.get("data") or resp
        if isinstance(data, list):
            return data[0] if data else {}
        return data if isinstance(data, dict) else {}

    # ── Get booking ──────────────────────────────────────────────────────

    def get_booking(self, booking_id: str) -> dict:
        """Retrieve a confirmed booking by its ID."""
        resp = self._get(f"/flights/bookings/{booking_id}")
        data = resp.get("data") or resp
        if isinstance(data, list):
            return data[0] if data else {}
        return data if isinstance(data, dict) else {}


# ── Response normalisation ──────────────────────────────────────────────────


def _code(airport: dict) -> str:
    return str(airport.get("iata") or airport.get("iataCode") or airport.get("code") or "").upper()


def _airport_rank(airport: dict, query: str) -> int:
    """Lower is better: the airport's own city named exactly ("Goa" -> GOI, not GOA,
    which is Genoa), then the query appearing in its name, then anything else.
    Airports with airline service come before city-wide groupings."""
    q = query.strip().lower()
    city = str(airport.get("city") or "").lower()
    words = str(airport.get("name") or "").lower().replace("-", " ").split()
    served = 0 if airport.get("hasAirlineService", True) else 1
    if city == q:
        return 0 + served
    if q in words:
        return 2 + served
    return 4 + served


def _extract_offers(raw_data: list[dict]) -> list[dict]:
    """Flatten the LiteAPI journeys/offers structure into a list of normalized dicts."""
    result: list[dict] = []
    for batch in raw_data:
        journeys = batch.get("journeys") or []
        for journey in journeys:
            segments = journey.get("segments") or []
            is_cheapest_journey = journey.get("isCheapest", False)
            for offer in journey.get("offers") or []:
                norm = normalize_offer(offer, segments, is_cheapest=is_cheapest_journey)
                if norm.get("option_id"):
                    result.append(norm)
    return result


def _leg(segments: list[dict]) -> dict:
    """One direction's facts from its segments (in flight order)."""
    first, last = segments[0], segments[-1]
    carrier = first.get("carrier") or {}
    code = carrier.get("marketingCode") or carrier.get("operatingCode") or ""
    total_min = sum(int((s.get("duration") or {}).get("minutes") or 0) for s in segments)
    h, m = divmod(total_min, 60)
    return {
        "airline": carrier.get("marketingName") or carrier.get("operatingName") or "",
        "airline_iata": code,
        "flight_number": f"{code}{(first.get('flight') or {}).get('marketingNumber') or ''}",
        "origin": first.get("originCode") or "",
        "destination": last.get("destinationCode") or "",
        "departure_time": first.get("departureTime") or "",
        "arrival_time": last.get("arrivalTime") or "",
        "duration": f"{h}h {m:02d}m" if total_min else "",
        "stops": len(segments) - 1,
        "departure_period": _period(first.get("departureTime") or ""),
    }


def normalize_offer(offer: dict, segments: list[dict], is_cheapest: bool = False) -> dict:
    """Convert a LiteAPI offer + its journey segments into a flat dict for ranking.

    Segments carry ``direction`` (OUTBOUND / INBOUND). The outbound leg fills the
    top-level fields; a round trip adds the inbound leg as ``return_*`` fields.
    ``price`` is pricing.display.total: the whole journey, all passengers.
    """
    if not segments:
        return {}
    outbound = [s for s in segments if (s.get("direction") or "OUTBOUND").upper() != "INBOUND"]
    inbound = [s for s in segments if (s.get("direction") or "").upper() == "INBOUND"]
    out = _leg(outbound or segments)

    pricing = (offer.get("pricing") or {}).get("display") or {}
    cabin = "economy"
    for sf in offer.get("segmentFares") or []:
        raw = (sf.get("cabinClass") or sf.get("cabin") or "").lower().replace("_", " ")
        if raw:
            cabin = raw
            break

    norm = {
        "option_id": offer.get("offerId") or "",
        **out,
        "price": float(pricing.get("total") or 0.0),
        "currency": pricing.get("currency") or None,    # never assumed
        "cabin_class": cabin,
        "fare_family": (offer.get("fare") or {}).get("family") or "",
        "expiration": offer.get("expiration") or "",
        "trip_type": "round_trip" if inbound else "one_way",
        "source": "liteapi",
        "is_cheapest": is_cheapest,
    }
    if inbound:
        back = _leg(inbound)
        norm.update({f"return_{k}": back[k] for k in (
            "airline", "flight_number", "departure_time", "arrival_time", "duration",
            "stops", "departure_period")})
    return norm


def _period(iso_dt: str) -> str:
    """'morning' | 'afternoon' | 'evening' | 'any' from an ISO datetime string."""
    try:
        hour = datetime.fromisoformat(iso_dt).hour
        if hour < 12:
            return "morning"
        if hour < 17:
            return "afternoon"
        return "evening"
    except (ValueError, AttributeError):
        return "any"
