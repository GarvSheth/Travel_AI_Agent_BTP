"""LangGraph nodes for the hotel recommendation workflow.

    clarify_accommodation_location -> (collect_location_answer -> clarify ...)
    -> clarify_star_rating -> resolve_location -> search_hotels -> load_facilities -> rank_hotels
    -> verify_prices -> get_hotel_details -> prepare_output

Nodes return only the keys they change. ``warnings`` uses an additive reducer,
so each node returns just its new warnings. Failures that make the whole search
impossible set ``error`` and the router sends the graph to ``prepare_output``.
"""
from __future__ import annotations

import logging
import math
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any

from langgraph.types import interrupt

from config.settings import (
    HOTEL_LOCATION_MAX_KM_FROM_CITY,
    HOTEL_MAX_LOCATION_CLARIFICATIONS,
    HOTEL_OVER_BUDGET_FALLBACK,
    HOTEL_PREBOOK_WORKERS,
    HOTEL_PRICE_CHECK_LIMIT,
    HOTEL_SEARCH_LIMIT,
    HOTEL_STAR_OPTIONS,
    HOTEL_TOP_N,
)
from services import budget as budgeting
from schemas.trip_schema import parse_star_categories
from services.geocoding import GeocodingError, GeoLocation, geocode
from services.hotel_provider.nuitee_client import NuiteeAPIError, NuiteeAuthError, NuiteeClient

from .agent import HotelAgent, RecommendedHotel, stay_from_state
from .clarification import clean_stars, decide_accommodation_location, parse_star_answer
from .ranking import HotelRankingError, distance_km, haversine_km, rank_hotels
from .state import HotelState

logger = logging.getLogger(__name__)


def star_label(stars: list[float]) -> str:
    """[4.0, 5.0] -> "4★, 5★"; [] -> "No preference"."""
    return ", ".join(f"{s:g}★" for s in stars) if stars else "No preference"


_YES = re.compile(r"^\s*(y|yes|yeah|yep|yup|sure|ok|okay|continue|same|go ahead|haan|ha)\b",
                  re.IGNORECASE)


def confirm_answer(answer, usual: list[float]) -> list[float] | None:
    """Answer to "continue with your usual stars?": the stars to use, or None to ask.

    True / "yes" -> usual; a list or typed stars ("no, 5 star") -> those; else None.
    """
    if isinstance(answer, bool):
        return list(usual) if answer else None
    if isinstance(answer, list):
        return clean_stars(answer) or None
    text = str(answer or "")
    named = clean_stars(parse_star_categories(text))
    if named:
        return named
    return list(usual) if _YES.match(text) else None


def _valid(loc: GeoLocation | None) -> bool:
    """Real coordinates only: finite, in range and not the (0, 0) placeholder."""
    if loc is None:
        return False
    lat, lon = loc.latitude, loc.longitude
    return (
        isinstance(lat, (int, float)) and isinstance(lon, (int, float))
        and math.isfinite(lat) and math.isfinite(lon)
        and -90 <= lat <= 90 and -180 <= lon <= 180
        and not (lat == 0 and lon == 0)
    )


def _safe_geocode(query: str, country_code: str | None) -> GeoLocation | None:
    try:
        loc = geocode(query, country_code)
    except GeocodingError as exc:
        logger.warning("%s", exc)
        return None
    return loc if _valid(loc) else None


class HotelWorkflowNodes:
    """Node implementations bound to one Nuitee client and LLM (injectable for tests)."""

    def __init__(self, client: NuiteeClient | None = None, llm=None) -> None:
        self._client = client
        self._llm = llm             # None -> services.llm_client.get_client() when needed

    @property
    def client(self) -> NuiteeClient:
        if self._client is None:
            self._client = NuiteeClient()      # raises NuiteeAuthError without a key
        return self._client

    # ── 1. Clarification ────────────────────────────────────────────────

    def clarify_accommodation_location_node(self, state: HotelState) -> dict:
        """Decide whether the stay location is clear; if not, generate a question."""
        city = state["city"]
        given = (state.get("location") or "").strip()
        answers = state.get("clarification_history") or []

        # Location supplied up front and nothing asked yet: no LLM call needed.
        if given and not answers:
            logger.info("Accommodation location given up front: %r", given)
            return {"clarification_required": False, "clarification_question": None,
                    "accommodation_location": given, "location_kind": "specific"}

        try:
            decision = decide_accommodation_location(
                city=city, preferences=state.get("preferences", ""),
                vibe=state.get("vibe", ""), answers=answers, llm=self._llm,
            )
        except Exception as exc:  # LLM unavailable / bad output: don't block the search
            logger.warning("Location clarification failed: %s", exc)
            return {"clarification_required": False, "clarification_question": None,
                    "accommodation_location": None, "location_kind": "city_centre",
                    "warnings": [f"Couldn't work out a preferred area; searching around "
                                 f"central {city}."]}

        if decision.status == "unclear":
            if state.get("clarification_attempts", 0) >= HOTEL_MAX_LOCATION_CLARIFICATIONS:
                logger.info("Location still unclear after %d answers; using city.",
                            state.get("clarification_attempts", 0))
                return {"clarification_required": False, "clarification_question": None,
                        "accommodation_location": None, "location_kind": "city_centre",
                        "warnings": [f"Couldn't pin down a preferred area; searching "
                                     f"around central {city}."]}
            return {"clarification_required": True,
                    "clarification_question": decision.question}

        update = {"clarification_required": False, "clarification_question": None,
                  "accommodation_location": decision.location_query or None,
                  "location_kind": decision.status,
                  "star_question": decision.star_question or None}
        if decision.stars_mentioned and state.get("star_rating") is None:
            logger.info("Star category already stated: %s", decision.stars_mentioned)
            update["star_rating"] = decision.stars_mentioned
        return update

    def collect_location_answer_node(self, state: HotelState) -> dict:
        """Pause the graph until the user answers (resumed with Command(resume=answer)).

        Kept separate from the LLM node because LangGraph re-runs an interrupted
        node from the top on resume; here that only re-reads the question.
        """
        question = state["clarification_question"]
        answer = str(interrupt({"question": question, "kind": "text"}) or "").strip()
        logger.info("Accommodation location answer: %r", answer)
        history = list(state.get("clarification_history") or [])
        history.append({"question": question, "answer": answer or "(no answer)"})
        return {"user_location_answer": answer,
                "clarification_history": history,
                "clarification_attempts": state.get("clarification_attempts", 0) + 1}

    def confirm_usual_stars_node(self, state: HotelState) -> dict:
        """The profile has a usual star category and this trip named none: confirm it.

        Yes -> use it. No -> clarify_star_rating shows the usual options. A typed
        answer that names stars ("no, 5 star") uses those. No LLM involved.
        """
        usual = clean_stars(state.get("usual_stars") or [])
        if state.get("star_rating") is not None or not usual:
            return {}
        label = star_label(usual)
        answer = interrupt({"question": f"You usually stay in {label} hotels. Do you want to "
                                        f"continue with {label} this time?",
                            "kind": "star_confirm", "options": usual})
        stars = confirm_answer(answer, usual)
        logger.info("Usual stars %s confirmed? answer=%r -> %s", usual, answer, stars)
        if stars is None:
            return {"star_answer": "no"}
        return {"star_rating": stars, "star_answer": star_label(stars)}

    def clarify_star_rating_node(self, state: HotelState) -> dict:
        """Ask which star category the user wants, unless it is already known.

        The interrupt comes first, so on resume the node re-runs straight to
        the answer and the LLM parses it exactly once.
        """
        if state.get("star_rating") is not None:
            return {}
        city = state["city"]
        question = state.get("star_question") or (
            f"Which hotel star category would you like in {city}: 3-star, 4-star, "
            "5-star, or no preference?")
        answer = interrupt({"question": question, "kind": "star_rating",
                            "options": list(HOTEL_STAR_OPTIONS)})
        logger.info("Star category answer: %r", answer)

        if isinstance(answer, list):            # options picked in the UI: no LLM needed
            stars = clean_stars(answer)
            return {"star_rating": stars, "star_answer": star_label(stars)}

        text = str(answer or "").strip()        # typed answer: let the LLM read it
        try:
            stars = parse_star_answer(text, llm=self._llm)
        except Exception as exc:  # unparseable answer: search without a star filter
            logger.warning("Star answer not understood: %s", exc)
            return {"star_rating": [], "star_answer": text,
                    "warnings": ["Couldn't understand the star preference; showing all "
                                 "star categories."]}
        return {"star_rating": stars, "star_answer": text}

    # ── 2. Coordinates ──────────────────────────────────────────────────

    def resolve_location_node(self, state: HotelState) -> dict:
        """Geocode the chosen place; fall back to the city's own coordinates."""
        city, cc = state["city"], state.get("country_code") or ""

        city_loc = _safe_geocode(city, cc or None)
        if city_loc is None:
            logger.error("City-level geocoding failed for %s, %s.", city, cc or "?")
            return {"error": f"Could not find coordinates for {city}, so hotels "
                             "cannot be searched. Check the city name."}
        if not cc:                       # trip input has no country: take it from the geocoder
            cc = city_loc.country_code or ""
            if not cc:
                return {"error": f"Could not determine which country {city} is in."}
            logger.info("Country for %s resolved to %s.", city, cc)

        place = state.get("accommodation_location")
        warnings: list[str] = []
        if state.get("location_kind") == "specific" and place:
            query = place if city.lower() in place.lower() else f"{place}, {city}"
            loc = _safe_geocode(query, cc)
            if loc is not None:
                km = haversine_km(city_loc.latitude, city_loc.longitude,
                                  loc.latitude, loc.longitude)
                if km <= HOTEL_LOCATION_MAX_KM_FROM_CITY:
                    logger.info("Resolved %r -> (%.5f, %.5f)", query, loc.latitude, loc.longitude)
                    return {"latitude": loc.latitude, "longitude": loc.longitude,
                            "location_label": loc.display_name, "location_source": "landmark",
                            "country_code": cc}
                logger.warning("%r resolved %.0f km from %s; treating as ambiguous.",
                               query, km, city)
            warnings.append(f"Could not locate '{place}' in {city}; searching around "
                            f"central {city} instead.")

        source = "city_centre" if state.get("location_kind") == "city_centre" else "city_fallback"
        return {"latitude": city_loc.latitude, "longitude": city_loc.longitude,
                "location_label": city_loc.display_name, "location_source": source,
                "country_code": cc, "warnings": warnings}

    # ── 3. Search ───────────────────────────────────────────────────────

    def search_hotels_node(self, state: HotelState) -> dict:
        try:
            hotels = self.client.search_hotels(
                country_code=state["country_code"],
                city_name=state["city"],
                latitude=state["latitude"],
                longitude=state["longitude"],
                radius=state["radius"],
                star_rating=state.get("star_rating") or None,
                min_rating=state.get("min_rating"),
                limit=HOTEL_SEARCH_LIMIT,
            )
        except NuiteeAuthError:
            return {"error": "Hotel API key missing. Set NUITEE_API_KEY in .env."}
        except (NuiteeAPIError, ValueError) as exc:
            return {"error": f"Hotel search failed: {exc}"}
        return {"hotels": hotels, "candidates_found": len(hotels)}

    def load_facilities_node(self, state: HotelState) -> dict:
        try:
            return {"facilities": self.client.get_facilities()}
        except NuiteeAPIError as exc:
            logger.warning("Facility lookup failed: %s", exc)
            return {"facilities": None,
                    "warnings": ["Facility names unavailable; facilities treated as unknown."]}

    # ── 4. Rank ─────────────────────────────────────────────────────────

    def rank_hotels_node(self, state: HotelState) -> dict:
        try:
            ranked = rank_hotels(
                state["hotels"],
                preferences=state.get("preferences", ""),
                mandatory_requirements=state.get("mandatory_requirements") or [],
                vibe=state.get("vibe", ""),
                facilities=state.get("facilities"),
                reference=(state["latitude"], state["longitude"]),
                top_n=max(HOTEL_TOP_N, HOTEL_PRICE_CHECK_LIMIT),   # shortlist to price
                llm=self._llm,
                star_filter=state.get("star_rating") or None,
            )
        except HotelRankingError as exc:
            return {"error": f"Could not rank hotels: {exc}"}
        except RuntimeError as exc:  # LLM client not initialised / API key problems
            return {"error": str(exc)}
        return {"ranked_hotels": [asdict(r) for r in ranked]}

    # ── 5. Verify prices against the budget ─────────────────────────────

    def verify_prices_node(self, state: HotelState) -> dict:
        """Price the shortlist for real, then keep and order hotels by preference match
        and budget suitability.

        1. One /hotels/rates call for the shortlisted hotels (availability + offers).
        2. Prebook (reprice) each available hotel's cheapest offer; the prebook price
           plus taxes payable at the hotel is the authoritative whole-stay price.
        3. Compare it with the hotel budget for that hotel's star category
           (services/budget.py, soft boundary) and re-rank.
        Nothing is booked: a prebook only re-checks the price.
        """
        ranked = state.get("ranked_hotels") or []
        stay = stay_from_state(state)
        if not ranked or stay is None:
            return {"ranked_hotels": ranked[:HOTEL_TOP_N]}

        trip_budget = state.get("budget") or {}
        total, currency = trip_budget.get("total"), trip_budget.get("currency") or stay.currency
        stars_of = {str(h["id"]): h.get("stars") for h in state["hotels"]}
        shortlist = ranked[:HOTEL_PRICE_CHECK_LIMIT]
        agent = HotelAgent(self.client)

        try:
            rates = agent.get_rates([r["hotel_id"] for r in shortlist], stay)
        except (NuiteeAPIError, ValueError) as exc:
            logger.warning("Live rates failed: %s", exc)
            return {"ranked_hotels": ranked[:HOTEL_TOP_N],
                    "warnings": ["Couldn't check live prices right now, so these hotels are "
                                 "ranked by preference only and their prices aren't verified."]}

        available = [r for r in shortlist if rates[r["hotel_id"]].offers]
        no_rooms = [r["hotel_name"] for r in shortlist if not rates[r["hotel_id"]].offers]

        def reprice(r: dict) -> dict:
            name = r["hotel_name"]
            for offer in rates[r["hotel_id"]].offers[:2]:   # cheapest; next one if it's gone
                try:
                    pb = agent.prebook(offer.offer_id, name)
                except (NuiteeAPIError, ValueError) as exc:
                    logger.warning("Prebook (reprice) failed for %s: %s", name, exc)
                    continue
                notes = []
                if pb.price_changed:
                    notes.append(f"Price changed by {pb.price_difference_pct:+g}% since search.")
                if pb.taxes_excluded:
                    notes.append(f"Includes {budgeting.money(pb.taxes_excluded, pb.currency)} "
                                 "of taxes/fees payable at the hotel.")
                return {"price_total": pb.total_due, "price_currency": pb.currency,
                        "price_verified": True, "price_room": pb.room_name,
                        "price_note": " ".join(notes) or None}
            return {"price_total": None, "price_currency": None, "price_verified": False,
                    "price_room": None,
                    "price_note": "Rooms are listed for your dates, but the price couldn't "
                                  "be confirmed right now."}

        with ThreadPoolExecutor(max_workers=max(1, min(HOTEL_PREBOOK_WORKERS,
                                                       len(available)))) as pool:
            priced = dict(zip([r["hotel_id"] for r in available], pool.map(reprice, available)))

        kept, far_over = [], []
        for r in available:
            info = priced[r["hotel_id"]]
            allocation = budgeting.hotel_allocation(total, stars_of.get(r["hotel_id"]))
            fit = budgeting.assess(info["price_total"], info["price_currency"],
                                   allocation, currency)
            info["budget"] = fit.to_dict()
            (kept if fit.allowed(r["match_score"]) else far_over).append((r, fit))

        warnings = []
        if no_rooms:
            warnings.append(f"No rooms for your dates at {len(no_rooms)} shortlisted "
                            f"hotel(s): {', '.join(no_rooms)}.")
        dropped = list(far_over)
        if dropped:
            warnings.append(f"Left out {len(dropped)} hotel(s) whose verified price is too far "
                            "above your hotel budget: "
                            + ", ".join(f"{r['hotel_name']} ({budgeting.money(f.price, f.currency)})"
                                        for r, f in dropped) + ".")
        if not kept and dropped:
            dropped.sort(key=lambda pair: pair[1].price or float("inf"))
            kept = dropped[:HOTEL_OVER_BUDGET_FALLBACK]
            warnings.append("None of the hotels fits your hotel budget, so here are the "
                            "closest ones. Their prices are over budget, as shown on each.")

        if not kept and not dropped:
            warnings.append("None of the shortlisted hotels has rooms for your dates. Try "
                            "other dates or another star category.")
        kept.sort(key=lambda pair: budgeting.budget_rank_key(pair[0]["match_score"], pair[1]))
        final = []
        for rank, (r, _) in enumerate(kept[:HOTEL_TOP_N], start=1):
            final.append({**r, "rank": rank})
        print(f"[hotel_agent] verify_prices: {len(shortlist)} shortlisted, "
              f"{len(available)} available, "
              f"{sum(1 for p in priced.values() if p['price_verified'])} repriced, "
              f"{len(final)} kept", flush=True)
        return {"ranked_hotels": final, "hotel_prices": priced, "warnings": warnings}

    # ── 6. Describe ─────────────────────────────────────────────────────

    def get_hotel_details_node(self, state: HotelState) -> dict:
        """Build the top hotels and fetch their Ask-API descriptions concurrently."""
        by_id = {str(h["id"]): h for h in state["hotels"]}
        reference = (state["latitude"], state["longitude"])
        prices = state.get("hotel_prices") or {}
        hotels = [_build(r, by_id[r["hotel_id"]], reference, prices.get(r["hotel_id"]))
                  for r in state["ranked_hotels"]]
        agent = HotelAgent(self.client)    # asks HOTEL_DESCRIPTION_QUESTION via /data/hotel/ask

        def fetch(hotel: RecommendedHotel) -> None:
            try:
                hotel.description = agent.get_hotel_details(hotel.hotel_id)
            except (NuiteeAPIError, ValueError) as exc:
                logger.warning("Description failed for %s: %s", hotel.hotel_id, exc)
                hotel.description_error = "Description unavailable for this hotel."

        if hotels:
            with ThreadPoolExecutor(max_workers=len(hotels)) as pool:
                list(pool.map(fetch, hotels))
        return {"recommended_hotels": [asdict(h) for h in hotels]}

    # ── 7. Output ───────────────────────────────────────────────────────

    def prepare_output_node(self, state: HotelState) -> dict:
        out = {
            "recommended_hotels": state.get("recommended_hotels") or [],
            "candidates_found": state.get("candidates_found", 0),
        }
        if not state.get("error"):
            # The only terminal output of the workflows: printed once the hotels are ready.
            print(f"Hotels fetched: {out['candidates_found']}", flush=True)
        return out


def _build(ranked: dict, hotel: dict[str, Any], reference: tuple[float, float],
           price: dict | None = None) -> RecommendedHotel:
    return RecommendedHotel(
        **(price or {}),
        hotel_id=ranked["hotel_id"],
        name=ranked["hotel_name"],
        rank=ranked["rank"],
        match_score=ranked["match_score"],
        explanation=ranked["explanation"],
        stars=hotel.get("stars"),
        guest_rating=hotel.get("rating"),
        review_count=hotel.get("reviewCount"),
        address=hotel.get("address") or None,
        city=hotel.get("city") or None,
        image_url=hotel.get("main_photo") or hotel.get("thumbnail") or None,
        distance_km=distance_km(hotel, reference),
    )
