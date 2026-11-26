"""LangGraph nodes for the flight recommendation workflow.

    clarify_flight_preferences → (collect_preference_answer → clarify ...)
    → search_flights → rank_flights → prepare_output

Nodes return only the keys they change. ``warnings`` uses an additive reducer,
so each node returns just its new warnings. Failures that make the whole search
impossible set ``error`` and the router sends the graph to ``prepare_output``.
"""
from __future__ import annotations

import logging
import os
from dataclasses import asdict
from typing import Any, Optional

from langgraph.types import interrupt

from config.settings import (
    FLIGHT_MAX_CLARIFICATION_ATTEMPTS,
    FLIGHT_OVER_BUDGET_FALLBACK,
    FLIGHT_SEARCH_LIMIT,
    FLIGHT_TOP_N,
)
from services import budget as budgeting
from services.flight_provider.liteapi_client import (
    LiteAPIAuthError,
    LiteAPIClient,
    LiteAPIError,
)

from .agent import RecommendedFlight
from .clarification import decide_flight_preferences
from .ranking import FlightRankingError, RankedFlight, rank_flights
from .state import FlightState

logger = logging.getLogger(__name__)


def _stops_over(offer: dict, max_stops: int) -> bool:
    """More stops than ``max_stops`` in either direction."""
    return ((offer.get("stops") or 0) > max_stops
            or (offer.get("return_stops") or 0) > max_stops)


def _stops_label(n: Optional[int]) -> str:
    return {0: "direct", 1: "1-stop"}.get(n, f"{n}-stop")


def _price_key(pair) -> float:
    return pair[1].price if pair[1].price is not None else float("inf")


def _value_key(pair) -> tuple:
    """Within budget first (best match), then the smallest overshoot."""
    r, fit = pair
    if fit.status == budgeting.WITHIN:
        return (0, *budgeting.budget_rank_key(r["match_score"], fit))
    return (1, fit.over_by if fit.status != budgeting.UNKNOWN else float("inf"),
            -r["match_score"])


def _numbered(pairs) -> list[dict]:
    return [{**r, "rank": i} for i, (r, _) in enumerate(pairs, start=1)]


class FlightWorkflowNodes:
    """Node implementations bound to one LiteAPIClient and LLM (injectable for tests)."""

    def __init__(self, client: LiteAPIClient | None = None, llm=None) -> None:
        self._client = client
        self._llm = llm

    @property
    def client(self) -> LiteAPIClient:
        if self._client is None:
            self._client = LiteAPIClient(api_key=os.getenv("NUITEE_API_KEY", ""))
        return self._client

    # ── 1. Clarification ─────────────────────────────────────────────────

    def clarify_flight_preferences_node(self, state: FlightState) -> dict:
        """Decide whether flight preferences are clear; generate a question if not."""
        # Already have preferences from a prior clarification round or input
        if state.get("cabin_class") is not None and state.get("max_stops") is not None:
            return {"clarification_required": False, "clarification_question": None}

        origin = state.get("origin") or ""
        destination = state.get("destination") or ""
        answers = state.get("clarification_history") or []

        try:
            decision = decide_flight_preferences(
                origin=origin,
                destination=destination,
                preferences=state.get("preferences", ""),
                answers=answers,
                llm=self._llm,
            )
        except Exception as exc:
            logger.warning("Flight preference clarification failed: %s", exc)
            return {
                "clarification_required": False,
                "clarification_question": None,
                "cabin_class": "economy",
                "max_stops": 2,
                "preferred_departure_period": "any",
                "warnings": ["Couldn't determine preferences; searching economy, any stops."],
            }

        if decision.status == "unclear":
            if state.get("clarification_attempts", 0) >= FLIGHT_MAX_CLARIFICATION_ATTEMPTS:
                logger.info(
                    "Preferences still unclear after %d answers; using defaults.",
                    state.get("clarification_attempts", 0),
                )
                return {
                    "clarification_required": False,
                    "clarification_question": None,
                    "cabin_class": "economy",
                    "max_stops": 2,
                    "preferred_departure_period": "any",
                    "warnings": ["Couldn't determine preferences; searching economy, any stops."],
                }
            return {
                "clarification_required": True,
                "clarification_question": decision.question,
            }

        return {
            "clarification_required": False,
            "clarification_question": None,
            "cabin_class": decision.cabin_class,
            "max_stops": decision.max_stops,
            "preferred_departure_period": decision.preferred_departure_period,
        }

    def collect_preference_answer_node(self, state: FlightState) -> dict:
        """Pause the graph until the user answers (resumed via Command(resume=answer)).

        Kept separate from the LLM node because LangGraph re-runs an interrupted
        node from the top on resume; here that only re-reads the question.
        """
        question = state["clarification_question"]
        answer = str(interrupt({"question": question}) or "").strip()
        logger.info("Flight preference answer: %r", answer)

        history = list(state.get("clarification_history") or [])
        history.append({"question": question, "answer": answer or "(no answer)"})
        return {
            "preference_answer": answer,
            "clarification_history": history,
            "clarification_attempts": state.get("clarification_attempts", 0) + 1,
        }

    # ── 2. Search ─────────────────────────────────────────────────────────

    def search_flights_node(self, state: FlightState) -> dict:
        """Resolve city names to IATA codes, then call LiteAPI to search for flight offers."""
        origin_raw = (state.get("origin") or "").strip()
        destination_raw = (state.get("destination") or "").strip()
        departure_date = state.get("departure_date") or ""

        if not origin_raw or not destination_raw or not departure_date:
            return {"error": "Origin, destination, and departure date are required to search flights."}

        warnings: list[str] = []

        try:
            origin_code, origin_label = self.client.resolve_iata(origin_raw)
        except (ValueError, LiteAPIError) as exc:      # LiteAPIAuthError included
            return {"error": str(exc)}

        try:
            dest_code, dest_label = self.client.resolve_iata(destination_raw)
        except (ValueError, LiteAPIError) as exc:      # LiteAPIAuthError included
            return {"error": str(exc)}

        if origin_code != origin_raw.upper():
            warnings.append(f"'{origin_raw}' resolved to {origin_code} ({origin_label})")
        if dest_code != destination_raw.upper():
            warnings.append(f"'{destination_raw}' resolved to {dest_code} ({dest_label})")

        cabin = state.get("cabin_class") or "economy"
        max_stops = state.get("max_stops")
        max_conn = max_stops if max_stops is not None and max_stops < 2 else None

        try:
            offers = self.client.search_flights(
                origin=origin_code,
                destination=dest_code,
                departure_date=departure_date,
                return_date=state.get("return_date"),    # round trip: one offer, both ways
                num_passengers=state.get("num_passengers") or 1,
                cabin_class=cabin,
                max_connections=max_conn,
                currency=state.get("currency"),
                limit=FLIGHT_SEARCH_LIMIT,
            )
        except LiteAPIAuthError:
            return {"error": "LiteAPI key missing or invalid. Set NUITEE_API_KEY in .env."}
        except LiteAPIError as exc:
            return {"error": f"Flight search failed: {exc}"}
        logger.info("LiteAPI search returned %d normalized offers.", len(offers))

        result: dict = {}
        extra = self._search_with_one_more_stop(state, offers, dict(
            origin=origin_code, destination=dest_code, departure_date=departure_date,
            return_date=state.get("return_date"),
            num_passengers=state.get("num_passengers") or 1, cabin_class=cabin,
            currency=state.get("currency"), limit=FLIGHT_SEARCH_LIMIT))
        if extra:
            offers = offers + extra
            result["stops_relaxed"] = True
        result.update(raw_offers=offers, candidates_found=len(offers))
        if warnings:
            result["warnings"] = warnings
        return result

    def _search_with_one_more_stop(self, state: FlightState, offers: list[dict],
                                   search: dict) -> list[dict]:
        """The traveller limited the stops (direct / 1 stop) and has a flight budget,
        but no offer within that limit fits the budget: search again allowing one more
        stop. Returns only the offers with more stops than asked for, tagged
        ``extra_stops``; [] when not needed or on failure (the first results stand)."""
        max_stops, budget = state.get("max_stops"), state.get("budget")
        if budget is None or max_stops not in (0, 1):
            return []
        if any(budgeting.assess(o.get("price"), o.get("currency"), budget,
                                state.get("currency")).status == budgeting.WITHIN
               for o in offers):
            return []
        relaxed = max_stops + 1
        try:
            more = self.client.search_flights(
                **search, max_connections=relaxed if relaxed < 2 else None)
        except LiteAPIError as exc:
            logger.warning("Search with %d stop(s) failed: %s", relaxed, exc)
            return []
        seen = {o.get("option_id") for o in offers}
        extra = [{**o, "extra_stops": True} for o in more
                 if o.get("option_id") not in seen and _stops_over(o, max_stops)]
        logger.info("No offer within %d stop(s) fits the budget; added %d offer(s) with "
                    "one more stop.", max_stops, len(extra))
        return extra

    # ── 3. Rank ──────────────────────────────────────────────────────────

    def rank_flights_node(self, state: FlightState) -> dict:
        """Use the LLM to filter and rank the offers against the whole flight budget
        (each offer's price covers the whole journey and all passengers)."""
        max_stops = state.get("max_stops")
        relaxed = bool(state.get("stops_relaxed"))
        try:
            ranked = rank_flights(
                state.get("raw_offers") or [],
                preferences=state.get("preferences", ""),
                cabin_class=state.get("cabin_class"),
                # offers with one more stop were added on purpose (none within the
                # traveller's stop limit fits the budget): don't let the LLM drop them
                max_stops=max_stops + 1 if relaxed else max_stops,
                preferred_max_stops=max_stops if relaxed else None,
                preferred_period=state.get("preferred_departure_period"),
                budget=state.get("budget"),
                budget_currency=state.get("currency"),
                # extra candidates so the budget cut below still leaves enough options
                top_n=FLIGHT_TOP_N * 2,
                llm=self._llm,
            )
        except FlightRankingError as exc:
            return {"error": f"Could not rank flights: {exc}"}
        except RuntimeError as exc:
            return {"error": str(exc)}
        ranked_flights, warnings = self._apply_budget(
            [asdict(r) for r in ranked], state.get("raw_offers") or [],
            state.get("budget"), state.get("currency"), max_stops=max_stops)
        result: dict = {"ranked_flights": ranked_flights}
        if warnings:
            result["warnings"] = warnings
        return result

    @staticmethod
    def _budget_cut(pairs: list[tuple[dict, Any]], fallback: int
                    ) -> tuple[list[tuple[dict, Any]], list[tuple[dict, Any]], bool]:
        """(kept, far_over, fell_back): flights too far over the budget are dropped, but
        if none is left the ``fallback`` cheapest are kept (cheapest first)."""
        kept = [p for p in pairs if p[1].allowed(p[0]["match_score"])]
        far_over = [p for p in pairs if not p[1].allowed(p[0]["match_score"])]
        if not kept and far_over:
            return sorted(far_over, key=_price_key)[:fallback], far_over, True
        kept.sort(key=lambda p: budgeting.budget_rank_key(p[0]["match_score"], p[1]))
        return kept, far_over, False

    @classmethod
    def _apply_budget(cls, ranked: list[dict], offers: list[dict], budget, currency,
                      max_stops: Optional[int] = None) -> tuple[list[dict], list[str]]:
        """Soft budget boundary (services/budget.py), like the hotel agent: drop flights
        too far over the flight budget, but if none fits, keep the cheapest few and say
        they overshoot the budget. Each kept flight carries its ``budget_fit``.

        When offers with one more stop than asked for were added (``extra_stops``: no
        flight within the stop limit fits the budget), both kinds are shown: the best
        extra-stop options first (one is ``suggested`` when it is cheaper), then the
        requested ones with how much they overshoot the budget."""
        if budget is None:
            return ranked[:FLIGHT_TOP_N], []
        by_id = {o.get("option_id"): o for o in offers}
        asked, extra = [], []
        for r in ranked:
            o = by_id.get(r["flight_id"]) or {}
            fit = budgeting.assess(o.get("price"), o.get("currency"), budget, currency)
            r = {**r, "budget_fit": fit.to_dict(), "extra_stops": bool(o.get("extra_stops"))}
            (extra if r["extra_stops"] else asked).append((r, fit))
        target = budgeting.money(budget, currency)

        if not extra:
            kept, far_over, fell_back = cls._budget_cut(asked, FLIGHT_OVER_BUDGET_FALLBACK)
            warnings = []
            if fell_back:
                cheapest = kept[0][1]
                warnings.append(
                    f"None of the flights fits your flight budget of {target}, so here are "
                    f"the {len(kept)} cheapest option(s). They overshoot your budget (the "
                    f"cheapest by {budgeting.money(cheapest.over_by, cheapest.currency)}, "
                    f"{cheapest.over_pct:.0%}).")
            elif far_over:
                warnings.append(f"Left out {len(far_over)} flight(s) priced too far above "
                                f"your flight budget of {target}.")
            return _numbered(kept[:FLIGHT_TOP_N]), warnings

        # requested stops overshoot the budget: show both, the better value first
        asked_kept, _, _ = cls._budget_cut(asked, FLIGHT_OVER_BUDGET_FALLBACK)
        extra_kept, _, _ = cls._budget_cut(extra, FLIGHT_OVER_BUDGET_FALLBACK)
        asked_part = sorted(asked_kept, key=_price_key)[:2]
        extra_part = extra_kept[:FLIGHT_TOP_N - len(asked_part)]
        final = sorted(extra_part + asked_part, key=_value_key)

        asked_label = _stops_label(max_stops)
        extra_label = _stops_label((max_stops or 0) + 1)
        cheapest_asked = min((f for _, f in asked), key=lambda f: f.price
                             if f.price is not None else float("inf"), default=None)
        if cheapest_asked is not None and cheapest_asked.price is not None:
            lead = (f"No {asked_label} flight fits your flight budget of {target}: the "
                    f"cheapest {asked_label} option is {budgeting.money(cheapest_asked.price, cheapest_asked.currency)}, "
                    f"{budgeting.money(cheapest_asked.over_by, cheapest_asked.currency)} "
                    f"({cheapest_asked.over_pct:.0%}) over budget.")
        else:
            lead = f"No {asked_label} flight was found within your flight budget of {target}."
        warnings = [f"{lead} So {extra_label} flights are included too."]

        best_r, best_fit = final[0] if final else (None, None)
        if best_r is not None and best_r["extra_stops"] and (
                cheapest_asked is None or cheapest_asked.price is None
                or (best_fit.price or float("inf")) < cheapest_asked.price):
            best_r["suggested"] = True
            price = budgeting.money(best_fit.price, best_fit.currency)
            if best_fit.status == budgeting.WITHIN:
                tip = "fits your budget"
            else:
                tip = (f"still {budgeting.money(best_fit.over_by, best_fit.currency)} "
                       f"({best_fit.over_pct:.0%}) over your budget")
            saving = ""
            if cheapest_asked is not None and cheapest_asked.price is not None:
                saving = (f", {budgeting.money(cheapest_asked.price - best_fit.price, best_fit.currency)} "
                          f"cheaper than the cheapest {asked_label} flight")
            warnings.append(f"Suggested: {best_r['airline']} {best_r['flight_number']} "
                            f"({extra_label}) at {price}, {tip}{saving}.")
        return _numbered(final), warnings

    # ── 4. Output ─────────────────────────────────────────────────────────

    _OFFER_FIELDS = ("origin", "destination", "departure_time", "arrival_time", "duration",
                     "currency", "departure_period", "cabin_class", "fare_family",
                     "expiration", "trip_type", "return_airline", "return_flight_number",
                     "return_departure_time", "return_arrival_time", "return_duration",
                     "return_stops")

    def prepare_output_node(self, state: FlightState) -> dict:
        """Merge ranked data with the original offer data into RecommendedFlight dicts."""
        by_id = {o["option_id"]: o for o in (state.get("raw_offers") or [])}
        recommended: list[dict] = []
        for r in state.get("ranked_flights") or []:
            offer = by_id.get(r["flight_id"]) or {}
            facts = {k: offer.get(k) for k in self._OFFER_FIELDS if offer.get(k) is not None}
            recommended.append(asdict(RecommendedFlight(
                flight_id=r["flight_id"],
                airline=r["airline"],
                flight_number=r["flight_number"],
                origin=facts.pop("origin", ""),
                destination=facts.pop("destination", ""),
                departure_time=facts.pop("departure_time", ""),
                arrival_time=facts.pop("arrival_time", ""),
                duration=facts.pop("duration", ""),
                price=offer.get("price") or 0.0,
                currency=facts.pop("currency", None),
                stops=offer.get("stops") or 0,
                departure_period=facts.pop("departure_period", "any"),
                cabin_class=facts.pop("cabin_class", ""),
                rank=r["rank"],
                match_score=r["match_score"],
                explanation=r["explanation"],
                source=offer.get("source") or "liteapi",
                budget_fit=r.get("budget_fit"),
                extra_stops=bool(r.get("extra_stops")),
                suggested=bool(r.get("suggested")),
                **facts,
            )))
        if not state.get("error"):
            print(f"Flights fetched: {state.get('candidates_found', 0)}", flush=True)
        return {"recommended_flights": recommended,
                "candidates_found": state.get("candidates_found", 0)}
