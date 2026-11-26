"""Budget-aware recommendations: allocations, soft boundaries, verified (prebook) prices
and the shared trip budget state. No network: Nuitee and the LLMs are faked."""
import pytest

from agents.hotel_agent import StayDetails
from config import settings
from services import budget as b
from tests.test_hotel_pipeline import (  # noqa: F401  (fixtures)
    FakeRankingLLM,
    client,
    geo,
    make_hotel,
    recommend,
    request,
)
from tests.test_hotel_pipeline import MUMBAI


# ── allocations ──────────────────────────────────────────────────────────────

def test_hotel_and_flight_allocations_from_the_total_budget():
    assert [b.hotel_allocation(30000, s) for s in (3, 4, 5)] == [9000, 12000, 15000]
    assert b.flight_allocation(30000) == 9000
    assert b.hotel_allocation(30000, 4.5) == 12000          # half star -> category below
    assert b.hotel_allocation(30000, 2) == 9000             # below 3★ -> 3★ share
    assert b.hotel_allocation(30000, None) == 30000 * settings.HOTEL_BUDGET_SHARE_DEFAULT
    assert b.hotel_allocation(None, 3) is None and b.flight_allocation(0) is None
    assert b.planning_stars([3.0, 5.0]) == 5.0 and b.planning_stars([]) is None


def test_allocations_are_configurable(monkeypatch):
    monkeypatch.setattr(settings, "HOTEL_BUDGET_SHARE", {3.0: 0.25, 4.0: 0.35, 5.0: 0.45})
    monkeypatch.setattr(settings, "FLIGHT_BUDGET_SHARE", 0.2)
    assert b.hotel_allocation(30000, 3) == 7500 and b.flight_allocation(30000) == 6000


# ── soft boundary (the spec's ₹9,000 3-star example) ─────────────────────────

@pytest.mark.parametrize("price,status,kept_weak,kept_strong", [
    (8500, "within", True, True),
    (9000, "within", True, True),
    (9500, "slightly_over", True, True),
    (10500, "over", False, True),          # only for a strong preference match
    (10800, "over", False, True),          # exactly 20% over
    (11000, "far_over", False, False),     # excluded by default
])
def test_soft_boundary(price, status, kept_weak, kept_strong):
    fit = b.assess(price, "INR", 9000, "INR")
    assert fit.status == status
    assert fit.allowed(60) is kept_weak and fit.allowed(85) is kept_strong
    assert fit.penalty == {"within": 0, "slightly_over": settings.BUDGET_SMALL_PENALTY}.get(
        status, settings.BUDGET_STRONG_PENALTY)


def test_over_budget_is_never_called_within_budget():
    assert b.assess(8500, "INR", 9000, "INR").note() == \
        "Within your budget of 9,000 INR (500 INR to spare)."
    over = b.assess(9500, "INR", 9000, "INR").note("hotel budget")
    assert over == "500 INR (6%) over your hotel budget of 9,000 INR." and "Within" not in over


def test_other_currency_or_missing_price_is_not_compared():
    usd = b.assess(100, "USD", 9000, "INR")
    assert usd.status == "unknown" and "not compared" in usd.note() and usd.allowed(0)
    missing = b.assess(None, None, 9000, "INR")
    assert missing.status == "unknown" and missing.penalty == settings.BUDGET_UNVERIFIED_PENALTY
    assert "couldn't be verified" in missing.note()


# ── shared budget state ──────────────────────────────────────────────────────

def test_budget_state_example_and_recalculation():
    plan = b.plan_budget(30000, "inr", tasks=["flights", "accommodation", "itinerary"],
                         hotel_stars=3.0)
    assert (plan["hotel_allocation"], plan["flight_allocation"], plan["remaining"]) == \
        (9000, 9000, 12000)
    assert plan["currency"] == "INR" and plan["notes"] == []

    plan = b.replan(plan, hotel_cost=9600, hotel_cost_currency="INR")
    assert plan["hotel_cost"] == 9600 and plan["remaining"] == 11400   # verified replaces allocation

    plan = b.replan(plan, flight_cost=25000, flight_cost_currency="INR")
    assert plan["over_total"] and "more than your total budget" in plan["notes"][0]


def test_only_requested_tasks_reserve_money_and_costs_in_other_currencies_are_flagged():
    plan = b.plan_budget(30000, "INR", tasks=["itinerary"])
    assert plan["hotel_allocation"] is None and plan["remaining"] == 30000
    plan = b.plan_budget(30000, "INR", tasks=["accommodation"], hotel_stars=4.0,
                         hotel_cost=100, hotel_cost_currency="USD")
    assert plan["hotel_cost"] is None and plan["remaining"] == 18000
    assert "isn't counted" in plan["notes"][0]
    assert b.plan_budget(None, "INR", tasks=["accommodation"]) is None


def test_itinerary_estimate_over_what_is_left_is_flagged():
    plan = b.plan_budget(30000, "INR", tasks=["accommodation", "itinerary"], hotel_stars=3.0,
                         estimated_other=25000)
    assert "estimated spending" in plan["notes"][0]


# ── hotel agent: verified prices decide budget fit ───────────────────────────

STAY = StayDetails("2026-11-14", "2026-11-16", adults=2, rooms=1, currency="INR")


def budget_request(**kw):
    base = dict(star_rating=[3.0], stay=STAY, trip_budget=30000, budget_currency="INR",
                mandatory_requirements=[], adults=2)
    base.update(kw)
    return request(**base)


def three_star(n):
    return [make_hotel(i, stars=3) for i in range(1, n + 1)]


def test_hotels_are_repriced_filtered_and_reranked_by_budget(client, geo):
    # 3★ hotel budget = 9,000 INR. FakeRankingLLM scores hotel i as 90 - i.
    c, session = client(hotels=three_star(6), prices={
        "lp0001": 8500, "lp0002": 9500, "lp0003": 10500, "lp0004": 11000,
        "lp0005": None, "lp0006": 9000}, excluded_taxes={"lp0006": 600})
    geo({"Mumbai": MUMBAI})

    result = recommend(c, FakeRankingLLM(), budget_request())

    assert len(session.calls_to("/hotels/rates")) == 1          # one call for the shortlist
    assert len(session.calls_to("/rates/prebook")) == 5         # every available hotel repriced
    names = [h.name for h in result.hotels]
    # 89-0, 88-8, (84 with 9,600 incl. tax)-8, 87-20 ; hotel 4 >20% over, hotel 5 no rooms
    assert names == ["Hotel 1", "Hotel 2", "Hotel 6", "Hotel 3"]
    by_name = {h.name: h for h in result.hotels}
    assert by_name["Hotel 6"].price_total == 9600 and by_name["Hotel 6"].price_verified
    assert "600 INR of taxes/fees payable at the hotel" in by_name["Hotel 6"].price_note
    assert [by_name[n].budget["status"] for n in names] == \
        ["within", "slightly_over", "slightly_over", "over"]
    warnings = " ".join(result.warnings)
    assert "No rooms for your dates" in warnings and "Hotel 5" in warnings
    assert "Hotel 4 (11,000 INR)" in warnings
    assert result.budget["allocations"] == [{"stars": 3.0, "share": 0.3, "amount": 9000}]


def test_ten_to_twenty_percent_over_needs_a_strong_match(client, geo):
    c, _ = client(hotels=three_star(2), prices={"lp0001": 8000, "lp0002": 10500})
    geo({"Mumbai": MUMBAI})
    weak = FakeRankingLLM(rankings=[
        {"hotel_id": "lp0001", "hotel_name": "Hotel 1", "rank": 1, "match_score": 70,
         "explanation": "ok"},
        {"hotel_id": "lp0002", "hotel_name": "Hotel 2", "rank": 2, "match_score": 75,
         "explanation": "ok"}])
    result = recommend(c, weak, budget_request())
    assert [h.name for h in result.hotels] == ["Hotel 1"]


def test_per_hotel_star_category_sets_its_allocation(client, geo):
    # 3★ and 5★ allowed: a 5★ hotel is judged against 15,000, a 3★ against 9,000
    hotels = [make_hotel(1, stars=5), make_hotel(2, stars=3)]
    c, _ = client(hotels=hotels, prices={"lp0001": 14000, "lp0002": 9500})
    geo({"Mumbai": MUMBAI})
    result = recommend(c, FakeRankingLLM(), budget_request(star_rating=[3.0, 5.0]))
    fits = {h.name: (h.budget["allocation"], h.budget["status"]) for h in result.hotels}
    assert fits == {"Hotel 1": (15000, "within"), "Hotel 2": (9000, "slightly_over")}


def test_reprice_failure_keeps_hotels_but_never_claims_budget_fit(client, geo):
    c, _ = client(hotels=three_star(2), prebook_status=500)
    geo({"Mumbai": MUMBAI})
    result = recommend(c, FakeRankingLLM(), budget_request())
    assert [h.name for h in result.hotels] == ["Hotel 1", "Hotel 2"]
    for h in result.hotels:
        assert h.price_total is None and not h.price_verified
        assert h.budget["status"] == "unknown" and "couldn't be confirmed" in h.price_note


def test_rates_failure_falls_back_to_preference_ranking(client, geo):
    c, session = client(hotels=three_star(3), rates_status=500)
    geo({"Mumbai": MUMBAI})
    result = recommend(c, FakeRankingLLM(), budget_request())
    assert [h.name for h in result.hotels] == ["Hotel 1", "Hotel 2", "Hotel 3"]
    assert all(h.budget is None for h in result.hotels)
    assert session.calls_to("/rates/prebook") == []
    assert any("aren't verified" in w for w in result.warnings)


def test_when_nothing_fits_the_closest_are_shown_clearly_flagged(client, geo):
    c, _ = client(hotels=three_star(5), prices={f"lp000{i}": 20000 + i * 1000 for i in range(1, 6)})
    geo({"Mumbai": MUMBAI})
    result = recommend(c, FakeRankingLLM(), budget_request())
    assert [h.price_total for h in result.hotels] == [21000, 22000, 23000]   # cheapest 3
    assert all(h.budget["status"] == "far_over" for h in result.hotels)
    assert any("None of the hotels fits your hotel budget" in w for w in result.warnings)


def test_no_budget_still_verifies_prices(client, geo):
    c, _ = client(hotels=three_star(2), prices={"lp0001": 7000, "lp0002": 6000})
    geo({"Mumbai": MUMBAI})
    result = recommend(c, FakeRankingLLM(), budget_request(trip_budget=None))
    assert [h.price_total for h in result.hotels] == [7000, 6000]       # preference order kept
    assert all(h.budget["status"] == "unknown" for h in result.hotels)
    assert result.budget is None


def test_prebook_parses_taxes_payable_at_the_hotel():
    from agents.hotel_agent.booking import parse_prebook
    pre = parse_prebook({"data": {
        "prebookId": "pb", "currency": "INR", "price": 9000, "priceDifferencePercent": 2.5,
        "roomTypes": [{"rates": [{"occupancyNumber": 1, "retailRate": {"taxesAndFees": [
            {"included": True, "amount": 900, "currency": "INR"},
            {"included": False, "amount": 400, "currency": "INR"},
            {"included": False, "amount": 5, "currency": "USD"}]}}]}]}}, "Hotel")
    assert pre.taxes_excluded == 400 and pre.total_due == 9400
    assert pre.price_changed and pre.price_difference_pct == 2.5


# ── what the user sees ───────────────────────────────────────────────────────

def _render_hotels():
    import streamlit as st  # noqa: F401
    from agents.hotel_agent import HotelRecommendationResult, RecommendedHotel
    from services import budget as b
    from ui.hotel_view import render_hotel_results
    from ui.trip_view import render_budget

    def hotel(i, price, alloc):
        return RecommendedHotel(f"h{i}", f"Hotel {i}", i, 90, "Nice", 3.0, 8.0, 100, "Addr",
                                "Jaipur", None, 1.0, "About", price_total=price,
                                price_currency="INR", price_verified=True, price_room="Deluxe",
                                budget=b.assess(price, "INR", alloc, "INR").to_dict())
    result = HotelRecommendationResult(
        [hotel(1, 8500, 9000), hotel(2, 9500, 9000)], 20, None,
        budget={"total": 30000, "currency": "INR",
                "allocations": [{"stars": 3.0, "share": 0.3, "amount": 9000}]})
    render_hotel_results(result, "sel")
    render_budget(b.plan_budget(30000, "INR", tasks=["accommodation", "flights"],
                                hotel_stars=3.0, hotel_cost=9500, hotel_cost_currency="INR"))


def test_hotel_cards_show_verified_totals_and_honest_budget_notes():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_function(_render_hotels).run()
    assert not at.exception
    text = " ".join([m.value for m in at.markdown] + [c.value for c in at.caption]
                    + [s.value for s in at.success] + [w.value for w in at.warning])
    assert "Verified total for your stay:** 8,500 INR incl. taxes" in text
    assert "Within your hotel budget of 9,000 INR (500 INR to spare)." in text
    assert "500 INR (6%) over your hotel budget of 9,000 INR." in text
    assert "9,000 INR (30% for 3★) of your 30,000 INR trip budget" in text
    assert [m.value for m in at.metric if m.label.startswith("Left for")] == ["11,500 INR"]
