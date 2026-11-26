"""Trip budget: allocations, soft budget boundaries and the shared budget state.

All arithmetic is plain Python; the LLM never calculates money. The shares come
from config/settings.py:

    hotel  (whole stay)       3★ 30% · 4★ 40% · 5★ 50% of the total trip budget
    flights (all travellers,  30% of the total trip budget
             whole journey)

They are internal targets for ranking, not separate budgets. A price is judged
against its target with a soft boundary:

    price <= target            "within"          no penalty
    up to 10% over             "slightly_over"   small ranking penalty
    10-20% over                "over"            kept only for a strong preference match,
                                                  bigger penalty
    more than 20% over         "far_over"        excluded by default
    no verified price /        "unknown"         never called "within budget"
    other currency

Only verified prices (prebook / repricing) are compared. Prices in a different
currency from the budget are not converted; they are reported as not compared.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional

from config import settings

WITHIN, SLIGHTLY_OVER, OVER, FAR_OVER, UNKNOWN = (
    "within", "slightly_over", "over", "far_over", "unknown")


def money(amount: Optional[float], currency: Optional[str]) -> str:
    if amount is None:
        return "—"
    return f"{amount:,.0f} {currency or ''}".strip()


# ── Allocations ──────────────────────────────────────────────────────────────

def hotel_share(stars: Optional[float]) -> float:
    """Share for a hotel's star category: 3★ 30%, 4★ 40%, 5★ 50% (configurable).

    Half stars use the category below (4.5★ -> 4★); below 3★ uses 3★; unknown stars
    use HOTEL_BUDGET_SHARE_DEFAULT.
    """
    shares = settings.HOTEL_BUDGET_SHARE
    if not isinstance(stars, (int, float)) or stars <= 0:
        return settings.HOTEL_BUDGET_SHARE_DEFAULT
    eligible = [k for k in shares if k <= stars]
    return shares[max(eligible)] if eligible else shares[min(shares)]


def hotel_allocation(total: Optional[float], stars: Optional[float]) -> Optional[float]:
    """Whole-stay hotel budget for a star category (None without a trip budget)."""
    if not total or total <= 0:
        return None
    return round(total * hotel_share(stars), 2)


def planning_stars(stars: Optional[list[float]]) -> Optional[float]:
    """The star category used for planning when several are allowed: the highest
    (the most the hotel could take). None = not chosen / no preference."""
    valid = [s for s in stars or [] if isinstance(s, (int, float))]
    return max(valid) if valid else None


def flight_allocation(total: Optional[float]) -> Optional[float]:
    """All travellers, the whole journey (return included)."""
    if not total or total <= 0:
        return None
    return round(total * settings.FLIGHT_BUDGET_SHARE, 2)


# ── Soft boundary ────────────────────────────────────────────────────────────

@dataclass
class BudgetFit:
    status: str                      # within | slightly_over | over | far_over | unknown
    price: Optional[float]
    allocation: Optional[float]
    currency: Optional[str]
    over_by: float = 0.0             # amount above the allocation (0 if within)
    over_pct: float = 0.0            # 0.05 = 5% over
    reason: str = ""                 # why "unknown"

    @property
    def penalty(self) -> int:
        return {WITHIN: 0, SLIGHTLY_OVER: settings.BUDGET_SMALL_PENALTY,
                OVER: settings.BUDGET_STRONG_PENALTY, FAR_OVER: settings.BUDGET_STRONG_PENALTY,
                UNKNOWN: settings.BUDGET_UNVERIFIED_PENALTY}[self.status]

    def allowed(self, match_score: Optional[float]) -> bool:
        """Kept in the recommendations? 10-20% over needs a strong preference match."""
        if self.status == OVER:
            return (match_score or 0) >= settings.BUDGET_STRONG_MATCH_SCORE
        return self.status != FAR_OVER

    def note(self, what: str = "budget") -> str:
        """Honest one-liner; an over-budget price is never called within budget."""
        target = money(self.allocation, self.currency)
        if self.status == UNKNOWN:
            return self.reason or f"Not compared with your {what}."
        if self.status == WITHIN:
            spare = (self.allocation or 0) - (self.price or 0)
            return (f"Within your {what} of {target}"
                    + (f" ({money(spare, self.currency)} to spare)." if spare >= 1 else "."))
        return (f"{money(self.over_by, self.currency)} ({self.over_pct:.0%}) over your "
                f"{what} of {target}.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def assess(price: Optional[float], price_currency: Optional[str],
           allocation: Optional[float], budget_currency: Optional[str]) -> BudgetFit:
    """Compare a verified price with its allocation (same currency only)."""
    cur = (budget_currency or "").upper() or None
    if allocation is None:
        return BudgetFit(UNKNOWN, price, None, cur, reason="No trip budget to compare with.")
    if price is None:
        return BudgetFit(UNKNOWN, None, allocation, cur,
                         reason="Price couldn't be verified, so it wasn't compared with "
                                "your budget.")
    if (price_currency or "").upper() != cur:
        return BudgetFit(UNKNOWN, price, allocation, cur,
                         reason=f"Price is in {price_currency or 'an unknown currency'}, your "
                                f"budget in {cur}; not compared.")
    over_by = round(max(0.0, price - allocation), 2)
    over_pct = over_by / allocation if allocation else 0.0
    if over_by <= 0:
        status = WITHIN
    elif over_pct <= settings.BUDGET_SOFT_OVER + 1e-9:
        status = SLIGHTLY_OVER
    elif over_pct <= settings.BUDGET_MAX_OVER + 1e-9:
        status = OVER
    else:
        status = FAR_OVER
    return BudgetFit(status, price, allocation, cur, over_by, round(over_pct, 4))


def fit_from_dict(d: Optional[dict]) -> Optional[BudgetFit]:
    return BudgetFit(**d) if d else None


def budget_rank_key(match_score: float, fit: BudgetFit) -> tuple:
    """Sort key, best first: preference match minus the budget penalty, then the
    cheaper verified price, then verified before unverified."""
    return (-(match_score - fit.penalty), fit.price if fit.price is not None else float("inf"))


# ── Shared trip budget state ─────────────────────────────────────────────────

def plan_budget(total: Optional[float], currency: Optional[str], *,
                tasks: list[str], hotel_stars: Optional[float] = None,
                hotel_cost: Optional[float] = None, hotel_cost_currency: Optional[str] = None,
                flight_cost: Optional[float] = None, flight_cost_currency: Optional[str] = None,
                estimated_other: Optional[float] = None) -> Optional[dict]:
    """The shared budget state (plain dict, checkpointed by the orchestrator).

    Hotel and flight allocations are only reserved for the tasks the user asked for.
    Once a verified cost is known it replaces its allocation in the remaining budget.
    Costs in another currency are not counted (no conversion) and are flagged.
    """
    if not total or total <= 0:
        return None
    cur = (currency or "").upper() or None
    notes: list[str] = []

    def actual(cost, cost_cur, label):
        if cost is None:
            return None
        if (cost_cur or "").upper() != cur:
            notes.append(f"The {label} price is in {cost_cur}, not {cur}, so it isn't "
                         "counted here.")
            return None
        return float(cost)

    hotel_alloc = hotel_allocation(total, hotel_stars) if "accommodation" in tasks else None
    flight_alloc = flight_allocation(total) if "flights" in tasks else None
    hotel_actual = actual(hotel_cost, hotel_cost_currency, "hotel")
    flight_actual = actual(flight_cost, flight_cost_currency, "flight")

    reserved_hotel = hotel_actual if hotel_actual is not None else (hotel_alloc or 0.0)
    reserved_flight = flight_actual if flight_actual is not None else (flight_alloc or 0.0)
    remaining = round(total - reserved_hotel - reserved_flight, 2)
    verified = (hotel_actual or 0.0) + (flight_actual or 0.0)
    over_total = verified > total
    if over_total:
        notes.append(f"Verified hotel and flight costs ({money(verified, cur)}) are more than "
                     f"your total budget of {money(total, cur)}. Consider a cheaper option.")
    elif remaining < 0:
        notes.append(f"Hotel and flights would leave {money(remaining, cur)} for food, "
                     "activities and local transport. Consider a cheaper option.")
    if estimated_other is not None and remaining >= 0 and estimated_other > remaining:
        notes.append(f"The itinerary's estimated spending ({money(estimated_other, cur)}) is more "
                     f"than what's left ({money(remaining, cur)}).")

    return {
        "total": float(total), "currency": cur, "tasks": list(tasks),
        "hotel_stars": hotel_stars,
        "hotel_share": hotel_share(hotel_stars) if hotel_alloc is not None else None,
        "hotel_allocation": hotel_alloc, "hotel_cost": hotel_actual,
        "flight_share": settings.FLIGHT_BUDGET_SHARE if flight_alloc is not None else None,
        "flight_allocation": flight_alloc, "flight_cost": flight_actual,
        "remaining": remaining,            # for food, activities and local transport
        "estimated_other": estimated_other,
        "over_total": over_total,
        "notes": notes,
    }


def replan(budget: Optional[dict], **changes) -> Optional[dict]:
    """Recalculate the budget state with some inputs changed (e.g. a verified hotel cost)."""
    if not budget:
        return None
    args = {"tasks": budget["tasks"], "hotel_stars": budget.get("hotel_stars"),
            "hotel_cost": budget.get("hotel_cost"), "hotel_cost_currency": budget["currency"],
            "flight_cost": budget.get("flight_cost"), "flight_cost_currency": budget["currency"],
            "estimated_other": budget.get("estimated_other")}
    args.update(changes)
    return plan_budget(budget["total"], budget["currency"], **args)
