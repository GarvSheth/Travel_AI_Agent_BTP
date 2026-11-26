"""Map the input pipeline's OrchestratorInput straight onto a HotelSearchRequest.

Pure field mapping, no API calls. The trip has no country field, so
country_code is left empty; resolve_location_node fills it in from the same
city geocoding call that provides the coordinates.
"""

from __future__ import annotations

from datetime import date, timedelta

from schemas.trip_schema import parse_star_categories

from .agent import HotelSearchRequest, StayDetails, rooms_for_adults


def _profile_preferences(profile: dict) -> str:
    """Lasting wishes learned from earlier chats; the trip's own details come first.

    Star categories are left out on purpose: they would read as stated for this trip.
    The usual category is confirmed with the user instead (``usual_stars``).
    """
    hotel = [v for v in profile.get("hotel") or [] if not parse_star_categories(v)]
    parts = [f"{label}: {', '.join(values)}"
             for values, label in ((hotel, "usually likes"), (profile.get("food"), "food"),
                                   (profile.get("accessibility"), "needs")) if values]
    return ("from the traveller's profile - " + ", ".join(parts)) if parts else ""


def _preferences(ex, profile: dict | None = None) -> str:
    parts: list[str] = []
    if ex.num_travelers:
        parts.append(f"{ex.num_travelers} traveler(s)")
    if ex.traveler_details:
        parts.append(", ".join(ex.traveler_details))
    if ex.budget:
        nights = ex.duration_max_days or ex.duration_min_days
        trip = f" for a {nights}-day trip" if nights else ""
        parts.append(f"total trip budget {ex.budget:,.0f} {ex.currency or ''}".rstrip() + trip)
    if ex.interests:
        parts.append("interests: " + ", ".join(ex.interests))
    learned = _profile_preferences(profile or {})
    if learned:
        parts.append(learned)
    return "; ".join(parts)


def _stay(ex) -> StayDetails | None:
    """check-in = departure, check-out = return (at least 1 night); rooms = [adults/2]."""
    try:
        check_in = date.fromisoformat(ex.departure_date)
        check_out = date.fromisoformat(ex.return_date)
    except (TypeError, ValueError):
        return None
    if check_out <= check_in:
        check_out = check_in + timedelta(days=1)
    adults = max(1, int(ex.num_travelers or 1))
    return StayDetails(check_in.isoformat(), check_out.isoformat(), adults=adults,
                       rooms=rooms_for_adults(adults), currency=(ex.currency or "INR").upper())


def hotel_request_from_trip(oi) -> HotelSearchRequest:
    """city <- destination, preferences <- traveller details, vibe <- trip_style,
    star_rating <- accommodation_type (hotel star category, if the user stated one),
    stay <- dates / travellers / currency (for pricing a selected hotel)."""

    ex = oi.trip_extraction
    city = (ex.destination or "").strip()
    if not city:
        raise ValueError("No destination was collected, so hotels cannot be searched.")

    return HotelSearchRequest(
        city=city,
        preferences=_preferences(ex, getattr(oi, "user_profile", None)),
        vibe=ex.trip_style or "",
        star_rating=parse_star_categories(ex.accommodation_type) or None,   # None -> graph asks
        usual_stars=parse_star_categories(
            (getattr(oi, "user_profile", None) or {}).get("hotel_stars")) or None,
        adults=max(1, int(ex.num_travelers or 1)),
        stay=_stay(ex),
        trip_budget=ex.budget,
        budget_currency=(ex.currency or "").upper() or None,
    )
