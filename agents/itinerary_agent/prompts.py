"""LLM prompt and output schema for itinerary generation."""
from __future__ import annotations

# The traveller picks the hotel later in the chat, so the plan never names one.
HOTEL_PLACEHOLDER = "Your hotel"

_ACTIVITY = {
    "type": "object",
    "properties": {
        "name": {"type": "string"},
        "location": {"type": "string"},
        "description": {"type": "string"},
        "estimated_cost": {"type": "number"},
        "indoor": {"type": "boolean"},
        "weather_alternative": {"type": "string"},
    },
    "required": ["name", "location", "description"],
}

ITINERARY_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "overview": {"type": "string"},
        "days": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "day": {"type": "integer"},
                    "theme": {"type": "string"},
                    "weather_note": {"type": "string"},
                    "morning": {"type": "array", "items": _ACTIVITY},
                    "afternoon": {"type": "array", "items": _ACTIVITY},
                    "evening": {"type": "array", "items": _ACTIVITY},
                    "tips": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["day", "morning", "afternoon", "evening"],
            },
        },
        "general_tips": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["days"],
}

SYSTEM = """You are a travel planner. Write a practical day-wise itinerary for the trip
described in the user message (JSON). Return exactly {num_days} day(s), day 1 to {num_days}.

The input contains:
- trip: destination, dates, travellers, budget, currency, style, interests, traveller details,
  hotel star category and the traveller's original request.
- trip.traveller_profile (may be null): lasting habits learned from the traveller's earlier
  chats (food, interests, pace, accessibility, usual companions). Respect them: food habits
  for restaurant picks, accessibility for how much walking, pace for how full a day is.
  This trip's own details win when they differ; usual companions are not necessarily on
  this trip (trust travellers / traveller details for who is coming).
- forecast: daily weather from a weather API, keyed by date. A date that is missing has NO
  forecast. weather_available=false means no forecast at all.

Rules:
1. Only use real, well-known places that exist in or near {destination}. location must be the
   place's real name as written on maps (e.g. "Mehrangarh Fort"), so it can be looked up.
   If you are not sure a place exists, do not include it.
2. Never state opening hours, ticket prices as facts, travel times or distances.
   Order each day so that places close to each other are visited together.
3. estimated_cost: approximate cost per person in {currency_text}, a rough estimate; 0 for free
   places; omit it when you cannot estimate. trip.spending_budget (may be null) is what is
   left of the total budget for food, activities and local transport, for ALL travellers
   and the whole trip, after the hotel and flights are set aside. Keep the sum of
   estimated_cost x travellers within it; prefer free and low-cost options when it is tight.
   Without it, keep the whole plan within budget_total.
4. Weather: use ONLY the forecast given. weather_note summarises that day's forecast and how the
   plan adapts (e.g. rain likely -> indoor options first; heat -> outdoor sights early morning /
   evening). For a date with no forecast, set weather_note to "" and say nothing about weather.
   For outdoor activities on a day with a rain chance of 50% or more, give weather_alternative:
   a real indoor alternative nearby. Set indoor=true for indoor activities.
5. Day 1 is arrival day and the last day is departure day: keep them lighter.
   The traveller has NOT chosen a hotel yet. Never name, recommend or describe any hotel,
   resort, guesthouse or other accommodation. For check-in on day 1 use exactly
   name "Check in at your hotel" and location "{hotel}"; for check-out on the last day
   use name "Check out from your hotel" and location "{hotel}". Refer to it only as
   "your hotel" anywhere else (e.g. "rest at your hotel"). Restaurants are fine.
6. Each part of the day (morning / afternoon / evening) has 1-2 activities; include local food
   experiences when the traveller likes food. Respect traveller details (kids, elderly, couple).
7. description: 1-2 sentences on what to do there and why it suits this traveller.
8. tips: 0-3 short practical tips for that day. general_tips: 0-5 for the whole trip.
9. overview: 2-3 sentences describing the plan.
Return JSON only."""
