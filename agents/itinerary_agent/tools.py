"""Tools used by the itinerary agent: weather forecast and place verification.

Weather: Open-Meteo daily forecast (https://open-meteo.com), free and keyless.
It forecasts about WEATHER_FORECAST_DAYS days ahead; dates outside that window
simply have no forecast. Values are passed through as the provider returns them;
nothing is estimated or filled in.

Places: reuses services.geocoding (OpenStreetMap Nominatim, rate-limited) to
check that an activity's location exists near the destination.
"""
from __future__ import annotations

import logging
from datetime import date, timedelta
from typing import Optional

import requests

from config.settings import WEATHER_API_URL, WEATHER_FORECAST_DAYS
from services.geocoding import GeocodingError, GeoLocation, geocode

from .agent import WeatherDay

logger = logging.getLogger(__name__)

_DAILY = ("weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max,"
          "precipitation_sum,wind_speed_10m_max,uv_index_max,sunrise,sunset")

# WMO weather interpretation codes (Open-Meteo documentation).
_WMO = {
    0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
    45: "Fog", 48: "Depositing rime fog",
    51: "Light drizzle", 53: "Moderate drizzle", 55: "Dense drizzle",
    56: "Light freezing drizzle", 57: "Dense freezing drizzle",
    61: "Slight rain", 63: "Moderate rain", 65: "Heavy rain",
    66: "Light freezing rain", 67: "Heavy freezing rain",
    71: "Slight snow", 73: "Moderate snow", 75: "Heavy snow", 77: "Snow grains",
    80: "Slight rain showers", 81: "Moderate rain showers", 82: "Violent rain showers",
    85: "Slight snow showers", 86: "Heavy snow showers",
    95: "Thunderstorm", 96: "Thunderstorm with slight hail", 99: "Thunderstorm with heavy hail",
}


class WeatherError(Exception):
    """The weather service could not be reached or returned unusable data."""


def forecast_window(today: Optional[date] = None) -> tuple[date, date]:
    today = today or date.today()
    return today, today + timedelta(days=WEATHER_FORECAST_DAYS - 1)


def get_weather_forecast(latitude: float, longitude: float, dates: list[str],
                         today: Optional[date] = None) -> list[WeatherDay]:
    """Daily forecast for the trip dates that fall inside the provider's window.

    Returns [] when none of the dates can be forecast yet (too far ahead or past).
    Raises WeatherError on network / provider errors.
    """
    wanted = sorted(d for d in dates if d)
    if not wanted:
        return []
    first, last = forecast_window(today)
    in_window = [d for d in wanted if first <= date.fromisoformat(d) <= last]
    if not in_window:
        logger.info("Trip dates %s..%s are outside the forecast window %s..%s.",
                    wanted[0], wanted[-1], first, last)
        return []

    params = {"latitude": latitude, "longitude": longitude, "daily": _DAILY,
              "timezone": "auto", "start_date": in_window[0], "end_date": in_window[-1]}
    try:
        resp = requests.get(WEATHER_API_URL, params=params, timeout=15)
        resp.raise_for_status()
        daily = resp.json()["daily"]
    except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
        raise WeatherError(f"Weather forecast unavailable: {exc}") from exc

    def col(name, i):
        values = daily.get(name) or []
        return values[i] if i < len(values) else None

    out: list[WeatherDay] = []
    for i, day in enumerate(daily.get("time") or []):
        if day not in in_window:
            continue
        code = col("weather_code", i)
        out.append(WeatherDay(
            date=day,
            condition=_WMO.get(code, f"Weather code {code}") if code is not None else "Unknown",
            weather_code=code,
            temp_max_c=col("temperature_2m_max", i),
            temp_min_c=col("temperature_2m_min", i),
            precipitation_probability=col("precipitation_probability_max", i),
            precipitation_mm=col("precipitation_sum", i),
            wind_max_kmh=col("wind_speed_10m_max", i),
            uv_index_max=col("uv_index_max", i),
            sunrise=col("sunrise", i),
            sunset=col("sunset", i),
        ))
    logger.info("Weather forecast for %d of %d trip day(s).", len(out), len(wanted))
    return out


def locate(query: str, country_code: Optional[str] = None) -> Optional[GeoLocation]:
    """Geocode a place via the shared (cached, rate-limited) geocoder; None if not found."""
    try:
        return geocode(query, country_code)
    except GeocodingError as exc:
        logger.warning("%s", exc)
        return None
