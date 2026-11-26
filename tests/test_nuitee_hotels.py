"""Standalone test: fetch hotel metadata from the Nuitee (LiteAPI) endpoint."""

import json
import os
import sys

import requests
from dotenv import load_dotenv

# ── Configurable params ───────────────────────────────────────────────────────
CITY_NAME = "Mumbai"
STAR_RATING = 3

# ── Fixed params ──────────────────────────────────────────────────────────────
COUNTRY_CODE = "IN"
RADIUS = 3000
MIN_RATING = 6

load_dotenv()

API_KEY = os.getenv("NUITEE_API_KEY")
if not API_KEY:
    sys.exit("Error: NUITEE_API_KEY is not set in .env")

url = "https://api.liteapi.travel/v3.0/data/hotels"
headers = {"X-API-Key": API_KEY}
params = {
    "countryCode": COUNTRY_CODE,
    "cityName": CITY_NAME,
    "radius": RADIUS,
    "starRating": STAR_RATING,
    "minRating": MIN_RATING,
}

try:
    response = requests.get(url, headers=headers, params=params, timeout=30)
    print(f"HTTP status: {response.status_code}")
    response.raise_for_status()
except requests.HTTPError as e:
    sys.exit(f"HTTP error {response.status_code}: {e}")
except requests.RequestException as e:
    sys.exit(f"Request failed: {e}")

data = response.json()
print(json.dumps(data, indent=2))

hotels = data.get("data", [])
print(f"\nPage count (this response): {len(hotels)}")

# Show any pagination/total metadata the API includes outside the data array
meta = {k: v for k, v in data.items() if k != "data"}
if meta:
    print(f"Response metadata: {json.dumps(meta, indent=2)}")
