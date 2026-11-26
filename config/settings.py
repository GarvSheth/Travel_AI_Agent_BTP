LLM_PROVIDER = "openrouter"  # "openrouter" | "gemini"; override via LLM_PROVIDER env var
GEMINI_MODEL_ID = "gemini-3.5-flash-lite"  # override via GEMINI_MODEL env var
# Tried in order: Gemini Flash (paid), then free models when out of credits / rate-limited.
OPENROUTER_MODEL_ID = "google/gemini-2.5-flash,nvidia/nemotron-3.5-super-vl:free,openrouter/free"

MAX_TOKENS = 4096
OPENROUTER_REASONING_MAX_TOKENS = 1024  # thinking budget inside MAX_TOKENS
OPENROUTER_NETWORK_RETRIES = 2          # extra tries per model after a dropped connection

# LangGraph checkpoints (MongoDBSaver-managed collections in MONGODB_DATABASE)
CHECKPOINT_COLLECTION = "checkpoints"
CHECKPOINT_WRITES_COLLECTION = "checkpoint_writes"

APP_NAME = "AI Travel Agent"
APP_VERSION = "1.0.0"

MONGODB_URI = ""
MONGODB_DATABASE = "travel_agent"

# ── Hotel recommendation pipeline ─────────────────────────────────────────────
HOTEL_SEARCH_RADIUS_M = 5000      # around the user's preferred location
HOTEL_SEARCH_LIMIT = 1000         # candidates sent to the LLM for ranking
HOTEL_TOP_N = 5
HOTEL_STAR_OPTIONS = [3.0, 4.0, 5.0]   # choices offered for the star-category question
HOTEL_MIN_RATING = 6.0            # minimum guest rating (0-10) sent to the hotel search
HOTEL_DESCRIPTION_QUESTION = (
    "Provide a concise and useful description of this hotel, covering its "
    "atmosphere, location, notable facilities, accommodation experience, and "
    "distinguishing features that would help a traveller decide whether to stay "
    "here. Only provide information supported by the available hotel information."
)
HOTEL_RATES_MAX_OFFERS = 6        # room offers shown when a hotel is selected
HOTEL_GUEST_NATIONALITY = "IN"    # ISO-2, sent with live-rate searches
# Payment for /rates/book. ACC_CREDIT_CARD charges the card stored on the Nuitee account;
# with a sandbox key the booking is simulated and nothing is charged.
HOTEL_PAYMENT_METHOD = "ACC_CREDIT_CARD"
HOTEL_MAX_LOCATION_CLARIFICATIONS = 2   # questions before falling back to the city
HOTEL_LOCATION_MAX_KM_FROM_CITY = 50    # geocode hits farther than this are treated as wrong
HOTEL_PRICE_CHECK_LIMIT = 15      # shortlisted hotels whose price is verified via prebook
HOTEL_PREBOOK_WORKERS = 5         # prebook (repricing) calls run in parallel
HOTEL_OVER_BUDGET_FALLBACK = 3    # if none fits the budget, show this many cheapest (flagged)

# ── Trip budget (services/budget.py) ──────────────────────────────────────────
# Shares of the TOTAL trip budget, used as internal recommendation targets.
# Hotel: whole-stay accommodation budget by hotel star category.
HOTEL_BUDGET_SHARE = {3.0: 0.30, 4.0: 0.40, 5.0: 0.50}
HOTEL_BUDGET_SHARE_DEFAULT = 0.40   # star category not chosen yet / not 3-5
# Flights: all travellers, the whole journey (return included).
FLIGHT_BUDGET_SHARE = 0.30
# Soft boundary: up to SOFT over -> small penalty; up to MAX over -> only for a strong
# preference match, bigger penalty; beyond MAX -> excluded by default.
BUDGET_SOFT_OVER = 0.10
BUDGET_MAX_OVER = 0.20
BUDGET_SMALL_PENALTY = 8            # match-score points
BUDGET_STRONG_PENALTY = 20
BUDGET_UNVERIFIED_PENALTY = 15      # price couldn't be verified
BUDGET_STRONG_MATCH_SCORE = 80      # match score needed for the 10-20% band
GEOCODER_URL = "https://nominatim.openstreetmap.org/search"
GEOCODER_USER_AGENT = "TravelAIAgent-BTP/1.0"   # required by Nominatim usage policy
GEOCODER_MIN_INTERVAL_S = 1.0     # Nominatim: max ~1 request/second (shared by both agents)

# ── Flight agent ──────────────────────────────────────────────────────────────
FLIGHT_SEARCH_LIMIT = 30       # max offers fetched per search
FLIGHT_TOP_N = 5               # max flight recommendations shown to user
FLIGHT_OVER_BUDGET_FALLBACK = 3   # if none fits the flight budget, show this many cheapest (flagged)
FLIGHT_MAX_CLARIFICATION_ATTEMPTS = 2   # max times the agent asks about preferences
# Flight booking: the card stored on the Nuitee account (simulated, no charge, with a
# sand_ key; a prod_ key makes a real, charged booking). The booking is usually
# PENDING_CONFIRMATION at first and is polled until CONFIRMED.
FLIGHT_PAYMENT_METHOD = "ACC_CREDIT_CARD"
FLIGHT_CONFIRM_POLLS = 6
FLIGHT_CONFIRM_POLL_SECONDS = 2.0

# ── Itinerary agent ───────────────────────────────────────────────────────────
WEATHER_API_URL = "https://api.open-meteo.com/v1/forecast"   # free, no API key
WEATHER_FORECAST_DAYS = 16        # Open-Meteo forecasts reach ~16 days ahead
ITINERARY_MAX_DAYS = 14           # longer trips are planned for the first 14 days
ITINERARY_MAX_LOCATION_CHECKS = 8 # activity places verified via the geocoder (1 req/s)
ITINERARY_MAX_KM_FROM_CITY = 60   # a verified place must lie this close to the destination

