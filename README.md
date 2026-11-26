# AI Travel Agent

A conversational hotel-trip planner built with Python, LangGraph, Pydantic, Streamlit and MongoDB.
It chats with the traveller to collect the trip details, then finds, ranks and books a hotel
through Nuitee (LiteAPI), and produces a booking-confirmation PDF.

## Flow

1. **Input pipeline** (`workflows/input_pipeline/`, LangGraph): an LLM extracts trip details
   (destination, origin, dates, travellers, budget, preferences) from each message; a
   deterministic validator decides what is still missing and asks for it.
2. **Hotel agent** (`agents/hotel_agent/`, LangGraph): asks where in the city and which star
   category, geocodes the area (OpenStreetMap Nominatim), searches Nuitee, ranks the candidates
   with the LLM and adds hotel descriptions.
3. **Flight agent** (`agents/flight_agent/`, LangGraph): asks about cabin, stops and departure
   time if they aren't clear, resolves the cities to airports, and searches LiteAPI
   (`services/flight_provider/`, same `NUITEE_API_KEY`). A trip with a return date is one
   round-trip search: each option covers both directions for all travellers at one price.
   The LLM ranks the options. The agent recommends only.
   **Flight booking** (`agents/flight_agent/booking.py`, Flights page / CLI) is a user action:
   verify the fare → passenger details → hold (prebook) → book → wait for CONFIRMED →
   confirmation PDF. The held fare is recorded in the shared budget.
4. **Itinerary agent** (`agents/itinerary_agent/`): a day-by-day plan with weather.
5. **Booking**: live room prices → prebook → guest details → book → confirmation PDF
   (`services/booking_pdf.py`, ReportLab).

The trip orchestrator (`workflows/trip_orchestrator/`) runs the chosen agents in parallel.
If the hotel and flight agents both have a question, they're asked one at a time, hotel first.

## Persistence

MongoDB stores users, conversations and messages, plus the LangGraph checkpoints
(`checkpoints` / `checkpoint_writes`, managed by `MongoDBSaver`; see `services/checkpointing.py`
and `models/checkpoint.py`). One conversation has one `thread_id` shared by every workflow; each
workflow keeps its own history in its own `checkpoint_ns` (`workflow:input`, `workflow:hotel`).
A conversation can be reopened after a refresh or restart and continued where it stopped.

## Shared trip state

The trip orchestrator owns one central `TripState` (`workflows/trip_orchestrator/state.py`),
checkpointed in `workflow:orchestrator`. It holds:

- the validated trip (`payload`)
- the shared budget (`initial_budget`, `budget`)
- each agent's result (`hotel`, `itinerary`, `flights`)
- execution info (`selected_hotel`, `completed_tasks`, `status`)

Each agent still keeps its own private state (`HotelState`, `ItineraryState`) in a nested
namespace. Raw search results and other intermediate data never enter `TripState`.

Agents read the shared state through a view (`hotel_view`, `itinerary_view`, `flight_view`).
Each writes back only the fields it owns (`OWNERS`, enforced by `owned`). `completed_tasks`
is the only field written by parallel branches, so it has a reducer. Branches don't see each
other's results while they run; `aggregate` sees all of them.

## Budget-aware recommendations

`services/budget.py` does all money calculations in plain Python. The shares are set in
`config/settings.py`:

- **Hotel (whole stay):** 3★ 30%, 4★ 40%, 5★ 50% of the total trip budget. Each hotel is judged
  against the share for its own star category.
- **Flights (all travellers, whole journey):** 30%.

These shares are ranking targets, not separate budgets. A price is compared with its target
using a soft boundary:

| Price vs target | Treatment |
|---|---|
| Within | Preferred |
| Up to 10% over | Kept, small ranking penalty |
| 10–20% over | Kept only for a strong preference match, bigger penalty |
| More than 20% over | Left out by default |

How the hotel agent uses it:
1. The LLM ranks a shortlist of 15 hotels.
2. **`verify_prices`** makes one `/hotels/rates` call for the whole shortlist. Hotels with no
   rooms for the dates are dropped.
3. It prebooks (reprices) each remaining hotel's cheapest room. The prebook price plus any taxes
   payable at the hotel is the authoritative whole-stay price.
4. It compares that price with the hotel's budget target and re-ranks by preference match minus
   the budget penalty.

Nothing is booked by repricing. If repricing fails, the hotel is shown as "price not verified"
and is never called within budget. Prices in another currency are not compared. If nothing
fits, the closest options are shown and clearly flagged as over budget.

The orchestrator keeps a shared budget state (`plan_budget` → `aggregate`). It holds the total,
the hotel and flight allocations, the verified hotel cost (recorded at prebook), what's left for
food, activities and local transport, and the itinerary's estimated spending. The itinerary
agent plans within what's left. The Trip Workspace has a **💰 Budget** tab.

Flights: the flight agent gets the 30% flight allocation (whole journey, all travellers) in
the trip's currency, not the total trip budget. Each option's price covers the whole journey
and all travellers, so options are compared with the full allocation. The ranking drops one
more than 20% over only when both prices are in the same currency. No currency is ever
assumed. Holding a fare records its verified price (`record_flight_cost`), the same way the
hotel prebook does.

Flight booking is paid with `FLIGHT_PAYMENT_METHOD` (`ACC_CREDIT_CARD`: the card stored on
the Nuitee account). With a `sand_` key the booking is simulated and nothing is charged; with
a `prod_` key it is a real, charged booking. A booking is saved, with its PDF, only once the
provider reports CONFIRMED. In sandbox, fares on real airlines (for example IndiGo) stay
CREATED and are never ticketed; the test airline (Nuitée Air) confirms.

## Learned user profile

Users never fill in a profile. When a trip chat's details are complete, `services/user_profile.py`
reads that chat in the background and updates the user's own `users` document:

- **`profile.facts`:** usual departure point, food, interests, pace, hotel taste and accessibility.
  Each fact keeps the user's own words as a quote.
- **`companions`:** the people they travel with: name, relation, age (stated on a date, so it
  moves forward each year) and their own needs.

Rules:
- Nothing is guessed. A fact whose quote isn't in the user's own messages is dropped.
- One trip's details are never learned: no budget, number of travellers, dates or destination.
- Food and accessibility count from the first mention. Habits (departure point, interests,
  pace, hotel taste) count once they appear in a second chat, or right away when stated as
  lasting ("I live in Pune").

How it's used:
- **At the start of a chat,** the input pipeline gets a snapshot of the profile. A missing
  origin is filled from the usual departure point, and the user is told so. "Me and Priya"
  is understood. The chat always overrides the profile.
- **Hotel and itinerary agents** receive the profile through the orchestrator payload.
- **Usual hotel star category** (`hotel_stars`): learned from the chat ("we always take
  4 star") and from the stars the user picks. It's never used silently. If this chat names no
  stars, the hotel agent first asks *"You usually stay in 4★ hotels. Do you want to continue
  with 4★ this time?"*. **Yes** uses it; **No** shows the usual star options.
- **Sidebar:** "🧠 What I know about you" shows what was learned; any item can be removed.

To read chats saved before this feature into profiles, run: `python3 learn_profiles.py [username]`.

## LLM providers

`LLM_PROVIDER=gemini` (Google Gemini API) or `LLM_PROVIDER=openrouter`, where
`OPENROUTER_MODEL` is a comma-separated fallback list (`:free` models cost nothing).

## Configuration

Copy `.env.example` to `.env` and fill in:

```text
LLM_PROVIDER=gemini            # or openrouter
GEMINI_API_KEY=...             # or OPENROUTER_API_KEY=...
NUITEE_API_KEY=...             # sand_... = test prices / simulated bookings
MONGODB_URI=mongodb://localhost:27017
MONGODB_DATABASE=travel_agent
```

A `sand_` Nuitee key returns the real hotel catalogue but test prices and availability, and
bookings are simulated. A `prod_` key makes real bookings charged to the Nuitee account.

## Run

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py          # chat app (login / sign-up first)
python3 main.py --pdf-dir out           # terminal version of the same flow
python3 create_user.py <username> <email>
python3 -m pytest -q                    # tests (MongoDB tests use throwaway databases)
```
