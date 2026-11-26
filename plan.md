# Travel AI Agent — Full Architecture Plan

> Based on target architecture diagram (`image.png`)

---

## Target Architecture Overview

```
Frontend (Later)
    │ HTTPS
    ▼
② API Layer (FastAPI)
    Auth · Validation · Authorization · Rate limiting
    Endpoints: /trips  /planning  /bookings  /users
    │
    ▼
③ AI Orchestration Layer (LangGraph)
    ┌─────────────────────────────────────┐
    │   Supervisor / Orchestrator Agent   │
    │   · Understand user intent          │
    │   · Check missing details           │
    │   · Route to specialist agents      │
    │   · Manage workflow state           │
    └──────────────┬──────────────────────┘
                   │ Parallel Execution
        ┌──────────┼──────────┐
        ▼          ▼          ▼
  Transport   Accommodation  Experiences
   Agent        Agent         Agent
  (flights/   (hotels/      (activities/
  trains/bus)  stays)        tours)
        └──────────┼──────────┘
                   ▼
       Aggregator & Itinerary Planner
       · Merge & rank results
       · Check budget & constraints
       · Generate itinerary options
                   │
                   ▼
          Booking Workflow
          · Revalidate offer
          · Get user approval
          · Execute booking
          · Verify & handle errors

④ External Providers
    Flight APIs · Hotel APIs · Activity/Tour APIs
    Maps/Places API · Weather API · Payment Provider

⑤ Shared Infrastructure
    LLM Gateway · Provider Adapters · Trip & Booking Services
    Context/Memory Service · Observability (logging/tracing/metrics)

⑥ Database (PostgreSQL)
    Users · Trips · Offers · Bookings
    Conversations · User preferences · LangGraph checkpoints · Audit logs
```

---

## End-to-End Flow

1. **User Request** — provide destination, dates, budget
2. **API Validation** — authenticate user, validate request, create/retrieve trip
3. **Initialize Workflow** — create LangGraph thread, load user context, start workflow
4. **Parallel Search** — Transport + Accommodation + Experiences agents search simultaneously
5. **Aggregate & Plan** — merge results, check budget, generate itinerary options
6. **Present Options** — return itinerary to user with prices and details
7. **User Approval** — user selects options and explicitly approves booking
8. **Book & Verify** — revalidate offer, execute booking, verify status, handle errors
9. **Persist & Finish** — save trip/itinerary/booking details, update status, return confirmation

---

## Phase 1 — Stabilize Current Code (Run in Mock Mode)

Get the existing single-graph app running end-to-end before refactoring.

### 1.1 Decouple MongoDB from startup
**File:** `main.py` → `configure_storage()`  
Default to `InMemoryStorage` when `MONGODB_URI` is absent. Log a warning. (InMemoryStorage already exists in `services/persistence.py`.)

### 1.2 Fix Gemini model ID
**File:** `config/settings.py`  
`GEMINI_MODEL = "gemini-3.8-flash"` → `"gemini-2.0-flash"`

### 1.3 Fix booking_node for mock mode
**File:** `agents/nodes/booking_node.py`  
When `TRAVEL_DATA_MODE=mock`, return a fake `BookingRecord` with a mock confirmation ID instead of raising `BookingUnavailableError`.

### 1.4 Remove dead code
**File:** `services/claude_client.py` — delete (nothing imports it; superseded by `llm_client.py`).

### Verification
```bash
TRAVEL_DATA_MODE=mock OPENROUTER_API_KEY=<key> python main.py
# Should complete full flow with no MongoDB and no real APIs
```

---

## Phase 2 — Multi-Agent Refactor (LangGraph)

Replace the single linear graph with a supervisor + specialist pattern.

### 2.1 Supervisor / Orchestrator Agent
**New file:** `agents/nodes/supervisor_node.py`  
- Understands user intent from conversation
- Checks for missing trip details (destination, dates, budget, travelers)
- Routes to specialist agents or back to preference gathering
- Manages overall workflow state

### 2.2 Specialist Agents (run in parallel)

**New files:**
- `agents/nodes/transport_agent.py` — searches flights, trains, buses via Transport provider adapters
- `agents/nodes/accommodation_agent.py` — searches hotels/stays via Hotel provider adapters  
- `agents/nodes/experiences_agent.py` — searches activities/tours via Activity/Tour APIs (new external provider)

Each agent: calls its provider adapter → scores/ranks results → returns structured results to Aggregator.

LangGraph parallel execution: use `Send` API or fan-out/fan-in edges so all three run simultaneously.

### 2.3 Aggregator & Itinerary Planner
**Update:** `agents/nodes/itinerary_node.py`  
- Receives merged results from all three agents
- Checks budget & constraints across all options
- Generates day-by-day itinerary with transport + accommodation + experiences combined

### 2.4 Booking Workflow
**Update:** `agents/nodes/booking_node.py`  
- Revalidate selected offer (re-check price/availability before charging)
- Get explicit user approval (already exists via `await_approval_node.py`)
- Execute booking via Payment Provider
- Verify booking status, handle errors gracefully

### 2.5 Graph restructure
**File:** `agents/graph.py`  
```
START → supervisor → [transport | accommodation | experiences] (parallel)
      → aggregator → present_itinerary → await_approval
      → booking_workflow → summary → END
```

---

## Phase 3 — Shared Infrastructure

### 3.1 LLM Gateway
**Update:** `services/llm_client.py`  
Add: model selection logic, structured output enforcement, usage tracking (tokens in/out per call). All agents route through this single gateway.

### 3.2 Provider Adapters / Tools
**New:** `services/providers/`  
```
providers/
├── transport_provider.py    # flights (Amadeus) + trains/bus stubs
├── accommodation_provider.py # hotels (Amadeus)
├── experiences_provider.py  # activities/tours (Google Places or Viator API)
└── base_provider.py         # shared interface: search(), standardize_result(), handle_error()
```
Standardized interface, error handling, rate limiting per provider.

### 3.3 Context / Memory Service
**New:** `services/context_service.py`  
- Store and retrieve conversation history per session
- User preferences across sessions
- Summarize long conversations before passing to LLM (token management)

### 3.4 Observability
**New:** `services/observability.py`  
- Structured logging (extend existing `audit_logger.py`)
- Tracing: tag each LangGraph node execution with trace IDs
- Metrics: node latency, LLM token counts, search result counts
- Alerts: configurable thresholds (e.g., booking failure rate)

---

## Phase 4 — Database (PostgreSQL)

Replace MongoDB with PostgreSQL. SQLite (LangGraph checkpoints) stays.

### 4.1 Schema
```sql
users            (id, profile_id, email, created_at)
trips            (id, user_id, destination, dates, budget, status)
offers           (id, trip_id, type, provider, data_json, score)
bookings         (id, trip_id, offer_id, confirmation_id, status)
conversations    (id, trip_id, role, content, created_at)
user_preferences (id, user_id, key, value)
audit_logs       (id, event_type, data_json, created_at)
```
LangGraph checkpoints stay in SQLite (`~/.travel-agent/checkpoints.db`) — no change needed.

### 4.2 ORM / migrations
Use **SQLAlchemy** (async, `asyncpg` driver) + **Alembic** for migrations.

**New:** `services/db/`  
```
db/
├── models.py      # SQLAlchemy ORM models
├── session.py     # async engine + session factory
└── migrations/    # Alembic migration scripts
```

### 4.3 Update persistence layer
**Update:** `services/persistence.py`  
Add `PostgresStorage` implementing the existing `Storage` protocol. Drop `MongoStorage`. Keep `InMemoryStorage` for tests.

### Verification
```bash
alembic upgrade head
TRAVEL_DATA_MODE=mock DATABASE_URL=postgresql+asyncpg://... python main.py
# psql → SELECT * FROM trips; SELECT * FROM bookings;
```

---

## Phase 5 — FastAPI Layer

### 5.1 Directory structure
```
api/
├── main.py              # FastAPI app, lifespan, CORS
├── dependencies.py      # Auth, DB session, rate limiter DI
├── routes/
│   ├── trips.py         # GET/POST /trips, GET /trips/{id}
│   ├── planning.py      # POST /planning/start, POST /planning/{id}/respond
│   ├── bookings.py      # POST /bookings, GET /bookings/{id}
│   └── users.py         # POST /users, GET /users/me
├── models.py            # Pydantic request/response schemas
└── session_store.py     # session_id → LangGraph thread_id mapping
```

### 5.2 Authentication & Authorization
- JWT-based auth (issue token on login, validate on each request)
- User isolation: every DB query scoped to `user_id` from token
- **Libraries:** `python-jose` + `passlib`

### 5.3 Rate limiting
- Per-user limits on planning endpoints (LLM calls are expensive)
- **Library:** `slowapi`

### 5.4 Session lifecycle (interrupt/resume → HTTP)

| Endpoint | Action |
|---|---|
| `POST /planning/start` | Start LangGraph thread, run to first interrupt, return `session_id` + agent message |
| `POST /planning/{id}/respond` | Resume with user text, run to next interrupt or END |
| `GET /planning/{id}` | Return current state (phase, itinerary, bookings) |

### 5.5 Streaming
`StreamingResponse` + `graph.stream()` → Server-Sent Events for token-by-token output.

### Verification
```bash
uvicorn api.main:app --reload
curl -X POST http://localhost:8000/planning/start \
  -H "Authorization: Bearer <token>" \
  -d '{"destination":"Paris","dates":"...","budget":2000}'
```

---

## Phase 6 — Frontend (Later)

- Chat UI (React / Next.js)
- Create/manage trips, view itinerary options with prices
- Approve bookings, view booking history

Not in current scope — Phase 5 API is the integration boundary.

---

## Critical Files Summary

| File | Action | Phase |
|---|---|---|
| `main.py` | Make MongoDB optional, fall back to InMemoryStorage | 1 |
| `config/settings.py` | Fix Gemini model ID | 1 |
| `agents/nodes/booking_node.py` | Mock path + revalidation + real booking | 1, 2 |
| `services/claude_client.py` | Delete (dead code) | 1 |
| `agents/nodes/supervisor_node.py` | **New** — orchestrator agent | 2 |
| `agents/nodes/transport_agent.py` | **New** — parallel specialist | 2 |
| `agents/nodes/accommodation_agent.py` | **New** — parallel specialist | 2 |
| `agents/nodes/experiences_agent.py` | **New** — parallel specialist | 2 |
| `agents/nodes/itinerary_node.py` | Update to aggregate multi-agent results | 2 |
| `agents/graph.py` | Restructure for parallel fan-out/fan-in | 2 |
| `services/llm_client.py` | Add usage tracking | 3 |
| `services/providers/` | **New** — standardized provider adapters | 3 |
| `services/context_service.py` | **New** — conversation memory | 3 |
| `services/observability.py` | **New** — logging/tracing/metrics | 3 |
| `services/persistence.py` | Add PostgresStorage, drop MongoStorage | 4 |
| `services/db/` | **New** — SQLAlchemy models + Alembic | 4 |
| `api/` | **New** — FastAPI app | 5 |

## Existing Code to Reuse

- `InMemoryStorage` — `services/persistence.py` (tests, Phase 1)
- Mock mode — `services/amadeus_client.py` (`TRAVEL_DATA_MODE=mock`)
- `SqliteSaver` checkpoints — `agents/graph.py` (survives Phase 4 DB migration)
- `DestinationDataClient` — `services/travel_data.py` (wire into experiences agent, Phase 2)
- `rank_options` scorer — `services/confidence_scorer.py` (reuse in aggregator, Phase 2)
- `audit_logger.py` — extend into full observability service (Phase 3)
- `payment_gateway.py` — subprocess isolation pattern is good; wire to real provider (Phase 2)
