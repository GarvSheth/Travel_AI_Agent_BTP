# ✈️ AI Travel Agent

An AI-powered travel planning and booking application built with **Python, LangGraph, and Streamlit**. It coordinates multiple specialised agents to help users discover flights and hotels, generate personalised itineraries, and complete bookings through external travel APIs.

The project explores how agentic workflows can coordinate specialised tasks, use external tools, maintain conversational context, and handle multi-step operations.

---

## Overview

Planning a trip often involves switching between multiple platforms to search for flights, compare hotels, organise activities, and manage bookings.

This project brings these steps into one application through a multi-agent architecture. Users can interact with the application conversationally, provide their travel preferences, explore recommendations, and proceed with bookings.

## Key Features

- **Multi-Agent Architecture:** Uses specialised agents for flight search, hotel search, and itinerary generation.
- **Parallel Execution:** Flight and hotel agents execute concurrently, reducing unnecessary sequential processing.
- **Agent Orchestration:** Coordinates agent execution and combines their outputs into a unified travel-planning workflow.
- **Tool Calling:** Agents interact with external services and tools to retrieve relevant travel information.
- **Personalised Itineraries:** Generates travel plans based on destination, dates, budget, and user preferences.
- **Flight & Hotel Recommendations:** Retrieves travel options through external API integrations.
- **Booking Workflow:** Supports flight and hotel booking through Nuitee Connect's sandbox environment, including test credit-card payment flows.
- **Persistent Conversations:** Uses MongoDB-backed LangGraph checkpointing to save conversation messages and maintain workflow context.
- **Streamlit Interface:** Provides an interactive interface for travel planning and booking.

## Architecture

The application follows a multi-agent architecture orchestrated through LangGraph.

```mermaid
flowchart TD
    A["User Travel Request"] --> B["Agent Orchestrator"]

    B --> C["Flight Agent"]
    B --> D["Hotel Agent"]

    C --> E["Flight Recommendations"]
    D --> F["Hotel Recommendations"]

    E --> G["Itinerary Agent"]
    F --> G

    G --> H["External Tools & Tool Calling"]
    H --> I["Personalised Travel Itinerary"]

    I --> J["Booking Workflow"]
    J --> K["Nuitee Connect Sandbox"]

    B <--> L[("MongoDB Checkpointing")]
```

### Workflow

1. The user provides travel requirements through the Streamlit interface.
2. The orchestrator coordinates the specialised agents.
3. Flight and hotel agents execute in parallel to retrieve relevant recommendations.
4. The itinerary agent uses the available travel context and external tools to generate a personalised plan.
5. Users can proceed with flight and hotel booking through the integrated sandbox booking workflow.
6. LangGraph checkpointing persists conversation state in MongoDB.

## Tech Stack

| Category | Technologies |
|---|---|
| Language | Python |
| Agent Framework | LangGraph, LangChain |
| Interface | Streamlit |
| Database | MongoDB |
| Data Validation | Pydantic |
| API Integration | Nuitee Connect |
| AI Capabilities | LLMs, Tool Calling, Multi-Agent Workflows |
| Persistence | LangGraph Checkpointing |

## Booking Integration

The application integrates with **Nuitee Connect** to support travel booking workflows.

The integration covers:
- Flight and hotel search.
- Pre-booking and booking operations.
- Booking detail retrieval.
- Test credit-card payment flows in the sandbox environment.
- Booking confirmation generation.

*Note: Bookings and payments are performed in the sandbox environment, not as live commercial transactions.*

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/GarvSheth/Travel_AI_Agent_BTP.git
cd Travel_AI_Agent_BTP
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```bash
# Linux / macOS
source venv/bin/activate

# Windows
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a `.env` file in the project root and configure the required credentials.

```env
MONGODB_URI=your_mongodb_connection_string

# Add the required LLM and Nuitee Connect credentials
# using the variable names expected by the application.
```

Refer to the configuration files for the complete list of required environment variables.

### 5. Run the application

```bash
streamlit run streamlit_app.py
```

## Engineering Concepts Explored

Through this project, I explored:

- Designing multi-agent systems with specialised responsibilities.
- Parallel execution and agent orchestration using LangGraph.
- Integrating LLMs with external tools and APIs.
- Managing shared workflow state across agents.
- Persisting conversational context through MongoDB checkpointing.
- Handling multi-step booking workflows and external API interactions.

## Future Improvements

- Add more robust evaluation of agent outputs.
- Improve error handling and recovery across multi-agent workflows.
- Introduce comprehensive automated testing.
- Improve observability and workflow tracing.
- Expand integrations with additional travel services.

---

**Built with Python, LangGraph, and a curiosity for building practical AI-powered systems.**
