"""Tests for the LLM-driven input pipeline (workflows/input_pipeline).

The LLM is replaced by tests/conftest.py:FakeLLM, so no API calls are made.
"""
import importlib
import json
import pathlib
import uuid
from datetime import date

import pytest

from schemas.trip_schema import OrchestratorInput, TripExtraction
from services.debug_terminal import (
    format_payload,
    redact_for_display,
    reset_session_guard,
    show_orchestrator_input,
)
from workflows.input_pipeline import (
    build_input_graph,
    handle_user_message,
    orchestrator_input_to_state,
    start_conversation,
    submit_answer,
)
from workflows.input_pipeline.extraction import call_llm_extraction, merge_updates
from workflows.input_pipeline.payload import build_orchestrator_input
from workflows.input_pipeline.validator import REQUIRED_FIELDS, validate_trip

ROOT = pathlib.Path(__file__).resolve().parent.parent
UDAIPUR = "Plan a trip to Udaipur for 3 days"


def _thread() -> str:
    return uuid.uuid4().hex


def _choose(graph, thread, turn, tasks=("accommodation", "itinerary")):
    """Answer the final task question (flights / accommodation / itinerary)."""
    assert turn.kind == "tasks" and not turn.complete, turn.question
    return submit_answer(graph, thread, list(tasks))


def _complete_trip(**overrides) -> TripExtraction:
    data = dict(
        destination="Udaipur", origin="Chennai",
        departure_date="2027-01-10", return_date="2027-01-12",
        duration_min_days=3, duration_max_days=3,
        num_travelers=2, budget=50000, currency="INR",
        trip_style="cultural", accommodation_type="4-star",
        interests=["history"], traveler_details=["couple"],
    )
    data.update(overrides)
    return TripExtraction(**data)


def _graph_values(graph, thread):
    return graph.get_state({"configurable": {"thread_id": thread}}).values


# ── 1, 2: initial extraction ──────────────────────────────────────────────────

def test_udaipur_prompt_extracts_destination_and_duration(fake_llm):
    llm = fake_llm(extractions=[
        {"destination": "Udaipur", "duration_min_days": 3, "duration_max_days": 3},
    ])
    graph, thread = build_input_graph(), _thread()
    turn = start_conversation(graph, thread, UDAIPUR)

    trip = TripExtraction.model_validate(_graph_values(graph, thread)["trip_extraction"])
    assert trip.destination == "Udaipur"
    assert trip.duration_min_days == 3 and trip.duration_max_days == 3
    assert llm.extraction_calls[0]["message"] == UDAIPUR
    assert not turn.complete


def test_unknown_values_remain_unknown(fake_llm):
    fake_llm(extractions=[{"destination": "Udaipur", "duration_min_days": 3, "duration_max_days": 3}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, UDAIPUR)

    trip = TripExtraction.model_validate(_graph_values(graph, thread)["trip_extraction"])
    for field in ("origin", "departure_date", "return_date", "num_travelers", "budget", "currency"):
        assert getattr(trip, field) is None, field


def test_llm_nulls_are_dropped_from_extraction(fake_llm):
    fake_llm(extractions=[{"destination": "Goa", "origin": None, "currency": None, "interests": []}])
    updates = call_llm_extraction("Goa", original_prompt="Goa", current=TripExtraction(),
                                  history=[], question=None)
    assert updates == {"destination": "Goa"}


def test_fields_without_verbatim_evidence_are_dropped(fake_llm):
    message = "Chennai, departing on November 15, 2027, for 2 people"
    fake_llm(extractions=[{"facts": [
        {"field": "origin", "value": "Chennai", "quote": "Chennai"},
        {"field": "num_travelers", "value": "2", "quote": "for 2 people"},
        {"field": "currency", "value": "INR", "quote": "INR"},       # not in the message
        {"field": "trip_style", "value": "cultural", "quote": ""},   # no quote at all
    ]}])
    updates = call_llm_extraction(message, original_prompt=UDAIPUR,
                                  current=TripExtraction(destination="Udaipur"),
                                  history=[], question="Where from?")
    assert updates == {"origin": "Chennai", "num_travelers": 2}


MUMBAI = ("plan a trip to mumbai for 4 days, from 14th oct to 18th oct and my budget "
          "is 20000 rs. and we are 3 people travelling")

# Shape of the real Gemini response for MUMBAI under the facts schema.
MUMBAI_LLM_OUTPUT = {"facts": [
    {"field": "destination",       "value": "Mumbai",     "quote": "mumbai"},
    {"field": "duration_min_days", "value": "4",          "quote": "4 days"},
    {"field": "duration_max_days", "value": "4",          "quote": "4 days"},
    {"field": "departure_date",    "value": "2026-10-14", "quote": "14th oct"},
    {"field": "return_date",       "value": "2026-10-18", "quote": "18th oct"},
    {"field": "budget",            "value": "20000",      "quote": "20000 rs"},
    {"field": "currency",          "value": "INR",        "quote": "rs"},
    {"field": "num_travelers",     "value": "3",          "quote": "3 people"},
    {"field": "trip_style",        "value": "",           "quote": ""},
    {"field": "requested_tasks",   "value": "flights",    "quote": ""},
    {"field": "requested_tasks",   "value": "accommodation", "quote": ""},
    {"field": "requested_tasks",   "value": "bogus",      "quote": ""},
]}


def test_mumbai_prompt_extracts_all_stated_fields(fake_llm):
    """Regression: dates, budget, currency and travelers were dropped from this prompt."""
    fake_llm(extractions=[MUMBAI_LLM_OUTPUT])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, MUMBAI)

    trip = TripExtraction.model_validate(_graph_values(graph, thread)["trip_extraction"])
    assert trip.destination == "Mumbai"
    assert (trip.duration_min_days, trip.duration_max_days) == (4, 4)
    assert trip.departure_date == "2026-10-14"
    assert trip.return_date == "2026-10-18"   # stated dates kept, not re-derived from duration
    assert trip.budget == 20000
    assert trip.currency == "INR"
    assert trip.num_travelers == 3
    assert trip.requested_tasks == ["flights", "accommodation"]  # enum-filtered, not dropped


def test_extraction_does_not_drop_any_evidenced_supported_field():
    from workflows.input_pipeline.extraction import FIELDS, parse_extraction
    sample = {
        "destination": "Goa", "origin": "Pune", "departure_date": "2027-02-01",
        "return_date": "2027-02-05", "duration_min_days": 5, "duration_max_days": 5,
        "num_travelers": 2, "budget": 900.0, "currency": "USD", "trip_style": "relaxation",
        "accommodation_type": "4-star, 5-star", "interests": ["beaches"],
        "traveler_details": ["couple"], "requested_tasks": ["accommodation"],
    }
    assert set(sample) == set(FIELDS)
    facts = [{"field": k, "value": str(item), "quote": str(item)}
             for k, v in sample.items() for item in (v if isinstance(v, list) else [v])]
    message = " ".join(f["quote"] for f in facts)
    assert parse_extraction({"facts": facts}, message) == sample


def test_extraction_fields_match_trip_extraction_model():
    from workflows.input_pipeline.extraction import EXTRACTION_SCHEMA, FIELDS
    assert set(FIELDS) == set(TripExtraction.model_fields)
    field_enum = EXTRACTION_SCHEMA["properties"]["facts"]["items"]["properties"]["field"]["enum"]
    assert set(field_enum) == set(FIELDS)


def test_unparseable_number_is_reported_not_silently_dropped():
    updates = call_llm_extraction.__globals__["parse_extraction"](
        {"facts": [{"field": "num_travelers", "value": "three", "quote": "three of us"}]},
        "three of us")
    _, rejected = merge_updates(TripExtraction(), updates)
    assert rejected and rejected[0]["field"] == "num_travelers"


def test_past_date_without_year_triggers_clarification():
    from workflows.input_pipeline.extraction import parse_extraction
    trip, _ = merge_updates(TripExtraction(), parse_extraction(MUMBAI_LLM_OUTPUT, MUMBAI))
    result = validate_trip(trip, today=date(2026, 10, 30))
    assert "departure_date" in result.invalid_fields
    assert not result.is_valid


def test_mumbai_dates_and_duration_are_consistent():
    trip, _ = merge_updates(TripExtraction(), {
        "departure_date": "2027-10-14", "return_date": "2027-10-18",
        "duration_min_days": 4, "duration_max_days": 4,
    })
    assert "return_date" not in validate_trip(trip, today=date(2026, 10, 30)).invalid_fields


def test_conflicting_dates_and_duration_are_flagged():
    trip, _ = merge_updates(TripExtraction(), {
        "departure_date": "2027-10-14", "return_date": "2027-10-25",
        "duration_min_days": 4, "duration_max_days": 4,
    })
    assert trip.return_date == "2027-10-25"  # preserved, not overwritten
    result = validate_trip(trip, today=date(2026, 10, 30))
    assert "return_date" in result.invalid_fields
    assert any("stated duration is 4-4 days" in e for e in result.errors)


def test_empty_prompt_raises():
    with pytest.raises(ValueError, match="cannot be empty"):
        start_conversation(build_input_graph(), _thread(), "   ")


# ── 3: validator ──────────────────────────────────────────────────────────────

def test_validator_identifies_missing_required_fields():
    result = validate_trip(TripExtraction(destination="Udaipur", duration_min_days=3,
                                          duration_max_days=3))
    assert not result.is_valid
    assert set(result.missing_fields) == {
        "origin", "departure_date", "return_date", "num_travelers", "budget", "currency",
    }
    assert result.invalid_fields == []


def test_validator_passes_complete_trip():
    result = validate_trip(_complete_trip(), today=date(2026, 10, 30))
    assert result.is_valid
    assert result.missing_fields == [] and result.invalid_fields == []


def test_validator_flags_past_and_inconsistent_dates():
    trip = _complete_trip(departure_date="2026-01-10", return_date="2026-01-05",
                          duration_min_days=None, duration_max_days=None)
    result = validate_trip(trip, today=date(2026, 10, 30))
    assert "departure_date" in result.invalid_fields
    assert "return_date" in result.invalid_fields
    assert not result.is_valid


def test_validator_flags_rejected_llm_values():
    result = validate_trip(TripExtraction(destination="Goa"),
                           [{"field": "num_travelers", "value": 0, "error": "must be 1-20"}])
    assert "num_travelers" in result.invalid_fields
    assert "num_travelers" not in result.missing_fields


def test_validator_contains_no_question_text():
    source = (ROOT / "workflows/input_pipeline/validator.py").read_text()
    assert "?" not in source.replace("Optional", "")


def test_required_fields_match_orchestrator_contract():
    from models.trip import TripRequest
    contract_required = {n for n, f in TripRequest.model_fields.items() if f.is_required()}
    assert contract_required <= set(REQUIRED_FIELDS)


# ── 4, 15: old implementation removed ─────────────────────────────────────────

def test_old_clarification_module_removed():
    assert not (ROOT / "services/clarification.py").exists()
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("services.clarification")


def test_no_hardcoded_question_catalogue_remains():
    banned = ["_ALL_QUESTIONS", "_OPTIONAL_QUESTIONS", "next_question(", "merge_answer(",
              "_heuristic_merge", "services.clarification"]
    this_file = pathlib.Path(__file__).resolve()
    for path in ROOT.rglob("*.py"):
        if ".venv" in path.parts or path.resolve() == this_file:
            continue
        text = path.read_text(errors="ignore")
        for token in banned:
            assert token not in text, f"{token} found in {path}"


def test_entry_points_import_cleanly():
    importlib.import_module("workflows.input_pipeline")
    importlib.import_module("main")


# ── 5, 6: LLM generates questions; every answer goes to the LLM ───────────────

def test_question_comes_from_llm_with_missing_fields(fake_llm):
    llm = fake_llm(
        extractions=[{"destination": "Udaipur", "duration_min_days": 3, "duration_max_days": 3}],
        questions=["Where will you be departing from?"],
    )
    turn = start_conversation(build_input_graph(), _thread(), UDAIPUR)

    assert turn.question == "Where will you be departing from?"
    ctx = llm.question_calls[0]
    assert ctx["mode"] == "required_details"
    assert "origin" in ctx["missing_fields"]
    assert ctx["current_trip_state"]["destination"] == "Udaipur"


def test_every_answer_is_sent_to_llm(fake_llm):
    llm = fake_llm(extractions=[{"destination": "Udaipur"}, {"origin": "Chennai"}, {}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, UDAIPUR)
    submit_answer(graph, thread, "Chennai")
    submit_answer(graph, thread, "not sure yet")

    assert [c["message"] for c in llm.extraction_calls] == [UDAIPUR, "Chennai", "not sure yet"]
    assert "Generated question 1?" in llm.extraction_calls[1]["system"]  # question in context


# ── 7, 8, 9: merging ──────────────────────────────────────────────────────────

def test_single_answer_updates_multiple_fields(fake_llm):
    fake_llm(extractions=[
        {"destination": "Udaipur", "duration_min_days": 3, "duration_max_days": 3},
        {"origin": "Chennai", "departure_date": "2027-11-15", "num_travelers": 2},
    ])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, UDAIPUR)
    submit_answer(graph, thread, "Chennai, departing on November 15, 2027, for 2 people")

    trip = TripExtraction.model_validate(_graph_values(graph, thread)["trip_extraction"])
    assert trip.origin == "Chennai"
    assert trip.departure_date == "2027-11-15"
    assert trip.num_travelers == 2
    assert trip.return_date == "2027-11-17"  # derived from the fixed 3-day duration
    assert trip.destination == "Udaipur"


def test_existing_fields_not_overwritten_with_null():
    current = TripExtraction(destination="Udaipur", num_travelers=2)
    updated, rejected = merge_updates(current, {"origin": "Chennai"})
    assert updated.destination == "Udaipur" and updated.num_travelers == 2
    assert updated.origin == "Chennai" and rejected == []


def test_explicit_correction_updates_value(fake_llm):
    fake_llm(extractions=[
        {"destination": "Udaipur", "num_travelers": 2},
        {"num_travelers": 4},
    ])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, "Udaipur trip for 2")
    submit_answer(graph, thread, "actually we are 4 people")
    trip = TripExtraction.model_validate(_graph_values(graph, thread)["trip_extraction"])
    assert trip.num_travelers == 4


def test_invalid_llm_value_is_rejected_not_applied():
    updated, rejected = merge_updates(TripExtraction(num_travelers=2),
                                      {"num_travelers": 0, "departure_date": "15/11/2027"})
    assert updated.num_travelers == 2 and updated.departure_date is None
    assert {r["field"] for r in rejected} == {"num_travelers", "departure_date"}


def test_list_fields_are_unioned():
    updated, _ = merge_updates(TripExtraction(interests=["food"]), {"interests": ["history", "food"]})
    assert updated.interests == ["food", "history"]


# ── 10: no repeated questions ─────────────────────────────────────────────────

def test_answered_field_not_asked_again(fake_llm):
    llm = fake_llm(extractions=[{"destination": "Udaipur"}, {"origin": "Chennai"}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, UDAIPUR)
    submit_answer(graph, thread, "Chennai")

    first, second = llm.question_calls
    assert "origin" in first["fields_to_ask_about"]
    assert "origin" not in second["fields_to_ask_about"]
    assert {"role": "user", "content": "Chennai"} in second["conversation_history"]


# ── 11: optional preferences don't block ─────────────────────────────────────

_ALL_REQUIRED = {
    "destination": "Udaipur", "origin": "Chennai", "departure_date": "2027-01-10",
    "duration_min_days": 3, "duration_max_days": 3, "num_travelers": 2,
    "budget": 50000, "currency": "INR",
}


def test_optional_preferences_asked_once_then_complete(fake_llm):
    llm = fake_llm(extractions=[_ALL_REQUIRED, {}])
    graph, thread = build_input_graph(), _thread()
    turn = start_conversation(graph, thread, "full trip details")
    assert not turn.complete
    assert llm.question_calls[0]["mode"] == "optional_preferences"
    assert llm.question_calls[0]["missing_fields"] == []

    turn = _choose(graph, thread, submit_answer(graph, thread, "hmm, whatever"))
    assert turn.complete
    assert len(llm.question_calls) == 1


def test_no_optional_question_when_preferences_already_given(fake_llm):
    llm = fake_llm(extractions=[{**_ALL_REQUIRED, **{
        "trip_style": "cultural", "accommodation_type": "4", "interests": ["history"],
        "traveler_details": ["couple"]}}])
    graph, thread = build_input_graph(), _thread()
    turn = _choose(graph, thread, start_conversation(graph, thread, "everything"))
    assert turn.complete
    assert llm.question_calls == []


# ── 12: idempotent processing across reruns ──────────────────────────────────

def test_same_turn_is_processed_once(fake_llm):
    llm = fake_llm(extractions=[{"destination": "Udaipur"}, {"origin": "Chennai"}])
    graph, thread = build_input_graph(), _thread()
    first = handle_user_message(graph, thread, UDAIPUR, 0)
    replay = handle_user_message(graph, thread, UDAIPUR, 0)
    assert replay.question == first.question
    assert len(llm.extraction_calls) == 1 and len(llm.question_calls) == 1

    second = handle_user_message(graph, thread, "Chennai", 1)
    replay2 = handle_user_message(graph, thread, "Chennai", 1)
    assert replay2.question == second.question
    assert len(llm.extraction_calls) == 2 and len(llm.question_calls) == 2


# ── 13, 14: orchestrator handoff ──────────────────────────────────────────────

def test_orchestrator_payload_not_built_before_validation(fake_llm):
    fake_llm(extractions=[{"destination": "Udaipur"}])
    graph, thread = build_input_graph(), _thread()
    turn = start_conversation(graph, thread, UDAIPUR)
    assert turn.payload is None
    assert _graph_values(graph, thread).get("final_payload") is None
    with pytest.raises(Exception):
        build_orchestrator_input(UDAIPUR, TripExtraction(destination="Udaipur"))


def test_final_payload_not_printed_and_maps_to_state(fake_llm, capsys):
    fake_llm(extractions=[_ALL_REQUIRED, {}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, "full trip details")
    turn = _choose(graph, thread, submit_answer(graph, thread, "skip"))

    captured = capsys.readouterr()
    # Each extraction is logged to the terminal, but the final payload is not printed.
    assert captured.out.count("[input_pipeline] user message:") == 2
    assert "destination          = 'Udaipur'" in captured.out
    assert "booking orchestrator" not in captured.out and captured.err == ""
    assert turn.complete

    state = orchestrator_input_to_state(turn.payload)
    assert state["phase"] == "itinerary"
    tr = state["trip_request"]
    assert tr["budget"] == 50000 and tr["preferred_currency"] == "INR" and tr["budget_usd"] is None
    assert tr["return_date"] == "2027-01-12"


def test_orchestrator_prompt_built_from_payload():
    oi = build_orchestrator_input("Plan a trip to Udaipur for 3 days", _complete_trip(
        requested_tasks=["flights", "accommodation", "itinerary"]))
    p = oi.orchestrator_prompt
    for expected in ("Origin: Chennai", "Destination: Udaipur",
                     "Departure date: 2027-01-10 (Sunday)", "Return date: 2027-01-12 (Tuesday)",
                     "3 day(s) / 2 night(s)", "Travelers: 2 (couple)",
                     "50,000 INR (≈ 25,000 INR per traveler)", "Trip style: cultural",
                     "Interests: history", "check-in 2027-01-10, check-out 2027-01-12",
                     "from Chennai to Udaipur on 2027-01-10", "Do NOT make any booking",
                     '"Plan a trip to Udaipur for 3 days"', '"currency": "INR"'):
        assert expected in p, expected
    assert "None" not in p and "USD" not in p

    state = orchestrator_input_to_state(oi)
    assert state["orchestrator_prompt"] == p


def test_orchestrator_prompt_marks_missing_preferences_and_skips_unrequested_tasks():
    trip = _complete_trip(trip_style=None, accommodation_type=None, interests=[],
                          traveler_details=[], requested_tasks=["accommodation"])
    p = build_orchestrator_input("x", trip).orchestrator_prompt
    assert "Trip style: No preference stated" in p
    assert "Interests: No preference stated" in p
    assert "Transport (transport agent)" not in p
    assert "### 1. Accommodation" in p
    assert "None" not in p


def test_orchestrator_state_validates_against_trip_request():
    from models.trip import TripRequest
    oi = build_orchestrator_input("x", _complete_trip())
    TripRequest(**orchestrator_input_to_state(oi)["trip_request"])
    assert isinstance(oi, OrchestratorInput)


# ── TripExtraction schema ────────────────────────────────────────────────────

def test_invalid_traveler_count_raises():
    with pytest.raises(Exception):
        TripExtraction(num_travelers=0)


def test_removed_fields_not_in_schema():
    for field in ("special_instructions", "budget_usd", "declined_fields"):
        assert field not in TripExtraction.model_fields


def test_bad_date_format_raises():
    with pytest.raises(Exception):
        TripExtraction(departure_date="01-12-2026")


# ── Debug terminal ────────────────────────────────────────────────────────────

def test_redact_removes_api_keys():
    safe = redact_for_display({"api_key": "secret123", "destination": "Paris"})
    assert safe["api_key"] == "[REDACTED]"
    assert safe["destination"] == "Paris"


def test_redact_is_deep():
    safe = redact_for_display({"nested": {"token": "abc", "name": "Alice"}})
    assert safe["nested"]["token"] == "[REDACTED]"
    assert safe["nested"]["name"] == "Alice"


def test_redact_does_not_mutate_original():
    payload = {"api_key": "secret"}
    redact_for_display(payload)
    assert payload["api_key"] == "secret"


def test_format_payload_contains_invocation_id():
    text = format_payload({"original_prompt": "Paris"}, "inv-123")
    assert "inv-123" in text
    assert "FINAL INPUT TO ORCHESTRATOR" in text


def test_show_orchestrator_input_disabled_by_default(monkeypatch):
    reset_session_guard()
    monkeypatch.delenv("SHOW_ORCHESTRATOR_INPUT_TERMINAL", raising=False)
    launched = []
    monkeypatch.setattr("subprocess.Popen", lambda *a, **k: launched.append(a))
    show_orchestrator_input({"original_prompt": "test"}, "inv-000")
    assert launched == []


def test_show_orchestrator_input_falls_back_when_no_display(monkeypatch, tmp_path, capsys):
    reset_session_guard()
    monkeypatch.setenv("SHOW_ORCHESTRATOR_INPUT_TERMINAL", "true")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.setattr("services.debug_terminal.Path.home", lambda: tmp_path)
    show_orchestrator_input({"original_prompt": "test"}, "inv-001")
    assert "FINAL INPUT TO ORCHESTRATOR" in capsys.readouterr().out


def test_show_orchestrator_input_no_duplicate(monkeypatch):
    reset_session_guard()
    monkeypatch.setenv("SHOW_ORCHESTRATOR_INPUT_TERMINAL", "true")
    monkeypatch.delenv("DISPLAY", raising=False)
    calls = []
    original_format = format_payload

    def tracking_format(payload, inv_id):
        calls.append(inv_id)
        return original_format(payload, inv_id)

    monkeypatch.setattr("services.debug_terminal.format_payload", tracking_format)
    show_orchestrator_input({"x": 1}, "inv-A")
    show_orchestrator_input({"x": 2}, "inv-B")
    assert calls == ["inv-A"]



# ── accommodation_type = hotel star category; no user_context ─────────────────

def test_accommodation_type_is_stored_as_hotel_star_category(fake_llm):
    fake_llm(extractions=[{**_ALL_REQUIRED, "accommodation_type": "4,5"}, {}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, "full trip in a 4 or 5 star hotel")
    turn = _choose(graph, thread, submit_answer(graph, thread, "skip"))

    assert turn.payload.trip_extraction.accommodation_type == "4-star, 5-star"
    assert "user_context" not in turn.payload.model_dump()


def test_accommodation_without_stars_is_ignored_not_rejected():
    from workflows.input_pipeline.extraction import merge_updates, parse_extraction

    facts = {"facts": [{"field": "accommodation_type", "value": "hotel", "quote": "a hotel"}]}
    assert parse_extraction(facts, "I want a hotel") == {}          # dropped, no star given

    trip, rejected = merge_updates(_complete_trip(accommodation_type=None),
                                   {"accommodation_type": "five star"})
    assert trip.accommodation_type == "5-star" and rejected == []


def test_star_category_is_not_asked_in_the_trip_chat():
    from workflows.input_pipeline.validator import OPTIONAL_FIELDS
    assert "accommodation_type" not in OPTIONAL_FIELDS
    assert "Hotel star category: 4-star" in build_orchestrator_input(
        "x", _complete_trip()).orchestrator_prompt


# ── Task choice before the hand-off (flights / accommodation / itinerary) ──────

def test_tasks_are_chosen_last_and_saved_in_requested_tasks(fake_llm):
    fake_llm(extractions=[_ALL_REQUIRED, {}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, "full trip details")
    turn = submit_answer(graph, thread, "skip")                 # optional prefs answered
    assert turn.kind == "tasks" and not turn.complete
    assert turn.options == ["flights", "accommodation", "itinerary"]
    assert turn.labels["flights"] == "Flight booking" and turn.default == []

    turn = submit_answer(graph, thread, ["itinerary", "flights", "flights", "bogus"])
    assert turn.complete
    assert turn.payload.requested_tasks == ["flights", "itinerary"]            # cleaned, ordered
    assert turn.payload.trip_extraction.requested_tasks == ["flights", "itinerary"]
    history = graph.get_state({"configurable": {"thread_id": thread}}).values["conversation_history"]
    assert history[-1] == {"role": "user", "content": "Flight booking, Itinerary planning"}


def test_empty_task_choice_asks_again(fake_llm):
    fake_llm(extractions=[_ALL_REQUIRED, {}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, "full trip details")
    turn = submit_answer(graph, thread, "skip")
    turn = submit_answer(graph, thread, [])
    assert turn.kind == "tasks" and not turn.complete
    assert _choose(graph, thread, turn, ["accommodation"]).payload.requested_tasks == \
        ["accommodation"]


def test_tasks_named_in_chat_are_preselected(fake_llm):
    fake_llm(extractions=[{**_ALL_REQUIRED, "requested_tasks": ["accommodation"]}, {}])
    graph, thread = build_input_graph(), _thread()
    start_conversation(graph, thread, "just book a hotel")
    turn = submit_answer(graph, thread, "skip")
    assert turn.kind == "tasks" and turn.default == ["accommodation"]


def test_task_question_survives_restart(fake_llm):
    from langgraph.checkpoint.memory import InMemorySaver
    from workflows.input_pipeline import current_turn
    fake_llm(extractions=[_ALL_REQUIRED, {}])
    saver = InMemorySaver()
    thread = _thread()
    start_conversation(build_input_graph(saver), thread, "full trip details")
    submit_answer(build_input_graph(saver), thread, "skip")
    pending = current_turn(build_input_graph(saver), thread)      # new process
    assert pending.kind == "tasks" and pending.question.startswith("What would you like")
