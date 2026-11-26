"""Shared fake LLM for input-pipeline tests (no API calls)."""
import json

import pytest

from workflows.input_pipeline.extraction import EXTRACTION_SCHEMA
from workflows.input_pipeline.question_generator import QUESTION_SCHEMA


class FakeLLM:
    """Scripted LLM: pops extraction results and questions in order, records every call."""

    def __init__(self, extractions=None, questions=None):
        self.extractions = list(extractions or [])
        self.questions = list(questions or [])
        self.extraction_calls: list[dict] = []
        self.question_calls: list[dict] = []

    def structured_output(self, messages, system="", schema=None):
        if schema is EXTRACTION_SCHEMA:
            message = messages[-1]["content"]
            self.extraction_calls.append({"message": message, "system": system})
            result = self.extractions.pop(0) if self.extractions else {}
            if "facts" not in result:
                # plain {field: value}: one fact per value, quoting the whole message
                result = {"facts": [
                    {"field": k, "value": str(item), "quote": message}
                    for k, v in result.items()
                    for item in (v if isinstance(v, list) else [v])
                ]}
            return json.dumps(result)
        if schema is QUESTION_SCHEMA:
            self.question_calls.append(json.loads(messages[-1]["content"]))
            q = self.questions.pop(0) if self.questions else f"Generated question {len(self.question_calls)}?"
            return json.dumps({"question": q})
        raise AssertionError(f"unexpected schema {schema}")


@pytest.fixture
def fake_llm(monkeypatch):
    def install(**kwargs) -> FakeLLM:
        llm = FakeLLM(**kwargs)
        monkeypatch.setattr("services.llm_client.get_client", lambda: llm)
        return llm
    return install
