"""OpenRouter client: retries and model fallback (session mocked, no network)."""
from unittest.mock import MagicMock

import pytest
import requests

from services.llm_client import OpenRouterClient


def ok(text="hi"):
    resp = MagicMock(status_code=200)
    resp.json.return_value = {"choices": [{"message": {"content": text}, "finish_reason": "stop"}]}
    return resp


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    c = OpenRouterClient("key", "model-a:free,model-b:free")
    c._session.post = MagicMock()
    return c


def models_called(c):
    return [call.kwargs["json"]["model"] for call in c._session.post.call_args_list]


def chat(c):
    return c.chat([{"role": "user", "content": "x"}]).text


def test_dropped_connection_is_retried_on_same_model(client):
    broken = requests.exceptions.ChunkedEncodingError(
        "Connection broken: InvalidChunkLength(got length b'', 0 bytes read)")
    client._session.post.side_effect = [broken, ok("recovered")]
    assert chat(client) == "recovered"
    assert models_called(client) == ["model-a:free", "model-a:free"]


def test_connection_reset_and_bad_json_are_retried(client):
    bad_json = MagicMock(status_code=200)
    bad_json.json.side_effect = ValueError("truncated")
    client._session.post.side_effect = [requests.ConnectionError("reset"), bad_json, ok()]
    assert chat(client) == "hi"
    assert models_called(client) == ["model-a:free"] * 3


def test_model_failing_every_retry_falls_back_to_next_model(client):
    client._session.post.side_effect = [requests.Timeout()] * 3 + [ok("from b")]
    assert chat(client) == "from b"
    assert models_called(client) == ["model-a:free"] * 3 + ["model-b:free"]


def test_all_models_down_raises_after_retries(client):
    client._session.post.side_effect = requests.ConnectionError("offline")
    with pytest.raises(RuntimeError, match="connection problem"):
        chat(client)
    assert len(models_called(client)) == 6          # 3 tries x 2 models


def test_rate_limit_skips_straight_to_next_model(client):
    client._session.post.side_effect = [MagicMock(status_code=429, text="slow down"), ok("b")]
    assert chat(client) == "b"
    assert models_called(client) == ["model-a:free", "model-b:free"]


def test_invalid_key_fails_immediately(client):
    client._session.post.return_value = MagicMock(status_code=401, text="bad key")
    with pytest.raises(RuntimeError, match="invalid or missing"):
        chat(client)
    assert len(models_called(client)) == 1


def test_get_client_initialises_itself_after_the_module_global_is_reset(monkeypatch):
    """Streamlit re-imports edited modules (resetting _instance) while its
    cache_resource still says the client exists; get_client() must not fail then."""
    import services.llm_client as llm

    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setenv("OPENROUTER_MODEL", "model-a:free")
    monkeypatch.setattr(llm, "_instance", None)

    c = llm.get_client()
    assert isinstance(c, OpenRouterClient) and c._model_id == "model-a:free"
    assert llm.get_client() is c                    # created once, then reused
