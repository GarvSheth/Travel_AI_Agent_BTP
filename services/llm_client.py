"""
LLM client (Gemini or OpenRouter, chosen by the LLM_PROVIDER env var).

Usage:
    initialize_client(api_key)   # optional at startup; get_client() creates it from env
    client = get_client()        # call in any node
    resp = client.chat(messages, system, tools)
    resp.text          # assistant text
    resp.tool_calls    # [{"name": str, "input": dict}]
"""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Optional

from config.settings import (
    MAX_TOKENS,
    OPENROUTER_NETWORK_RETRIES,
    OPENROUTER_REASONING_MAX_TOKENS,
)

_log = logging.getLogger(__name__)


class LLMResponse:
    def __init__(self, text: str, tool_calls: list[dict]):
        self.text = text
        self.tool_calls = tool_calls  # [{"name": str, "input": dict}]

    def get_tool_call(self, name: str) -> Optional[dict]:
        for tc in self.tool_calls:
            if tc["name"] == name:
                return tc["input"]
        return None


class LLMClient(ABC):
    @abstractmethod
    def chat(
        self,
        messages: list[dict],
        system: str = "",
        tools: Optional[list[dict]] = None,
    ) -> LLMResponse: ...

    @abstractmethod
    def structured_output(
        self, messages: list[dict], system: str = "", schema: Optional[dict] = None
    ) -> str: ...


# ── Gemini (google-genai SDK) ─────────────────────────────────────────────────

class GeminiClient(LLMClient):
    def __init__(self, api_key: str, model_id: str):
        from google import genai
        from google.genai import types
        # Without a timeout an overloaded model hangs the request forever.
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=30_000)
        )
        self._model_id = model_id

    # ── Schema helpers ────────────────────────────────────────────────────────

    def _build_schema(self, schema_dict: dict):
        from google.genai import types
        TYPE_MAP = {
            "string": types.Type.STRING,   "STRING": types.Type.STRING,
            "integer": types.Type.INTEGER, "INTEGER": types.Type.INTEGER,
            "number": types.Type.NUMBER,   "NUMBER": types.Type.NUMBER,
            "boolean": types.Type.BOOLEAN, "BOOLEAN": types.Type.BOOLEAN,
            "array": types.Type.ARRAY,     "ARRAY": types.Type.ARRAY,
            "object": types.Type.OBJECT,   "OBJECT": types.Type.OBJECT,
        }
        kwargs: dict = {}
        if "type" in schema_dict:
            kwargs["type"] = TYPE_MAP.get(schema_dict["type"], types.Type.STRING)
        if "description" in schema_dict:
            kwargs["description"] = schema_dict["description"]
        if "enum" in schema_dict:
            kwargs["enum"] = schema_dict["enum"]
        if "required" in schema_dict:
            kwargs["required"] = schema_dict["required"]
        if "properties" in schema_dict:
            kwargs["properties"] = {
                k: self._build_schema(v) for k, v in schema_dict["properties"].items()
            }
        if "items" in schema_dict:
            kwargs["items"] = self._build_schema(schema_dict["items"])
        return types.Schema(**kwargs)

    def _build_tools(self, tools: list[dict]):
        from google.genai import types
        declarations = []
        for t in tools:
            declarations.append(types.FunctionDeclaration(
                name=t["name"],
                description=t.get("description", ""),
                parameters=self._build_schema(t.get("input_schema", {})),
            ))
        return [types.Tool(function_declarations=declarations)]

    def _build_contents(self, messages: list[dict]):
        """Convert message history to Gemini Contents, enforcing strict role alternation.

        Gemini requires: roles must alternate user/model. Consecutive same-role
        messages are merged into one Content with multiple text parts.
        Empty content is skipped to avoid API rejection.
        """
        from google.genai import types

        normalised: list[tuple[str, str]] = []  # (gemini_role, text)
        for m in messages:
            role = "model" if m["role"] == "assistant" else "user"
            content = m.get("content", "") or ""
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("text")
                )
            text = str(content).strip()
            if not text:
                continue  # skip empty messages — Gemini rejects empty parts
            if normalised and normalised[-1][0] == role:
                # Merge consecutive same-role messages
                normalised[-1] = (role, normalised[-1][1] + "\n" + text)
            else:
                normalised.append((role, text))

        return [
            types.Content(role=role, parts=[types.Part(text=text)])
            for role, text in normalised
        ]

    def _extract_response(self, response) -> tuple[str, list[dict]]:
        """Pull text and tool_calls out of a Gemini GenerateContentResponse."""
        text = ""
        tool_calls: list[dict] = []

        # Primary path: convenience accessors
        try:
            for fn_call in (response.function_calls or []):
                args = dict(fn_call.args) if fn_call.args else {}
                tool_calls.append({"name": fn_call.name, "input": args})
        except Exception:
            pass

        try:
            if response.text:
                text = response.text
        except Exception:
            pass

        # Fallback: iterate parts manually
        if not text and not tool_calls and response.candidates:
            candidate = response.candidates[0]
            finish = getattr(candidate, "finish_reason", None)
            # finish_reason 2 = MAX_TOKENS, 3 = SAFETY — surface these clearly
            if finish and str(finish) not in ("FinishReason.STOP", "1", "STOP"):
                raise RuntimeError(
                    f"Gemini response stopped unexpectedly: finish_reason={finish}. "
                    "Check safety settings or reduce prompt length."
                )
            for part in candidate.content.parts:
                if getattr(part, "text", None):
                    text = part.text
                fc = getattr(part, "function_call", None)
                if fc and getattr(fc, "name", None):
                    tool_calls.append({
                        "name": fc.name,
                        "input": dict(fc.args) if fc.args else {},
                    })

        return text, tool_calls

    # ── Public interface ──────────────────────────────────────────────────────

    def chat(self, messages, system="", tools=None) -> LLMResponse:
        from google.genai import types

        contents = self._build_contents(messages)
        cfg_kwargs: dict = {}
        if system:
            cfg_kwargs["system_instruction"] = system
        if tools:
            cfg_kwargs["tools"] = self._build_tools(tools)

        try:
            response = self._client.models.generate_content(
                model=self._model_id,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs) if cfg_kwargs else None,
            )
        except Exception as exc:
            _raise_gemini_error(exc)

        text, tool_calls = self._extract_response(response)
        return LLMResponse(text=text, tool_calls=tool_calls)

    def structured_output(self, messages, system="", schema: Optional[dict] = None) -> str:
        from google.genai import types

        contents = self._build_contents(messages)
        cfg_kwargs: dict = {
            "system_instruction": (system or "") + "\n\nReturn ONLY valid JSON. No markdown, no prose.",
            "response_mime_type": "application/json",
        }
        if schema is not None:
            try:
                cfg_kwargs["response_schema"] = self._build_schema(schema)
            except Exception:
                pass  # schema build failure is non-fatal — fall back to prompt-only JSON mode
        try:
            response = self._client.models.generate_content(
                model=self._model_id,
                contents=contents,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
        except Exception as exc:
            _raise_gemini_error(exc)

        text = ""
        try:
            text = response.text or ""
        except Exception:
            if response.candidates:
                for part in response.candidates[0].content.parts:
                    if getattr(part, "text", None):
                        text = part.text
                        break
        text = text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return text.strip()


def _raise_gemini_error(exc: Exception) -> None:
    """Re-raise Gemini API errors with actionable messages."""
    msg = str(exc)
    if "API_KEY_INVALID" in msg or "PermissionDenied" in msg or "403" in msg:
        raise RuntimeError(
            "Gemini API key is invalid or missing. "
            "Set GEMINI_API_KEY in your .env file."
        ) from exc
    if "ResourceExhausted" in msg or "429" in msg or "quota" in msg.lower():
        raise RuntimeError(
            "Gemini rate limit or quota exceeded. "
            "Wait a moment or check https://aistudio.google.com for quota details."
        ) from exc
    if "NOT_FOUND" in msg or "404" in msg:
        raise RuntimeError(
            f"Gemini model not found. Check GEMINI_MODEL in your .env — "
            "recommended model: gemini-3.5-flash-lite"
        ) from exc
    raise RuntimeError(f"Gemini API error: {exc}") from exc


# ── OpenRouter (OpenAI-compatible chat completions) ──────────────────────────

class OpenRouterClient(LLMClient):
    """Sends max_tokens explicitly: without it OpenRouter reserves the model maximum
    and free/low-credit keys fail with HTTP 402.

    ``model_id`` may be a comma-separated list: on a rate limit / credit / upstream
    error the next model is tried (free models are frequently rate-limited).
    """

    URL = "https://openrouter.ai/api/v1/chat/completions"
    _RETRYABLE = {402, 408, 429, 500, 502, 503, 504}

    def __init__(self, api_key: str, model_id: str, timeout: int = 60):
        import requests
        self._session = requests.Session()
        self._session.headers.update({
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": "AI Travel Agent",
        })
        self._model_ids = [m.strip() for m in model_id.split(",") if m.strip()]
        if not self._model_ids:
            raise RuntimeError("OPENROUTER_MODEL is empty.")
        self._model_id = self._model_ids[0]
        self._timeout = timeout

    @staticmethod
    def _build_messages(messages: list[dict], system: str) -> list[dict]:
        out: list[dict] = []
        if system:
            out.append({"role": "system", "content": system})
        for m in messages:
            role = "assistant" if m["role"] == "assistant" else "user"
            content = m.get("content", "") or ""
            if isinstance(content, list):
                content = " ".join(
                    b.get("text", "") for b in content
                    if isinstance(b, dict) and b.get("text")
                )
            text = str(content).strip()
            if not text:
                continue
            if out and out[-1]["role"] == role:
                out[-1]["content"] += "\n" + text
            else:
                out.append({"role": role, "content": text})
        return out

    @staticmethod
    def _build_tools(tools: list[dict]) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": t["name"],
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                },
            }
            for t in tools
        ]

    def _post(self, payload: dict) -> dict:
        """POST to each configured model in turn until one answers.

        Network drops (connection reset, broken chunked reply, timeout) are retried on
        the same model first, with a short pause; HTTP errors such as 429/402/5xx move
        straight on to the next model.
        """
        import time

        last_exc: Optional[Exception] = None
        for model in self._model_ids:
            for attempt in range(OPENROUTER_NETWORK_RETRIES + 1):
                try:
                    return self._post_once({**payload, "model": model})
                except _NetworkOpenRouterError as exc:
                    last_exc = exc
                    if attempt < OPENROUTER_NETWORK_RETRIES:
                        delay = 2 ** attempt
                        _log.warning("%s; retrying %s in %ss (%d/%d)", exc, model, delay,
                                     attempt + 1, OPENROUTER_NETWORK_RETRIES)
                        time.sleep(delay)
                except _RetryableOpenRouterError as exc:
                    last_exc = exc
                    _log.warning("%s; trying the next model.", exc)
                    break
        raise RuntimeError(str(last_exc)) from last_exc

    def _post_once(self, payload: dict) -> dict:
        import requests
        model = payload["model"]
        try:
            resp = self._session.post(self.URL, json=payload, timeout=self._timeout)
        except (requests.Timeout, requests.ConnectionError,
                requests.exceptions.ChunkedEncodingError) as exc:
            raise _NetworkOpenRouterError(
                f"OpenRouter connection problem ({model}): {type(exc).__name__}") from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"OpenRouter request failed: {exc}") from exc
        if resp.status_code != 200:
            self._raise(resp.status_code, resp.text, model)
        try:
            data = resp.json()
        except ValueError as exc:            # truncated / non-JSON body
            raise _NetworkOpenRouterError(
                f"OpenRouter sent an unreadable reply ({model})") from exc
        if "error" in data:
            self._raise(data["error"].get("code", 0), str(data["error"]), payload["model"])
        if not data.get("choices"):
            raise _RetryableOpenRouterError(f"OpenRouter returned no choices ({payload['model']}): {data}")
        choice = data["choices"][0]
        msg = choice.get("message") or {}
        if (choice.get("finish_reason") == "length"
                and not msg.get("content") and not msg.get("tool_calls")):
            raise _RetryableOpenRouterError(
                f"OpenRouter model {payload['model']} ran out of tokens before answering."
            )
        return choice

    def _raise(self, status, body: str, model: str) -> None:
        try:
            _raise_openrouter_error(int(status), body)
        except RuntimeError as exc:
            if int(status or 0) in self._RETRYABLE:
                raise _RetryableOpenRouterError(f"{exc} [model: {model}]") from None
            raise

    def chat(self, messages, system="", tools=None) -> LLMResponse:
        import json
        payload: dict = {
            "model": self._model_id,
            "max_tokens": MAX_TOKENS,
            # Thinking models otherwise spend the whole max_tokens on reasoning
            # and return empty content (finish_reason "length").
            "reasoning": {"max_tokens": OPENROUTER_REASONING_MAX_TOKENS},
            "messages": self._build_messages(messages, system),
        }
        if tools:
            payload["tools"] = self._build_tools(tools)
        choice = self._post(payload)
        msg = choice.get("message") or {}
        tool_calls: list[dict] = []
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            args = fn.get("arguments") or "{}"
            try:
                parsed = json.loads(args) if isinstance(args, str) else dict(args)
            except json.JSONDecodeError:
                parsed = {}
            tool_calls.append({"name": fn.get("name", ""), "input": parsed})
        return LLMResponse(text=msg.get("content") or "", tool_calls=tool_calls)

    def structured_output(self, messages, system="", schema: Optional[dict] = None) -> str:
        payload: dict = {
            "model": self._model_id,
            "max_tokens": MAX_TOKENS,
            # Thinking models otherwise spend the whole max_tokens on reasoning
            # and return empty content (finish_reason "length").
            "reasoning": {"max_tokens": OPENROUTER_REASONING_MAX_TOKENS},
            "messages": self._build_messages(
                messages, (system or "") + "\n\nReturn ONLY valid JSON. No markdown, no prose."
            ),
        }
        if schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "response", "strict": False, "schema": schema},
            }
        else:
            payload["response_format"] = {"type": "json_object"}
        choice = self._post(payload)
        text = ((choice.get("message") or {}).get("content") or "").strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        return text.strip()


class _RetryableOpenRouterError(RuntimeError):
    """Error worth retrying on the next model in the fallback list."""


class _NetworkOpenRouterError(_RetryableOpenRouterError):
    """Transient network failure: retried on the same model before moving on."""


def _raise_openrouter_error(status: int, body: str) -> None:
    if status in (401, 403):
        raise RuntimeError(
            "OpenRouter API key is invalid or missing. Set OPENROUTER_API_KEY in your .env file."
        )
    if status == 402:
        raise RuntimeError("OpenRouter account has insufficient credits for this model.")
    if status == 429:
        raise RuntimeError("OpenRouter rate limit exceeded. Wait a moment and retry.")
    if status in (400, 404) and "model" in body.lower():
        raise RuntimeError(
            f"OpenRouter rejected the model. Check OPENROUTER_MODEL in your .env. Details: {body}"
        )
    raise RuntimeError(f"OpenRouter API error ({status}): {body}")





# ── Singleton ────────────────────────────────────────────────────────────────

_instance: Optional[LLMClient] = None


def active_provider() -> str:
    """'gemini' or 'openrouter', from LLM_PROVIDER (falls back to config default)."""
    import os
    from config.settings import LLM_PROVIDER
    return (os.getenv("LLM_PROVIDER") or LLM_PROVIDER).strip().lower()


def api_key_env_var(provider: Optional[str] = None) -> str:
    return "OPENROUTER_API_KEY" if (provider or active_provider()) == "openrouter" else "GEMINI_API_KEY"


def provider_api_key() -> str:
    import os
    return os.getenv(api_key_env_var(), "")


def initialize_client(api_key: str = "") -> None:
    """Create the client for the active provider. ``api_key`` overrides the env key."""
    global _instance
    import os
    from config.settings import GEMINI_MODEL_ID, OPENROUTER_MODEL_ID
    provider = active_provider()
    key = api_key or provider_api_key()
    if provider == "openrouter":
        model_id = os.getenv("OPENROUTER_MODEL") or OPENROUTER_MODEL_ID
        _instance = OpenRouterClient(api_key=key, model_id=model_id)
    elif provider == "gemini":
        model_id = os.getenv("GEMINI_MODEL", GEMINI_MODEL_ID)
        _instance = GeminiClient(api_key=key, model_id=model_id)
    else:
        raise RuntimeError(f"Unknown LLM_PROVIDER '{provider}'. Use 'gemini' or 'openrouter'.")


def get_client() -> LLMClient:
    """The process-wide client, created from the env (provider + key) on first use.

    Lazy so a module reload (Streamlit re-imports edited files and resets ``_instance``
    while its ``cache_resource`` still says the client was initialised), a background
    thread, or any path that runs before startup still gets a working client.
    """
    if _instance is None:
        initialize_client()
    return _instance
