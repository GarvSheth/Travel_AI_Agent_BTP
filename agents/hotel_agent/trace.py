"""Terminal trace of the agent workflows: the input, every node's output, the outcome.

``traced(name, node, prefix)`` is shared by the hotel and itinerary agents.

Printing only; nothing here changes the workflow. Large values are summarised
(the raw hotel list can hold up to HOTEL_SEARCH_LIMIT records).
"""
from __future__ import annotations

import functools
from typing import Any, Callable

from langgraph.errors import GraphInterrupt

_RULE = "─" * 70
_MAX_CHARS = 300
_PREVIEW = 3


def _short(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= _MAX_CHARS else text[:_MAX_CHARS] + "…"


def _fmt(key: str, value: Any) -> str:
    """One readable line for a state value."""
    if key == "hotels" and isinstance(value, list):
        names = ", ".join(str(h.get("name")) for h in value[:_PREVIEW])
        more = f", … (+{len(value) - _PREVIEW} more)" if len(value) > _PREVIEW else ""
        return f"{len(value)} hotel(s) found: {names}{more}"
    if key == "facilities" and isinstance(value, dict):
        return f"{len(value)} facility names loaded"
    if key == "weather" and isinstance(value, list):
        return "; ".join(f"{w.get('date')}: {w.get('condition')}" for w in value) or "[]"
    if key in ("plan", "itinerary") and isinstance(value, dict):
        days = value.get("days") or []
        acts = sum(len(d.get(p) or []) for d in days for p in ("morning", "afternoon", "evening"))
        return f"{len(days)} day(s), {acts} activities"
    if key == "hotel_prices" and isinstance(value, dict):
        rows = []
        for hid, p in value.items():
            fit = p.get("budget") or {}
            price = (f"{p['price_total']:,.0f} {p.get('price_currency') or ''}"
                     if p.get("price_total") is not None else "not verified")
            rows.append(f"\n        {hid}: {price} · budget {fit.get('status', '?')}")
        return "".join(rows) or "{}"
    if key in ("ranked_hotels", "recommended_hotels") and isinstance(value, list):
        if not value:
            return "[]"
        rows = []
        for h in value:
            name = h.get("name") or h.get("hotel_name")
            extra = [f"score {h.get('match_score')}"]
            if h.get("stars") is not None:
                extra.append(f"{h['stars']:g}★")
            if h.get("distance_km") is not None:
                extra.append(f"{h['distance_km']} km")
            rows.append(f"\n        #{h.get('rank')} {name} ({', '.join(extra)})")
        return "".join(rows)
    return _short(value)


def _lines(values: dict) -> list[str]:
    return [f"    {k:24} = {_fmt(k, v)}" for k, v in values.items()]


def print_input(thread_id: str, state: dict) -> None:
    shown = {k: v for k, v in state.items() if v not in (None, [], {}, "")}
    print("\n".join(["", _RULE, f"[hotel_agent] START  thread={thread_id}", "  input:",
                     *_lines(shown)]), flush=True)


def print_resume(thread_id: str, answer: Any) -> None:
    print("\n".join(["", _RULE, f"[hotel_agent] RESUME thread={thread_id}",
                     f"  user answer: {answer!r}"]), flush=True)


def traced(name: str, node: Callable[[dict], dict],
           prefix: str = "hotel_agent") -> Callable[[dict], dict]:
    """Wrap a node so its output (or the question it pauses on) is printed."""

    @functools.wraps(node)
    def run(state: dict) -> dict:
        try:
            update = node(state)
        except GraphInterrupt as exc:
            questions = [getattr(i, "value", i) for i in (exc.args[0] if exc.args else [])]
            for q in questions:
                q = q if isinstance(q, dict) else {"question": q}
                options = f"  options={q['options']}" if q.get("options") else ""
                print(f"[{prefix}] ⏸ {name}: waiting for the user "
                      f"({q.get('kind', 'text')}): {q.get('question')!r}{options}", flush=True)
            raise
        except Exception as exc:
            print(f"[{prefix}] ✗ {name} failed: {type(exc).__name__}: {exc}", flush=True)
            raise
        lines = [f"[{prefix}] ▶ {name}"]
        lines += _lines(update or {}) or ["    (no changes)"]
        print("\n".join(lines), flush=True)
        return update

    return run


def print_outcome(outcome) -> None:
    lines = [f"[hotel_agent] OUTCOME status={outcome.status}"]
    if outcome.needs_input:
        lines.append(f"  question ({outcome.input_kind}): {outcome.question!r}")
    elif outcome.error:
        lines.append(f"  error: {outcome.error}")
    elif outcome.result is not None:
        r = outcome.result
        if r.location:
            lines.append(f"  location: {r.location.label} ({r.location.source}) "
                         f"{r.location.latitude:.5f},{r.location.longitude:.5f}")
        lines.append(f"  candidates found: {r.candidates_found}")
        for h in r.hotels:
            price = (f"{h.price_total:,.0f} {h.price_currency or ''} verified"
                     if h.price_total is not None else "price not verified")
            fit = (h.budget or {}).get("status", "?")
            lines.append(f"  #{h.rank} {h.name} · score {h.match_score} · "
                         f"{h.stars if h.stars is not None else '?'}★ · "
                         f"rating {h.guest_rating if h.guest_rating is not None else '?'} · "
                         f"{h.distance_km if h.distance_km is not None else '?'} km · "
                         f"{price} · budget {fit}")
            if h.explanation:
                lines.append(f"      why: {h.explanation}")
        for w in r.warnings:
            lines.append(f"  warning: {w}")
        if r.stay:
            lines.append(f"  stay: {r.stay.check_in} → {r.stay.check_out}, "
                         f"{r.stay.adults} adult(s), {r.stay.rooms} room(s), {r.stay.currency}")
    lines.append(_RULE)
    print("\n".join(lines), flush=True)
