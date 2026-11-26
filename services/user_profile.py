"""The user's learned profile and travel companions, kept in their `users` document.

Nobody types the profile in. After a trip chat's details are complete,
``learn_from_conversation`` asks the LLM what that chat says about the user, and
saves it as ``users.profile`` and ``users.companions``:

- **Facts:** lasting things only: usual departure point, food habits, interests,
  pace, hotel taste and accessibility needs.
- **Companions:** the people they travel with (name, relation, age).

Guards against guessing:

- Every fact needs a quote: the user's own words, found in their messages of that
  chat. Anything else is dropped.
- One trip's details are never learned: no budget, number of travellers, dates or
  destination.
- Personal needs (food, accessibility) count from the first mention. Habits
  (departure point, interests, pace, hotel taste) count once they show up in a
  second chat, or right away when stated as lasting ("I live in Pune").
- Each chat is read once (``profile.learned_from``), so re-running changes nothing.
- One-value facts (departure point, pace, hotel stars): a lasting statement wins,
  else the value from the most chats, newest on a tie (``_pick_single``).

``profile_context`` turns the confirmed part into the short dict the agents get at
the start of a chat. It holds background and defaults only; the chat itself always
wins.
"""
from __future__ import annotations

import json
import logging
import threading
from datetime import date, datetime, timezone
from typing import Any, Optional

from models.user import (
    SINGLE_VALUE_CATEGORIES,
    Companion,
    ProfileFact,
    User,
    UserProfile,
)

log = logging.getLogger(__name__)
# read-merge-write of a user's profile happens under this lock (the learner runs in a
# background thread while the chat may record a star choice)
_update_lock = threading.Lock()

CATEGORIES = ["usual_departure_point", "food", "interest", "pace", "hotel", "hotel_stars",
              "accessibility"]
MAX_QUOTES = 5
MAX_VALUE_LEN = 80
_SELF_WORDS = {"me", "myself", "self", "i", "user", "the user"}
# one word per relation, so "mom" in one chat and "mother" in the next is one person
_RELATIONS = {"mom": "mother", "mum": "mother", "mummy": "mother", "mommy": "mother",
              "maa": "mother", "ma": "mother", "dad": "father", "papa": "father",
              "daddy": "father", "hubby": "husband", "spouse": "partner",
              "grandma": "grandmother", "granny": "grandmother", "nani": "grandmother",
              "dadi": "grandmother", "grandpa": "grandfather", "nana": "grandfather",
              "dada": "grandfather", "bro": "brother", "sis": "sister"}

LEARN_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "category": {"type": "string", "enum": CATEGORIES},
                    "value": {"type": "string"},
                    "explicit": {"type": "boolean"},
                    "quote": {"type": "string"},
                },
                "required": ["category", "value", "explicit", "quote"],
            },
        },
        "companions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "relation": {"type": "string"},
                    "age": {"type": "string"},
                    "quote": {"type": "string"},
                    "notes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {"text": {"type": "string"},
                                           "quote": {"type": "string"}},
                            "required": ["text", "quote"],
                        },
                    },
                },
                "required": ["name", "relation", "age", "quote", "notes"],
            },
        },
    },
    "required": ["facts", "companions"],
}

_SYSTEM = """You read a travel-planning chat and note LASTING facts about the user
(the person typing) and the people they travel with, for their profile.
Today's date is {today}.

Already in their profile: {known}

Return {{"facts": [...], "companions": [...]}}.

facts: one item per lasting fact the USER stated about THEMSELVES:
- usual_departure_point: the city they live in or usually travel from. When they say
  so as a habit ("I live in Pune", "we always fly from Delhi") set explicit=true.
  The origin of THIS trip ("from Delhi to Goa") is also returned, with explicit=false.
- food: diet or allergies ("vegetarian", "Jain food", "allergic to peanuts").
- interest: things they enjoy ("history", "street food", "trekking").
- pace: "relaxed" or "packed", only when they describe how they like to travel.
- hotel_stars: the hotel star category they usually choose, as "4-star" or
  "4-star, 5-star", only when stated as a habit or for this trip ("we always take 4 star",
  "a 4-star hotel"). explicit=true only for a habit.
- hotel: other lasting hotel taste ("pool", "near the city centre"); never stars.
- accessibility: needs like "wheelchair access", "can't walk long distances".
value: short, standard English; correct spelling of places ("banglore" -> "Bangalore").
explicit: true only when stated as always / usually / generally true.

companions: one item per person who travels WITH the user (on this trip, or who the
user says usually comes along). Not people who are mentioned but not coming.
- name: their first name as written, or "" if not given ("my wife" -> "").
- relation: to the user, lowercase ("wife", "mother", "friend", "son"), or "".
- age: digits only if stated ("she is 28" -> "28"), else "".
- notes: that person's OWN lasting needs, each {{"text", "quote"}}: diet ("vegan"),
  mobility ("can't walk long distances"), health. [] when none.
Never include the user themselves.

quote: the exact words copied from ONE of the user's messages that state it. Items
whose quote is not in the user's messages are discarded.

RULES:
1. Never guess. Only what the user actually said. No values from the assistant's
   questions, and nothing inferred from a destination or a name.
2. NEVER return trip details: budget, number of travellers, dates, trip length,
   destination, or anything only about this one trip.
3. A need of a companion goes in THAT companion's notes, never in facts ("my mom can't
   walk far" -> mother's notes, not accessibility). "We are all vegetarian" is food for
   the user and a note for each companion.
4. Return empty lists when there is nothing. Raw JSON only."""


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _squash(text: Any) -> str:
    return " ".join(str(text or "").lower().split())


def _key(text: Optional[str]) -> str:
    return _squash(text).strip(" .")


# ── LLM output -> checked items ──────────────────────────────────────────────

def parse_learned(data: dict, user_messages: list[str]) -> tuple[list[dict], list[dict]]:
    """Keep only well-formed items whose quote is in one of the user's own messages."""
    said = [_squash(m) for m in user_messages if m]

    def quoted(item: dict) -> Optional[str]:
        quote = str(item.get("quote") or "").strip()
        return quote if quote and any(_squash(quote) in m for m in said) else None

    facts = []
    for item in data.get("facts") or []:
        if not isinstance(item, dict):
            continue
        category, value = item.get("category"), str(item.get("value") or "").strip()
        quote = quoted(item)
        if category not in CATEGORIES or not value or len(value) > MAX_VALUE_LEN or not quote:
            continue
        facts.append({"category": category, "value": value,
                      "explicit": item.get("explicit") is True, "quote": quote})

    companions = []
    for item in data.get("companions") or []:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip() or None
        relation = _key(item.get("relation")) or None
        relation = _RELATIONS.get(relation, relation)
        quote = quoted(item)
        if not quote or not (name or relation):
            continue
        if _key(name) in _SELF_WORDS or relation in _SELF_WORDS:
            continue
        try:
            age = int(str(item.get("age") or "").strip())
        except ValueError:
            age = None
        if age is not None and not 0 <= age <= 120:
            age = None
        notes = []
        for note in item.get("notes") or []:
            text = str((note or {}).get("text") or "").strip() if isinstance(note, dict) else ""
            if text and len(text) <= MAX_VALUE_LEN and quoted(note) and text not in notes:
                notes.append(text)
        companions.append({"name": name, "relation": relation, "age": age, "quote": quote,
                           "notes": notes})
    return facts, companions


# ── merging (pure) ───────────────────────────────────────────────────────────

def _add_source(item, quote: str, conversation_id: str, now: datetime) -> None:
    if quote not in item.quotes:
        item.quotes = (item.quotes + [quote])[-MAX_QUOTES:]
    if conversation_id not in item.conversation_ids:
        item.conversation_ids.append(conversation_id)
    item.updated_at = now


def _find_companion(companions: list[Companion], name: Optional[str],
                    relation: Optional[str]) -> Optional[Companion]:
    if name:
        same = [c for c in companions if _key(c.name) == _key(name)]
        if same:
            return same[0]
        nameless = [c for c in companions if not c.name and relation and c.relation == relation]
        return nameless[0] if len(nameless) == 1 else None
    same_relation = [c for c in companions if relation and c.relation == relation]
    return same_relation[0] if len(same_relation) == 1 else None


def merge_learned(profile: UserProfile, companions: list[Companion], facts: list[dict],
                  people: list[dict], conversation_id: str, *, now: Optional[datetime] = None,
                  mark_read: bool = True) -> tuple[UserProfile, list[Companion], list[str]]:
    """Apply one chat's checked items. Returns the new profile, companions and a list
    of human-readable changes. Running it again for the same chat changes nothing."""
    now = now or _now()
    profile = profile.model_copy(deep=True)
    companions = [c.model_copy(deep=True) for c in companions]
    changes: list[str] = []

    for f in facts:
        existing = next((x for x in profile.facts if x.category == f["category"]
                         and _key(x.value) == _key(f["value"])), None)
        if existing is None:
            existing = ProfileFact(category=f["category"], value=f["value"],
                                   first_learned_at=now, updated_at=now)
            profile.facts.append(existing)
            changes.append(f"new {f['category']}: {f['value']}")
        was_confirmed = existing.confirmed
        existing.explicit = existing.explicit or f["explicit"]
        _add_source(existing, f["quote"], conversation_id, now)
        if existing.confirmed and not was_confirmed and existing.conversation_ids != [conversation_id]:
            changes.append(f"confirmed {f['category']}: {existing.value}")

    for p in people:
        match = _find_companion(companions, p["name"], p["relation"])
        if match is None:
            if not p["name"] and any(c.relation == p["relation"] for c in companions):
                continue            # "my friend" with several friends saved: can't tell who
            match = Companion(name=p["name"], relation=p["relation"], created_at=now,
                              updated_at=now)
            companions.append(match)
            changes.append("new companion: " + match.label(now.date()))
        elif p["name"] and not match.name:
            match.name = p["name"]
            changes.append(f"named companion: {p['name']} ({p['relation']})")
        if p["relation"] and match.relation != p["relation"]:
            match.relation = p["relation"]
        if p["age"] is not None and p["age"] != match.age_on(now.date()):
            match.age, match.age_stated_on = p["age"], now.date().isoformat()
            changes.append(f"age of {match.name or match.relation}: {p['age']}")
        for note in p.get("notes") or []:
            if _key(note) not in {_key(n) for n in match.notes}:
                match.notes.append(note)
                changes.append(f"{match.name or match.relation}: {note}")
        _add_source(match, p["quote"], conversation_id, now)

    if mark_read and conversation_id not in profile.learned_from:
        profile.learned_from.append(conversation_id)
    profile.updated_at = now
    return profile, companions, changes


# ── what the agents get ──────────────────────────────────────────────────────

_LIST_KEYS = {"food": "food", "interest": "interests", "hotel": "hotel",
              "accessibility": "accessibility"}


def _pick_single(facts) -> Optional[ProfileFact]:
    """Which value of a one-value category (departure point, pace, hotel stars) to use.

    1. Stated as lasting ("I live in Pune") always wins; the newest such statement if
       there are several (they moved).
    2. Otherwise the value from the most chats.
    3. Ties: the most recently used.
    """
    facts = list(facts)
    explicit = [f for f in facts if f.explicit]
    if explicit:
        return max(explicit, key=lambda f: f.updated_at)
    return max(facts, key=lambda f: (len(f.conversation_ids), f.updated_at), default=None)


def profile_context(profile: UserProfile, companions: list[Companion],
                    today: Optional[date] = None) -> dict:
    """Confirmed facts and companions as a small dict ({} when nothing is known)."""
    today = today or date.today()
    confirmed = [f for f in profile.facts if f.confirmed]
    ctx: dict[str, Any] = {}
    for category in SINGLE_VALUE_CATEGORIES:
        chosen = _pick_single(f for f in confirmed if f.category == category)
        if chosen is not None:
            ctx[category] = chosen.value
    for category, key in _LIST_KEYS.items():
        values = [f.value for f in confirmed if f.category == category]
        if values:
            ctx[key] = values
    if companions:
        ctx["companions"] = [{"name": c.name, "relation": c.relation, "age": c.age_on(today),
                              "notes": list(c.notes), "label": c.label(today),
                              "summary": c.summary(today)} for c in companions]
    return ctx


def describe_context(ctx: dict) -> str:
    """One line for prompts and the terminal, e.g. "departs from Ahmedabad; food: veg"."""
    parts = []
    if ctx.get("usual_departure_point"):
        parts.append(f"usually departs from {ctx['usual_departure_point']}")
    for key, label in (("food", "food"), ("interests", "likes"), ("hotel", "hotel taste"),
                       ("accessibility", "needs")):
        if ctx.get(key):
            parts.append(f"{label}: {', '.join(ctx[key])}")
    if ctx.get("pace"):
        parts.append(f"pace: {ctx['pace']}")
    if ctx.get("hotel_stars"):
        parts.append(f"usually stays in {ctx['hotel_stars']} hotels")
    if ctx.get("companions"):
        parts.append("travels with: " + ", ".join(c["summary"] for c in ctx["companions"]))
    return "; ".join(parts)


# ── MongoDB (the user's own document) ────────────────────────────────────────

def load_user_profile(db, user_id) -> tuple[UserProfile, list[Companion]]:
    doc = db[User.collection_name].find_one({"_id": user_id},
                                            {"profile": 1, "companions": 1}) or {}
    return (UserProfile.model_validate(doc.get("profile") or {}),
            [Companion.model_validate(c) for c in doc.get("companions") or []])


def _save(db, user_id, profile: UserProfile, companions: list[Companion]) -> None:
    db[User.collection_name].update_one(
        {"_id": user_id},
        {"$set": {"profile": profile.model_dump(),
                  "companions": [c.model_dump() for c in companions]}})


def load_context(db, user_id, today: Optional[date] = None) -> dict:
    profile, companions = load_user_profile(db, user_id)
    return profile_context(profile, companions, today)


def _user_messages(history: list[dict]) -> list[str]:
    return [str(m.get("content") or "") for m in history if m.get("role") == "user"]


def learn_from_conversation(db, user_id, conversation_id, history: list[dict], *,
                            llm=None, today: Optional[date] = None) -> list[str]:
    """Read one finished trip chat into the user's profile (once per chat).

    ``history``: [{"role": "user"|"assistant", "content": str}]. Returns the changes.
    Raises on LLM / database failure (callers in the app log it and move on).
    """
    conversation_id = str(conversation_id)
    profile, companions = load_user_profile(db, user_id)
    if conversation_id in profile.learned_from:
        return []
    if llm is None:
        from services.llm_client import get_client
        llm = get_client()

    today = today or date.today()
    known = profile_context(profile, companions, today)
    transcript = "\n".join(f"{m['role']}: {m['content']}" for m in history)
    raw = llm.structured_output(
        messages=[{"role": "user", "content": transcript}],
        system=_SYSTEM.format(today=today.isoformat(),
                              known=json.dumps(known, ensure_ascii=False) if known else "(nothing)"),
        schema=LEARN_SCHEMA)
    data = json.loads(raw) if raw else {}
    facts, people = parse_learned(data if isinstance(data, dict) else {}, _user_messages(history))
    with _update_lock:                       # re-read: something may have changed meanwhile
        profile, companions = load_user_profile(db, user_id)
        if conversation_id in profile.learned_from:
            return []
        profile, companions, changes = merge_learned(profile, companions, facts, people,
                                                     conversation_id)
        _save(db, user_id, profile, companions)
    print(f"\n[profile] learned from chat {conversation_id}: "
          + ("; ".join(changes) or "nothing new"), flush=True)
    return changes


def learn_in_background(db, user_id, conversation_id, history: list[dict]) -> threading.Thread:
    """Run the learner without holding up the chat; failures are only logged."""
    def run():
        try:
            learn_from_conversation(db, user_id, conversation_id, history)
        except Exception:
            log.warning("Could not update the profile from chat %s.", conversation_id,
                        exc_info=True)
    thread = threading.Thread(target=run, name=f"profile-{conversation_id}", daemon=True)
    thread.start()
    return thread


def record_star_choice(db, user_id, conversation_id, stars: list[float]) -> list[str]:
    """The user picked hotel star categories in this chat (an explicit choice, so no LLM).

    Counts like any habit: used once it shows up in a second chat. "No preference"
    ([]) records nothing.
    """
    from schemas.trip_schema import format_star_categories
    if not stars:
        return []
    value = format_star_categories(stars)
    fact = {"category": "hotel_stars", "value": value, "explicit": False,
            "quote": f"picked {value} for this trip"}
    with _update_lock:
        profile, companions = load_user_profile(db, user_id)
        profile, companions, changes = merge_learned(
            profile, companions, [fact], [], str(conversation_id), mark_read=False)
        _save(db, user_id, profile, companions)
    print(f"[profile] star choice in chat {conversation_id}: {value}", flush=True)
    return changes


def forget_fact(db, user_id, category: str, value: str) -> None:
    """The user removes something learned about them."""
    db[User.collection_name].update_one(
        {"_id": user_id}, {"$pull": {"profile.facts": {"category": category, "value": value}}})


def forget_companion(db, user_id, companion_id: str) -> None:
    db[User.collection_name].update_one(
        {"_id": user_id}, {"$pull": {"companions": {"id": companion_id}}})
