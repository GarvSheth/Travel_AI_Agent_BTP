"""MongoDB connection and index setup for the application collections.

`init_chat_db()` runs once per process (application startup): it connects,
pings, and creates the indexes declared on the application models (users,
conversations, messages, hotel_selections, bookings, booking_documents).
LangGraph checkpoint collections are separate and managed by MongoDBSaver
(services/checkpointing.py); GridFS creates its own indexes for `booking_pdfs`. It returns None when MongoDB is not configured or not reachable; the
app then shows an error instead of the login form.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache

from pymongo import MongoClient
from pymongo.database import Database

from config import settings
from models.booking import Booking
from models.booking_document import BookingDocument
from models.conversation import Conversation
from models.hotel_selection import HotelSelection
from models.message import Message
from models.user import User

log = logging.getLogger(__name__)

CHAT_MODELS = (User, Conversation, Message, HotelSelection, Booking, BookingDocument)


def get_db(uri: str | None = None, database: str | None = None) -> Database | None:
    """Connect and ping; None when no URI is configured."""
    uri = (uri if uri is not None else os.getenv("MONGODB_URI", settings.MONGODB_URI)).strip()
    if not uri:
        return None
    name = database or os.getenv("MONGODB_DATABASE", "").strip() or settings.MONGODB_DATABASE
    client = MongoClient(uri, serverSelectionTimeoutMS=3000, tz_aware=True)
    client.admin.command("ping")
    return client[name]


def ensure_indexes(db: Database) -> None:
    """Create each model's declared indexes (idempotent)."""
    for model in CHAT_MODELS:
        db[model.collection_name].create_indexes(model.indexes)


@lru_cache(maxsize=1)
def init_chat_db() -> Database | None:
    """Startup: connect once and create indexes. None if MongoDB is unavailable."""
    try:
        db = get_db()
        if db is not None:
            ensure_indexes(db)
        return db
    except Exception:
        log.warning("MongoDB unavailable; users can't log in.", exc_info=True)
        return None
