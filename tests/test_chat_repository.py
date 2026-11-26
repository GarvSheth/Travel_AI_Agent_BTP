"""Chat history against the local MongoDB, in a throwaway database (skipped if unreachable)."""
import os
import uuid

import pytest
from dotenv import dotenv_values
from pymongo.errors import DuplicateKeyError, PyMongoError

from services import auth, chat_repository as repo
from services.database import ensure_indexes, get_db


@pytest.fixture
def db():
    uri = os.getenv("MONGODB_URI") or dotenv_values(".env").get("MONGODB_URI") or ""
    try:
        database = get_db(uri, f"travel_agent_test_{uuid.uuid4().hex[:8]}")
    except PyMongoError:
        database = None
    if database is None:
        pytest.skip("MongoDB not reachable")
    ensure_indexes(database)
    yield database
    database.client.drop_database(database.name)


def test_indexes_are_created_and_setup_is_idempotent(db):
    ensure_indexes(db)                                   # second run: no error
    assert {"email_unique", "username_unique"} <= set(db.users.index_information())
    assert {"thread_id_unique", "user_id_updated_at"} <= set(db.conversations.index_information())
    assert "conversation_id_created_at" in db.messages.index_information()
    assert db.users.index_information()["email_unique"]["unique"] is True


def test_login_checks_username_and_password_against_users(db):
    uid = auth.create_user(db, "Asha", "asha@example.com", "secret-pass")

    stored = db.users.find_one({"_id": uid})
    assert stored["username"] == "asha"
    assert "secret-pass" not in stored["password_hash"]         # only a hash is stored

    assert auth.authenticate(db, " ASHA ", "secret-pass").id == uid
    assert auth.authenticate(db, "asha", "wrong") is None
    assert auth.authenticate(db, "nobody", "secret-pass") is None


def test_empty_password_is_rejected_but_short_is_allowed(db):
    with pytest.raises(ValueError, match="must not be empty"):
        auth.create_user(db, "asha", "asha@example.com", "")
    assert db.users.count_documents({}) == 0

    auth.create_user(db, "asha", "asha@example.com", "abc")
    assert auth.authenticate(db, "asha", "abc") is not None


def test_user_without_username_cannot_log_in_and_does_not_block_others(db):
    # the shape of the guest user saved before login existed
    db.users.insert_one({"name": "Guest", "email": "guest@travel-ai.local", "password_hash": "!"})
    db.users.insert_one({"name": "Old", "email": "old@travel-ai.local", "password_hash": "!"})
    assert auth.authenticate(db, "Guest", "!") is None
    assert auth.create_user(db, "asha", "asha@example.com", "secret-pass")


def test_unique_thread_id_username_and_email(db):
    uid = auth.create_user(db, "asha", "asha@example.com", "secret-pass")
    repo.create_conversation(db, uid, "t-1", "Goa")
    with pytest.raises(DuplicateKeyError):
        repo.create_conversation(db, uid, "t-1", "Goa again")
    with pytest.raises(DuplicateKeyError):
        auth.create_user(db, "asha", "other@example.com", "secret-pass")
    with pytest.raises(DuplicateKeyError):
        auth.create_user(db, "other", "asha@example.com", "secret-pass")


def test_conversations_are_listed_per_user_and_messages_per_conversation(db):
    asha = auth.create_user(db, "asha", "asha@example.com", "secret-pass")
    ravi = auth.create_user(db, "ravi", "ravi@example.com", "secret-pass")
    goa = repo.create_conversation(db, asha, "t-goa", "Goa")
    delhi = repo.create_conversation(db, ravi, "t-delhi", "Delhi")
    repo.add_message(db, goa, "user", "Plan Goa")
    repo.add_message(db, delhi, "user", "Plan Delhi")

    assert [c.title for c in repo.list_conversations(db, asha)] == ["Goa"]
    assert [m.content for m in repo.list_messages(db, goa)] == ["Plan Goa"]


def test_messages_are_saved_in_order_and_bump_updated_at(db):
    uid = auth.create_user(db, "asha", "asha@example.com", "secret-pass")
    older = repo.create_conversation(db, uid, "t-old", "Old trip")
    cid = repo.create_conversation(db, uid, "t-new", "New trip")
    repo.add_message(db, older, "user", "hello")
    before = db.conversations.find_one({"_id": cid})["updated_at"]

    repo.add_message(db, cid, "user", "Plan a trip to Goa")
    repo.add_message(db, cid, "assistant", "When are you travelling?")

    msgs = repo.list_messages(db, cid)
    assert [(m.role, m.content) for m in msgs] == [
        ("user", "Plan a trip to Goa"), ("assistant", "When are you travelling?")]
    assert db.conversations.find_one({"_id": cid})["updated_at"] == msgs[-1].created_at > before
    assert [c.thread_id for c in repo.list_conversations(db, uid)] == ["t-new", "t-old"]
