"""MongoDB models: validation, ObjectId handling, collection and index metadata (no DB)."""
import pytest
from bson import ObjectId
from pydantic import ValidationError

from models.conversation import Conversation
from models.message import Message
from models.user import User


def test_user_email_is_validated_and_lowercased():
    user = User(username="asha", name="Asha", email="  Asha@Example.COM ", password_hash="h")
    assert user.email == "asha@example.com"
    with pytest.raises(ValidationError):
        User(username="asha", name="Asha", email="not-an-email", password_hash="h")


def test_username_is_validated_and_lowercased():
    user = User(username="  Asha.P ", name="Asha", email="a@example.com", password_hash="h")
    assert user.username == "asha.p"
    for bad in ("ab", "has space", "a" * 33):
        with pytest.raises(ValidationError):
            User(username=bad, name="Asha", email="a@example.com", password_hash="h")


def test_object_ids_round_trip_between_python_mongo_and_json():
    uid = ObjectId()
    conv = Conversation(user_id=str(uid), thread_id="t-1", title="Goa trip")
    assert conv.user_id == uid and isinstance(conv.id, ObjectId)

    doc = conv.to_document()
    assert doc["_id"] == conv.id and "id" not in doc and isinstance(doc["user_id"], ObjectId)
    assert Conversation.model_validate(doc) == conv          # read back from MongoDB
    assert conv.model_dump(mode="json")["user_id"] == str(uid)

    with pytest.raises(ValidationError):
        Conversation(user_id="123", thread_id="t-1", title="x")


def test_message_role_is_restricted():
    cid = ObjectId()
    assert Message(conversation_id=cid, role="assistant", content="Hi").role == "assistant"
    with pytest.raises(ValidationError):
        Message(conversation_id=cid, role="system", content="Hi")


def test_unknown_fields_are_rejected():
    with pytest.raises(ValidationError):
        Message(conversation_id=ObjectId(), role="user", content="Hi", extra="x")


def test_collection_names_and_indexes():
    assert (User.collection_name, Conversation.collection_name, Message.collection_name) == (
        "users", "conversations", "messages")

    def specs(model):
        return {ix.document["name"]: (list(ix.document["key"].items()),
                                      ix.document.get("unique", False))
                for ix in model.indexes}

    assert specs(User) == {"email_unique": ([("email", 1)], True),
                           "username_unique": ([("username", 1)], True)}
    assert specs(Conversation) == {
        "thread_id_unique": ([("thread_id", 1)], True),
        "user_id_updated_at": ([("user_id", 1), ("updated_at", -1)], False),
    }
    assert specs(Message) == {
        "conversation_id_created_at": ([("conversation_id", 1), ("created_at", 1)], False),
    }
