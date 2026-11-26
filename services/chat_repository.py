"""Chat history in MongoDB: each user's conversations and their messages."""
from __future__ import annotations

from bson import ObjectId
from pymongo import ASCENDING, DESCENDING
from pymongo.database import Database

from models.conversation import Conversation
from models.message import Message


def create_conversation(db: Database, user_id: ObjectId, thread_id: str, title: str) -> ObjectId:
    conv = Conversation(user_id=user_id, thread_id=thread_id, title=title)
    db[Conversation.collection_name].insert_one(conv.to_document())
    return conv.id


def add_message(db: Database, conversation_id: ObjectId, role: str, content: str) -> ObjectId:
    msg = Message(conversation_id=conversation_id, role=role, content=content)
    db[Message.collection_name].insert_one(msg.to_document())
    db[Conversation.collection_name].update_one(
        {"_id": conversation_id}, {"$set": {"updated_at": msg.created_at}})
    return msg.id


def list_conversations(db: Database, user_id: ObjectId) -> list[Conversation]:
    docs = db[Conversation.collection_name].find({"user_id": user_id}).sort("updated_at", DESCENDING)
    return [Conversation.model_validate(d) for d in docs]


def list_messages(db: Database, conversation_id: ObjectId) -> list[Message]:
    docs = (db[Message.collection_name].find({"conversation_id": conversation_id})
            .sort([("created_at", ASCENDING), ("_id", ASCENDING)]))
    return [Message.model_validate(d) for d in docs]
