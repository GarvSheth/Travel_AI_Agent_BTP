"""Username + password login against the `users` collection.

Only a salted scrypt hash is stored (stdlib hashlib, no extra dependency).
"""
from __future__ import annotations

import hashlib
import hmac
import os

from bson import ObjectId
from pymongo.database import Database

from models.user import User

_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        _, salt, digest = stored_hash.split("$")
        expected = bytes.fromhex(digest)
        actual = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
    except ValueError:                    # not one of our hashes, e.g. a placeholder
        return False
    return hmac.compare_digest(actual, expected)


def create_user(db: Database, username: str, email: str, password: str,
                name: str | None = None) -> ObjectId:
    """Insert a user.

    Raises ValueError for a bad password, ValidationError for a bad username or email,
    and DuplicateKeyError if the username or email is taken.
    """
    if not password:
        raise ValueError("Password must not be empty.")
    user = User(username=username, name=name or username, email=email,
                password_hash=hash_password(password))
    db[User.collection_name].insert_one(user.to_document())
    return user.id


def authenticate(db: Database, username: str, password: str) -> User | None:
    """The matching user, or None if the username or password is wrong."""
    doc = db[User.collection_name].find_one({"username": username.strip().lower()})
    if doc is None or not verify_password(password, doc["password_hash"]):
        return None
    return User.model_validate(doc)
