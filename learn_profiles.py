"""Learn users' profiles from the chats they already had (one-off backfill).

New chats are learned automatically once their trip details are complete. This
reads the saved chats from before that, oldest first, into ``users.profile`` and
``users.companions``. Chats already read are skipped, so it is safe to run again.

Run:
    python3 learn_profiles.py             # every user
    python3 learn_profiles.py asha        # one user
"""
from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from models.user import User
from services import chat_repository as repo
from services.database import ensure_indexes, get_db
from services.llm_client import initialize_client, provider_api_key
from services.user_profile import learn_from_conversation, load_user_profile


def main() -> int:
    parser = argparse.ArgumentParser(description="Learn user profiles from saved chats.")
    parser.add_argument("username", nargs="?", help="only this user (default: everyone)")
    args = parser.parse_args()

    load_dotenv()
    db = get_db()
    if db is None:
        print("MONGODB_URI is not set.", file=sys.stderr)
        return 1
    ensure_indexes(db)
    initialize_client(provider_api_key())

    query = {"username": args.username.strip().lower()} if args.username else {}
    users = list(db[User.collection_name].find(query, {"_id": 1, "username": 1}))
    if not users:
        print("No such user.", file=sys.stderr)
        return 1
    for user in users:
        profile, _ = load_user_profile(db, user["_id"])
        for conv in reversed(repo.list_conversations(db, user["_id"])):   # oldest first
            if str(conv.id) in profile.learned_from:
                continue
            history = [{"role": m.role, "content": m.content}
                       for m in repo.list_messages(db, conv.id)]
            if not any(m["role"] == "user" for m in history):
                continue
            print(f"{user.get('username')}: {conv.title!r}")
            try:
                learn_from_conversation(db, user["_id"], conv.id, history)
            except Exception as exc:                  # keep going with the other chats
                print(f"  failed: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
