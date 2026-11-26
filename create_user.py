"""Create a login for the Streamlit app in the `users` collection.

Run:
    python3 create_user.py <username> <email>
The password is prompted for, so it stays out of the shell history.
"""
from __future__ import annotations

import argparse
import getpass
import sys

from dotenv import load_dotenv
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError, PyMongoError

from services.auth import create_user
from services.database import ensure_indexes, get_db


def main() -> int:
    parser = argparse.ArgumentParser(description="Create a user who can log in to the chat app.")
    parser.add_argument("username")
    parser.add_argument("email")
    args = parser.parse_args()

    password = getpass.getpass("Password: ")
    if password != getpass.getpass("Repeat password: "):
        print("Passwords don't match.", file=sys.stderr)
        return 1

    load_dotenv()
    try:
        db = get_db()
        if db is None:
            print("MONGODB_URI is not set.", file=sys.stderr)
            return 1
        ensure_indexes(db)
        create_user(db, args.username, args.email, password)
    except DuplicateKeyError:
        print("That username or email is already taken.", file=sys.stderr)
        return 1
    except (ValidationError, ValueError) as exc:
        print(f"Invalid user: {exc}", file=sys.stderr)
        return 1
    except PyMongoError as exc:
        print(f"MongoDB error: {exc}", file=sys.stderr)
        return 1
    print(f"Created user {args.username.strip().lower()!r}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
