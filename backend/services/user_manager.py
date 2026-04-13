"""
User Activity Manager
Tracks harsh comment strikes per user.
After MAX_HARSH_STRIKES consecutive harsh comments → temporary block.
Data is persisted in a JSON file.
"""

import os
import json
import time

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TRAINED_MODELS_DIR, MAX_HARSH_STRIKES, BLOCK_DURATION_SECONDS

_DB_PATH = os.path.join(TRAINED_MODELS_DIR, "user_activity.json")


def _load_db() -> dict:
    if os.path.exists(_DB_PATH):
        with open(_DB_PATH) as f:
            return json.load(f)
    return {}


def _save_db(db: dict):
    os.makedirs(os.path.dirname(_DB_PATH), exist_ok=True)
    with open(_DB_PATH, "w") as f:
        json.dump(db, f, indent=2)


def get_user(user_id: str) -> dict:
    db = _load_db()
    return db.get(user_id, {
        "harsh_strikes": 0,
        "blocked_until": 0,
        "total_reviews": 0,
        "warnings": 0,
    })


def record_review(user_id: str, is_harsh: bool) -> dict:
    """
    Update user record after a review submission.
    Returns status dict with block/warning info.
    """
    db = _load_db()
    user = db.get(user_id, {
        "harsh_strikes": 0,
        "blocked_until": 0,
        "total_reviews": 0,
        "warnings": 0,
    })

    now = time.time()

    # Check if currently blocked
    if user["blocked_until"] > now:
        remaining = int(user["blocked_until"] - now)
        days    = remaining // 86400
        hours   = (remaining % 86400) // 3600
        msg     = f"You are blocked for {days} day(s) and {hours} hour(s)."
        return {
            "blocked": True,
            "remaining_seconds": remaining,
            "message": f"⚠️ {msg}",
            "harsh_strikes": user["harsh_strikes"],
            "warnings": user["warnings"],
        }

    user["total_reviews"] += 1

    if is_harsh:
        user["harsh_strikes"] += 1
    else:
        user["harsh_strikes"] = 0  # reset on clean comment

    status = {
        "blocked": False,
        "warning": False,
        "harsh_strikes": user["harsh_strikes"],
        "warnings": user["warnings"],
        "message": "",
    }

    if user["harsh_strikes"] >= MAX_HARSH_STRIKES:
        user["blocked_until"] = now + BLOCK_DURATION_SECONDS
        user["harsh_strikes"] = 0
        user["warnings"] += 1
        status["blocked"] = True
        status["message"] = (
            f"⚠️ You have been blocked for 15 days due to repeated harsh comments."
        )
    elif user["harsh_strikes"] > 0:
        status["warning"] = True
        remaining_strikes = MAX_HARSH_STRIKES - user["harsh_strikes"]
        status["message"] = (
            f"⚠️ Warning: Harsh language detected. "
            f"{remaining_strikes} more harsh comment(s) will result in a temporary block."
        )

    db[user_id] = user
    _save_db(db)
    return status


def is_blocked(user_id: str) -> tuple[bool, int]:
    """Returns (is_blocked, remaining_seconds)."""
    user = get_user(user_id)
    now = time.time()
    if user["blocked_until"] > now:
        return True, int(user["blocked_until"] - now)
    return False, 0
