"""
Redis-backed persistence for LiveKit interview sessions.

Adapted from the original POC session_store: instead of persisting an ad-hoc
history + current_idx, we persist the InterviewController's state_snapshot
(which already carries idx, follow-up budget usage, and the full Q&A records).

Every function is best-effort: failures are logged and swallowed, never raised.
Persistence must never break a live interview because Redis is slow/unreachable.
Keyed by the LiveKit room name (one interview == one room).
"""
from __future__ import annotations

import json
import logging
import os
import time

import redis.asyncio as redis

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SESSION_TTL_SECONDS = int(os.getenv("SESSION_STATE_TTL_SECONDS", "3600"))

_redis: redis.Redis | None = None


def _client() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = redis.from_url(REDIS_URL, decode_responses=True)
    return _redis


def _key(room: str) -> str:
    return f"interview:{room}"


async def save_state(room: str, snapshot: dict) -> None:
    """Persist the controller snapshot after every state change."""
    try:
        key = _key(room)
        await _client().hset(key, mapping={
            "snapshot": json.dumps(snapshot),
            "updated_at": time.time(),
        })
        await _client().expire(key, SESSION_TTL_SECONDS)
    except Exception:
        logger.exception(f"[session_store] save_state failed for {room}")


async def load_state(room: str) -> dict | None:
    """Return the persisted controller snapshot, or None if nothing to resume."""
    try:
        data = await _client().hgetall(_key(room))
        if not data or "snapshot" not in data:
            return None
        return json.loads(data["snapshot"])
    except Exception:
        logger.exception(f"[session_store] load_state failed for {room}")
        return None


async def clear_state(room: str) -> None:
    """Drop persisted state on clean completion."""
    try:
        await _client().delete(_key(room))
    except Exception:
        logger.exception(f"[session_store] clear_state failed for {room}")
