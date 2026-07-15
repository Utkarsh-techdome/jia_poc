"""
Redis-backed persistence for in-progress interview session state.

Lets a session survive a WebSocket disconnect and be resumed with full
conversational + question-bank continuity, instead of restarting the
interview from scratch. This module only WRITES state as turns happen —
consuming it to actually resume a dropped connection is a separate,
not-yet-built handshake (see docs/reconnect-resume-design-analysis.md in
the main AI-voice-bot repo for the full design).

Question-sequencing correctness depends on exactly one field: current_idx.
It is never re-derived from conversation history or LLM output (main.py's
InterviewSession.current_question() reads it directly), so it is updated
here via an atomic HINCRBY — never a Python read-modify-write — meaning a
crash between "advanced" and "persisted" can only ever repeat the same
question on resume, never skip or double-advance one.

Every public function here is best-effort: failures are logged and
swallowed, never raised. Session persistence must never be able to break
a live interview turn just because Redis is slow or unreachable.
"""
import json
import logging
import os
import time

import redis.asyncio as redis

logger = logging.getLogger(__name__)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")
SESSION_TTL_SECONDS = int(os.getenv("SESSION_STATE_TTL_SECONDS", "1800"))

_redis: redis.Redis | None = None


def _client() -> redis.Redis:
    global _redis
    if _redis is None:
        _redis = redis.from_url(REDIS_URL, decode_responses=True)
    return _redis


def _key(session_id: str) -> str:
    return f"poc_session:{session_id}"


async def init_session(
    session_id: str,
    candidate_id,
    system_prompt: str | None,
    greeting: str,
    questions: list[str],
) -> None:
    """Call once, right after a session is configured (the 'start' message)."""
    try:
        key = _key(session_id)
        await _client().hset(key, mapping={
            "candidate_id": str(candidate_id) if candidate_id is not None else "",
            "system_prompt": system_prompt or "",
            "greeting": greeting,
            "questions": json.dumps(questions),
            "current_idx": 0,
            "greeting_sent": 0,
            "turn_in_flight": 0,
            "history": json.dumps([]),
            "updated_at": time.time(),
        })
        await _client().expire(key, SESSION_TTL_SECONDS)
    except Exception:
        logger.exception(f"[session_store] init_session failed for {session_id}")


async def mark_greeting_sent(session_id: str, history: list[dict]) -> None:
    try:
        key = _key(session_id)
        await _client().hset(key, mapping={
            "greeting_sent": 1,
            "history": json.dumps(history),
            "updated_at": time.time(),
        })
        await _client().expire(key, SESSION_TTL_SECONDS)
    except Exception:
        logger.exception(f"[session_store] mark_greeting_sent failed for {session_id}")


async def set_turn_in_flight(session_id: str, in_flight: bool) -> None:
    """Marks whether a candidate turn is currently being processed (STT/LLM/
    TTS in progress). A resume handshake must check this before deciding
    whether to wait for the in-flight result or prompt for new input —
    otherwise a fast reconnect can race with the original turn finishing
    and produce two answers for what the candidate experienced as one."""
    try:
        await _client().hset(_key(session_id), "turn_in_flight", 1 if in_flight else 0)
    except Exception:
        logger.exception(f"[session_store] set_turn_in_flight failed for {session_id}")


async def commit_turn(session_id: str, history: list[dict]) -> int:
    """Call right after a turn's AI response is appended to history and the
    question pointer advances. Returns the new current_idx (-1 on failure).

    current_idx is incremented via HINCRBY, not read-modify-write in Python,
    so this is safe to call even if a previous write for this session was
    lost — it always advances from Redis's own last-known value.
    """
    try:
        key = _key(session_id)
        new_idx = await _client().hincrby(key, "current_idx", 1)
        await _client().hset(key, mapping={
            "history": json.dumps(history),
            "turn_in_flight": 0,
            "updated_at": time.time(),
        })
        await _client().expire(key, SESSION_TTL_SECONDS)
        return new_idx
    except Exception:
        logger.exception(f"[session_store] commit_turn failed for {session_id}")
        return -1


async def load_session(session_id: str) -> dict | None:
    """Fetch persisted state for a resume attempt. Returns None if expired,
    never existed, or Redis is unreachable — callers must treat that as
    "nothing to resume" and fall back to starting a fresh session."""
    try:
        data = await _client().hgetall(_key(session_id))
        if not data:
            return None
        return {
            "candidate_id": data.get("candidate_id") or None,
            "system_prompt": data.get("system_prompt") or None,
            "greeting": data.get("greeting", ""),
            "questions": json.loads(data.get("questions", "[]")),
            "current_idx": int(data.get("current_idx", 0)),
            "greeting_sent": data.get("greeting_sent") == "1",
            "turn_in_flight": data.get("turn_in_flight") == "1",
            "history": json.loads(data.get("history", "[]")),
        }
    except Exception:
        logger.exception(f"[session_store] load_session failed for {session_id}")
        return None


async def clear_session(session_id: str) -> None:
    """Call on a clean interview completion or an explicit reset — no need
    to keep state around for a resume that will never come."""
    try:
        await _client().delete(_key(session_id))
    except Exception:
        logger.exception(f"[session_store] clear_session failed for {session_id}")


def _lock_key(session_id: str) -> str:
    return f"poc_session_lock:{session_id}"


async def claim_session(session_id: str, lease_seconds: int = 3600) -> bool:
    """Single-owner invariant: only one live connection may actively process
    a given session_id at a time — without this, two concurrent connections
    (overlapping reconnect retries, two tabs) could both believe they own
    the same session and independently mutate the same Redis state,
    producing a split-brain transcript. Returns True if this caller now
    owns it, False if another live connection already does.

    Fails OPEN (returns True) if Redis is unreachable — a persistence
    outage should degrade to "no resume support, business as usual", never
    to blocking a candidate from interviewing at all.
    """
    try:
        acquired = await _client().set(_lock_key(session_id), "1", nx=True, ex=lease_seconds)
        return bool(acquired)
    except Exception:
        logger.exception(f"[session_store] claim_session failed for {session_id} — failing open")
        return True


async def release_claim(session_id: str) -> None:
    """Call unconditionally when a connection ends, regardless of whether
    it actually held the claim — deleting a lock key that isn't yours (or
    doesn't exist) is a harmless no-op."""
    try:
        await _client().delete(_lock_key(session_id))
    except Exception:
        logger.exception(f"[session_store] release_claim failed for {session_id}")
