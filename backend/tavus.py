"""
Tavus cloud avatar client (Echo mode).

The persona referenced by TAVUS_PERSONA_ID must be configured with
pipeline_mode="echo" — that bypasses Tavus's own STT/LLM/TTS and just
lip-syncs the replica to audio pushed in via conversation.echo events
(sent by the frontend over the Daily room; see frontend/src/utils/tavus.js).
This module only creates/ends the conversation record.
"""
import os
import logging
import httpx

logger = logging.getLogger(__name__)

TAVUS_API_KEY = os.getenv("TAVUS_API_KEY")
TAVUS_PERSONA_ID = os.getenv("TAVUS_PERSONA_ID")
TAVUS_API_URL = "https://tavusapi.com/v2/conversations"


async def create_conversation() -> dict | None:
    """
    Start a Tavus conversation for the configured echo persona.
    Returns {"conversation_id": ..., "conversation_url": ...} or None on failure.
    """
    if not TAVUS_API_KEY or not TAVUS_PERSONA_ID:
        logger.warning("TAVUS_API_KEY or TAVUS_PERSONA_ID not set — skipping Tavus.")
        return None

    headers = {"x-api-key": TAVUS_API_KEY, "Content-Type": "application/json"}
    payload = {"persona_id": TAVUS_PERSONA_ID}

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(TAVUS_API_URL, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            logger.info(
                f"Tavus conversation created: {data.get('conversation_id')} "
                f"-> {data.get('conversation_url')}"
            )
            return {
                "conversation_id": data.get("conversation_id"),
                "conversation_url": data.get("conversation_url"),
            }
    except Exception:
        logger.exception("Failed to create Tavus conversation")
        return None


async def end_conversation(conversation_id: str) -> None:
    """Best-effort cleanup so a dropped WS doesn't leave a conversation billing."""
    if not conversation_id or not TAVUS_API_KEY:
        return
    headers = {"x-api-key": TAVUS_API_KEY}
    url = f"{TAVUS_API_URL}/{conversation_id}/end"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            resp = await client.post(url, headers=headers)
            resp.raise_for_status()
            logger.info(f"Tavus conversation ended: {conversation_id}")
    except Exception:
        logger.exception(f"Failed to end Tavus conversation {conversation_id}")
