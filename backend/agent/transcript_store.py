"""
File-based transcript persistence — the durable record of every interview.

Redis (session_store) is for live resume and can be unreachable; this module
is the always-on, local source of truth for the completed Q&A. Every turn and
every session end (including the candidate clicking "Leave") writes the full
transcript to backend/transcripts/<room>.json, so no interview is ever lost.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

TRANSCRIPTS_DIR = Path(__file__).resolve().parent.parent / "transcripts"
TRANSCRIPTS_DIR.mkdir(exist_ok=True)


def _path(room: str) -> Path:
    # Sanitize room name for a filesystem-safe filename.
    safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in room)
    return TRANSCRIPTS_DIR / f"{safe}.json"


def save_transcript(room: str, transcript: dict, *, ended: bool = False) -> None:
    """Write the interview transcript to disk. Best-effort: never raises.

    Called on every turn (ended=False) and on session close (ended=True).
    """
    try:
        payload = {
            "room": room,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "ended": ended,
            **transcript,
        }
        _path(room).write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                               encoding="utf-8")
        if ended:
            logger.info(f"Transcript saved on end: {_path(room)}")
    except Exception:
        logger.exception(f"[transcript_store] save failed for {room}")


def load_transcript(room: str) -> dict | None:
    try:
        p = _path(room)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        logger.exception(f"[transcript_store] load failed for {room}")
        return None
