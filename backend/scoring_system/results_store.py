"""
Per-interview results storage.

On interview END, the backend scores the candidate and writes a single JSON
file per session under backend/results/<session>.json holding:
  - the score (/10) + a short summary of why
  - metrics (iterations, total input/output tokens, files, cost)
  - the full AI<->user conversation
  - the generated code, keyed by its workspace path (same folder structure)

This is the durable artifact the UI shows on the results screen and that a
reviewer can inspect later.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import observability as OBSERVABILITY

logger = OBSERVABILITY.get_logger("coding.results")

RESULTS_DIR = Path(os.getenv("RESULTS_DIR", "results")).resolve()
RESULTS_DIR.mkdir(exist_ok=True)


def _safe(session: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in session) or "default"


def save_result(session: str, result: dict) -> Path:
    """Write the result JSON for a session. Best-effort, never raises."""
    path = RESULTS_DIR / f"{_safe(session)}.json"
    try:
        payload = {
            "session": session,
            "created_at": datetime.now(timezone.utc).isoformat(),
            **result,
        }
        path.write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                        encoding="utf-8")
        logger.info(f"result saved: {path}")
    except Exception:
        logger.exception(f"[results_store] save failed for {session}")
    return path


def load_result(session: str) -> dict | None:
    path = RESULTS_DIR / f"{_safe(session)}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        logger.exception(f"[results_store] load failed for {session}")
        return None
