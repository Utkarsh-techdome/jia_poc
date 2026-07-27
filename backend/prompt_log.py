"""
Prompt logging — the raw material for scoring (M3).

Every candidate prompt and the assistant's response (chat text + which files
were written / commands run) is appended to a per-session JSONL file under
backend/logs/<session>.jsonl. This is the durable record the LLM-as-judge
will later score for prompt quality, iteration, and outcomes.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import observability as OBSERVABILITY

logger = OBSERVABILITY.get_logger("coding.promptlog")

LOGS_DIR = Path(os.getenv("LOGS_DIR", "logs")).resolve()
LOGS_DIR.mkdir(exist_ok=True)


def _safe(session: str) -> str:
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in session) or "default"


def log_turn(session: str, entry: dict) -> None:
    """Append one turn to the session's JSONL log. Best-effort, never raises."""
    try:
        record = {"ts": datetime.now(timezone.utc).isoformat(), **entry}
        path = LOGS_DIR / f"{_safe(session)}.jsonl"
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        logger.exception(f"prompt_log.log_turn failed for {session}")


def read_log(session: str) -> list[dict]:
    """Return all turns for a session (for scoring / review)."""
    path = LOGS_DIR / f"{_safe(session)}.jsonl"
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out
