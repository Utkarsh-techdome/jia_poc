"""
Per-connection state for a structured interview session.

When questions are provided via the start message, the session tracks
which question to ask next and injects a hard directive into every LLM
call so the model cannot re-ask or skip questions regardless of how long
the conversation history grows.

Without questions (standalone POC frontend), the session falls back to
the original LLM-driven behaviour — no state injection, no index tracking.

Pulled out of main.py so the directive-compliance eval harness
(backend/eval/) exercises the exact same prompts production uses.
"""
import asyncio
import logging

from prompts import build_messages

logger = logging.getLogger(__name__)


class InterviewSession:
    _DEFAULT_GREETING = (
        "Hi! Thanks for joining today. To start, could you tell me a "
        "bit about yourself and your background?"
    )

    def __init__(self):
        self.history: list[dict] = []
        self.system_prompt: str | None = None
        self.greeting: str = self._DEFAULT_GREETING
        self.questions: list[str] = []
        self.current_idx: int = 0
        self.send_lock: asyncio.Lock = asyncio.Lock()
        self.tavus_conversation_id: str | None = None

    def configure(self, msg: dict) -> None:
        """Parse a start message and populate session config."""
        self.system_prompt = msg.get("system_prompt") or None
        self.greeting = msg.get("greeting") or self.greeting
        raw = msg.get("questions") or []
        self.questions = [
            (q if isinstance(q, str) else q.get("text", "")).strip()
            for q in raw
            if q
        ]
        logger.info(
            f"Session configured — {len(self.questions)} questions, "
            f"system_prompt={'yes' if self.system_prompt else 'no'}"
        )

    def current_question(self) -> str | None:
        if self.questions and self.current_idx < len(self.questions):
            return self.questions[self.current_idx]
        return None

    def advance(self) -> None:
        if self.current_idx < len(self.questions):
            self.current_idx += 1
            logger.info(
                f"Question advanced → {self.current_idx}/{len(self.questions)}"
            )

    def is_complete(self) -> bool:
        return bool(self.questions) and self.current_idx >= len(self.questions)

    _MANAGED_SYSTEM_PROMPT = (
        "You are a professional job interviewer conducting a spoken interview. "
        "Ask one question at a time and wait for the candidate to answer. "
        "Keep responses short and conversational — this is voice, not chat. "
        "Never use markdown, bullet points, or special formatting."
    )

    def build_llm_messages(self, user_text: str) -> list[dict]:
        # When questions are managed externally, use the minimal persona so the
        # LLM never sees the full question list and cannot dump them all at once.
        system = self._MANAGED_SYSTEM_PROMPT if self.questions else self.system_prompt
        messages = build_messages(
            self.history[:-1], user_text, system_prompt=system
        )
        q = self.current_question()
        if q:
            messages.append({
                "role": "system",
                "content": (
                    "[INTERVIEWER DIRECTIVE — follow exactly, then STOP] "
                    "Output exactly two parts and nothing else: "
                    "(1) One short filler phrase only — e.g. 'Thank you.' or 'Got it.' or 'Understood.' — "
                    "do NOT summarize or reference what the candidate said. "
                    f"(2) This question, word for word, with zero changes: \"{q}\" "
                    "Do NOT ask any other question. Do NOT add closing remarks. STOP after the question."
                ),
            })
        elif self.is_complete():
            messages.append({
                "role": "system",
                "content": (
                    "[INTERVIEWER DIRECTIVE] All questions have been covered. "
                    "Thank the candidate warmly and close the interview."
                ),
            })
        return messages
