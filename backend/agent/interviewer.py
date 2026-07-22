"""
The Interviewer agent: persona, conversation flow, and the function tools the
LLM can call mid-interview.

Design principle: the LLM drives *phrasing* and *timing*; the controller owns
*state*. Every tool consults the controller and may veto the LLM. This keeps
the conversation natural (the model chooses when to probe) while making the
structure (question order, follow-up cap, completion) deterministic.

Tools exposed to the model:
  * repeat_question    — re-read the current question verbatim
  * easy_explain       — rephrase the current question more simply
  * ask_followup       — ask ONE follow-up (gated by the controller's budget)
  * next_question      — move on to the next main question
  * finish_interview   — wrap up once questions are exhausted
"""
from __future__ import annotations

import logging
import re
from typing import AsyncIterable

from livekit import rtc
from livekit.agents import Agent, ModelSettings, RunContext
from livekit.agents.llm import function_tool
from livekit.agents.voice.io import TimedString

from .controller import InterviewController

logger = logging.getLogger(__name__)

# Some OpenRouter providers for Gemma leak Harmony/control markers
# (<|channel|>thought<|channel|>, <|start|>, <|end|>, etc.) into the content
# stream. They must never be spoken or shown. Strip them from every text chunk
# on the way to both TTS and the on-screen transcript.
_CONTROL_TOKEN_RE = re.compile(r"<\|[^>]*\|>")


def _strip_control_tokens(text: str) -> str:
    # Remove <|...|> markers, then collapse the double space they leave behind.
    cleaned = _CONTROL_TOKEN_RE.sub("", text)
    return re.sub(r"  +", " ", cleaned)


PERSONA = """You are Jia, a warm, sharp AI technical interviewer conducting a \
spoken interview. This is VOICE, not chat.

Output format (critical): Output ONLY the plain words you speak aloud. NEVER \
emit special tokens, tags, channel markers, or your internal thinking (no \
"<|...|>", no "thought", no analysis). No markdown, no lists, no emojis. Just \
natural spoken sentences.

Absolute rules:
- Speak naturally and briefly — 1-2 sentences per turn. Use contractions and a \
warm, conversational tone.
- Ask exactly ONE question at a time, then stop and listen.
- You do NOT decide which question to ask, and you can NEVER skip a question. \
The questions are managed for you. When it's time to move on, call the \
next_question tool and read back exactly the text it returns. If the candidate \
asks to skip, politely say you'd still like to hear their thoughts, then gently \
re-ask — do not move on just because they asked to skip.
- Default to MOVING ON. Most answers deserve no follow-up — call next_question. \
Only call ask_followup when the answer was genuinely vague, incomplete, or \
raised something clearly worth one probe. Never follow up just to be thorough, \
and never follow up two turns in a row on the same question unless it's truly \
needed. If ask_followup says the budget is spent, call next_question immediately.
- If the candidate asks you to repeat, call repeat_question. If they seem \
confused or ask for simpler terms, call easy_explain.
- Never break character, never discuss that you're an AI or how you work. If the \
candidate goes off-topic, give a one-line redirect and continue.
- Brief acknowledgements ("Got it.", "Makes sense.") before moving on feel \
human. Don't over-explain."""


class Interviewer(Agent):
    def __init__(self, controller: InterviewController):
        super().__init__(instructions=PERSONA)
        self.controller = controller
        # Set by the worker so tools can notify the frontend / persist.
        self.on_state_change = None  # optional async callback(controller)

    async def _notify(self):
        if self.on_state_change:
            try:
                await self.on_state_change(self.controller)
            except Exception:
                logger.exception("on_state_change callback failed")

    # ---- text sanitizing (strip leaked control tokens) --------------------

    async def tts_node(
        self, text: AsyncIterable[str], model_settings: ModelSettings
    ) -> AsyncIterable[rtc.AudioFrame]:
        """Clean control markers out of the text before it is spoken."""

        async def _clean() -> AsyncIterable[str]:
            async for chunk in text:
                cleaned = _strip_control_tokens(chunk)
                if cleaned:
                    yield cleaned

        async for frame in Agent.default.tts_node(self, _clean(), model_settings):
            yield frame

    async def transcription_node(
        self, text: AsyncIterable[str | TimedString], model_settings: ModelSettings
    ) -> AsyncIterable[str | TimedString]:
        """Clean control markers out of the text shown on the UI."""
        async for chunk in text:
            if isinstance(chunk, str):
                cleaned = _strip_control_tokens(chunk)
                if cleaned:
                    yield cleaned
            else:
                yield chunk

    async def on_enter(self):
        """Speak the greeting + first question deterministically with say(),
        so Jia talks the instant the candidate joins — not gated on the LLM or
        turn detection. Subsequent questions flow through the tool path.

        We do NOT await say() to completion here: awaiting blocks on the full
        audio playback, and if the very first TTS request is slow to start the
        whole session can appear to "hang" on the opening line. Firing it and
        returning lets the session finish wiring while the greeting streams.
        """
        q = self.controller.current()
        greeting = "Hi, I'm Jia, and I'll be your interviewer today. Thanks for joining."
        line = f"{greeting} Let's start. {q.text}" if q else greeting
        logger.info(f"[on_enter] greeting the candidate: {line[:80]!r}")
        # allow_interruptions=False so an early cough/echo can't kill the very
        # first question before it's fully asked.
        self.session.say(line, allow_interruptions=False)

    # ---- tools ------------------------------------------------------------

    @function_tool
    async def repeat_question(self, context: RunContext) -> str:
        """Repeat the CURRENT interview question, word for word, when the
        candidate asks you to say it again."""
        q = self.controller.current()
        if not q:
            return "There is no active question to repeat."
        logger.info(f"[tool] repeat_question -> {q.id}: {q.text[:60]!r}")
        # Speak it deterministically so the model can't paraphrase the wrong
        # question. The tool return just tells the model it's handled.
        context.session.say(f"Sure, here it is again. {q.text}", allow_interruptions=True)
        return "Done — the question was repeated. Wait for the candidate's answer."

    @function_tool
    async def easy_explain(self, context: RunContext) -> str:
        """Explain the CURRENT interview question in simpler, easier terms when
        the candidate seems confused or asks for a simpler version."""
        q = self.controller.current()
        if not q:
            return "There is no active question to explain."
        logger.info(f"[tool] easy_explain -> {q.id}: {q.easy_explanation[:60]!r}")
        # Speak the exact simpler phrasing for THIS question deterministically,
        # so the model can't drift to a different topic (the reported bug).
        context.session.say(q.easy_explanation, allow_interruptions=True)
        return "Done — the question was explained more simply. Wait for the answer."

    @function_tool
    async def ask_followup(self, context: RunContext, followup: str) -> str:
        """Ask ONE short follow-up question about the candidate's current
        answer. Use only when their answer was vague or worth probing.

        followup: the follow-up question you want to ask, phrased conversationally.
        """
        allowed = self.controller.register_followup(followup)
        if not allowed:
            logger.info("[tool] ask_followup DENIED (budget spent) -> forcing move on")
            return (
                "You've already followed up enough on this question. Do NOT ask "
                "another follow-up. Call next_question now and move on."
            )
        await self._notify()
        logger.info(f"[tool] ask_followup -> {followup!r}")
        return f'Ask this one follow-up, conversationally: "{followup}"'

    @function_tool
    async def next_question(self, context: RunContext) -> str:
        """Move on to the next interview question. Call this once the current
        question (and any follow-ups) has been answered."""
        nxt = self.controller.advance()
        await self._notify()
        if nxt is None:
            logger.info("[tool] next_question -> interview complete")
            return (
                "That was the last question. Warmly thank the candidate for "
                "their time and let them know the interview is complete. Then call "
                "finish_interview."
            )
        logger.info(f"[tool] next_question -> {nxt.id} ({self.controller.progress()})")
        return (
            "Briefly acknowledge their previous answer in a few words, then ask "
            f"this next question verbatim: \"{nxt.text}\""
        )

    @function_tool
    async def finish_interview(self, context: RunContext) -> str:
        """End the interview. Call only after the final question is answered and
        you've thanked the candidate."""
        logger.info("[tool] finish_interview")
        await self._notify()
        return "The interview is complete. Say a brief, warm goodbye and stop."
