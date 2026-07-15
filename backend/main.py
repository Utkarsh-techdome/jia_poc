"""
FastAPI server orchestrating the AI interview pipeline.

Flow per turn:
  1. Browser records audio, sends as binary WebSocket message
  2. STT transcribes (faster-whisper)
  3. LLM streams response tokens (OpenRouter / llamacpp)
  4. Each completed sentence -> TTS (Kokoro) -> sent as binary to browser
  5. Browser plays audio chunks in order, animates avatar from amplitude

State management (JIA mode):
  When the JIA backend passes a `questions` array in the start message,
  InterviewSession tracks which question to ask next and injects a hard
  directive into every LLM call.  The model cannot re-ask or skip questions
  regardless of conversation length.
"""
import os
import re
import json
import time
import uuid
import asyncio
import logging
from contextlib import asynccontextmanager
from dotenv import load_dotenv

# Load env before importing modules that read it
load_dotenv()

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

import stt
import llm
import tts
import session_store
from prompts import build_messages

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("=" * 60)
    logger.info("AI Interview POC backend ready.")
    backend = os.getenv("LLM_BACKEND", "openrouter").lower()
    if backend == "llamacpp":
        logger.info(
            f"LLM backend: llamacpp @ {os.getenv('LLAMA_BASE_URL')}  "
            f"model: {os.getenv('LLAMA_MODEL')}"
        )
    else:
        logger.info(
            f"LLM backend: openrouter  "
            f"model: {os.getenv('LLM_MODEL', 'meta-llama/llama-3.3-70b-instruct')}"
        )
    logger.info(
        f"Whisper: {stt.WHISPER_MODEL} on {stt.WHISPER_DEVICE} "
        f"(compute={stt.WHISPER_COMPUTE_TYPE})"
    )
    logger.info(f"Kokoro voice: {os.getenv('KOKORO_VOICE')}")
    logger.info("=" * 60)
    yield


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok"}


SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+(?=[A-Z"\'])|(?<=[.!?])$')


def _split_sentences(buffer: str) -> tuple[list[str], str]:
    parts = SENTENCE_END_RE.split(buffer)
    if len(parts) <= 1:
        return [], buffer
    complete = [p.strip() for p in parts[:-1] if p.strip()]
    remaining = parts[-1]
    return complete, remaining


async def _safe_send_text(ws: WebSocket, payload: dict) -> bool:
    try:
        await ws.send_text(json.dumps(payload))
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


async def _safe_send_bytes(ws: WebSocket, data: bytes) -> bool:
    try:
        await ws.send_bytes(data)
        return True
    except (WebSocketDisconnect, RuntimeError):
        return False


async def _synthesize_and_send(ws: WebSocket, sentence: str, send_lock: asyncio.Lock):
    if not sentence.strip():
        return
    t0 = time.perf_counter()
    wav_bytes = await asyncio.to_thread(tts.synthesize, sentence)
    if not wav_bytes:
        logger.warning(f"TTS returned empty for: {sentence[:60]!r}")
        return
    dt = (time.perf_counter() - t0) * 1000
    logger.info(f"TTS '{sentence[:40]}...' -> {len(wav_bytes)} bytes in {dt:.0f}ms")
    # Serialize sends: concurrent TTS tasks must not interleave frames on the socket.
    async with send_lock:
        if await _safe_send_text(ws, {"type": "tts_chunk_start", "text": sentence}):
            await _safe_send_bytes(ws, wav_bytes)


class InterviewSession:
    """Per-connection state for a structured interview session.

    When questions are provided via the start message, the session tracks
    which question to ask next and injects a hard directive into every LLM
    call so the model cannot re-ask or skip questions regardless of how long
    the conversation history grows.

    Without questions (standalone POC frontend), the session falls back to
    the original LLM-driven behaviour — no state injection, no index tracking.
    """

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
        # Set from the "start" message when the caller is the JIA backend
        # (RTSession/POCServiceClient) — absent for the PoC's own standalone
        # frontend, in which case session persistence is simply skipped
        # (guarded by `if session.session_id:` at every call site below).
        self.session_id: str | None = None
        self.candidate_id: str | None = None

    def configure(self, msg: dict) -> None:
        """Parse a start message and populate session config."""
        self.system_prompt = msg.get("system_prompt") or None
        self.greeting = msg.get("greeting") or self.greeting
        self.session_id = msg.get("session_id") or self.session_id
        self.candidate_id = msg.get("candidate_id") or self.candidate_id
        raw = msg.get("questions") or []
        self.questions = [
            (q if isinstance(q, str) else q.get("text", "")).strip()
            for q in raw
            if q
        ]
        logger.info(
            f"Session configured — {len(self.questions)} questions, "
            f"system_prompt={'yes' if self.system_prompt else 'no'}, "
            f"session_id={self.session_id or 'none'}"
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


async def _replay_last_ai_turn(ws: WebSocket, session: "InterviewSession", text: str) -> None:
    """Resume support (Scenario 1 — last turn belongs to the AI): re-synthesize
    and re-send an already-computed response instead of re-invoking the LLM,
    so the replayed answer always matches what's on record. Mirrors the tail
    of _handle_audio's normal per-turn message shape, so the frontend needs
    no special handling to display/play it. See
    docs/reconnect-resume-design-analysis.md.

    The stored text's opening filler ("Understood.", "Got it.", ...) was
    picked by the LLM with no awareness this would be replayed after a
    disconnect — repeating it verbatim reads as a non-sequitur. When this
    turn asked a real question (not the greeting), current_idx has already
    advanced past it (see _handle_audio), so the verbatim question is
    recoverable from session.questions and we rebuild the line around a
    resume-appropriate opener instead of the original filler. The greeting
    has no such filler baked in, so it's just prefixed as-is.
    """
    if session.questions and session.current_idx > 0 and text != session.greeting:
        q = session.questions[session.current_idx - 1]
        replay_text = f"Sorry about the interruption. {q}"
    else:
        replay_text = f"Sorry about the interruption. {text}"

    # Synthesize per sentence, exactly like _handle_audio's live turn flow —
    # a single-shot TTS call over the whole replay text produces one WAV
    # binary as one WebSocket frame, which can exceed the library's default
    # 1 MiB per-frame limit for a long enough line and kill the entire
    # resume attempt with a 1009 (message too big) close instead of just
    # skipping this one message.
    sentences, remainder = _split_sentences(replay_text)
    for sentence in sentences:
        await _synthesize_and_send(ws, sentence, session.send_lock)
    if remainder.strip():
        await _synthesize_and_send(ws, remainder.strip(), session.send_lock)

    await _safe_send_text(ws, {"type": "ai_text_final", "text": replay_text})
    await _safe_send_text(ws, {"type": "turn_end"})


async def _wait_for_in_flight_turn(session_id: str, timeout_s: float = 8.0,
                                    poll_interval_s: float = 0.5) -> dict | None:
    """Resume support (Scenario 2b — candidate's last answer was still being
    processed when the disconnect happened). That processing continues
    server-side on the old connection regardless of the dead socket (see
    _handle_audio's _safe_send_* usage), so poll briefly for it to land
    rather than assuming it's lost. Returns the refreshed state if the turn
    resolved in time, else None (caller should proceed without a replay —
    the turn is abandoned, not recoverable)."""
    elapsed = 0.0
    while elapsed < timeout_s:
        state = await session_store.load_session(session_id)
        if (state is not None and not state["turn_in_flight"]
                and state["history"] and state["history"][-1]["role"] == "assistant"):
            return state
        await asyncio.sleep(poll_interval_s)
        elapsed += poll_interval_s
    return None


async def _try_resume(session: "InterviewSession", ctrl: dict) -> bool:
    """Handle a 'resume' control message. Returns True if state was restored
    from Redis (caller should call _resume_playback, then claim_session, in
    that order — see _run_session), False if there was nothing to resume —
    falls back to a fresh session using the same config fields a 'start'
    message carries (also present on 'resume', as a fallback)."""
    session_id = ctrl.get("session_id")
    candidate_id = ctrl.get("candidate_id")

    persisted = await session_store.load_session(session_id) if session_id else None

    if persisted is None:
        logger.info(f"Resume requested for {session_id} — no persisted state, starting fresh")
        session.configure(ctrl)
        return False

    if persisted["candidate_id"] and candidate_id and persisted["candidate_id"] != str(candidate_id):
        # Persisted state belongs to a different candidate than the one
        # requesting resume — never trust a client-suppliable session_id
        # alone as authorization. Fall back to a fresh session under a
        # freshly minted id (not the disputed one — reusing it here would
        # let this fresh init_session() overwrite the legitimate owner's
        # still-live state under the same key).
        logger.warning(
            f"Resume requested for {session_id} — candidate_id mismatch "
            f"(persisted={persisted['candidate_id']!r}, requested={candidate_id!r}), starting fresh"
        )
        session.configure(ctrl)
        session.session_id = str(uuid.uuid4())
        return False

    # Note: the single-owner claim is NOT taken here — the old connection's
    # last turn (see _handle_audio) keeps running to completion even after
    # its own socket has died, so it very often still holds the claim at the
    # exact moment a fast reconnect arrives. Claiming here first would make
    # the Scenario 2(b) in-flight-turn wait below almost never reachable in
    # the common case it exists for. The claim is taken by the caller after
    # _resume_playback instead, once the old connection has had time to
    # actually finish and tear down. See _run_session.
    session.session_id = session_id
    session.candidate_id = persisted["candidate_id"] or (str(candidate_id) if candidate_id else None)
    session.system_prompt = persisted["system_prompt"]
    session.greeting = persisted["greeting"]
    session.questions = persisted["questions"]
    session.current_idx = persisted["current_idx"]
    session.history = persisted["history"]
    logger.info(
        f"Resumed session {session_id} — "
        f"q={session.current_idx}/{len(session.questions)}, history_len={len(session.history)}"
    )
    return True


async def _resume_playback(ws: WebSocket, session: "InterviewSession") -> None:
    """After a successful _try_resume, replay whatever the candidate missed.
    Disambiguates Scenario 1 (last turn = AI) vs Scenario 2 (last turn =
    candidate) purely from the restored history's last entry — see
    docs/reconnect-resume-design-analysis.md."""
    if not session.history:
        return

    last = session.history[-1]
    if last["role"] == "assistant":
        await _replay_last_ai_turn(ws, session, last["content"])
        return

    if last["role"] == "user":
        state = await _wait_for_in_flight_turn(session.session_id)
        if state is not None:
            session.history = state["history"]
            session.current_idx = state["current_idx"]
            await _replay_last_ai_turn(ws, session, session.history[-1]["content"])
        # else: the in-flight turn never resolved in time — abandoned, not
        # recoverable. Proceed silently; the candidate continues from here
        # exactly as if this were a normal pause between turns.


@app.websocket("/ws")
async def interview_socket(ws: WebSocket):
    await ws.accept()
    logger.info("Client connected.")

    session = InterviewSession()
    try:
        await _run_session(ws, session)
    finally:
        # Guaranteed regardless of how the session ended (clean disconnect,
        # unhandled error, etc.) — releases the single-owner claim so a
        # later, independent resume attempt for this session_id isn't
        # permanently blocked by a lease from a connection that's long gone.
        if session.session_id:
            await session_store.release_claim(session.session_id)


async def _run_session(ws: WebSocket, session: "InterviewSession") -> None:
    pending_audio = None
    resume_attempted = False
    resumed = False

    # Peek at the first message. JIA sends {"type":"start"} (or {"type":"resume"}
    # when reattaching after a dropped connection) immediately before any audio
    # so we can pick up the system prompt, greeting, and questions. The PoC's
    # own React frontend sends audio straight away, so we time-out after 2 s
    # and fall back to defaults in that case.
    try:
        first_msg = await asyncio.wait_for(ws.receive(), timeout=2.0)
        if first_msg.get("type") != "websocket.disconnect":
            if "text" in first_msg and first_msg["text"]:
                try:
                    ctrl = json.loads(first_msg["text"])
                    if ctrl.get("type") == "start":
                        session.configure(ctrl)
                        logger.info(
                            f"Session start received: "
                            f"system_prompt={'yes' if session.system_prompt else 'no'}, "
                            f"greeting={session.greeting[:60]!r}"
                        )
                        if session.session_id:
                            # Trivial in practice (a freshly minted session_id
                            # has no existing claim) — held mainly so a later
                            # concurrent "resume" for this same id (a stray
                            # duplicate tab/connection) correctly fails to
                            # claim it instead of racing this one.
                            await session_store.claim_session(session.session_id)
                    elif ctrl.get("type") == "resume":
                        resume_attempted = True
                        resumed = await _try_resume(session, ctrl)
                except json.JSONDecodeError:
                    pass
            elif "bytes" in first_msg and first_msg["bytes"]:
                pending_audio = first_msg["bytes"]
    except asyncio.TimeoutError:
        logger.info("No start message within 2 s — using defaults")

    if resume_attempted:
        # Explicit ack so the JIA backend can log/observe whether this was a
        # real resume or a transparent fallback to a fresh session — see
        # poc_client.py's translation of this message type.
        await _safe_send_text(ws, {"type": "resume_result", "resumed": resumed})

    if resumed:
        await _resume_playback(ws, session)
        # Claimed here, after playback, not in _try_resume — by now the old
        # connection has had the Scenario 2(b) polling window (plus however
        # long Scenario 1's replay took) to actually finish and release its
        # own claim. Best-effort: if another connection somehow still holds
        # it, don't abort a resume the candidate has already heard part of —
        # just log for visibility and continue.
        if session.session_id and not await session_store.claim_session(session.session_id):
            logger.warning(
                f"Could not claim session {session.session_id} after resume "
                f"playback — another connection may still be active; continuing anyway"
            )
    else:
        session.history.append({"role": "assistant", "content": session.greeting})
        await _safe_send_text(ws, {"type": "ai_text", "text": session.greeting})
        await _synthesize_and_send(ws, session.greeting, session.send_lock)
        await _safe_send_text(ws, {"type": "turn_end"})

        if session.session_id:
            await session_store.init_session(
                session.session_id,
                candidate_id=session.candidate_id,
                system_prompt=session.system_prompt,
                greeting=session.greeting,
                questions=session.questions,
            )
            await session_store.mark_greeting_sent(session.session_id, session.history)

    async def _handle_audio(audio_bytes: bytes):
        logger.info(f"Received {len(audio_bytes)} bytes of user audio")

        if session.session_id:
            await session_store.set_turn_in_flight(session.session_id, True)

        try:
            t0 = time.perf_counter()
            try:
                user_text = await asyncio.to_thread(stt.transcribe_audio, audio_bytes)
            except Exception as e:
                logger.exception("STT failed")
                await _safe_send_text(ws, {"type": "error", "message": f"STT error: {e}"})
                return
            stt_ms = (time.perf_counter() - t0) * 1000

            if not user_text:
                logger.info("STT returned empty — skipping turn silently")
                return

            ok = await _safe_send_text(ws, {
                "type": "user_text",
                "text": user_text,
                "stt_ms": round(stt_ms),
            })
            if not ok:
                logger.info("Client disconnected during STT — aborting turn")
                return
            session.history.append({"role": "user", "content": user_text})

            t0 = time.perf_counter()
            first_token_ms = None
            buffer = ""
            full_response = ""

            try:
                async for token in llm.stream_completion(
                    session.build_llm_messages(user_text)
                ):
                    if first_token_ms is None:
                        first_token_ms = (time.perf_counter() - t0) * 1000
                        logger.info(f"LLM TTFT: {first_token_ms:.0f}ms")

                    buffer += token
                    full_response += token

                    sentences, buffer = _split_sentences(buffer)
                    for sent in sentences:
                        await _synthesize_and_send(ws, sent, session.send_lock)

                if buffer.strip():
                    await _synthesize_and_send(ws, buffer.strip(), session.send_lock)

            except Exception as e:
                logger.exception("LLM failed")
                await _safe_send_text(ws, {"type": "error", "message": f"LLM error: {e}"})
                return

            session.history.append({"role": "assistant", "content": full_response})
            session.advance()
            logger.info(
                f"AI: {full_response!r}  "
                f"[q={session.current_idx}/{len(session.questions)}]"
            )
            await _safe_send_text(ws, {"type": "ai_text_final", "text": full_response})
            await _safe_send_text(ws, {"type": "turn_end"})

            if session.session_id:
                await session_store.commit_turn(session.session_id, session.history)

            if session.is_complete():
                await _safe_send_text(ws, {"type": "interview_complete"})
                if session.session_id:
                    await session_store.clear_session(session.session_id)
        finally:
            # Always clears, regardless of which return path was taken above —
            # a resume handshake checks this flag to decide whether a turn is
            # still being processed server-side (see session_store.py).
            if session.session_id:
                await session_store.set_turn_in_flight(session.session_id, False)

    # Process any audio that arrived before the greeting (PoC frontend only)
    if pending_audio:
        await _handle_audio(pending_audio)

    try:
        while True:
            msg = await ws.receive()

            if msg.get("type") == "websocket.disconnect":
                break

            if "bytes" in msg and msg["bytes"] is not None:
                await _handle_audio(msg["bytes"])

            elif "text" in msg and msg["text"] is not None:
                try:
                    ctrl = json.loads(msg["text"])
                except json.JSONDecodeError:
                    continue
                if ctrl.get("type") == "reset":
                    session.history.clear()
                    session.current_idx = 0
                    session.history.append(
                        {"role": "assistant", "content": session.greeting}
                    )
                    await _safe_send_text(
                        ws, {"type": "ai_text", "text": session.greeting}
                    )
                    await _synthesize_and_send(ws, session.greeting, session.send_lock)
                    await _safe_send_text(ws, {"type": "turn_end"})
                    if session.session_id:
                        await session_store.init_session(
                            session.session_id,
                            candidate_id=session.candidate_id,
                            system_prompt=session.system_prompt,
                            greeting=session.greeting,
                            questions=session.questions,
                        )
                        await session_store.mark_greeting_sent(session.session_id, session.history)
                elif ctrl.get("type") == "start":
                    # Late-arriving start — update system prompt for next turn
                    session.system_prompt = (
                        ctrl.get("system_prompt") or session.system_prompt
                    )

    except WebSocketDisconnect:
        logger.info("Client disconnected.")
    except Exception as e:
        logger.exception(f"Unhandled error in websocket handler: {e}")
        try:
            await ws.close()
        except Exception:
            pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=os.getenv("HOST", "0.0.0.0"),
        port=int(os.getenv("PORT", "8000")),
        reload=False,
    )
